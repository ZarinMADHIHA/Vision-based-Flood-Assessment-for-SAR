"""
Integrated Pipeline: RF-DETR Segmentation + Depth Anything V3 + 3D Reconstruction

Uses DA3's native API for depth estimation with model-predicted intrinsics
and confidence maps. Back-projects using the correct K_inv @ pixel * depth
formula, avoiding FOV guessing and destructive depth normalization.
"""

import sys
import math
import torch
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Dict, Optional

try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    print("Warning: Open3D not available. Mesh/GLB generation will be disabled.")

# COCO class colors for visualization (distinct colors per class)
CLASS_COLORS = [
    [174, 199, 232], [152, 223, 138], [255, 152, 150], [197, 176, 213],
    [196, 156, 148], [247, 182, 210], [199, 199, 199], [219, 219, 141],
    [158, 218, 229], [255, 127, 14],  [44, 160, 44],   [214, 39, 40],
    [148, 103, 189], [140, 86, 75],   [227, 119, 194], [127, 127, 127],
    [188, 189, 34],  [23, 190, 207],  [31, 119, 180],  [255, 187, 120],
]

# Color overrides keyed by lowercase substring of class name.
# Handles both clean names and garbled Roboflow-export category names.
CLASS_COLOR_OVERRIDES = {
    # Flood / water
    "flood": [30, 100, 255],
    "water": [30, 100, 255],
    # House / building
    "house": [255, 230, 0],
    "building": [255, 230, 0],
    # Human — garbled Roboflow separator "---..." and clean variants
    "----------": [255, 80, 80],
    "human": [255, 80, 80],
    "person": [255, 80, 80],
    "people": [255, 80, 80],
    # Vehicle — garbled Roboflow project name contains "ntut"
    "ntut": [255, 140, 0],
    "vehicle": [255, 140, 0],
    "car": [255, 140, 0],
    "truck": [255, 140, 0],
}

# Friendly display names for garbled class names stored in checkpoints
DISPLAY_NAME_OVERRIDES = {
    "----------": "human",
    "ntut": "vehicle",
    "flood": "flood",
    "water": "flood",
    "human": "human",
    "person": "human",
    "vehicle": "vehicle",
    "car": "vehicle",
}


def _friendly_name(raw_name: str) -> str:
    """Return a human-readable display name for a (possibly garbled) class name."""
    low = raw_name.lower()
    for keyword, display in DISPLAY_NAME_OVERRIDES.items():
        if keyword in low:
            return display
    return raw_name


def _detect_model_type(weights_path: str) -> str:
    """Return 'yolo' for .pt files, 'rfdetr' for .pth files."""
    ext = Path(weights_path).suffix.lower()
    if ext == ".pt":
        return "yolo"
    return "rfdetr"


class _YOLODetections:
    """Mimics the sv.Detections interface used by the rest of the pipeline."""

    def __init__(self, result):
        import torch

        if result.masks is None or len(result.boxes) == 0:
            self.mask = None
            self.class_id = np.array([], dtype=np.int32)
            self.confidence = np.array([], dtype=np.float32)
            return

        orig_h, orig_w = result.orig_shape
        masks_tensor = result.masks.data.cpu().numpy()  # (N, mh, mw)
        n = masks_tensor.shape[0]

        self.mask = np.zeros((n, orig_h, orig_w), dtype=bool)
        for i in range(n):
            resized = cv2.resize(
                masks_tensor[i], (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
            )
            self.mask[i] = resized > 0.5

        self.class_id = result.boxes.cls.cpu().numpy().astype(np.int32)
        self.confidence = result.boxes.conf.cpu().numpy().astype(np.float32)

    def __len__(self):
        return len(self.class_id)


class _YOLOAdapter:
    """Wraps ultralytics YOLO to match the RF-DETR model interface."""

    def __init__(self, weights_path: str):
        from ultralytics import YOLO
        self._model = YOLO(weights_path)
        # YOLO .names is already {int: str}
        self.class_names = self._model.names

    def predict(self, image, threshold: float = 0.5) -> _YOLODetections:
        results = self._model(image, conf=threshold, verbose=False)
        return _YOLODetections(results[0])


def _read_num_classes_from_checkpoint(weights_path: str) -> int:
    """Read num_classes from checkpoint args (avoids relying on library defaults)."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    # Prefer the value stored in the checkpoint's class_embed bias shape
    state = ckpt.get("model", ckpt)
    if "class_embed.bias" in state:
        return int(state["class_embed.bias"].shape[0])
    # Fallback: read from saved args
    args = ckpt.get("args")
    if args is not None:
        return getattr(args, "num_classes", 91)
    return 91


class IntegratedPipeline:
    def __init__(
        self,
        da3_model_dir: str = "./checkpoints/DA3-BASE",
        seg_weights: str = None,
        class_names: list = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        self._seg_weights = seg_weights
        self._user_class_names = class_names
        print(f"Using device: {self.device}")

        self.da3_model = self._load_da3(da3_model_dir)
        self.seg_model = None  # Lazy-loaded on first use

    # ── DA3 ──────────────────────────────────────────────────────────────────

    def _load_da3(self, model_dir: str):
        """Load DA3 via its native API."""
        try:
            from depth_anything_3.api import DepthAnything3
        except ModuleNotFoundError:
            # Fallback: add the src dir relative to the model checkpoint location
            sys.path.insert(0, str(Path(model_dir).resolve().parent.parent / "src"))
            from depth_anything_3.api import DepthAnything3

        print(f"Loading Depth Anything V3 from {model_dir}...")
        model = DepthAnything3.from_pretrained(model_dir)
        model = model.to(self.device)
        model.eval()
        print("  Depth Anything V3 loaded")
        return model

    # ── RF-DETR ───────────────────────────────────────────────────────────────

    def _detect_seg_variant(self, weights_path: str) -> str:
        """Auto-detect RF-DETR Seg variant from checkpoint positional embedding shape."""
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        pe_key = "backbone.0.encoder.encoder.embeddings.position_embeddings"
        resolution = None
        state = ckpt.get("model", ckpt)
        if pe_key in state:
            num_patches = state[pe_key].shape[1] - 1
            side = int(math.sqrt(num_patches))
            resolution = side * 12
        if resolution is None:
            args = ckpt.get("args")
            if args is not None:
                resolution = getattr(args, "resolution", None)
        res_to_variant = {
            312: "nano", 384: "small", 432: "medium",
            504: "large", 624: "xlarge", 768: "2xlarge",
        }
        variant = res_to_variant.get(resolution, "large")
        print(f"  Auto-detected variant: RFDETRSeg-{variant} (resolution={resolution})")
        return variant

    def _load_seg_model(self):
        """Load segmentation model — auto-detects YOLO (.pt) vs RF-DETR (.pth)."""
        if self._seg_weights:
            model_type = _detect_model_type(self._seg_weights)
        else:
            model_type = "rfdetr"

        if model_type == "yolo":
            return self._load_yolo_model()
        return self._load_rfdetr_model()

    def _load_yolo_model(self):
        print(f"Loading YOLO segmentation model: {self._seg_weights}")
        model = _YOLOAdapter(self._seg_weights)
        print(f"  YOLO loaded — class names: {model.class_names}")
        return model

    def _load_rfdetr_model(self):
        """Load RF-DETR segmentation model.

        FIX: passes num_classes read directly from the checkpoint so the class
        head is always the right size, regardless of library defaults.
        """
        import rfdetr

        if self._seg_weights:
            variant = self._detect_seg_variant(self._seg_weights)
            num_classes = _read_num_classes_from_checkpoint(self._seg_weights)
            print(f"  Checkpoint num_classes: {num_classes}")

            variant_cls = {
                "nano":    rfdetr.RFDETRSegNano,
                "small":   rfdetr.RFDETRSegSmall,
                "medium":  rfdetr.RFDETRSegMedium,
                "large":   rfdetr.RFDETRSegLarge,
                "xlarge":  rfdetr.RFDETRSegXLarge,
                "2xlarge": rfdetr.RFDETRSeg2XLarge,
            }
            cls = variant_cls[variant]
            print(f"Loading {cls.__name__} with weights: {self._seg_weights}")
            model = cls(pretrain_weights=self._seg_weights, num_classes=num_classes)
            model.model.reinitialize_detection_head(num_classes)
        else:
            print("Loading RF-DETR SegLarge (COCO pretrained)...")
            model = rfdetr.RFDETRSegLarge()

        if self._user_class_names:
            model.model.class_names = self._user_class_names
            print(f"  Using user-provided class names: {self._user_class_names}")

        model.optimize_for_inference()
        print("  RF-DETR optimized for inference")

        # RF-DETR class_names is 1-indexed ({1:"flood",...}) but predict() returns
        # 0-indexed class IDs. Remap to 0-indexed and store on a custom attribute
        # so optimize_for_inference() or wrapper properties can't overwrite it.
        raw_names = model.class_names
        if raw_names and isinstance(raw_names, dict) and min(raw_names.keys()) == 1:
            raw_names = {k - 1: v for k, v in raw_names.items()}
            print(f"  Remapped class_names to 0-indexed: {raw_names}")
        raw_names = {k: str(v) for k, v in raw_names.items()}  # ensure str values
        model._mvsar_class_names = raw_names

        friendly = {k: _friendly_name(v) for k, v in raw_names.items()}
        print(f"  RF-DETR loaded — class names : {raw_names}")
        print(f"  RF-DETR loaded — display names: {friendly}")
        return model

    # ── Inference ─────────────────────────────────────────────────────────────

    def run_depth(self, image_path: str, process_res: int = 504,
                  conf_percentile: float = 10.0):
        """Run DA3 inference, returning Prediction with depth, intrinsics, conf, sky."""
        prediction = self.da3_model.inference(
            image=[image_path],
            process_res=process_res,
            conf_thresh_percentile=conf_percentile,
        )
        return prediction

    def run_segmentation(self, image_path: str, threshold: float = 0.5):
        """Run RF-DETR segmentation, returning sv.Detections."""
        if self.seg_model is None:
            self.seg_model = self._load_seg_model()
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        detections = self.seg_model.predict(img, threshold=threshold)
        return detections

    # ── 3-D helpers ───────────────────────────────────────────────────────────

    def get_conf_threshold(self, conf: np.ndarray, sky: np.ndarray = None,
                           percentile: float = 40.0) -> float:
        if sky is not None and (~sky).sum() > 10:
            conf_pixels = conf[~sky]
        else:
            conf_pixels = conf.ravel()
        lower = np.percentile(conf_pixels, percentile)
        upper = np.percentile(conf_pixels, 90.0)
        return min(lower, upper)

    def backproject(self, prediction, conf_percentile: float = 10.0):
        """Back-project depth to 3D using model-predicted intrinsics (or a 60° FOV default)."""
        depth = prediction.depth[0]
        conf = prediction.conf[0] if prediction.conf is not None else None
        sky = prediction.sky[0].astype(bool) if prediction.sky is not None else None
        image = prediction.processed_images[0]

        H, W = depth.shape
        if prediction.intrinsics is not None:
            K = prediction.intrinsics[0]
        else:
            # Default pinhole: 60° horizontal FOV, principal point at image centre
            f = W / (2 * math.tan(math.radians(60) / 2))
            K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=np.float64)
            print(f"  Using default intrinsics (60° FOV, f={f:.1f})")

        valid = np.isfinite(depth) & (depth > 0)
        if sky is not None:
            valid &= ~sky
        if conf is not None:
            conf_thr = self.get_conf_threshold(conf, sky, conf_percentile)
            valid &= (conf >= conf_thr)
            print(f"  Confidence threshold: {conf_thr:.4f} (percentile={conf_percentile})")

        print(f"  Valid pixels: {valid.sum()} / {H*W} ({100*valid.sum()/(H*W):.1f}%)")

        vs, us = np.where(valid)
        ones = np.ones_like(us)
        pix = np.stack([us, vs, ones], axis=0).astype(np.float64)

        K_inv = np.linalg.inv(K.astype(np.float64))
        rays = K_inv @ pix
        d_vals = depth[valid].astype(np.float64)
        xyz = (rays * d_vals[None, :]).T
        colors = image[valid]

        return xyz.astype(np.float32), colors, valid

    def align_seg_masks(self, detections, da3_shape):
        """Resize RF-DETR segmentation masks to DA3 processing resolution."""
        if detections is None or detections.mask is None or len(detections.mask) == 0:
            return None, None, None

        H, W = da3_shape
        n_det = len(detections.mask)
        masks_resized = np.zeros((n_det, H, W), dtype=bool)
        for i in range(n_det):
            mask = detections.mask[i].astype(np.uint8)
            resized = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
            masks_resized[i] = resized.astype(bool)

        return masks_resized, detections.class_id, detections.confidence

    def assign_class_labels(self, valid_mask, seg_masks, class_ids):
        """Assign a class label to each valid 3D point from overlapping seg masks."""
        H, W = valid_mask.shape
        label_map = np.full((H, W), -1, dtype=np.int32)
        if seg_masks is not None:
            for i in reversed(range(len(seg_masks))):
                label_map[seg_masks[i]] = class_ids[i]
        return label_map[valid_mask]

    def assign_instance_labels(self, valid_mask, seg_masks, seg_class_ids, seg_confs, class_names):
        """Assign a unique instance ID to each valid 3D point.

        Returns:
            instance_labels: int array (N,) — instance ID per point, -1 = background
            instance_info:   dict[int, dict] — instance_id → class/name/confidence
        """
        H, W = valid_mask.shape
        label_map = np.full((H, W), -1, dtype=np.int32)
        instance_info = {}
        if seg_masks is not None:
            # Count per-class to build human_1, human_2, ... labels
            class_counters: dict[str, int] = {}
            for i in reversed(range(len(seg_masks))):
                label_map[seg_masks[i]] = i
            for i in range(len(seg_masks)):
                cid = int(seg_class_ids[i])
                cname = _friendly_name(class_names.get(cid, f"class_{cid}"))
                class_counters[cname] = class_counters.get(cname, 0) + 1
                instance_info[i] = {
                    "class_id": cid,
                    "class_name": cname,
                    "instance_label": f"{cname}_{class_counters[cname]}",
                    "confidence": round(float(seg_confs[i]) if seg_confs is not None else 0.0, 3),
                }
        return label_map[valid_mask], instance_info

    def _get_class_color(self, class_id: int, class_names: dict) -> list:
        name = class_names.get(class_id, "").lower()
        for keyword, color in CLASS_COLOR_OVERRIDES.items():
            if keyword in name:
                return color
        return CLASS_COLORS[class_id % len(CLASS_COLORS)]

    def colorize_by_class(self, colors_rgb, labels, class_names: dict = None,
                          class_alpha: float = 0.80):
        """Color segmented points by class; background keeps original image color.

        class_alpha controls how dominant the class color is for segmented
        regions (0 = original image, 1 = pure class color).
        """
        if class_names is None:
            class_names = {}
        out = colors_rgb.astype(np.float32).copy()
        for label in np.unique(labels):
            if label == -1:
                continue
            mask = labels == label
            class_color = np.array(
                self._get_class_color(label, class_names), dtype=np.float32
            )
            out[mask] = (1 - class_alpha) * out[mask] + class_alpha * class_color
        return np.clip(out, 0, 255).astype(np.uint8)

    # ── I/O ──────────────────────────────────────────────────────────────────

    def save_ply(self, xyz: np.ndarray, colors_uint8: np.ndarray, filename: str):
        if OPEN3D_AVAILABLE:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz)
            pcd.colors = o3d.utility.Vector3dVector(
                colors_uint8.astype(np.float64) / 255.0
            )
            o3d.io.write_point_cloud(filename, pcd)
        else:
            with open(filename, "w") as f:
                f.write("ply\nformat ascii 1.0\n")
                f.write(f"element vertex {len(xyz)}\n")
                f.write(
                    "property float x\nproperty float y\nproperty float z\n"
                    "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                    "end_header\n"
                )
                for i in range(len(xyz)):
                    x, y, z = xyz[i]
                    r, g, b = colors_uint8[i]
                    f.write(f"{x} {y} {z} {r} {g} {b}\n")

    def generate_mesh(self, xyz: np.ndarray, colors_uint8: np.ndarray, filename: str):
        if not OPEN3D_AVAILABLE:
            print("  Open3D required for mesh generation, skipping.")
            return None
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(
            colors_uint8.astype(np.float64) / 255.0
        )
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )
        pcd.orient_normals_consistent_tangent_plane(k=15)
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=9
        )
        densities = np.asarray(densities)
        mesh.remove_vertices_by_mask(densities < np.percentile(densities, 5))
        o3d.io.write_triangle_mesh(filename, mesh)
        print(
            f"  Saved mesh: {filename} "
            f"({len(mesh.vertices)} vertices, {len(mesh.triangles)} faces)"
        )
        return mesh

    def _create_text_billboard(self, text: str, position: np.ndarray,
                               color: list, width: float):
        import trimesh
        from PIL import Image, ImageDraw, ImageFont

        img_w, img_h = 512, 128
        img = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        pad = 8
        draw.rounded_rectangle(
            [pad, pad, img_w - pad, img_h - pad],
            radius=16,
            fill=(color[0], color[1], color[2], 200),
        )
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 52
            )
        except (OSError, IOError):
            font = ImageFont.load_default(size=40)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((img_w - tw) // 2, (img_h - th) // 2), text,
                  fill=(255, 255, 255, 255), font=font)
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        height = width * (img_h / img_w)
        hw, hh = width / 2, height / 2
        px, py, pz = position
        vertices = np.array([
            [px - hw, py + hh, pz], [px + hw, py + hh, pz],
            [px + hw, py - hh, pz], [px - hw, py - hh, pz],
            [px - hw, py + hh, pz], [px + hw, py + hh, pz],
            [px + hw, py - hh, pz], [px - hw, py - hh, pz],
        ], dtype=np.float64)
        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [6, 5, 4], [7, 6, 4],
        ], dtype=np.int64)
        uv = np.array([
            [0, 1], [1, 1], [1, 0], [0, 0],
            [1, 1], [0, 1], [0, 0], [1, 0],
        ], dtype=np.float64)
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=img, alphaMode="BLEND", doubleSided=True,
        )
        visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
        return trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual)

    def save_glb(self, xyz: np.ndarray, colors_uint8: np.ndarray,
                 labels: np.ndarray, class_names: dict, filename: str,
                 poisson_depth: int = 9):
        """Generate a GLB mesh with floating class-name billboards."""
        if not OPEN3D_AVAILABLE:
            print("  Open3D required for GLB export, skipping.")
            return None
        import trimesh

        xyz_glb = xyz.copy()
        xyz_glb[:, 1] = -xyz_glb[:, 1]
        xyz_glb[:, 2] = -xyz_glb[:, 2]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz_glb)
        pcd.colors = o3d.utility.Vector3dVector(
            colors_uint8.astype(np.float64) / 255.0
        )
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )
        pcd.orient_normals_towards_camera_location(camera_location=[0.0, 0.0, 0.0])

        print(f"  Poisson depth: {poisson_depth}")
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=poisson_depth
        )
        densities = np.asarray(densities)
        mesh.remove_vertices_by_mask(densities < np.percentile(densities, 5))
        mesh.compute_vertex_normals()

        verts = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        vcols = (np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
        vcols_rgba = np.column_stack(
            [vcols, np.full(len(vcols), 255, dtype=np.uint8)]
        )
        main_mesh = trimesh.Trimesh(
            vertices=verts, faces=faces, vertex_colors=vcols_rgba
        )
        main_mesh.fix_normals()

        scene = trimesh.Scene()
        scene.add_geometry(main_mesh, node_name="scene_mesh")

        bbox_extent = xyz_glb.max(axis=0) - xyz_glb.min(axis=0)
        billboard_width = float(np.max(bbox_extent)) * 0.12

        detected_ids = sorted(set(int(l) for l in np.unique(labels) if l != -1))
        for cid in detected_ids:
            mask = labels == cid
            centroid = xyz_glb[mask].mean(axis=0).copy()
            centroid[1] += billboard_width * 1.2
            raw_name = class_names.get(cid, f"class_{cid}")
            display = _friendly_name(raw_name)
            color = self._get_class_color(cid, class_names)
            billboard = self._create_text_billboard(
                display, centroid, color, billboard_width
            )
            scene.add_geometry(billboard, node_name=f"label_{display}_{cid}")
            print(
                f"  Added label: '{display}' at "
                f"[{centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}]"
            )

        scene.export(filename, file_type="glb")
        print(
            f"  Saved GLB: {filename} "
            f"({len(verts)} mesh verts, {len(detected_ids)} labels)"
        )
        return main_mesh

    def visualize_depth(self, depth: np.ndarray, save_path: str):
        plt.figure(figsize=(10, 8))
        plt.imshow(depth, cmap="turbo")
        plt.colorbar(label="Depth (m)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()

    # ── Height statistics ─────────────────────────────────────────────────────

    def compute_height_statistics(self, depth_map, valid_mask, labels, class_names):
        """Compute per-class relative height statistics."""
        depth_valid = depth_map[valid_mask]
        ground_level = float(np.percentile(depth_valid, 95))
        height_valid = ground_level - depth_valid
        unique_labels = np.unique(labels)

        stats = {
            "ground_reference_depth": round(ground_level, 4),
            "scene": {
                "mean_height": round(float(np.mean(height_valid)), 4),
                "median_height": round(float(np.median(height_valid)), 4),
                "min_height": round(float(height_valid.min()), 4),
                "max_height": round(float(height_valid.max()), 4),
                "std": round(float(np.std(height_valid)), 4),
                "num_points": int(len(height_valid)),
            },
        }

        class_stats = {}
        for label in unique_labels:
            mask = labels == label
            h = height_valid[mask]
            raw_name = class_names.get(label, f"class_{label}")
            name = "background" if label == -1 else _friendly_name(raw_name)
            class_stats[name] = {
                "class_id": int(label),
                "mean_height": round(float(np.mean(h)), 4),
                "median_height": round(float(np.median(h)), 4),
                "min_height": round(float(h.min()), 4),
                "max_height": round(float(h.max()), 4),
                "std": round(float(np.std(h)), 4),
                "num_points": int(len(h)),
                "pct_of_scene": round(100 * len(h) / len(height_valid), 1),
            }
        stats["classes"] = class_stats

        sc = stats["scene"]
        print("\n  Relative Height Statistics (ground = 0):")
        print(
            f"  {'Class':<20} {'Points':>8} {'%Scene':>7} "
            f"{'Mean(m)':>9} {'Median':>9} {'Min':>9} {'Max':>9}"
        )
        print(f"  {'-'*20} {'-'*8} {'-'*7} {'-'*9} {'-'*9} {'-'*9} {'-'*9}")
        print(
            f"  {'[scene]':<20} {sc['num_points']:>8} {'100.0':>7} "
            f"{sc['mean_height']:>9.4f} {sc['median_height']:>9.4f} "
            f"{sc['min_height']:>9.4f} {sc['max_height']:>9.4f}"
        )
        for name, cs in class_stats.items():
            print(
                f"  {name:<20} {cs['num_points']:>8} {cs['pct_of_scene']:>6.1f}% "
                f"{cs['mean_height']:>9.4f} {cs['median_height']:>9.4f} "
                f"{cs['min_height']:>9.4f} {cs['max_height']:>9.4f}"
            )

        detected = {n: s for n, s in class_stats.items() if s["class_id"] != -1}
        if len(detected) > 1:
            names = list(detected.keys())
            pairwise = {}
            print("\n  Pairwise Height Comparison:")
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    diff = (
                        detected[names[i]]["mean_height"]
                        - detected[names[j]]["mean_height"]
                    )
                    higher = names[i] if diff > 0 else names[j]
                    print(
                        f"    {names[i]} vs {names[j]}: "
                        f"delta={abs(diff):.4f}m  ({higher} is higher)"
                    )
                    pairwise[f"{names[i]}_vs_{names[j]}"] = {
                        "delta_height": round(abs(diff), 4),
                        "higher": higher,
                    }
            stats["pairwise"] = pairwise

        return stats

    def compute_instance_height_statistics(self, depth_map, valid_mask, instance_labels, instance_info):
        """Per-instance height stats with comparison against flood mean height."""
        depth_valid = depth_map[valid_mask]
        ground_level = float(np.percentile(depth_valid, 95))
        height_valid = ground_level - depth_valid

        per_instance = {}
        flood_heights = []

        for iid, info in instance_info.items():
            mask = instance_labels == iid
            if not mask.any():
                continue
            h = height_valid[mask]
            per_instance[iid] = {
                **info,
                "mean_height":   round(float(np.mean(h)), 4),
                "median_height": round(float(np.median(h)), 4),
                "min_height":    round(float(h.min()), 4),
                "max_height":    round(float(h.max()), 4),
                "num_points":    int(len(h)),
            }
            if info["class_name"] == "flood":
                flood_heights.extend(h.tolist())

        flood_mean = float(np.mean(flood_heights)) if flood_heights else None
        for s in per_instance.values():
            if flood_mean is not None and s["class_name"] != "flood":
                delta = s["mean_height"] - flood_mean
                s["vs_flood_delta"] = round(delta, 4)
                s["vs_flood"] = (
                    f"{'↑' if delta >= 0 else '↓'} {abs(delta):.3f}m "
                    f"{'above' if delta >= 0 else 'below'} flood"
                )
            else:
                s["vs_flood_delta"] = None
                s["vs_flood"] = "—"

        return per_instance, flood_mean

    def compute_instance_geometry(self, xyz, instance_labels, instance_info,
                                   target_classes=("house", "human", "vehicle")):
        """Per-instance 3D centroid, bounding box, and extents.

        Restricted to `target_classes` (house / human / vehicle) — these are
        discrete objects with a meaningful centroid/extent, unlike `flood`
        which is a scene-covering region already summarized elsewhere.

        xyz and instance_labels must be point-aligned (same ordering as
        produced by backproject() / assign_instance_labels(), i.e. both
        already restricted to the valid-depth mask).
        """
        geometry = {}
        for iid, info in instance_info.items():
            if info["class_name"] not in target_classes:
                continue
            mask = instance_labels == iid
            if not mask.any():
                continue
            pts = xyz[mask]
            bbox_min = pts.min(axis=0)
            bbox_max = pts.max(axis=0)
            centroid = pts.mean(axis=0)
            dims = bbox_max - bbox_min
            geometry[info["instance_label"]] = {
                "class_name": info["class_name"],
                "confidence": info["confidence"],
                "centroid": [round(float(v), 4) for v in centroid],
                "bbox_min": [round(float(v), 4) for v in bbox_min],
                "bbox_max": [round(float(v), 4) for v in bbox_max],
                "dimensions": [round(float(v), 4) for v in dims],
                "num_points": int(mask.sum()),
            }

        if geometry:
            print("\n  3D Geometric Coordinates (target classes: house / human / vehicle):")
            print(f"  {'Instance':<14} {'Centroid (x,y,z)':<28} {'Size (w×h×d) m':<24} {'Pts':>6}")
            print(f"  {'-'*14} {'-'*28} {'-'*24} {'-'*6}")
            for label, g in geometry.items():
                cx, cy, cz = g["centroid"]
                dx, dy, dz = g["dimensions"]
                print(
                    f"  {label:<14} ({cx:7.3f},{cy:7.3f},{cz:7.3f})    "
                    f"{dx:6.3f}×{dy:6.3f}×{dz:6.3f}         {g['num_points']:>6}"
                )

        return geometry

    # ── Main process ──────────────────────────────────────────────────────────

    def process_image(
        self,
        image_path: str,
        output_dir: str = "./output",
        conf_percentile: float = 10.0,
        seg_threshold: float = 0.5,
        generate_mesh: bool = False,
        export_glb: bool = False,
        poisson_depth: int = 9,
    ) -> Dict:
        """Complete pipeline: DA3 depth + RF-DETR segmentation + 3D reconstruction."""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        image_path = str(Path(image_path).resolve())
        img_stem = Path(image_path).stem

        print(f"\n{'='*60}")
        print(f"Processing: {image_path}")
        print(f"{'='*60}")

        # 1. DA3 depth
        print("\n[1/7] Running Depth Anything V3 (native API)...")
        prediction = self.run_depth(image_path, conf_percentile=conf_percentile)
        depth = prediction.depth[0]
        print(f"  Depth shape: {depth.shape}")
        print(f"  Depth range: [{depth.min():.3f}, {depth.max():.3f}] m")
        if prediction.intrinsics is not None:
            print(f"  Intrinsics (predicted):\n{prediction.intrinsics[0]}")
        else:
            print("  Intrinsics: not predicted by this model (will use default FOV)")
        da3_h, da3_w = depth.shape

        # 2. Save depth
        print("\n[2/7] Saving depth outputs...")
        self.visualize_depth(depth, str(output_dir / f"{img_stem}_depth.png"))
        np.save(str(output_dir / f"{img_stem}_depth.npy"), depth)
        print(f"  Saved {img_stem}_depth.png and {img_stem}_depth.npy")

        # 3. Segmentation (YOLO or RF-DETR)
        model_type = _detect_model_type(self._seg_weights) if self._seg_weights else "rfdetr"
        print(f"\n[3/7] Running segmentation ({model_type.upper()})...")
        detections = self.run_segmentation(image_path, threshold=seg_threshold)
        raw_class_names = (getattr(self.seg_model, '_mvsar_class_names', None)
                           or (self.seg_model.class_names if self.seg_model else {}))
        # Use friendly display names throughout
        class_names = {k: _friendly_name(v) for k, v in raw_class_names.items()}
        n_det = len(detections) if detections is not None else 0
        print(f"  Detected {n_det} objects")
        if n_det > 0 and detections.class_id is not None:
            for i in range(n_det):
                cid = int(detections.class_id[i])
                conf = float(detections.confidence[i]) if detections.confidence is not None else 0
                print(f"    [{i}] {class_names.get(cid, f'class_{cid}')} (id={cid}, conf={conf:.2f})")

        seg_masks, seg_class_ids, seg_confs = self.align_seg_masks(
            detections, (da3_h, da3_w)
        )

        # 4. Back-project to 3D
        print("\n[4/7] Back-projecting to 3D...")
        xyz, colors, valid_mask = self.backproject(
            prediction, conf_percentile=conf_percentile
        )
        print(f"  Point cloud: {len(xyz)} points")
        labels = self.assign_class_labels(valid_mask, seg_masks, seg_class_ids)
        colored = self.colorize_by_class(colors, labels, raw_class_names)
        ply_path = output_dir / f"{img_stem}_pointcloud.ply"
        self.save_ply(xyz, colored, str(ply_path))
        print(
            f"  Saved {ply_path.name} "
            f"({len(xyz)} points, {(labels != -1).sum()} segmented)"
        )

        # 5. Height statistics
        print("\n[5/7] Computing relative height statistics...")
        depth_stats = self.compute_height_statistics(
            depth, valid_mask, labels, raw_class_names
        )
        instance_labels, instance_info = self.assign_instance_labels(
            valid_mask, seg_masks, seg_class_ids, seg_confs, raw_class_names
        )
        instance_stats, flood_ref = self.compute_instance_height_statistics(
            depth, valid_mask, instance_labels, instance_info
        )
        instance_geometry = self.compute_instance_geometry(
            xyz, instance_labels, instance_info
        )

        # 6. Optional mesh
        print("\n[6/7] Mesh generation...")
        if generate_mesh:
            self.generate_mesh(
                xyz, colored, str(output_dir / f"{img_stem}_mesh.ply")
            )
        else:
            print("  Skipped (use --generate-mesh to enable)")

        # 7. GLB export
        glb_path = None
        print("\n[7/7] GLB export...")
        if export_glb:
            glb_path = str(output_dir / f"{img_stem}_scene.glb")
            self.save_glb(
                xyz, colored, labels, raw_class_names, glb_path,
                poisson_depth=poisson_depth,
            )
        else:
            print("  Skipped (use --export-glb to enable)")

        # Save reference image
        import shutil
        shutil.copy2(
            image_path,
            str(output_dir / f"{img_stem}_original{Path(image_path).suffix}"),
        )

        # Save metadata JSON
        import json
        meta = {
            "image_path": image_path,
            "depth_shape": list(depth.shape),
            "depth_range": [float(depth.min()), float(depth.max())],
            "intrinsics": prediction.intrinsics[0].tolist() if prediction.intrinsics is not None else None,
            "num_points": len(xyz),
            "num_detections": n_det,
            "conf_percentile": conf_percentile,
            "seg_threshold": seg_threshold,
            "detections": [
                {
                    "class_id": int(detections.class_id[i]),
                    "class_name": class_names.get(int(detections.class_id[i]), "unknown"),
                    "confidence": float(detections.confidence[i]),
                }
                for i in range(n_det)
            ] if n_det > 0 and detections.class_id is not None else [],
            "height_statistics": depth_stats,
            "instance_stats": {s["instance_label"]: {k: v for k, v in s.items() if k != "instance_label"}
                               for s in instance_stats.values()},
            "instance_geometry": instance_geometry,
        }
        with open(output_dir / f"{img_stem}_metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        print(f"\n{'='*60}")
        print(f"Processing complete! Output: {output_dir.resolve()}")
        print(f"{'='*60}\n")

        return {
            "prediction": prediction,
            "detections": detections,
            "point_cloud": {"xyz": xyz, "colors": colors, "labels": labels},
            "depth_statistics": depth_stats,
            "instance_stats": instance_stats,
            "instance_geometry": instance_geometry,
            "flood_reference_height": flood_ref,
            "output_dir": str(output_dir),
            "glb_path": glb_path,
            "depth_png": str(output_dir / f"{img_stem}_depth.png"),
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="DA3 Depth + RF-DETR Segmentation + 3D Reconstruction Pipeline"
    )
    parser.add_argument("--image", type=str, required=True,
                        help="Path to input image")
    parser.add_argument("--output", type=str, default="./output",
                        help="Output directory")
    parser.add_argument("--model-dir", type=str, default="depth-anything/DA3METRIC-LARGE",
                        help="DA3 model: HuggingFace ID (e.g. depth-anything/DA3METRIC-LARGE) "
                             "or local checkpoint path")
    parser.add_argument("--seg-weights", type=str, default=None,
                        help="Path to segmentation weights: YOLO .pt or RF-DETR .pth "
                             "(auto-detected from extension; default: COCO pretrained SegLarge)")
    parser.add_argument("--class-names", type=str, nargs="+", default=None,
                        help="Override class names (e.g. --class-names human vehicle flood)")
    parser.add_argument("--conf-percentile", type=float, default=10.0,
                        help="DA3 confidence filtering percentile (0-100)")
    parser.add_argument("--seg-threshold", type=float, default=0.5,
                        help="RF-DETR detection confidence threshold")
    parser.add_argument("--generate-mesh", action="store_true",
                        help="Enable Poisson mesh generation (.ply)")
    parser.add_argument("--export-glb", action="store_true",
                        help="Export GLB scene for web 3D viewers")
    parser.add_argument("--poisson-depth", type=int, default=9,
                        help="Poisson reconstruction depth (6=fast, 12=fine)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda/cpu)")
    args = parser.parse_args()

    pipeline = IntegratedPipeline(
        da3_model_dir=args.model_dir,
        seg_weights=args.seg_weights,
        class_names=args.class_names,
        device=args.device,
    )
    pipeline.process_image(
        image_path=args.image,
        output_dir=args.output,
        conf_percentile=args.conf_percentile,
        seg_threshold=args.seg_threshold,
        generate_mesh=args.generate_mesh,
        export_glb=args.export_glb,
        poisson_depth=args.poisson_depth,
    )


if __name__ == "__main__":
    main()
