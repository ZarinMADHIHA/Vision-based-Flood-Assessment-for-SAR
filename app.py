"""
MV-SAR Web App
==============
Gradio interface for the Flood Level Detector in Context pipeline.
Combines RF-DETR instance segmentation with Depth Anything V3 to produce
a 3D segmented scene, relative height statistics, and a GLB for web viewing.

Run:
    python app.py
    python app.py --share          # public Gradio link
    python app.py --port 7861
"""

import argparse
import tempfile
import shutil
from pathlib import Path

import gradio as gr

from pipeline.seg_depth_3d import (
    IntegratedPipeline,
    CLASS_COLORS,
    CLASS_COLOR_OVERRIDES,
    _friendly_name,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEFAULT_DA3_DIR   = "depth-anything/DA3METRIC-LARGE"
DEFAULT_WEIGHTS   = "./checkpoints/yolo11m_seg_v3/weights/best.pt"

# ---------------------------------------------------------------------------
# Global state — pipeline is loaded once and kept in GPU memory
# ---------------------------------------------------------------------------
_pipeline: IntegratedPipeline = None
_loaded_weights_hash: str     = None


def _get_pipeline(da3_dir: str) -> IntegratedPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = IntegratedPipeline(da3_model_dir=da3_dir, seg_weights=None)
    return _pipeline


def _file_hash(path: str) -> str:
    p = Path(path)
    return f"{p.stat().st_size}_{p.stat().st_mtime_ns}"


def _rgb_to_hex(rgb: list) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


# ---------------------------------------------------------------------------
# Output formatters
# ---------------------------------------------------------------------------

def _color_legend(stats: dict) -> str:
    classes = stats.get("classes", {})
    detected = {n: cs for n, cs in classes.items() if cs.get("class_id", -1) != -1}
    if not detected:
        return ""
    lines = ["### Color Legend", ""]
    for name, cs in detected.items():
        cid = cs["class_id"]
        rgb = None
        for kw, col in CLASS_COLOR_OVERRIDES.items():
            if kw in name.lower():
                rgb = col
                break
        if rgb is None:
            rgb = CLASS_COLORS[cid % len(CLASS_COLORS)]
        lines.append(
            f'- <span style="display:inline-block;width:14px;height:14px;'
            f'background:{_rgb_to_hex(rgb)};border:1px solid #888;'
            f'vertical-align:middle;margin-right:6px;border-radius:2px;"></span>'
            f' **{name}** (class {cid})'
        )
    return "\n".join(lines)


def _instance_height_table(instance_stats: dict, flood_ref: float | None) -> str:
    if not instance_stats:
        return "### Per-Instance Heights\n\nNo detections."
    ref = f"{flood_ref:.3f}m" if flood_ref is not None else "N/A"
    lines = [
        f"### Per-Instance Heights  *(flood reference: {ref})*", "",
        "| Instance | Conf | Mean (m) | Median (m) | vs Flood |",
        "|----------|-----:|---------:|-----------:|----------|",
    ]
    for s in instance_stats.values():
        lines.append(
            f"| **{s['instance_label']}** | {s['confidence']:.2f} "
            f"| {s['mean_height']:.3f} | {s['median_height']:.3f} "
            f"| {s['vs_flood']} |"
        )
    return "\n".join(lines)


def _instance_geometry_table(geometry: dict) -> str:
    if not geometry:
        return "### 3D Geometric Coordinates\n\nNo house / human / vehicle instances detected."
    lines = [
        "### 3D Geometric Coordinates *(house / human / vehicle)*", "",
        "| Instance | Conf | Centroid (x, y, z) m | Size (w × h × d) m | Points |",
        "|----------|-----:|-----------------------|---------------------|-------:|",
    ]
    for label, g in geometry.items():
        cx, cy, cz = g["centroid"]
        dx, dy, dz = g["dimensions"]
        lines.append(
            f"| **{label}** | {g['confidence']:.2f} "
            f"| ({cx:.3f}, {cy:.3f}, {cz:.3f}) "
            f"| {dx:.3f} × {dy:.3f} × {dz:.3f} "
            f"| {g['num_points']:,} |"
        )
    return "\n".join(lines)


def _instance_count_table(counts: dict) -> str:
    if not counts:
        return "### Instance Counts\n\nNo detections."
    lines = ["### Instance Counts", "", "| Class | Count |", "|-------|------:|"]
    total = 0
    for name, n in sorted(counts.items()):
        lines.append(f"| {name} | {n} |")
        total += n
    lines.append(f"| **total** | **{total}** |")
    return "\n".join(lines)


def _height_table(stats: dict) -> str:
    sc = stats.get("scene", {})
    lines = [
        "### Per-Class Relative Height Statistics (ground = 0)", "",
        "| Class | Points | % Scene | Mean | Median | Min | Max |",
        "|-------|-------:|--------:|-----:|-------:|----:|----:|",
        f"| **[scene]** | {sc.get('num_points',0):,} | 100.0% "
        f"| {sc.get('mean_height',0):.4f} | {sc.get('median_height',0):.4f} "
        f"| {sc.get('min_height',0):.4f} | {sc.get('max_height',0):.4f} |",
    ]
    for name, cs in stats.get("classes", {}).items():
        lines.append(
            f"| {name} | {cs['num_points']:,} | {cs['pct_of_scene']:.1f}% "
            f"| {cs['mean_height']:.4f} | {cs['median_height']:.4f} "
            f"| {cs['min_height']:.4f} | {cs['max_height']:.4f} |"
        )
    lines += [
        "",
        "*Heights are relative. Ground/water surface = 0; "
        "higher values = closer to camera (drone altitude).*",
    ]
    pairwise = stats.get("pairwise", {})
    if pairwise:
        lines += [
            "", "### Pairwise Height Comparisons", "",
            "| Pair | Delta (m) | Higher |",
            "|------|----------:|--------|",
        ]
        for pair, info in pairwise.items():
            lines.append(
                f"| {pair.replace('_vs_', ' vs ')} "
                f"| {info['delta_height']:.4f} | {info['higher']} |"
            )
    legend = _color_legend(stats)
    if legend:
        lines += ["", legend]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Gradio callback
# ---------------------------------------------------------------------------

def run_pipeline(
    da3_dir, weights_path_str, image,
    seg_thresh, conf_pct, mesh_detail,
):
    if image is None:
        raise gr.Error("Please upload an image.")

    global _loaded_weights_hash
    pipe = _get_pipeline(da3_dir)

    # Reload seg model only when weights path changes
    weights_path = str(Path(weights_path_str.strip()).resolve()) if weights_path_str else None
    if weights_path:
        if not Path(weights_path).is_file():
            raise gr.Error(f"Weights file not found:\n{weights_path}")
        new_hash = _file_hash(weights_path)
        if new_hash != _loaded_weights_hash:
            pipe._seg_weights = weights_path
            pipe.seg_model = None
            _loaded_weights_hash = new_hash
    else:
        if _loaded_weights_hash is not None:
            pipe._seg_weights = None
            pipe.seg_model = None
            _loaded_weights_hash = None

    # Save uploaded image to a temp dir
    tmpdir = tempfile.mkdtemp(prefix="mvsar_")
    if isinstance(image, str):
        ext = Path(image).suffix or ".png"
        img_path = str(Path(tmpdir) / f"input{ext}")
        shutil.copy2(image, img_path)
    else:
        import cv2
        img_path = str(Path(tmpdir) / "input.png")
        cv2.imwrite(img_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    result = pipe.process_image(
        image_path=img_path,
        output_dir=tmpdir,
        conf_percentile=conf_pct,
        seg_threshold=seg_thresh,
        export_glb=True,
        poisson_depth=int(mesh_detail),
    )

    # Build detection metadata
    dets = result["detections"]
    raw_names = pipe.seg_model.class_names if pipe.seg_model else {}
    meta = {
        "num_points": len(result["point_cloud"]["xyz"]),
        "depth_range": [
            float(result["prediction"].depth[0].min()),
            float(result["prediction"].depth[0].max()),
        ],
        "num_detections": len(dets) if dets is not None else 0,
        "detections": [],
    }

    # Count instances per class
    instance_counts: dict[str, int] = {}
    if dets is not None and len(dets) > 0 and dets.class_id is not None:
        for i in range(len(dets)):
            cid = int(dets.class_id[i])
            name = _friendly_name(raw_names.get(cid, "unknown"))
            instance_counts[name] = instance_counts.get(name, 0) + 1
            meta["detections"].append({
                "class_id":   cid,
                "class_name": name,
                "confidence": round(float(dets.confidence[i]), 3),
            })
    meta["instance_counts"] = instance_counts
    meta["instance_geometry"] = result.get("instance_geometry", {})

    count_md     = _instance_count_table(instance_counts)
    inst_ht_md   = _instance_height_table(result.get("instance_stats", {}), result.get("flood_reference_height"))
    geom_md      = _instance_geometry_table(result.get("instance_geometry", {}))
    return result.get("glb_path"), _height_table(result["depth_statistics"]), count_md, inst_ht_md, geom_md, meta


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def build_ui(default_da3: str, default_weights: str):
    with gr.Blocks(title="MV-SAR — Flood Level Detector") as demo:
        gr.Markdown("# MV-SAR — Flood Level Detector in Context")
        gr.Markdown(
            "Upload a scene image and optionally provide segmentation weights. "
            "Supports **YOLO11-seg** (`.pt`) and **RF-DETR** (`.pth`) — detected automatically from file extension. "
            "The pipeline runs Depth Anything V3 for metric depth estimation, "
            "instance segmentation (human / vehicle / flood), "
            "and reconstructs a 3D GLB scene with per-class height statistics."
        )

        with gr.Row():
            with gr.Column(scale=1):
                da3_input = gr.Textbox(
                    label="DA3 Model (HuggingFace ID or local path)",
                    value=default_da3,
                )
                weights_input = gr.Textbox(
                    label="Segmentation Weights — YOLO .pt or RF-DETR .pth (auto-detected)",
                    placeholder="e.g. ./checkpoints/yolo11m_seg_v3/weights/best.pt",
                    value=default_weights,
                )
                image_input = gr.Image(label="Scene Image", type="filepath")
                seg_thresh = gr.Slider(
                    0.1, 1.0, value=0.5, step=0.05, label="Detection Threshold"
                )
                conf_pct = gr.Slider(
                    1, 50, value=10, step=1, label="DA3 Confidence Percentile"
                )
                mesh_detail = gr.Slider(
                    6, 12, value=9, step=1,
                    label="Mesh Detail (Poisson depth: 6=fast, 12=fine)",
                )
                run_btn = gr.Button("Run Pipeline", variant="primary")

            with gr.Column(scale=2):
                model_viewer = gr.Model3D(label="3D Scene (GLB)")

        with gr.Row():
            count_md  = gr.Markdown(label="Instance Counts")
            stats_md  = gr.Markdown(label="Per-Class Height Statistics")
        inst_ht_md = gr.Markdown(label="Per-Instance Heights vs Flood")
        geom_md    = gr.Markdown(label="3D Geometric Coordinates")
        json_meta  = gr.JSON(label="Detection Metadata")

        run_btn.click(
            fn=run_pipeline,
            inputs=[da3_input, weights_input, image_input,
                    seg_thresh, conf_pct, mesh_detail],
            outputs=[model_viewer, stats_md, count_md, inst_ht_md, geom_md, json_meta],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--da3-dir",  default=DEFAULT_DA3_DIR,
                        help="DA3 model: HuggingFace ID or local path")
    parser.add_argument("--weights",  default=DEFAULT_WEIGHTS)
    parser.add_argument("--port",     type=int, default=7860)
    parser.add_argument("--share",    action="store_true")
    cli = parser.parse_args()

    demo = build_ui(cli.da3_dir, cli.weights)
    demo.launch(server_port=cli.port, share=cli.share)
