"""
MV-SAR Web App — SAM3 edition
==============================
Same Gradio pipeline as app.py but uses facebook/sam3 text-prompted
segmentation instead of RF-DETR / YOLO weights.

Run:
    conda run -n deformation python app_sam3.py
    conda run -n deformation python app_sam3.py --share
    conda run -n deformation python app_sam3.py --port 7861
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
from pipeline.sam3_adapter import SAM3Adapter, CLASS_NAMES as SAM3_CLASS_NAMES

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEFAULT_DA3_DIR = "depth-anything/DA3METRIC-LARGE"
SAM3_MODEL_ID   = "facebook/sam3"

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
_pipeline : IntegratedPipeline = None
_sam3     : SAM3Adapter        = None


def _get_pipeline(da3_dir: str) -> IntegratedPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = IntegratedPipeline(da3_model_dir=da3_dir, seg_weights=None)
    return _pipeline


def _get_sam3(sam3_conf: float) -> SAM3Adapter:
    global _sam3
    if _sam3 is None:
        _sam3 = SAM3Adapter(model_id=SAM3_MODEL_ID)
    return _sam3


def _rgb_to_hex(rgb: list) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


# ---------------------------------------------------------------------------
# Output formatters (identical to app.py)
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


def _instance_height_table(instance_stats: dict, flood_ref) -> str:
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

def run_pipeline(da3_dir, image, sam3_conf, conf_pct, mesh_detail):
    if image is None:
        raise gr.Error("Please upload an image.")

    pipe = _get_pipeline(da3_dir)
    sam3 = _get_sam3(sam3_conf)

    # Wire SAM3 in as the seg model for this call
    pipe.seg_model = sam3
    pipe._seg_weights = None

    tmpdir = tempfile.mkdtemp(prefix="mvsar_sam3_")
    if isinstance(image, str):
        ext = Path(image).suffix or ".png"
        img_path = str(Path(tmpdir) / f"input{ext}")
        shutil.copy2(image, img_path)
    else:
        import cv2
        img_path = str(Path(tmpdir) / "input.png")
        cv2.imwrite(img_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    # Monkey-patch run_segmentation to pass sam3_conf as threshold
    from PIL import Image as PILImage
    original_run_seg = pipe.run_segmentation

    def _sam3_seg(image_path, threshold=0.5):
        img = PILImage.open(image_path).convert("RGB")
        return sam3.predict(img, threshold=sam3_conf)

    pipe.run_segmentation = _sam3_seg

    try:
        result = pipe.process_image(
            image_path=img_path,
            output_dir=tmpdir,
            conf_percentile=conf_pct,
            seg_threshold=sam3_conf,
            export_glb=True,
            poisson_depth=int(mesh_detail),
        )
    finally:
        pipe.run_segmentation = original_run_seg

    dets = result["detections"]
    meta = {
        "num_points": len(result["point_cloud"]["xyz"]),
        "depth_range": [
            float(result["prediction"].depth[0].min()),
            float(result["prediction"].depth[0].max()),
        ],
        "num_detections": len(dets) if dets is not None else 0,
        "segmentation_model": f"SAM3 ({SAM3_MODEL_ID})",
        "sam3_conf_threshold": sam3_conf,
        "classes_prompted": list(SAM3_CLASS_NAMES.values()),
        "detections": [],
    }
    instance_counts: dict[str, int] = {}
    if dets is not None and len(dets) > 0 and dets.class_id is not None:
        for i in range(len(dets)):
            cid = int(dets.class_id[i])
            name = SAM3_CLASS_NAMES.get(cid, f"class_{cid}")
            instance_counts[name] = instance_counts.get(name, 0) + 1
            meta["detections"].append({
                "class_id":   cid,
                "class_name": name,
                "confidence": round(float(dets.confidence[i]), 3),
            })
    meta["instance_counts"] = instance_counts

    count_md   = _instance_count_table(instance_counts)
    inst_ht_md = _instance_height_table(result.get("instance_stats", {}), result.get("flood_reference_height"))
    return result.get("glb_path"), _height_table(result["depth_statistics"]), count_md, inst_ht_md, meta


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def build_ui(default_da3: str):
    with gr.Blocks(title="MV-SAR — SAM3 Flood Detector") as demo:
        gr.Markdown("# MV-SAR — Flood Level Detector  *(SAM3 segmentation)*")
        gr.Markdown(
            "Upload a scene image. SAM3 segments **flood · human · house · vehicle** "
            "using open-vocabulary text prompts — no weights file needed. "
            "Depth Anything V3 provides metric depth for 3D reconstruction."
        )

        with gr.Row():
            with gr.Column(scale=1):
                da3_input = gr.Textbox(
                    label="DA3 Model (HuggingFace ID or local path)",
                    value=default_da3,
                )
                image_input = gr.Image(label="Scene Image", type="filepath")
                sam3_conf = gr.Slider(
                    0.10, 0.90, value=0.25, step=0.05,
                    label="SAM3 Detection Confidence",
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
        json_meta  = gr.JSON(label="Detection Metadata")

        run_btn.click(
            fn=run_pipeline,
            inputs=[da3_input, image_input, sam3_conf, conf_pct, mesh_detail],
            outputs=[model_viewer, stats_md, count_md, inst_ht_md, json_meta],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--da3-dir", default=DEFAULT_DA3_DIR)
    parser.add_argument("--port",    type=int, default=7860)
    parser.add_argument("--share",   action="store_true")
    cli = parser.parse_args()

    demo = build_ui(cli.da3_dir)
    demo.launch(server_port=cli.port, share=cli.share)
