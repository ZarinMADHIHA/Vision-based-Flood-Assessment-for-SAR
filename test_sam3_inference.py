#!/usr/bin/env python3
"""
Quick SAM3 inference test on a single image.
Run with:  conda run -n deformation python test_sam3_inference.py <image_path>
"""

import sys
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

CLASSES = ["flood", "person", "house", "vehicle"]
COLORS = {
    "flood":   (30, 144, 255),   # dodger blue
    "person":  (50, 205, 50),    # lime green
    "house":   (255, 165, 0),    # orange
    "vehicle": (220, 20, 60),    # crimson
}
MODEL_ID = "facebook/sam3"


def draw_results(image_np: np.ndarray, all_results: list[dict], conf: float) -> np.ndarray:
    """Overlay masks + boxes on BGR image."""
    vis = image_np.copy()
    overlay = vis.copy()

    for cls_idx, (cls_name, result) in enumerate(zip(CLASSES, all_results)):
        color_rgb = COLORS[cls_name]
        color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
        scores = result["scores"].cpu()
        boxes = result["boxes"].cpu()
        masks = result["masks"].cpu().numpy()

        for k in range(len(scores)):
            score = float(scores[k])
            mask = masks[k].astype(np.uint8)

            # Fill mask on overlay
            overlay[mask == 1] = color_bgr

            # Draw bounding box
            x1, y1, x2, y2 = boxes[k].tolist()
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color_bgr, 2)

            # Label
            label = f"{cls_name} {score:.2f}"
            cv2.putText(vis, label, (int(x1), int(y1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 2)

    # Blend mask overlay
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    return vis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--mask-threshold", type=float, default=0.50)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--out", default=None, help="Output path (default: <image>_sam3.jpg)")
    parser.add_argument("--hf-token", default=None)
    args = parser.parse_args()

    # Resolve token: flag > env var > cached file
    token = args.hf_token
    if not token:
        import os
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        cache_file = Path.home() / ".cache" / "huggingface" / "token"
        if cache_file.exists():
            token = cache_file.read_text().strip()
    if token:
        from huggingface_hub import login
        login(token=token, add_to_git_credential=False)

    img_path = Path(args.image)
    if not img_path.exists():
        sys.exit(f"Image not found: {img_path}")

    out_path = Path(args.out) if args.out else img_path.parent / (img_path.stem + "_sam3.jpg")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device:  {device}")
    print(f"Model:   {args.model}")
    print(f"Image:   {img_path}")
    print(f"Conf:    {args.conf}")

    print("Loading model...")
    processor = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(
        args.model,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()
    print("Model loaded.")

    pil_img = Image.open(img_path).convert("RGB")
    orig_h, orig_w = pil_img.height, pil_img.width
    print(f"Image size: {orig_w}×{orig_h}")

    # Batch: same image × num_classes, each with a different text prompt
    flat_images = [pil_img] * len(CLASSES)
    flat_texts = list(CLASSES)

    inputs = processor(
        images=flat_images,
        text=flat_texts,
        return_tensors="pt",
    ).to(device)
    if device.type == "cuda":
        inputs["pixel_values"] = inputs["pixel_values"].half()

    print("Running inference...")
    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=args.conf,
        mask_threshold=args.mask_threshold,
        target_sizes=[(orig_h, orig_w)] * len(CLASSES),
    )

    print("\n=== Results ===")
    total = 0
    for cls_name, result in zip(CLASSES, results):
        n = len(result["scores"])
        total += n
        scores_str = ", ".join(f"{s:.2f}" for s in result["scores"].tolist())
        print(f"  {cls_name:8s}: {n} instance(s)  scores=[{scores_str}]")
    print(f"  Total: {total} instances")

    # Visualise
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    vis = draw_results(img_bgr, results, args.conf)
    cv2.imwrite(str(out_path), vis)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
