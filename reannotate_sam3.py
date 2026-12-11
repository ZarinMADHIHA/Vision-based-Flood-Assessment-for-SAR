#!/usr/bin/env python3
"""
Re-annotate combined_v2 dataset using SAM3 with text prompts.

Replaces flawed segmentation polygons with SAM3-generated masks.
Adds 'house' as a new category. Outputs to dataset/combined_v3.

Usage:
    conda run -n rfdetr python reannotate_sam3.py
    conda run -n rfdetr python reannotate_sam3.py --conf 0.25 --splits train valid test
    conda run -n rfdetr python reannotate_sam3.py --hf-token hf_xxxx

Setup (one-time):
    conda run -n rfdetr pip install -U "transformers>=5.0" huggingface_hub
    huggingface-cli login  # then request access at huggingface.co/facebook/sam3-base
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

DATASET_DIR = Path(__file__).parent / "dataset" / "combined_v2"
OUTPUT_DIR = Path(__file__).parent / "dataset" / "combined_v3"
MODEL_ID = "facebook/sam3"

# One text prompt per class; order defines category_id (1-indexed)
CLASSES = ["flood", "person", "house", "vehicle"]
CLASS_DISPLAY = ["flood", "human", "house", "vehicle"]  # names in output COCO JSON


# ---------------------------------------------------------------------------
# Polygon helpers
# ---------------------------------------------------------------------------

def mask_to_polygons(mask: np.ndarray, min_area: int = 20) -> list[list[float]]:
    """Convert a binary H×W mask to a list of COCO polygon segments."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        # Simplify to reduce point count
        eps = 0.005 * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True)
        flat = c.flatten().tolist()
        if len(flat) >= 6:  # at least 3 points
            polygons.append(flat)
    return polygons


def bbox_from_mask(mask: np.ndarray) -> list[float]:
    """Return [x, y, w, h] bounding box from a binary mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return [0.0, 0.0, 0.0, 0.0]
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return [float(cmin), float(rmin), float(cmax - cmin + 1), float(rmax - rmin + 1)]


# ---------------------------------------------------------------------------
# Core reannotation
# ---------------------------------------------------------------------------

def reannotate_split(
    split: str,
    model,
    processor,
    device: torch.device,
    conf: float,
    mask_threshold: float,
    batch_size: int,
) -> None:
    split_dir = DATASET_DIR / split
    ann_file = split_dir / "_annotations.coco.json"
    out_dir = OUTPUT_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(ann_file) as f:
        coco = json.load(f)

    num_classes = len(CLASSES)
    categories = [
        {"id": i + 1, "name": CLASS_DISPLAY[i], "supercategory": "none"}
        for i in range(num_classes)
    ]

    new_annotations: list[dict] = []
    ann_id = 1
    skipped = 0

    images = coco["images"]
    # Process in chunks: each chunk = batch_size images × num_classes text prompts
    for chunk_start in tqdm(range(0, len(images), batch_size), desc=split, unit="batch"):
        chunk = images[chunk_start : chunk_start + batch_size]
        pil_images, orig_sizes, valid_infos = [], [], []

        for img_info in chunk:
            img_path = split_dir / img_info["file_name"]
            if not img_path.exists():
                skipped += 1
                continue
            pil_images.append(Image.open(img_path).convert("RGB"))
            orig_sizes.append((img_info["height"], img_info["width"]))
            valid_infos.append(img_info)

        if not pil_images:
            continue

        n = len(pil_images)

        # Build a flat batch: repeat each image num_classes times
        # Layout: [img0_class0, img0_class1, ..., img1_class0, img1_class1, ...]
        flat_images = [img for img in pil_images for _ in range(num_classes)]
        flat_texts = CLASSES * n  # interleaved per image
        # Re-order texts to match flat_images layout
        flat_texts = [CLASSES[c] for _ in range(n) for c in range(num_classes)]
        flat_sizes = [orig_sizes[i] for i in range(n) for _ in range(num_classes)]

        inputs = processor(
            images=flat_images,
            text=flat_texts,
            return_tensors="pt",
        ).to(device)
        if device.type == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].half()

        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=conf,
            mask_threshold=mask_threshold,
            target_sizes=flat_sizes,
        )

        # Unpack: results has n * num_classes entries
        for img_idx, img_info in enumerate(valid_infos):
            for cls_idx, class_name in enumerate(CLASSES):
                slot = img_idx * num_classes + cls_idx
                result = results[slot]
                if len(result["scores"]) == 0:
                    continue

                masks_tensor = result["masks"]  # (K, H, W) binary long tensor
                scores = result["scores"]

                for k in range(masks_tensor.shape[0]):
                    mask_np = masks_tensor[k].cpu().numpy().astype(np.uint8)
                    polygons = mask_to_polygons(mask_np)
                    if not polygons:
                        continue

                    bbox = bbox_from_mask(mask_np)
                    area = float(mask_np.sum())

                    new_annotations.append({
                        "id": ann_id,
                        "image_id": img_info["id"],
                        "category_id": cls_idx + 1,
                        "bbox": bbox,
                        "area": area,
                        "segmentation": polygons,
                        "iscrowd": 0,
                        "score": float(scores[k]),
                    })
                    ann_id += 1

    # Write new annotation file
    new_coco = {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "categories": categories,
        "images": coco["images"],
        "annotations": new_annotations,
    }
    out_ann = out_dir / "_annotations.coco.json"
    with open(out_ann, "w") as f:
        json.dump(new_coco, f)

    # Symlink images into out_dir (avoids duplicating ~GB of data)
    for img_info in coco["images"]:
        src = (split_dir / img_info["file_name"]).resolve()
        dst = out_dir / img_info["file_name"]
        if src.exists() and not dst.exists():
            dst.symlink_to(src)

    cls_counts = {}
    for ann in new_annotations:
        cls_counts[ann["category_id"]] = cls_counts.get(ann["category_id"], 0) + 1
    counts_str = ", ".join(
        f"{CLASS_DISPLAY[i]}={cls_counts.get(i+1, 0)}" for i in range(num_classes)
    )
    print(f"  {split}: {len(new_annotations)} anns over {len(coco['images'])} images "
          f"({skipped} skipped) — {counts_str}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID, help="HF model id for SAM3")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--conf", type=float, default=0.30, help="Score threshold")
    parser.add_argument("--mask-threshold", type=float, default=0.50)
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Images per GPU batch (each processed ×4 classes)")
    parser.add_argument("--hf-token", default=None,
                        help="HuggingFace token for gated model access")
    args = parser.parse_args()

    # Check transformers version
    try:
        from transformers import Sam3Model, Sam3Processor
        import transformers
        version = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        if version < (5, 0):
            print(f"[ERROR] transformers {transformers.__version__} < 5.0 — SAM3 not available.")
            print("  Run: pip install -U 'transformers>=5.0'")
            sys.exit(1)
    except ImportError:
        print("[ERROR] transformers not installed.")
        sys.exit(1)

    # Resolve token: flag > env var > cached file
    token = args.hf_token
    if not token:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        cache_file = Path.home() / ".cache" / "huggingface" / "token"
        if cache_file.exists():
            token = cache_file.read_text().strip()
    if token:
        from huggingface_hub import login
        login(token=token, add_to_git_credential=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model:  {args.model}")
    print(f"Output: {OUTPUT_DIR}")

    print("Loading SAM3 processor and model...")
    processor = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    model = model.to(device).eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        if not (DATASET_DIR / split).exists():
            print(f"  Skipping '{split}' — not found in {DATASET_DIR}")
            continue
        reannotate_split(
            split, model, processor, device,
            conf=args.conf,
            mask_threshold=args.mask_threshold,
            batch_size=args.batch_size,
        )

    print("\nDone. Output at:", OUTPUT_DIR)
    print("Category mapping:")
    for i, name in enumerate(CLASS_DISPLAY):
        print(f"  {i+1}: {name}  (SAM3 prompt: '{CLASSES[i]}')")


if __name__ == "__main__":
    main()
