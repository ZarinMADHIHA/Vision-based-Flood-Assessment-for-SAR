#!/usr/bin/env python3
"""
Convert a COCO-format segmentation dataset to YOLO segmentation format.

Usage:
    python convert_coco_to_yolo.py \
        --src dataset/combined_v3 \
        --dst dataset/yolo_seg_v3
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm


def convert_split(src_split: Path, dst_images: Path, dst_labels: Path, cat_id_to_cls: dict):
    ann_file = src_split / "_annotations.coco.json"
    with open(ann_file) as f:
        coco = json.load(f)

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    img_info = {img["id"]: img for img in coco["images"]}

    # Group annotations by image
    anns_by_img: dict[int, list] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    skipped_poly = 0
    for img in tqdm(coco["images"], desc=src_split.name, leave=False):
        iid   = img["id"]
        fname = img["file_name"]
        w, h  = img["width"], img["height"]

        # Symlink image
        src_img = src_split / fname
        dst_img = dst_images / fname
        if src_img.exists() and not dst_img.exists():
            # Resolve through symlink chain so dst points to real file
            dst_img.symlink_to(src_img.resolve())

        # Write label file
        stem     = Path(fname).stem
        lbl_path = dst_labels / f"{stem}.txt"
        lines    = []

        for ann in anns_by_img.get(iid, []):
            cls_id = cat_id_to_cls.get(ann["category_id"])
            if cls_id is None:
                continue

            for seg in ann["segmentation"]:
                if len(seg) < 6:          # need ≥ 3 points
                    skipped_poly += 1
                    continue
                pts = np.array(seg, dtype=np.float32).reshape(-1, 2)
                pts[:, 0] /= w
                pts[:, 1] /= h
                pts = pts.clip(0.0, 1.0)
                coord_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
                lines.append(f"{cls_id} {coord_str}")

        lbl_path.write_text("\n".join(lines))

    if skipped_poly:
        print(f"  [{src_split.name}] skipped {skipped_poly} degenerate polygons")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="dataset/combined_v3")
    parser.add_argument("--dst", default="dataset/yolo_seg_v3")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    # Read categories from train split
    with open(src / "train" / "_annotations.coco.json") as f:
        coco = json.load(f)

    categories = sorted(coco["categories"], key=lambda c: c["id"])
    cat_id_to_cls = {c["id"]: i for i, c in enumerate(categories)}
    names = [c["name"] for c in categories]
    print(f"Categories: {names}")
    print(f"COCO id → YOLO class: {cat_id_to_cls}")

    for split in ["train", "valid", "test"]:
        src_split = src / split
        if not src_split.exists():
            continue
        convert_split(
            src_split,
            dst / "images" / split,
            dst / "labels" / split,
            cat_id_to_cls,
        )

    # Write data.yaml
    yaml_content = f"""path: {dst.resolve()}
train: images/train
val:   images/valid
test:  images/test

nc: {len(names)}
names: {names}
"""
    (dst / "data.yaml").write_text(yaml_content)
    print(f"\ndata.yaml written to {dst / 'data.yaml'}")
    print(f"nc={len(names)}  names={names}")


if __name__ == "__main__":
    main()
