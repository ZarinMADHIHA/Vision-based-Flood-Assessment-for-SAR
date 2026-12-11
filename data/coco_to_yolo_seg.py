"""
Convert COCO-segmentation dataset to YOLO segmentation format.

YOLO seg label format (one .txt per image):
  <class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>
  - class_id: 0-indexed
  - coordinates: normalized to [0, 1] by image width/height
"""

import json
import shutil
from pathlib import Path


def convert(src_dir: Path, dst_dir: Path):
    splits = ["train", "valid", "test"]

    for split in splits:
        src_split = src_dir / split
        ann_path  = src_split / "_annotations.coco.json"
        if not ann_path.exists():
            print(f"  [skip] {split} — no annotations")
            continue

        dst_images = dst_dir / "images" / split
        dst_labels = dst_dir / "labels" / split
        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        coco = json.loads(ann_path.read_text())
        img_map  = {i["id"]: i for i in coco["images"]}

        # Group annotations by image
        from collections import defaultdict
        anns_by_img = defaultdict(list)
        for a in coco["annotations"]:
            anns_by_img[a["image_id"]].append(a)

        # COCO cat id → 0-indexed YOLO class id
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        cat_to_yolo = {c["id"]: i for i, c in enumerate(cats)}

        copied = 0
        for img_info in coco["images"]:
            img_id  = img_info["id"]
            fname   = img_info["file_name"]
            w, h    = img_info["width"], img_info["height"]

            src_img = src_split / fname
            dst_img = dst_images / fname
            if src_img.exists() and not dst_img.exists():
                shutil.copy2(src_img, dst_img)

            # Build label file
            lines = []
            for ann in anns_by_img.get(img_id, []):
                seg = ann.get("segmentation")
                if not seg or not isinstance(seg, list) or not any(seg):
                    continue
                cls = cat_to_yolo.get(ann["category_id"])
                if cls is None:
                    continue
                # Use first polygon (YOLO seg supports one polygon per instance)
                poly = seg[0]
                coords = []
                for i in range(0, len(poly), 2):
                    x = max(0.0, min(1.0, poly[i]     / w))
                    y = max(0.0, min(1.0, poly[i + 1] / h))
                    coords.extend([f"{x:.6f}", f"{y:.6f}"])
                lines.append(f"{cls} " + " ".join(coords))

            label_path = dst_labels / (Path(fname).stem + ".txt")
            label_path.write_text("\n".join(lines))
            copied += 1

        print(f"  {split:6s}: {copied} images → {dst_images}")

    # Write data.yaml
    cats = sorted(
        json.loads((src_dir / "train" / "_annotations.coco.json").read_text())["categories"],
        key=lambda c: c["id"]
    )
    names = [c["name"] for c in cats]
    yaml_content = f"""\
path: {dst_dir.resolve()}
train: images/train
val:   images/valid
test:  images/test

nc: {len(names)}
names: {names}
"""
    (dst_dir / "data.yaml").write_text(yaml_content)
    print(f"\n  data.yaml written → {dst_dir / 'data.yaml'}")
    print(f"  classes ({len(names)}): {names}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="./dataset/combined_balanced")
    p.add_argument("--dst", default="./dataset/yolo_seg")
    args = p.parse_args()
    print(f"Converting {args.src} → {args.dst}")
    convert(Path(args.src), Path(args.dst))
    print("Done.")
