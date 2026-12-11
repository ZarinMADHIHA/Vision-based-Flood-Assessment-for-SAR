"""
Merge raw COCO-segmentation datasets into a single combined dataset with
clean, canonical category names: human | vehicle | flood.

Category normalisation rules
-----------------------------
Any source category whose name (case-insensitive) matches one of the
keywords below is mapped to the canonical label.  Annotations whose
source category does not match any keyword are dropped.

Annotations without a segmentation polygon are always dropped (this
dataset is used exclusively for instance segmentation).

Flood images that are significantly larger than the training resolution
are resized to TARGET_SIZE × TARGET_SIZE on disk and their polygon
coordinates are rescaled accordingly to avoid COCO evaluator mismatches
at eval time.
"""

import json
import os
import shutil
import argparse
from pathlib import Path
from PIL import Image

# ── Canonical classes ─────────────────────────────────────────────────────────
CANONICAL_CATEGORIES = [
    {"id": 1, "name": "human",   "supercategory": "none"},
    {"id": 2, "name": "vehicle", "supercategory": "none"},
    {"id": 3, "name": "flood",   "supercategory": "none"},
]

# Map raw category names → canonical id  (case-insensitive substring match)
_KEYWORD_TO_ID = {
    # human
    "human":   1,
    "person":  1,
    "people":  1,
    "female":  1,
    "male":    1,
    # vehicle
    "vehicle": 2,
    "bus":     2,
    "car":     2,
    "truck":   2,
    "motor":   2,   # motorcycle
    "tricycl": 2,
    # flood
    "flood":   3,
    "water":   3,
}

TARGET_SIZE = 432   # resize images larger than this threshold
LARGE_THRESHOLD = 1000  # only resize if either dimension exceeds this


def _canonical_id(raw_name: str) -> int | None:
    low = raw_name.lower()
    for kw, cid in _KEYWORD_TO_ID.items():
        if kw in low:
            return cid
    return None


def _scale_poly(seg, sx, sy):
    out = []
    for poly in seg:
        scaled = [v * sx if i % 2 == 0 else v * sy for i, v in enumerate(poly)]
        out.append(scaled)
    return out


def _maybe_resize_image(img_path: Path, w: int, h: int):
    """Resize image to TARGET_SIZE if either dimension exceeds LARGE_THRESHOLD.
    Returns (new_w, new_h, sx, sy)."""
    if w <= LARGE_THRESHOLD and h <= LARGE_THRESHOLD:
        return w, h, 1.0, 1.0
    with Image.open(img_path) as im:
        im_resized = im.resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
        im_resized.save(img_path, quality=95)
    sx = TARGET_SIZE / w
    sy = TARGET_SIZE / h
    return TARGET_SIZE, TARGET_SIZE, sx, sy


def _build_cat_map(coco: dict) -> dict[int, int | None]:
    """Map source category id → canonical id (None = drop)."""
    return {c["id"]: _canonical_id(c["name"]) for c in coco.get("categories", [])}


def merge(sources: list[tuple[str, Path]], out_dir: Path):
    """
    sources: list of (tag, raw_dataset_root)
    out_dir: destination for combined dataset
    """
    splits = ["train", "valid", "test"]

    for split in splits:
        out_split = out_dir / split
        out_split.mkdir(parents=True, exist_ok=True)

        new_images, new_anns = [], []
        new_img_id = 1
        new_ann_id = 1

        for tag, src_root in sources:
            ann_path = src_root / split / "_annotations.coco.json"
            if not ann_path.exists():
                print(f"  [skip] {tag}/{split} — annotation file not found")
                continue

            coco = json.loads(ann_path.read_text())
            cat_map = _build_cat_map(coco)
            img_id_map: dict[int, int] = {}

            for img in coco.get("images", []):
                new_fname = f"{tag}_{img['file_name']}"
                src_file = src_root / split / img["file_name"]
                dst_file = out_split / new_fname

                if not src_file.exists():
                    continue

                if not dst_file.exists():
                    shutil.copy2(src_file, dst_file)

                # Resize large images (mainly flood aerials)
                new_w, new_h, sx, sy = _maybe_resize_image(
                    dst_file, img["width"], img["height"]
                )

                img_id_map[img["id"]] = new_img_id
                new_images.append({
                    **img,
                    "id":        new_img_id,
                    "file_name": new_fname,
                    "width":     new_w,
                    "height":    new_h,
                })
                new_img_id += 1

            for ann in coco.get("annotations", []):
                # Drop if no segmentation polygon
                seg = ann.get("segmentation")
                if not seg or not isinstance(seg, list) or not any(seg):
                    continue

                new_cat_id = cat_map.get(ann["category_id"])
                if new_cat_id is None:
                    continue

                new_img_id_val = img_id_map.get(ann["image_id"])
                if new_img_id_val is None:
                    continue

                # Re-scale polygons if image was resized
                img_entry = next(
                    (i for i in new_images if i["id"] == new_img_id_val), None
                )
                sx = sy = 1.0
                if img_entry:
                    orig = next(
                        (i for i in coco["images"] if i["id"] == ann["image_id"]), None
                    )
                    if orig and (
                        orig["width"] != img_entry["width"]
                        or orig["height"] != img_entry["height"]
                    ):
                        sx = img_entry["width"] / orig["width"]
                        sy = img_entry["height"] / orig["height"]

                new_seg = _scale_poly(seg, sx, sy)
                x, y, w, h = ann["bbox"]
                new_bbox = [x * sx, y * sy, w * sx, h * sy]
                new_area = ann.get("area", w * h) * sx * sy

                new_anns.append({
                    **ann,
                    "id":            new_ann_id,
                    "image_id":      new_img_id_val,
                    "category_id":   new_cat_id,
                    "segmentation":  new_seg,
                    "bbox":          new_bbox,
                    "area":          new_area,
                })
                new_ann_id += 1

        merged = {
            "info":        {},
            "licenses":    [],
            "categories":  CANONICAL_CATEGORIES,
            "images":      new_images,
            "annotations": new_anns,
        }
        out_ann = out_split / "_annotations.coco.json"
        out_ann.write_text(json.dumps(merged))

        # Per-class annotation summary
        from collections import Counter
        cls_counts = Counter(a["category_id"] for a in new_anns)
        id_to_name = {c["id"]: c["name"] for c in CANONICAL_CATEGORIES}
        cls_summary = " | ".join(
            f"{id_to_name[cid]}={n}" for cid, n in sorted(cls_counts.items())
        )
        print(
            f"  {split:6s}: {len(new_images):4d} imgs  "
            f"{len(new_anns):5d} anns  [{cls_summary}]"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir",     default="./raw_datasets",  help="Raw datasets root")
    parser.add_argument("--out-dir",     default="./dataset/combined", help="Output combined dataset")
    args = parser.parse_args()

    raw = Path(args.raw_dir)
    sources = [
        ("human",   raw / "human"),
        ("vehicle", raw / "vehicle"),
        ("flood",   raw / "flood"),
    ]

    print("Merging datasets →", args.out_dir)
    merge(sources, Path(args.out_dir))
    print("Done.")
