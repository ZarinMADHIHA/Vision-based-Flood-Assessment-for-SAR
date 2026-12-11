"""
MV-SAR Training Script
======================
Trains RF-DETR-Medium for instance segmentation on the combined
human / vehicle / flood dataset.

Usage
-----
# Full run (download + merge + train):
    python train.py --output-dir ./checkpoints/run1

# Skip download if raw datasets already exist:
    python train.py --skip-download --output-dir ./checkpoints/run1

# Resume from checkpoint:
    python train.py --skip-download --resume ./checkpoints/run1/checkpoint.pth

# Skip download AND merge (reuse existing combined dataset):
    python train.py --skip-download --skip-merge --output-dir ./checkpoints/run2
"""

import os
import json
import shutil
import argparse
from pathlib import Path
from collections import Counter

import torch

# ── Monkey-patch: cap mask upsampling to prevent CUDA OOM ─────────────────────
# Flood aerial images can be 5000+ px. Upsampling 200 mask logits to that
# resolution allocates ~3.9 GiB just for the boolean threshold tensor.
# Capping at 1024 px loses no real information since the model runs at ≤640 px.
_MAX_MASK_EVAL_SIZE = 1024

import rfdetr.engine as _rfdetr_engine
import rfdetr.main as _rfdetr_main

_orig_evaluate = _rfdetr_engine.evaluate


def _evaluate_with_capped_masks(
    model, criterion, postprocess, data_loader, base_ds, device, args=None, header="Eval"
):
    class _CappedPostProcess(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, outputs, target_sizes):
            capped = target_sizes.float()
            max_dims = capped.max(dim=1).values
            scale = (_MAX_MASK_EVAL_SIZE / max_dims).clamp(max=1.0)
            capped = (capped * scale.unsqueeze(1)).long()
            return self.inner(outputs, capped)

    return _orig_evaluate(
        model, criterion, _CappedPostProcess(postprocess),
        data_loader, base_ds, device, args, header,
    )


_rfdetr_engine.evaluate = _evaluate_with_capped_masks
_rfdetr_main.evaluate   = _evaluate_with_capped_masks

# ─────────────────────────────────────────────────────────────────────────────

from rfdetr import RFDETRSegMedium


def parse_args():
    p = argparse.ArgumentParser(description="MV-SAR RF-DETR Training")
    p.add_argument("--raw-dir",      default="./raw_datasets",
                   help="Directory where raw Roboflow datasets are downloaded")
    p.add_argument("--dataset-dir",  default="./dataset/combined",
                   help="Path to the merged combined dataset")
    p.add_argument("--output-dir",   default="./checkpoints/run1",
                   help="Where to save model checkpoints and logs")
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch-size",   type=int,   default=1,
                   help="Per-step batch size (effective batch = batch_size × grad_accum_steps)")
    p.add_argument("--imgsz",        type=int,   default=640,
                   help="Training resolution (must be divisible by 24 for RF-DETR-Medium)")
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--resume",       default="",
                   help="Path to checkpoint to resume from")
    p.add_argument("--skip-download", action="store_true",
                   help="Skip Roboflow download if raw datasets already exist")
    p.add_argument("--skip-merge",   action="store_true",
                   help="Skip dataset merging if combined dataset already exists")
    p.add_argument("--balance", action="store_true", default=True,
                   help="Undersample each class to the size of the smallest class (default: on)")
    p.add_argument("--no-balance", dest="balance", action="store_false",
                   help="Disable class balancing")
    p.add_argument("--warmup-epochs", type=float, default=5.0,
                   help="Linear LR warmup epochs before cosine decay (default: 5)")
    return p.parse_args()


def download(raw_dir: str):
    from data.download import download_all
    download_all(Path(raw_dir))


def merge(raw_dir: str, dataset_dir: str):
    from data.merge import merge as _merge, CANONICAL_CATEGORIES
    raw = Path(raw_dir)
    sources = [
        ("human",   raw / "human"),
        ("vehicle", raw / "vehicle"),
        ("flood",   raw / "flood"),
    ]
    print("\nMerging datasets …")
    _merge(sources, Path(dataset_dir))


def balance_classes(src_dir: Path, dst_dir: Path, seed: int = 42):
    """
    Create a balanced copy of the training split by undersampling each class
    to the size of the smallest class.  Valid/test splits are copied as-is.

    Assumes each image belongs to exactly one class (no multi-class images).
    Images are grouped by their dominant category (most annotations), then
    randomly sampled to the minimum class size.
    """
    import random
    random.seed(seed)

    print(f"\n  Balancing classes → {dst_dir}")

    for split in ["train", "valid", "test"]:
        src_split = src_dir / split
        dst_split = dst_dir / split
        dst_split.mkdir(parents=True, exist_ok=True)

        ann_path = src_split / "_annotations.coco.json"
        if not ann_path.exists():
            print(f"  [skip] {split} — no annotation file")
            continue

        coco = json.loads(ann_path.read_text())

        if split != "train":
            # Copy valid/test unchanged
            for img in coco.get("images", []):
                src_f = src_split / img["file_name"]
                dst_f = dst_split / img["file_name"]
                if src_f.exists() and not dst_f.exists():
                    shutil.copy2(src_f, dst_f)
            (dst_split / "_annotations.coco.json").write_text(ann_path.read_text())
            continue

        # --- Group images by dominant class ---
        from collections import defaultdict
        img_class_count: dict[int, Counter] = defaultdict(Counter)
        for a in coco["annotations"]:
            img_class_count[a["image_id"]][a["category_id"]] += 1

        class_to_imgs: dict[int, list] = defaultdict(list)
        for img in coco["images"]:
            counts = img_class_count.get(img["id"], Counter())
            if counts:
                dominant = counts.most_common(1)[0][0]
                class_to_imgs[dominant].append(img)

        min_count = min(len(imgs) for imgs in class_to_imgs.values())
        id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
        print(f"  Per-class image counts: " +
              ", ".join(f"{id_to_name.get(cid,cid)}={len(imgs)}"
                        for cid, imgs in sorted(class_to_imgs.items())))
        print(f"  Sampling {min_count} images per class → {min_count * len(class_to_imgs)} total")

        # Sample min_count images per class
        kept_imgs = []
        for cid, imgs in class_to_imgs.items():
            kept_imgs.extend(random.sample(imgs, min_count))

        kept_ids = {img["id"] for img in kept_imgs}
        kept_anns = [a for a in coco["annotations"] if a["image_id"] in kept_ids]

        # Copy only the selected images
        for img in kept_imgs:
            src_f = src_split / img["file_name"]
            dst_f = dst_split / img["file_name"]
            if src_f.exists() and not dst_f.exists():
                shutil.copy2(src_f, dst_f)

        merged = {**coco, "images": kept_imgs, "annotations": kept_anns}
        (dst_split / "_annotations.coco.json").write_text(json.dumps(merged))

        cls_counts = Counter(a["category_id"] for a in kept_anns)
        summary = " | ".join(
            f"{id_to_name.get(cid, cid)}={n}" for cid, n in sorted(cls_counts.items())
        )
        print(f"  train balanced: {len(kept_imgs)} imgs  {len(kept_anns)} anns  [{summary}]")

    return dst_dir


def get_num_classes(dataset_dir: str) -> int:
    ann = Path(dataset_dir) / "train" / "_annotations.coco.json"
    coco = json.loads(ann.read_text())
    cats = coco["categories"]
    print(f"  Categories ({len(cats)}): {[c['name'] for c in cats]}")
    return len(cats)


def train(args, dataset_dir: Path, num_classes: int):
    os.makedirs(args.output_dir, exist_ok=True)

    model = RFDETRSegMedium(num_classes=num_classes)

    # ── Fix: reinitialize class head to correct size ───────────────────────────
    # rfdetr.__init__ loads COCO pretrained weights (91-class head) and
    # reinitializes the head to the checkpoint's class count (91), not ours.
    # detr.py then skips reinit because model_config.num_classes already matches
    # the dataset-derived count. Calling it explicitly here ensures the head is
    # always [num_classes, 256] before training starts.
    model.model.reinitialize_detection_head(num_classes)
    print(f"  class_embed resized → [{num_classes}, 256]  ✓")

    print(f"\n{'='*55}")
    print(f"  MV-SAR Training")
    print(f"{'='*55}")
    print(f"  Epochs      : {args.epochs}")
    print(f"  Batch size  : {args.batch_size} (effective: {args.batch_size * 4})")
    print(f"  Image size  : {args.imgsz}")
    print(f"  Classes     : {num_classes}")
    print(f"  Dataset     : {dataset_dir}")
    print(f"  Output      : {args.output_dir}")
    print(f"{'='*55}\n")

    model.train(
        dataset_dir=str(dataset_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        resolution=args.imgsz,
        output_dir=args.output_dir,
        grad_accum_steps=4,
        gradient_checkpointing=True,
        resume=args.resume,
        lr_scheduler="cosine",
        warmup_epochs=args.warmup_epochs,
        lr_min_factor=0.01,
        early_stopping=True,
        early_stopping_patience=15,
        early_stopping_min_delta=0.001,
    )

    print(f"\n  Training complete. Weights → {args.output_dir}")


def verify(args, num_classes: int):
    """Quick inference check on one validation image per class."""
    import glob
    from PIL import Image as PILImage

    best = Path(args.output_dir) / "checkpoint_best_total.pth"
    if not best.exists():
        print("  [verify] checkpoint_best_total.pth not found, skipping.")
        return

    # Try to find one image per class for a more informative check
    val_dir = Path(args.dataset_dir) / "valid"
    class_prefixes = {"human": "human_", "vehicle": "vehicle_", "flood": "flood_"}
    imgs = []
    for cls, prefix in class_prefixes.items():
        found = sorted(glob.glob(str(val_dir / f"{prefix}*.jpg")))
        if found:
            imgs.append((cls, found[0]))
    if not imgs:
        imgs_all = glob.glob(str(val_dir / "*.jpg")) or glob.glob(str(val_dir / "*.png"))
        if imgs_all:
            imgs = [("any", imgs_all[0])]

    if not imgs:
        print("  [verify] No validation images found.")
        return

    model = RFDETRSegMedium(pretrain_weights=str(best), num_classes=num_classes)
    model.model.reinitialize_detection_head(num_classes)

    for cls, img_path in imgs:
        img = PILImage.open(img_path).convert("RGB")
        dets = model.predict(img, threshold=0.3)
        n = len(dets)
        conf = sorted(dets.confidence.tolist(), reverse=True)[:3] if n > 0 else []
        print(f"  [verify:{cls}] {Path(img_path).name} → {n} dets  conf={conf}")


if __name__ == "__main__":
    args = parse_args()

    # 1. Download
    if args.skip_download:
        print(f"  [skip download] using raw datasets at: {args.raw_dir}")
    else:
        print("\nDownloading datasets …")
        download(args.raw_dir)

    # 2. Merge
    if args.skip_merge and Path(args.dataset_dir).exists():
        print(f"  [skip merge] using combined dataset at: {args.dataset_dir}")
    else:
        merge(args.raw_dir, args.dataset_dir)

    # 3. Balance classes by undersampling to the smallest class
    base_dataset = Path(args.dataset_dir)
    if args.balance:
        balanced_dir = base_dataset.parent / (base_dataset.name + "_balanced")
        if balanced_dir.exists() and (balanced_dir / "train" / "_annotations.coco.json").exists():
            print(f"  [skip balance] using existing: {balanced_dir}")
        else:
            balance_classes(src_dir=base_dataset, dst_dir=balanced_dir)
        training_dataset = balanced_dir
    else:
        training_dataset = base_dataset

    # 4. Class count
    print("\nReading class info …")
    num_classes = get_num_classes(str(training_dataset))

    # 5. Train
    train(args, training_dataset, num_classes)

    # 6. Verify
    print("\nRunning inference sanity check …")
    verify(args, num_classes)
