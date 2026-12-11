# Vision-based Flood Assessment for SAR

Monocular drone imagery to segmented 3D flood maps. Fuses instance segmentation (RF-DETR-Seg / YOLO11-seg) for flood, human, vehicle and house with Depth Anything 3 depth to build labeled point clouds, .glb meshes and per-class relative height stats for UAV search and rescue. No LiDAR needed.

Codename: **MV-SAR** (Multi-View Scene Analysis & Reconstruction).

Detects **flood · human · house · vehicle** → estimates metric depth with Depth Anything V3 → back-projects into a 3D scene → exports a GLB with per-class color coding and height statistics.



![Uploading Finalvideo-ezgif.com-video-to-gif-converter.gif…]()

---

## Quick start

Pre-trained YOLO11m-seg weights (all 4 classes, trained on SAM3-annotated data) are included at `checkpoints/yolo11m_seg_v3/weights/best.pt`.

```bash
# 1. Clone
git clone https://github.com/ZarinMADHIHA/Vision-based-Flood-Assessment-for-SAR.git && cd Vision-based-Flood-Assessment-for-SAR

# 2. Install (rfdetr env)
conda create -n rfdetr python=3.11 -y
conda activate rfdetr
pip install -r requirements.txt
pip install --no-deps -r requirements-depth.txt   # Depth Anything V3 — see file for why --no-deps

# 3. Launch the web app
python app.py --weights checkpoints/yolo11m_seg_v3/weights/best.pt
```

Open `http://127.0.0.1:7860`, upload an image, click **Run Pipeline**.

---

## Repository structure

```
MV-SAR/
├── app.py                   # Gradio app — YOLO11 / RF-DETR segmentation
├── app_sam3.py              # Gradio app — SAM3 text-prompted segmentation (no weights needed)
├── train.py                 # RF-DETR training entry point
├── reannotate_sam3.py       # Re-annotate a COCO dataset using SAM3 text prompts
├── convert_coco_to_yolo.py  # Convert COCO segmentation → YOLO seg format
├── test_sam3_inference.py   # Single-image SAM3 inference test + visualisation
├── requirements.txt
├── requirements-depth.txt   # Depth Anything V3 deps — install with --no-deps, see file
├── pipeline/
│   ├── seg_depth_3d.py      # Core pipeline: depth + segmentation + 3D
│   └── sam3_adapter.py      # SAM3 drop-in adapter for the pipeline
├── data/
│   ├── download.py          # Download raw datasets from Roboflow
│   └── merge.py             # Merge splits into a single COCO dataset
└── checkpoints/
    └── yolo11m_seg_v3/
        └── weights/
            └── best.pt      # ← included (44 MB, 4 classes)
```

---

## Conda environments

| Env | Purpose |
|-----|---------|
| `rfdetr` | YOLO11 training/inference, RF-DETR training, `app.py` |
| `deformation` | SAM3 reannotation, `app_sam3.py` |

### rfdetr env

```bash
conda create -n rfdetr python=3.11 -y
conda activate rfdetr
pip install -r requirements.txt
pip install --no-deps -r requirements-depth.txt   # Depth Anything V3 — see file for why --no-deps
```

### deformation env (SAM3 only)

```bash
conda create -n deformation python=3.11 -y
conda activate deformation
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=5.0" huggingface_hub pillow opencv-python tqdm gradio
# Depth Anything V3 from source
pip install -e /path/to/Depth-Anything-3
```

---

## Credentials

```bash
cp .env.example .env
# Set ROBOFLOW_API_KEY=your_key  (needed only for raw dataset download)
```

**HuggingFace token** (needed only for SAM3 — it's a gated model):

1. Request access at <https://huggingface.co/facebook/sam3>
2. Save your token once:
```bash
conda activate deformation
python -c "from huggingface_hub import login; login(token='hf_YOUR_TOKEN')"
```

---

## Web Apps

### Standard app (YOLO11 / RF-DETR)

```bash
conda activate rfdetr

# With included YOLO11 weights
python app.py --weights checkpoints/yolo11m_seg_v3/weights/best.pt

# With your own RF-DETR weights
python app.py --weights checkpoints/your_run/checkpoint_best_total.pth

# Public link
python app.py --weights checkpoints/yolo11m_seg_v3/weights/best.pt --share
```

### SAM3 app (no weights file needed)

```bash
conda activate deformation
python app_sam3.py
python app_sam3.py --share
```

Both apps output: 3D GLB mesh with class color coding · per-class relative height statistics · detection metadata.

---

## Datasets

### Download raw datasets from Roboflow

```bash
conda activate rfdetr
python data/download.py --output-dir ./raw_datasets
```

### Merge into a single COCO dataset

```bash
python data/merge.py --raw-dir ./raw_datasets --output-dir ./dataset/combined
```

### Re-annotate with SAM3 (generates combined_v3 — what the included weights were trained on)

```bash
conda activate deformation
python reannotate_sam3.py --splits train valid test --conf 0.30 --batch-size 4
# Output: dataset/combined_v3/  (~95k annotations, 4 classes)
```

---

## Training YOLO11

```bash
conda activate rfdetr

# Step 1 — convert COCO → YOLO format
python convert_coco_to_yolo.py \
    --src dataset/combined_v3 \
    --dst dataset/yolo_seg_v3

# Step 2 — train
python -c "
from ultralytics import YOLO
YOLO('yolo11m-seg.pt').train(
    data='dataset/yolo_seg_v3/data.yaml',
    epochs=100, imgsz=640, batch=8, device=0,
    project='checkpoints', name='yolo11m_seg_v3',
    patience=15,
)
"
```

**Included weights results (YOLO11m-seg, combined_v3, epoch 82/100):**

| Metric | Value |
|--------|------:|
| mAP50 (mask) | 0.573 |
| mAP50-95 (mask) | 0.356 |
| mAP50 (box) | 0.693 |
| Precision | 0.698 |
| Recall | 0.536 |

---

## Training RF-DETR

Pre-trained RF-DETR weights (all 4 classes, 136 MB) are too large for the git repo and are published as a GitHub Release asset. Download them into place:

```bash
mkdir -p checkpoints/rfdetr_v3
wget -O checkpoints/rfdetr_v3/checkpoint_best_total.pth \
    https://github.com/ZarinMADHIHA/Vision-based-Flood-Assessment-for-SAR/releases/download/v1.0/checkpoint_best_total.pth
```

Or download manually from the [Releases page](https://github.com/ZarinMADHIHA/Vision-based-Flood-Assessment-for-SAR/releases/tag/v1.0).

To train from scratch:

```bash
conda activate rfdetr

# Step 1 — prepare dataset (download + merge + SAM3 reannotation first — see above)

# Step 2 — train RF-DETR-Medium on combined_v3
python train.py \
    --skip-download \
    --skip-merge \
    --dataset-dir ./dataset/combined_v3 \
    --no-balance \
    --epochs 100 \
    --imgsz 672 \
    --output-dir ./checkpoints/rfdetr_v3

# Resume from checkpoint
python train.py \
    --skip-download --skip-merge \
    --dataset-dir ./dataset/combined_v3 \
    --no-balance \
    --imgsz 672 \
    --resume ./checkpoints/rfdetr_v3/checkpoint.pth \
    --output-dir ./checkpoints/rfdetr_v3
```

Best checkpoint saved to `checkpoints/rfdetr_v3/checkpoint_best_total.pth`.

Key training options:

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs` | 100 | Training epochs |
| `--batch-size` | 1 | Per-step batch (effective = ×4 with grad accum) |
| `--imgsz` | 640 | Training resolution |
| `--lr` | 1e-4 | Learning rate |
| `--warmup-epochs` | 5 | LR warmup epochs |
| `--no-balance` | off | Disable class undersampling |

---

## Test SAM3 on a single image

```bash
conda activate deformation
python test_sam3_inference.py path/to/image.jpg --conf 0.25
# Saves: path/to/image_sam3.jpg
```

---

## Class reference

| ID | Name | Color | SAM3 prompt |
|----|------|-------|-------------|
| 0 | flood | blue `#1e64ff` | `"flood"` |
| 1 | human | red `#ff5050` | `"person"` |
| 2 | house | yellow `#ffe600` | `"house"` |
| 3 | vehicle | orange `#ff8c00` | `"vehicle"` |
