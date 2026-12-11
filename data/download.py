"""
Download all raw datasets from Roboflow.

Datasets:
  - human1  : human-segmentation-from-crowd  (coco-segmentation)
  - vehicle : vehicle-segmentation            (coco-segmentation)
  - flood   : flood segmentation              (coco-segmentation)

Dataset 2 (person-ayyjk-3kpak) is an object-detection project with no
segmentation masks — it is intentionally excluded.
"""

import os
import argparse
from pathlib import Path
from roboflow import Roboflow

# Load from .env if present (python-dotenv is optional but recommended)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

def _api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY not set. "
            "Copy .env.example → .env and add your key, or export it:\n"
            "  export ROBOFLOW_API_KEY=your_key_here"
        )
    return key

DATASETS = {
    "human": {
        "workspace": "cropdetection-jwzz1",
        "project":   "human-segmentation-from-crowd-qibvo",
        "version":   1,
        "format":    "coco-segmentation",
    },
    "vehicle": {
        "workspace": "cropdetection-jwzz1",
        "project":   "vehicle-segmentation-7picx-arsj1",
        "version":   1,
        "format":    "coco-segmentation",
    },
    "flood": {
        "workspace": "cropdetection-jwzz1",
        "project":   "dataset_3-wkife",
        "version":   2,
        "format":    "coco-segmentation",
    },
}


def download_all(raw_dir: Path):
    rf = Roboflow(api_key=_api_key())
    for tag, cfg in DATASETS.items():
        dest = raw_dir / tag
        if dest.exists():
            print(f"  [skip] {tag} already at {dest}")
            continue
        print(f"\n  Downloading {tag} ...")
        project = rf.workspace(cfg["workspace"]).project(cfg["project"])
        project.version(cfg["version"]).download(cfg["format"], location=str(dest))
        print(f"  Done → {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-dir", default="./raw_datasets",
        help="Directory to download raw datasets into",
    )
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    download_all(raw_dir)
    print("\nAll downloads complete.")
