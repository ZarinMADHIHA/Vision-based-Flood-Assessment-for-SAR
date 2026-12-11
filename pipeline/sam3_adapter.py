"""
SAM3 segmentation adapter — drops into the IntegratedPipeline in place of
RF-DETR / YOLO.  Presents the same .mask / .class_id / .confidence interface
that the rest of the pipeline expects.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


# Text prompts sent to SAM3 — one per class, order defines class_id (0-indexed)
CLASSES     = ["flood", "person", "house", "vehicle"]
# Friendly names used in the pipeline's color/stats logic
CLASS_NAMES = {0: "flood", 1: "human", 2: "house", 3: "vehicle"}


class SAM3Detections:
    """Minimal detection container matching the sv.Detections interface."""

    def __init__(
        self,
        mask: np.ndarray,        # (N, H, W) bool
        class_id: np.ndarray,    # (N,)  int32
        confidence: np.ndarray,  # (N,)  float32
    ):
        self.mask       = mask
        self.class_id   = class_id
        self.confidence = confidence

    def __len__(self) -> int:
        return len(self.class_id)


class SAM3Adapter:
    """
    Wraps facebook/sam3 for multi-class text-prompted instance segmentation.

    Usage (matches _YOLOAdapter / RF-DETR interfaces):
        adapter = SAM3Adapter()
        dets = adapter.predict(pil_image, threshold=0.25)
        # dets.mask      — (N, H, W) bool
        # dets.class_id  — (N,) int, index into CLASS_NAMES
        # dets.confidence— (N,) float
    """

    def __init__(
        self,
        model_id: str = "facebook/sam3",
        mask_threshold: float = 0.50,
    ):
        from transformers import Sam3Model, Sam3Processor

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.mask_threshold = mask_threshold
        self.class_names    = CLASS_NAMES  # pipeline compatibility

        # Resolve HF token from cache (set once via huggingface_hub.login)
        token = _read_hf_token()
        if token:
            from huggingface_hub import login
            login(token=token, add_to_git_credential=False)

        print(f"Loading SAM3 ({model_id}) on {self.device}…")
        self._processor = Sam3Processor.from_pretrained(model_id)
        self._model = Sam3Model.from_pretrained(
            model_id,
            dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
        ).to(self.device).eval()
        print("  SAM3 loaded.")

    # ------------------------------------------------------------------

    def predict(self, image: Image.Image, threshold: float = 0.25) -> SAM3Detections:
        """Run SAM3 on *image* with all class text prompts; return detections."""
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        orig_h, orig_w = image.height, image.width
        n_cls = len(CLASSES)

        # One copy of the image per class — batched forward pass
        inputs = self._processor(
            images=[image] * n_cls,
            text=list(CLASSES),
            return_tensors="pt",
        ).to(self.device)
        if self.device.type == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].half()

        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            mask_threshold=self.mask_threshold,
            target_sizes=[(orig_h, orig_w)] * n_cls,
        )

        all_masks, all_cls, all_conf = [], [], []
        for cls_idx, result in enumerate(results):
            k = len(result["scores"])
            if k == 0:
                continue
            masks  = result["masks"].cpu().numpy().astype(bool)   # (K, H, W)
            scores = result["scores"].cpu().numpy().astype(np.float32)
            for i in range(k):
                all_masks.append(masks[i])
                all_cls.append(cls_idx)
                all_conf.append(scores[i])

        if not all_masks:
            return SAM3Detections(
                np.zeros((0, orig_h, orig_w), dtype=bool),
                np.array([], dtype=np.int32),
                np.array([], dtype=np.float32),
            )

        return SAM3Detections(
            np.stack(all_masks),
            np.array(all_cls,  dtype=np.int32),
            np.array(all_conf, dtype=np.float32),
        )


# ------------------------------------------------------------------

def _read_hf_token() -> str | None:
    import os
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    p = Path.home() / ".cache" / "huggingface" / "token"
    return p.read_text().strip() if p.exists() else None
