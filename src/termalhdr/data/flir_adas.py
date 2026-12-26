"""FLIR Thermal ADAS v2 (14/16-bit TIFF + COCO JSON) dataset & YOLO converter."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .tiff_io import read_raw_thermal, to_8bit_clahe, to_8bit_minmax

# Canonical 15-class FLIR ADAS v2 category names (order preserves readability)
FLIR_V2_DEFAULT_CLASSES: Tuple[str, ...] = (
    "person",
    "bike",
    "car",
    "motor",
    "bus",
    "train",
    "truck",
    "light",
    "hydrant",
    "sign",
    "dog",
    "skateboard",
    "stroller",
    "scooter",
    "other vehicle",
)


@dataclass(frozen=True)
class FLIRSplitPaths:
    split_name: str
    split_dir: Path
    coco_json: Path
    tiff_dir: Optional[Path]
    jpg_dir: Optional[Path]


def _resolve_image_candidate(
    split_dir: Path,
    file_name: str,
    extra_dirs: Sequence[Path],
    extensions: Tuple[str, ...],
) -> Optional[Path]:
    """Resolve a COCO `file_name` to an on-disk TIFF or JPG frame."""
    rel = Path(file_name)
    stem = rel.stem

    # 1. Exact relative path under split_dir
    direct = split_dir / rel
    if direct.exists() and direct.suffix.lower() in extensions:
        return direct

    # 2. Same stem with target extension in candidate directories
    for d in extra_dirs:
        if not d or not d.exists():
            continue
        for ext in extensions:
            cand = d / f"{stem}{ext}"
            if cand.exists():
                return cand
        # Handle nested file_name like "data/video-xyz.jpg" -> "analyticsData/video-xyz.tiff"
        if rel.parent != Path("."):
            for ext in extensions:
                cand2 = d / rel.parent / f"{stem}{ext}"
                if cand2.exists():
                    return cand2
    return None


def discover_flir_splits(dataset_root: str | Path) -> Dict[str, FLIRSplitPaths]:
    """Locate train/val splits and 16-bit TIFF / 8-bit JPG directories under FLIR ADAS v2/v1."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"FLIR dataset root does not exist: {root}")

    splits: Dict[str, FLIRSplitPaths] = {}
    candidates = [
        ("train", ["images_thermal_train", "train"]),
        ("val", ["images_thermal_val", "val"]),
        ("test", ["video_thermal_test", "images_thermal_test", "test"]),
    ]

    for split_key, dir_names in candidates:
        split_dir = next((root / d for d in dir_names if (root / d).is_dir()), None)
        if split_dir is None:
            continue

        coco_json = split_dir / "coco.json"
        if not coco_json.exists():
            alt_coco = split_dir / "thermal_annotations.json"
            coco_json = alt_coco if alt_coco.exists() else coco_json

        tiff_candidates = [
            split_dir / "analyticsData",
            split_dir / "thermal_16_bit",
            root / f"thermal_16_bit_{split_key}",
            split_dir / "data_16bit",
            split_dir,
        ]
        tiff_dir = next(
            (
                d
                for d in tiff_candidates
                if d.is_dir() and (any(d.glob("*.tiff")) or any(d.glob("*.tif")))
            ),
            None,
        )

        jpg_candidates = [split_dir / "data", split_dir / "thermal_8_bit", split_dir]
        jpg_dir = next(
            (
                d
                for d in jpg_candidates
                if d.is_dir() and (any(d.glob("*.jpg")) or any(d.glob("*.jpeg")))
            ),
            None,
        )

        splits[split_key] = FLIRSplitPaths(
            split_name=split_key,
            split_dir=split_dir,
            coco_json=coco_json,
            tiff_dir=tiff_dir,
            jpg_dir=jpg_dir,
        )

    return splits


class FLIRThermalDataset(Dataset):
    """PyTorch Dataset for FLIR ADAS v2 supporting 14/16-bit TIFF & 8-bit baselines.

    Modes:
      - ``16bit``: returns raw single-channel float32 tensor [1, H, W] (DN preserved).
      - ``8bit_minmax``: linear min-max quantized uint8 replicated to [3, H, W] float [0, 1].
      - ``8bit_clahe``: 8-bit CLAHE replicated to [3, H, W] float [0, 1].
      - ``8bit_jpg``: reads native 8-bit AGC JPEG if present [3, H, W] float [0, 1].
    """

    def __init__(
        self,
        split_dir: str | Path,
        *,
        mode: str = "16bit",
        target_classes: Optional[Sequence[str]] = None,
        require_high_bit: bool = True,
        max_samples: Optional[int] = None,
        skip_empty: bool = True,
        tiff_dir: Optional[str | Path] = None,
        coco_json: Optional[str | Path] = None,
        augment: bool = False,
        hflip_prob: float = 0.5,
        crop_prob: float = 0.4,
        crop_min_scale: float = 0.85,
    ) -> None:
        valid_modes = {"16bit", "8bit_minmax", "8bit_clahe", "8bit_jpg"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {sorted(valid_modes)}")

        self.split_dir = Path(split_dir)
        self.mode = mode
        self.require_high_bit = require_high_bit
        self.skip_empty = bool(skip_empty)
        self.augment = bool(augment)
        self.hflip_prob = float(hflip_prob)
        self.crop_prob = float(crop_prob)
        self.crop_min_scale = float(crop_min_scale)
        self.coco_path = Path(coco_json) if coco_json else (self.split_dir / "coco.json")
        if not self.coco_path.exists():
            alt = self.split_dir / "thermal_annotations.json"
            if alt.exists():
                self.coco_path = alt
            else:
                raise FileNotFoundError(f"COCO annotation JSON not found: {self.coco_path}")

        with self.coco_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        # Build class mapping: torchvision expects 1..K (0 is background)
        raw_cats = {int(c["id"]): c["name"].strip().lower() for c in coco.get("categories", [])}
        if target_classes is not None:
            allowed = [c.strip().lower() for c in target_classes]
        else:
            allowed = sorted(set(raw_cats.values()))

        self.class_names: List[str] = list(allowed)
        self.name_to_label: Dict[str, int] = {name: i + 1 for i, name in enumerate(self.class_names)}
        self.coco_cat_to_label: Dict[int, int] = {
            cid: self.name_to_label[cname]
            for cid, cname in raw_cats.items()
            if cname in self.name_to_label
        }

        anns_by_img: Dict[int, List[dict]] = {}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0):
                continue
            cid = int(ann["category_id"])
            if cid not in self.coco_cat_to_label:
                continue
            x, y, w, h = ann["bbox"]
            if w <= 1.0 or h <= 1.0:
                continue
            anns_by_img.setdefault(int(ann["image_id"]), []).append(
                {
                    "bbox_xyxy": [float(x), float(y), float(x + w), float(y + h)],
                    "label": self.coco_cat_to_label[cid],
                }
            )

        extra_tiff_dirs = [
            Path(tiff_dir) if tiff_dir else Path(),
            self.split_dir / "analyticsData",
            self.split_dir / "thermal_16_bit",
            self.split_dir / "data_16bit",
            self.split_dir.parent / "thermal_16_bit_train",
            self.split_dir.parent / "thermal_16_bit_val",
            self.split_dir,
        ]
        extra_jpg_dirs = [self.split_dir / "data", self.split_dir / "thermal_8_bit", self.split_dir]

        self.samples: List[dict] = []
        for img in coco.get("images", []):
            img_id = int(img["id"])
            objs = anns_by_img.get(img_id, [])
            if skip_empty and not objs:
                continue

            if mode == "8bit_jpg":
                img_path = _resolve_image_candidate(
                    self.split_dir,
                    img["file_name"],
                    extra_jpg_dirs,
                    (".jpg", ".jpeg", ".png"),
                )
            else:
                img_path = _resolve_image_candidate(
                    self.split_dir,
                    img["file_name"],
                    extra_tiff_dirs,
                    (".tiff", ".tif", ".png"),
                )

            if img_path is None or img_path.stat().st_size == 0:
                continue

            self.samples.append(
                {
                    "image_id": img_id,
                    "path": img_path,
                    "file_name": img["file_name"],
                    "width": int(img.get("width", 640)),
                    "height": int(img.get("height", 512)),
                    "objects": objs,
                }
            )
            if max_samples is not None and len(self.samples) >= max_samples:
                break

        if not self.samples:
            raise RuntimeError(
                f"No matched samples found in {self.split_dir} for mode='{mode}'. "
                f"Check COCO file ({self.coco_path}) and image extensions."
            )
        self.num_empty_frames: int = sum(1 for s in self.samples if not s["objects"])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rec = self.samples[idx]
        if self.mode == "8bit_jpg":
            img_bgr = cv2.imread(str(rec["path"]), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError(f"Failed to read JPEG: {rec['path']}")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
            tensor = torch.from_numpy(img_rgb.astype(np.float32) / 255.0)
        else:
            raw = read_raw_thermal(rec["path"], require_high_bit=self.require_high_bit)
            if self.mode == "16bit":
                tensor = torch.from_numpy(raw[None, :, :].copy())
            elif self.mode == "8bit_minmax":
                tensor = torch.from_numpy(to_8bit_minmax(raw))
            elif self.mode == "8bit_clahe":
                tensor = torch.from_numpy(to_8bit_clahe(raw))
            else:
                raise AssertionError(f"Unhandled mode: {self.mode}")

        boxes = [o["bbox_xyxy"] for o in rec["objects"]]
        labels = [o["label"] for o in rec["objects"]]
        boxes_t = (
            torch.tensor(boxes, dtype=torch.float32)
            if boxes
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        labels_t = torch.tensor(labels, dtype=torch.int64)

        if self.augment and boxes_t.numel() > 0:
            tensor, boxes_t, labels_t = self._apply_thermal_safe_augment(tensor, boxes_t, labels_t)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([rec["image_id"]], dtype=torch.int64),
        }
        return tensor, target

    def _apply_thermal_safe_augment(
        self,
        tensor: torch.Tensor,
        boxes: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Geometry-only augmentation that preserves raw 14/16-bit radiometric DN physics."""
        _, h, w = tensor.shape

        # 1. Random horizontal flip (preserves exact DN values & aspect ratio)
        if random.random() < self.hflip_prob:
            tensor = torch.flip(tensor, dims=[2])
            x1 = w - boxes[:, 2]
            x2 = w - boxes[:, 0]
            boxes = torch.stack([x1, boxes[:, 1], x2, boxes[:, 3]], dim=1)

        # 2. Mild random aspect-preserving zoom crop (0.85..1.0), resized back to (H, W)
        if random.random() < self.crop_prob and h >= 32 and w >= 32:
            scale = random.uniform(self.crop_min_scale, 1.0)
            new_h = max(16, int(round(h * scale)))
            new_w = max(16, int(round(w * scale)))
            if new_h < h or new_w < w:
                y0 = random.randint(0, h - new_h)
                x0 = random.randint(0, w - new_w)

                cropped_boxes = boxes.clone()
                cropped_boxes[:, [0, 2]] = (cropped_boxes[:, [0, 2]] - x0).clamp(0.0, float(new_w))
                cropped_boxes[:, [1, 3]] = (cropped_boxes[:, [1, 3]] - y0).clamp(0.0, float(new_h))
                bw = cropped_boxes[:, 2] - cropped_boxes[:, 0]
                bh = cropped_boxes[:, 3] - cropped_boxes[:, 1]
                orig_area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).clamp(min=1.0)
                keep = (bw >= 3.0) & (bh >= 3.0) & ((bw * bh) / orig_area >= 0.35)

                if bool(keep.any()):
                    crop_t = tensor[:, y0 : y0 + new_h, x0 : x0 + new_w].unsqueeze(0)
                    # Bilinear resize preserves DN range without overshoot
                    resized = F.interpolate(
                        crop_t, size=(h, w), mode="bilinear", align_corners=False
                    ).squeeze(0)
                    sx = float(w) / float(new_w)
                    sy = float(h) / float(new_h)
                    kept_boxes = cropped_boxes[keep]
                    kept_boxes[:, [0, 2]] = (kept_boxes[:, [0, 2]] * sx).clamp(0.0, float(w))
                    kept_boxes[:, [1, 3]] = (kept_boxes[:, [1, 3]] * sy).clamp(0.0, float(h))
                    tensor = resized
                    boxes = kept_boxes
                    labels = labels[keep]

        return tensor, boxes, labels


def detection_collate_fn(
    batch: Iterable[Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
    """Collate variable-target detection batches as lists for torchvision detectors."""
    images, targets = zip(*batch)
    return list(images), list(targets)


def export_flir_to_yolo(
    split_dir: str | Path,
    out_labels_dir: str | Path,
    *,
    target_classes: Optional[Sequence[str]] = None,
    coco_json: Optional[str | Path] = None,
) -> Dict[str, int]:
    """Convert FLIR COCO annotations to YOLO normalized (cls cx cy w h) `.txt` files."""
    split_path = Path(split_dir)
    coco_path = Path(coco_json) if coco_json else (split_path / "coco.json")
    out_dir = Path(out_labels_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with coco_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    raw_cats = {int(c["id"]): c["name"].strip().lower() for c in coco.get("categories", [])}
    allowed = (
        [c.strip().lower() for c in target_classes]
        if target_classes is not None
        else sorted(set(raw_cats.values()))
    )
    name_to_idx = {name: i for i, name in enumerate(allowed)}
    cat_map = {cid: name_to_idx[cname] for cid, cname in raw_cats.items() if cname in name_to_idx}

    img_meta = {int(im["id"]): im for im in coco.get("images", [])}
    lines_by_img: Dict[int, List[str]] = {img_id: [] for img_id in img_meta}
    box_count = 0

    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        cid = int(ann["category_id"])
        if cid not in cat_map:
            continue
        im = img_meta.get(int(ann["image_id"]))
        if im is None:
            continue
        iw = float(im.get("width", 640))
        ih = float(im.get("height", 512))
        x, y, w, h = ann["bbox"]
        if w <= 1.0 or h <= 1.0:
            continue
        cx = np.clip((x + w / 2.0) / iw, 0.0, 1.0)
        cy = np.clip((y + h / 2.0) / ih, 0.0, 1.0)
        nw = np.clip(w / iw, 0.0, 1.0)
        nh = np.clip(h / ih, 0.0, 1.0)
        lines_by_img[int(ann["image_id"])].append(
            f"{cat_map[cid]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
        )
        box_count += 1

    for img_id, im in img_meta.items():
        stem = Path(im["file_name"]).stem
        (out_dir / f"{stem}.txt").write_text("\n".join(lines_by_img[img_id]), encoding="utf-8")

    (out_dir.parent / "classes.txt").write_text("\n".join(allowed), encoding="utf-8")
    return {"images": len(img_meta), "boxes": box_count, "classes": len(allowed)}
