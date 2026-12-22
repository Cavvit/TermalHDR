"""Synthetic 14-bit FLIR-like thermal dataset generator for smoke-testing Konu 47."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .tiff_io import to_8bit_minmax, write_16bit_tiff


def _make_scene(
    rng: np.random.Generator,
    height: int = 512,
    width: int = 640,
    with_glare: bool = True,
) -> Tuple[np.ndarray, List[dict]]:
    """Create a 14-bit thermal frame (DN in ~2000..16200) with low-contrast targets + HDR glare.

    This models the exact SAYZEK Konu 47 physical bottleneck:
    - Ambient thermal background: ~4200-4900 DN
    - Subtle targets (person/bike/car): +140..+550 DN above local background
    - Hot distractor (exhaust/sun/lamp glare): 12500..16200 DN (crushes 8-bit min-max contrast!)
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Smooth asphalt / horizon gradient + sensor noise
    bg = 4350.0 + 350.0 * (yy / height) + 120.0 * np.sin(xx * 0.01)
    bg += rng.normal(0.0, 22.0, size=(height, width)).astype(np.float32)

    objects: List[dict] = []
    num_objs = int(rng.integers(2, 5))
    placed_boxes: List[Tuple[int, int, int, int]] = []

    for _ in range(num_objs):
        cat_id = int(rng.choice([1, 2, 3]))  # 1: person, 2: bike, 3: car
        if cat_id == 1:  # person (tall narrow silhouette)
            bw, bh = int(rng.integers(26, 44)), int(rng.integers(68, 108))
            delta_dn = float(rng.uniform(160.0, 320.0))
        elif cat_id == 2:  # bike
            bw, bh = int(rng.integers(44, 70)), int(rng.integers(52, 82))
            delta_dn = float(rng.uniform(190.0, 360.0))
        else:  # car
            bw, bh = int(rng.integers(90, 145)), int(rng.integers(58, 95))
            delta_dn = float(rng.uniform(260.0, 520.0))

        x1 = int(rng.integers(24, max(25, width - bw - 24)))
        y1 = int(rng.integers(int(height * 0.25), max(int(height * 0.25) + 1, height - bh - 24)))
        x2, y2 = x1 + bw, y1 + bh

        # Avoid heavy overlap between synthetic targets
        overlaps = any(
            not (x2 < px1 or x1 > px2 or y2 < py1 or y1 > py2)
            for (px1, py1, px2, py2) in placed_boxes
        )
        if overlaps:
            continue
        placed_boxes.append((x1, y1, x2, y2))

        # Soft Gaussian-edged thermal blob inside box
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rx, ry = bw / 2.2, bh / 2.2
        mask = np.exp(-0.5 * (((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2))
        mask = np.where((xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2), mask, 0.0)
        bg += delta_dn * mask

        objects.append({"category_id": cat_id, "bbox": [float(x1), float(y1), float(bw), float(bh)]})

    # Add extreme high-temperature distractor (sun glint / exhaust / street lamp)
    if with_glare:
        num_glares = int(rng.integers(1, 3))
        for _ in range(num_glares):
            gx = float(rng.integers(30, width - 30))
            gy = float(rng.integers(20, int(height * 0.55)))
            rad = float(rng.uniform(10.0, 24.0))
            peak = float(rng.uniform(8500.0, 11500.0))
            glare = peak * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * rad * rad))
            bg += glare

    raw_14bit = np.clip(bg, 100.0, 16383.0)
    return raw_14bit, objects


def generate_synthetic_flir_dataset(
    output_root: str | Path,
    *,
    num_train: int = 32,
    num_val: int = 12,
    height: int = 512,
    width: int = 640,
    seed: int = 42,
) -> Path:
    """Create a FLIR ADAS v2-compatible 14-bit TIFF + COCO dataset for smoke testing."""
    root = Path(output_root)
    rng = np.random.default_rng(seed)

    categories = [
        {"id": 1, "name": "person"},
        {"id": 2, "name": "bike"},
        {"id": 3, "name": "car"},
    ]

    for split_name, count in [("images_thermal_train", num_train), ("images_thermal_val", num_val)]:
        split_dir = root / split_name
        tiff_dir = split_dir / "analyticsData"
        jpg_dir = split_dir / "data"
        tiff_dir.mkdir(parents=True, exist_ok=True)
        jpg_dir.mkdir(parents=True, exist_ok=True)

        images_meta: List[dict] = []
        annotations: List[dict] = []
        ann_id = 1

        for idx in range(count):
            stem = f"frame_{idx:05d}"
            raw, objs = _make_scene(rng, height=height, width=width, with_glare=True)

            tiff_path = tiff_dir / f"{stem}.tiff"
            jpg_path = jpg_dir / f"{stem}.jpg"
            write_16bit_tiff(tiff_path, raw)

            # Also write 8-bit min-max JPEG mimicking FLIR preview JPEGs
            rgb8 = (to_8bit_minmax(raw)[0] * 255.0).astype(np.uint8)
            cv2.imwrite(str(jpg_path), rgb8)

            img_id = idx + 1
            images_meta.append(
                {
                    "id": img_id,
                    "file_name": f"data/{stem}.jpg",
                    "width": width,
                    "height": height,
                }
            )
            for obj in objs:
                x, y, w, h = obj["bbox"]
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": obj["category_id"],
                        "bbox": [x, y, w, h],
                        "area": float(w * h),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

        coco_obj: Dict[str, object] = {
            "images": images_meta,
            "annotations": annotations,
            "categories": categories,
        }
        (split_dir / "coco.json").write_text(json.dumps(coco_obj, indent=2), encoding="utf-8")

    return root
