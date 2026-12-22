"""TermalHDR Live Studio — Local Interactive 16-bit Pipeline & Comparison Inspector.

Runs locally on GTX 1660 Ti (CUDA FP32) using only Python stdlib HTTP + existing .venv
(PyTorch, OpenCV, NumPy, Pillow, PyYAML, tifffile). Zero extra web frameworks required.

Features:
  - Curated left-panel browser of 1,465 unseen FLIR ADAS validation frames grouped by
    real performance & dynamic range (HDR Wins, High-DR Top 20%, Hotspot Top 10%,
    Hardest / Failure Cases, Narrow-DR < 700 DN, All Val).
  - Click or drag-and-drop any frame onto the stage (plus external 16-bit TIFF upload).
  - Live GTX 1660 Ti inference capturing every real intermediate tensor inside
    LearnableHDRLayer + SpatialHDRUNet (27,722 params) -> Faster R-CNN ResNet-50 FPN v2.
  - Simultaneous live comparison against 8bit_jpg_best.pt baseline with real GPU ms/FPS
    and live GT TP/FP/FN/F1 telemetry.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from termalhdr.data.tiff_io import read_raw_thermal, to_8bit_minmax
from termalhdr.models import build_detector_experiment

DEFAULT_CONFIG = REPO_ROOT / "configs" / "v51_resnet50.yaml"
DEFAULT_V52_CONFIG = REPO_ROOT / "configs" / "v52_resnet50_stage2_finetune.yaml"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "FLIR_ADAS_v2" / "images_thermal_train"
DEFAULT_DRIVE_OUT = Path(r"G:\Drive'ım\TermalHDR_Colab_Outputs")
DEFAULT_HDR_CKPT = DEFAULT_DRIVE_OUT / "run_v51_resnet50_50ep" / "hdr_irnet_best.pt"
_V522_CD_CKPT = DEFAULT_DRIVE_OUT / "run_v522_cooldown_8ep" / "hdr_irnet_best.pt"
_V522_CD_CACHE = DEFAULT_DRIVE_OUT / "run_v522_cooldown_8ep" / "high_dr_eval" / "_preds_cache_hdr_irnet_best.pt"
DEFAULT_V52_CKPT = _V522_CD_CKPT if _V522_CD_CKPT.exists() else (DEFAULT_DRIVE_OUT / "run_v52_stage2_finetune" / "hdr_irnet_best.pt")
DEFAULT_BASE_CKPT = DEFAULT_DRIVE_OUT / "baselines_50ep" / "8bit_jpg_best.pt"
DEFAULT_VAL_CSV = DEFAULT_DRIVE_OUT / "run_v51_resnet50_50ep" / "high_dr_eval" / "val_dr_stats.csv"
DEFAULT_HDR_CACHE = DEFAULT_DRIVE_OUT / "run_v51_resnet50_50ep" / "high_dr_eval" / "_preds_cache_hdr_irnet_best.pt"
DEFAULT_V52_CACHE = _V522_CD_CACHE if _V522_CD_CACHE.exists() else (DEFAULT_DRIVE_OUT / "run_v52_stage2_finetune" / "high_dr_eval" / "_preds_cache_hdr_irnet_best.pt")
DEFAULT_BASE_CACHE = DEFAULT_DRIVE_OUT / "run_v51_resnet50_50ep" / "high_dr_eval" / "_preds_cache_8bit_jpg_best.pt"
UI_HTML_PATH = Path(__file__).resolve().parent / "hdr_inspector_ui.html"

CLASS_NAMES = ["person", "bike", "car", "motor", "bus", "truck", "light", "sign"]


def _encode_png_b64(img_rgb_or_gray: np.ndarray, *, quality: int = 92, as_jpeg: bool = False) -> str:
    """Encode HxW gray or HxWx3 RGB uint8 numpy array to data-URI string."""
    if img_rgb_or_gray.ndim == 3 and img_rgb_or_gray.shape[2] == 3:
        bgr = cv2.cvtColor(img_rgb_or_gray, cv2.COLOR_RGB2BGR)
    else:
        bgr = img_rgb_or_gray
    if as_jpeg:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        mime = "image/jpeg"
    else:
        ok, buf = cv2.imencode(".png", bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        mime = "image/png"
    if not ok:
        raise RuntimeError("Failed to encode image buffer")
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def _to_u8_gray(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def _to_u8_rgb(tensor_chw: torch.Tensor) -> np.ndarray:
    arr = tensor_chw.detach().float().cpu().clamp(0.0, 1.0).numpy()
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def _robust_stretch_rgb(tensor_chw: torch.Tensor) -> np.ndarray:
    arr = tensor_chw.detach().float().cpu().numpy()
    out = np.zeros_like(arr)
    for c in range(arr.shape[0]):
        lo = float(np.percentile(arr[c], 0.5))
        hi = float(np.percentile(arr[c], 99.5))
        out[c] = np.clip((arr[c] - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    return np.clip(np.rint(np.transpose(out, (1, 2, 0)) * 255.0), 0, 255).astype(np.uint8)


def _diverging_heatmap(delta: np.ndarray, vmax: float) -> np.ndarray:
    """Map signed modulation [-vmax, +vmax] to crisp Cyan(suppress)-Obsidian(0)-AmberRed(boost) RGB."""
    norm = np.clip(delta / max(vmax, 1e-6), -1.0, 1.0)
    h, w = norm.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    # Neutral base obsidian slate
    base = np.array([18.0, 22.0, 28.0], dtype=np.float32)
    pos_col = np.array([245.0, 158.0, 11.0], dtype=np.float32)  # Thermal Amber boost
    pos_hot = np.array([239.0, 68.0, 68.0], dtype=np.float32)   # Peak hot boost
    neg_col = np.array([6.0, 182.0, 212.0], dtype=np.float32)   # Cool Cyan suppress

    pos = np.clip(norm, 0.0, 1.0)[..., None]
    neg = np.clip(-norm, 0.0, 1.0)[..., None]
    pos_mid = np.clip(pos * 2.0, 0.0, 1.0)
    pos_hi = np.clip((pos - 0.5) * 2.0, 0.0, 1.0)

    rgb = base + (pos_col - base) * pos_mid + (pos_hot - pos_col) * pos_hi + (neg_col - base) * neg
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)
    return inter / union


def _frame_f1_at_conf(
    pred: Optional[Dict[str, np.ndarray]],
    gt: Optional[Dict[str, np.ndarray]],
    *,
    conf_thr: float = 0.50,
    iou_thr: float = 0.50,
) -> Tuple[int, int, int, float]:
    if gt is None:
        return 0, 0, 0, 0.0
    gt_boxes = np.asarray(gt.get("boxes", np.zeros((0, 4))), dtype=np.float32)
    gt_labels = np.asarray(gt.get("labels", np.zeros((0,))), dtype=np.int64)
    n_gt = len(gt_boxes)
    if pred is None:
        return 0, 0, n_gt, 0.0
    p_boxes = np.asarray(pred.get("boxes", np.zeros((0, 4))), dtype=np.float32)
    p_scores = np.asarray(pred.get("scores", np.zeros((0,))), dtype=np.float32)
    p_labels = np.asarray(pred.get("labels", np.zeros((0,))), dtype=np.int64)
    keep = p_scores >= conf_thr
    p_boxes, p_scores, p_labels = p_boxes[keep], p_scores[keep], p_labels[keep]
    order = np.argsort(-p_scores)
    p_boxes, p_labels = p_boxes[order], p_labels[order]

    matched_gt = np.zeros(n_gt, dtype=bool)
    tp = 0
    fp = 0
    iou_mat = _compute_iou_matrix(p_boxes, gt_boxes)
    for i in range(len(p_boxes)):
        best_j = -1
        best_iou = iou_thr
        for j in range(n_gt):
            if matched_gt[j] or gt_labels[j] != p_labels[i]:
                continue
            if iou_mat[i, j] >= best_iou:
                best_iou = float(iou_mat[i, j])
                best_j = j
        if best_j >= 0:
            matched_gt[best_j] = True
            tp += 1
        else:
            fp += 1
    fn = int(n_gt - matched_gt.sum())
    denom = 2 * tp + fp + fn
    f1 = (2.0 * tp / denom) if denom > 0 else 1.0
    return tp, fp, fn, float(f1)


class HDRInspectorEngine:
    """Holds live GPU models, curated unseen validation catalog, and inference routines."""

    def __init__(
        self,
        *,
        config_path: Path,
        hdr_ckpt: Path,
        baseline_ckpt: Path,
        data_dir: Path,
        val_csv: Path,
        hdr_cache: Path,
        baseline_cache: Path,
        v52_config_path: Optional[Path] = None,
        v52_ckpt: Optional[Path] = None,
        v52_cache: Optional[Path] = None,
    ) -> None:
        self.config_path = config_path
        self.v52_config_path = v52_config_path
        self.hdr_ckpt = hdr_ckpt
        self.v52_ckpt = v52_ckpt
        self.baseline_ckpt = baseline_ckpt
        v52_str = str(v52_ckpt or "").lower()
        if "cooldown" in v52_str:
            self.v52_short = "v5.2.2 CD"
            self.v52_label = "v5.2.2 (+8ep CD) HDR-IRNet"
        elif "v522" in v52_str:
            self.v52_short = "v5.2.2"
            self.v52_label = "v5.2.2 HDR-IRNet (50ep)"
        else:
            self.v52_short = "v5.2"
            self.v52_label = "v5.2 HDR-IRNet (Stage-2)"
        self.data_dir = data_dir
        self.tiff_dir = data_dir / "analyticsData"
        self.jpg_dir = data_dir / "data"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self._gpu_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-worker")
        self._thumb_cache: Dict[int, bytes] = {}

        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.v52_cfg: Optional[Dict[str, Any]] = None
        if v52_config_path is not None and v52_config_path.exists():
            with open(v52_config_path, "r", encoding="utf-8") as f:
                self.v52_cfg = yaml.safe_load(f)

        self.class_names: List[str] = list(self.cfg.get("data", {}).get("target_classes", CLASS_NAMES))
        self.num_classes = len(self.class_names)

        print(f"[Inspector] Device: {self.gpu_name} ({self.device})")
        self.hdr_model = self._gpu_exec.submit(self._load_hdr_model).result()
        self.v52_model = (
            self._gpu_exec.submit(self._load_v52_model).result()
            if (v52_ckpt is not None and v52_ckpt.exists() and self.v52_cfg is not None)
            else None
        )
        self.baseline_model = (
            self._gpu_exec.submit(self._load_baseline_model).result()
            if baseline_ckpt.exists()
            else None
        )
        self._gpu_exec.submit(self._warmup_models).result()

        self.frames: List[Dict[str, Any]] = []
        self.frames_by_id: Dict[int, Dict[str, Any]] = {}
        self.gts_by_id: Dict[int, List[Dict[str, Any]]] = {}
        self.groups: Dict[str, List[int]] = {}
        self._index_unseen_val(val_csv, hdr_cache, baseline_cache, v52_cache)

    def _load_hdr_model(self) -> torch.nn.Module:
        det_cfg = self.cfg.get("detector", {})
        hdr_cfg = self.cfg.get("hdr_layer", {})
        print(f"[Inspector] Loading v5.1 HDR-IRNet from {self.hdr_ckpt} ...")
        model, _ = build_detector_experiment(
            variant="hdr_irnet",
            num_classes=self.num_classes,
            backbone_name=det_cfg.get("backbone", "fasterrcnn_resnet50_fpn_v2"),
            pretrained_backbone=False,
            freeze_backbone=False,
            freeze_detector=False,
            trainable_backbone_layers=int(det_cfg.get("trainable_backbone_layers", 5)),
            min_size=int(det_cfg.get("min_size", 640)),
            max_size=int(det_cfg.get("max_size", 800)),
            hdr_kwargs=hdr_cfg,
        )
        state = torch.load(self.hdr_ckpt, map_location=self.device, weights_only=True)
        model.load_state_dict(state)
        model.to(self.device).eval()
        return model

    def _load_v52_model(self) -> torch.nn.Module:
        assert self.v52_cfg is not None and self.v52_ckpt is not None
        det_cfg = self.v52_cfg.get("detector", {})
        hdr_cfg = self.v52_cfg.get("hdr_layer", {})
        print(f"[Inspector] Loading v5.2 HDR-IRNet from {self.v52_ckpt} ...")
        model, _ = build_detector_experiment(
            variant="hdr_irnet",
            num_classes=self.num_classes,
            backbone_name=det_cfg.get("backbone", "fasterrcnn_resnet50_fpn_v2"),
            pretrained_backbone=False,
            freeze_backbone=False,
            freeze_detector=False,
            trainable_backbone_layers=int(det_cfg.get("trainable_backbone_layers", 5)),
            min_size=int(det_cfg.get("min_size", 640)),
            max_size=int(det_cfg.get("max_size", 800)),
            hdr_kwargs=hdr_cfg,
        )
        state = torch.load(self.v52_ckpt, map_location=self.device, weights_only=True)
        model.load_state_dict(state)
        model.to(self.device).eval()
        return model

    def _load_baseline_model(self) -> torch.nn.Module:
        det_cfg = self.cfg.get("detector", {})
        print(f"[Inspector] Loading 8bit_jpg baseline from {self.baseline_ckpt} ...")
        model, _ = build_detector_experiment(
            variant="8bit_jpg",
            num_classes=self.num_classes,
            backbone_name=det_cfg.get("backbone", "fasterrcnn_resnet50_fpn_v2"),
            pretrained_backbone=False,
            freeze_backbone=False,
            trainable_backbone_layers=int(det_cfg.get("trainable_backbone_layers", 5)),
            min_size=int(det_cfg.get("min_size", 640)),
            max_size=int(det_cfg.get("max_size", 800)),
        )
        state = torch.load(self.baseline_ckpt, map_location=self.device, weights_only=True)
        model.load_state_dict(state)
        model.to(self.device).eval()
        return model

    @torch.no_grad()
    def _warmup_models(self) -> None:
        print("[Inspector] Warming up persistent GPU worker thread (FP32)...")
        dummy_raw = torch.rand((1, 1, 512, 640), device=self.device, dtype=torch.float32) * 2000.0 + 6500.0
        dummy_rgb = torch.rand((3, 512, 640), device=self.device, dtype=torch.float32)
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            for _ in range(2):
                inter = self.hdr_model.hdr_layer.forward_with_intermediates(dummy_raw)
                _ = self.hdr_model.detector([inter["z_rgb"][0]])
                if self.v52_model is not None:
                    inter52 = self.v52_model.hdr_layer.forward_with_intermediates(dummy_raw)
                    _ = self.v52_model.detector([inter52["z_rgb"][0]])
                if self.baseline_model is not None:
                    _ = self.baseline_model([dummy_rgb])
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        print("[Inspector] Warmup complete.")

    def _index_unseen_val(
        self,
        val_csv: Path,
        hdr_cache: Path,
        base_cache: Path,
        v52_cache: Optional[Path] = None,
    ) -> None:
        print(f"[Inspector] Indexing unseen validation frames from {val_csv} ...")
        hdr_preds: Dict[int, Dict[str, np.ndarray]] = {}
        v52_preds: Dict[int, Dict[str, np.ndarray]] = {}
        base_preds: Dict[int, Dict[str, np.ndarray]] = {}
        raw_gts: Dict[int, Dict[str, np.ndarray]] = {}

        if hdr_cache.exists():
            cached = torch.load(hdr_cache, map_location="cpu", weights_only=False)
            hdr_preds = {int(k): v for k, v in cached.get("preds_by_id", {}).items()}
            raw_gts = {int(k): v for k, v in cached.get("gts_by_id", {}).items()}
        if v52_cache is not None and v52_cache.exists():
            cached_52 = torch.load(v52_cache, map_location="cpu", weights_only=False)
            v52_preds = {int(k): v for k, v in cached_52.get("preds_by_id", {}).items()}
            if not raw_gts:
                raw_gts = {int(k): v for k, v in cached_52.get("gts_by_id", {}).items()}
        if base_cache.exists():
            cached_b = torch.load(base_cache, map_location="cpu", weights_only=False)
            base_preds = {int(k): v for k, v in cached_b.get("preds_by_id", {}).items()}

        has_v52_cache = len(v52_preds) > 0

        with open(val_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = int(row["image_id"])
                file_name = row["file_name"]
                stem = Path(file_name).stem
                tiff_path = self.tiff_dir / f"{stem}.tiff"
                if not tiff_path.exists():
                    alt = self.tiff_dir / f"{stem}.tif"
                    tiff_path = alt if alt.exists() else tiff_path
                jpg_path = self.jpg_dir / f"{stem}.jpg"
                if not tiff_path.exists():
                    continue

                gt_raw = raw_gts.get(img_id)
                tp_h, fp_h, fn_h, f1_h = _frame_f1_at_conf(hdr_preds.get(img_id), gt_raw, conf_thr=0.50)
                tp_b, fp_b, fn_b, f1_b = _frame_f1_at_conf(base_preds.get(img_id), gt_raw, conf_thr=0.50)
                if has_v52_cache:
                    tp_52, fp_52, fn_52, f1_52 = _frame_f1_at_conf(v52_preds.get(img_id), gt_raw, conf_thr=0.50)
                else:
                    tp_52, fp_52, fn_52, f1_52 = tp_h, fp_h, fn_h, f1_h
                delta_f1 = (f1_52 - f1_b) if has_v52_cache else (f1_h - f1_b)
                delta_v52_v51 = f1_52 - f1_h

                dr_full = float(row["dr_full"])
                dr_rob = float(row["dr_robust"])
                hs_ratio = float(row["hotspot_ratio"])
                num_gt = int(row["num_gt_boxes"])

                tags: List[str] = []
                if dr_rob >= 1435.0:
                    tags.append("High-DR")
                if hs_ratio >= 4.671:
                    tags.append("Hotspot")
                if dr_rob < 700.0:
                    tags.append("Dar-DR")
                if has_v52_cache and num_gt >= 3 and delta_v52_v51 >= 0.08:
                    tags.append("v5.2+")
                if num_gt >= 4 and delta_f1 >= 0.08:
                    tags.append("HDR+")
                if num_gt >= 4 and ((f1_52 if has_v52_cache else f1_h) < 0.62 or delta_f1 <= -0.08):
                    tags.append("Zor")

                item = {
                    "image_id": img_id,
                    "stem": stem,
                    "short_name": stem.split("-frame-")[-1][:14] if "-frame-" in stem else stem[:16],
                    "tiff_path": str(tiff_path),
                    "jpg_path": str(jpg_path) if jpg_path.exists() else "",
                    "min_dn": float(row["min_dn"]),
                    "p0_5": float(row["p0_5"]),
                    "p50": float(row["p50"]),
                    "p99_5": float(row["p99_5"]),
                    "max_dn": float(row["max_dn"]),
                    "dr_full": round(dr_full, 1),
                    "dr_robust": round(dr_rob, 1),
                    "hotspot_ratio": round(hs_ratio, 2),
                    "num_gt": num_gt,
                    "f1_v52": round(f1_52, 3),
                    "f1_v51": round(f1_h, 3),
                    "f1_8bit": round(f1_b, 3),
                    "delta_f1": round(delta_f1, 3),
                    "delta_v52_v51": round(delta_v52_v51, 3),
                    "tp_v52": tp_52,
                    "tp_v51": tp_h,
                    "tp_8bit": tp_b,
                    "tags": tags,
                }
                self.frames.append(item)
                self.frames_by_id[img_id] = item

                # Pre-format GT boxes for instant UI delivery
                gt_list: List[Dict[str, Any]] = []
                if gt_raw is not None:
                    boxes = np.asarray(gt_raw.get("boxes", []), dtype=np.float32)
                    labels = np.asarray(gt_raw.get("labels", []), dtype=np.int64)
                    for b, lbl in zip(boxes, labels):
                        cid = int(lbl) - 1
                        cname = self.class_names[cid] if 0 <= cid < len(self.class_names) else f"cls_{lbl}"
                        gt_list.append(
                            {
                                "box": [round(float(v), 1) for v in b.tolist()],
                                "label": int(lbl),
                                "class_name": cname,
                            }
                        )
                self.gts_by_id[img_id] = gt_list

        # Build curated groups (all strictly from unseen 1,465 val set)
        v52_wins = sorted(
            [fr for fr in self.frames if fr["num_gt"] >= 3 and fr["delta_v52_v51"] > 0.02],
            key=lambda x: (x["delta_v52_v51"], x["f1_v52"]),
            reverse=True,
        )
        hdr_wins = sorted(
            [fr for fr in self.frames if fr["num_gt"] >= 4 and fr["delta_f1"] > 0.02],
            key=lambda x: (x["delta_f1"], x["dr_robust"]),
            reverse=True,
        )
        robust_hdr = sorted(
            [fr for fr in self.frames if fr["dr_robust"] >= 1435.0],
            key=lambda x: x["dr_robust"],
            reverse=True,
        )
        hotspot = sorted(
            [fr for fr in self.frames if fr["hotspot_ratio"] >= 4.671],
            key=lambda x: x["hotspot_ratio"],
            reverse=True,
        )
        hardest = sorted(
            [fr for fr in self.frames if fr["num_gt"] >= 5],
            key=lambda x: (x["delta_f1"] * 0.65 + (x["f1_v52"] if has_v52_cache else x["f1_v51"]) * 0.35),
        )[:160]
        narrow_dr = sorted(
            [fr for fr in self.frames if fr["dr_robust"] < 700.0],
            key=lambda x: x["dr_robust"],
        )
        all_sorted = sorted(self.frames, key=lambda x: x["dr_robust"], reverse=True)

        self.groups = {
            "v52_wins": [fr["image_id"] for fr in v52_wins],
            "hdr_wins": [fr["image_id"] for fr in hdr_wins],
            "robust_hdr": [fr["image_id"] for fr in robust_hdr],
            "hotspot": [fr["image_id"] for fr in hotspot],
            "hardest": [fr["image_id"] for fr in hardest],
            "narrow_dr": [fr["image_id"] for fr in narrow_dr],
            "all": [fr["image_id"] for fr in all_sorted],
        }
        print(
            f"[Inspector] Indexed {len(self.frames)} unseen val frames | "
            f"v52_wins={len(self.groups['v52_wins'])}, hdr_wins={len(self.groups['hdr_wins'])}, "
            f"robust_hdr={len(self.groups['robust_hdr'])}, hotspot={len(self.groups['hotspot'])}, "
            f"hardest={len(self.groups['hardest'])}, narrow_dr={len(self.groups['narrow_dr'])}"
        )

    def get_meta(self) -> Dict[str, Any]:
        primary = self.v52_model if self.v52_model is not None else self.hdr_model
        hdr = primary.hdr_layer
        spatial_params = (
            sum(p.numel() for p in hdr.spatial_unet.parameters())
            if getattr(hdr, "spatial_unet", None) is not None
            else 0
        )
        hdr_total_params = sum(p.numel() for p in hdr.parameters())
        all_params = sum(p.numel() for p in primary.parameters())
        groups_meta = [
            {"id": "hdr_wins", "label": "HDR Fark Attıkları", "badge": "v5.2 >> 8bit" if self.v52_model is not None else "v5.1 >> 8bit", "count": len(self.groups["hdr_wins"])},
            {"id": "v52_wins", "label": "v5.2 Fark Attıkları", "badge": "v5.2 >> v5.1", "count": len(self.groups["v52_wins"])},
            {"id": "robust_hdr", "label": "En Yüksek Dinamik Aralık", "badge": "Top %20 DR", "count": len(self.groups["robust_hdr"])},
            {"id": "hotspot", "label": "Aşırı Sıcak Nokta", "badge": "Hotspot %10", "count": len(self.groups["hotspot"])},
            {"id": "hardest", "label": "Modelin Zorlandıkları", "badge": "Hata Analizi", "count": len(self.groups["hardest"])},
            {"id": "narrow_dr", "label": "Dar Dinamik Aralık", "badge": "< 700 DN", "count": len(self.groups["narrow_dr"])},
            {"id": "all", "label": "Tüm Görülmemiş Val", "badge": "1465 Kare", "count": len(self.groups["all"])},
        ]
        if self.v52_model is None:
            groups_meta = [g for g in groups_meta if g["id"] != "v52_wins"]
        return {
            "gpu_name": self.gpu_name,
            "device": str(self.device),
            "precision": "FP32 (GTX 1660 Ti Safe)",
            "model_name": (
                f"HDR-IRNet {self.v52_short} + v5.1 vs 8-bit AGC (Faster R-CNN ResNet-50 FPN v2)"
                if self.v52_model is not None
                else "HDR-IRNet v5.1 (SpatialHDRUNet + Faster R-CNN ResNet-50 FPN v2)"
            ),
            "v52_available": self.v52_model is not None,
            "v52_short": self.v52_short,
            "v52_label": self.v52_label,
            "baseline_available": self.baseline_model is not None,
            "baseline_name": "8-bit AGC JPG Baseline (Faster R-CNN ResNet-50 FPN v2)",
            "spatial_unet_params": spatial_params,
            "hdr_total_params": hdr_total_params,
            "detector_total_params": all_params,
            "hdr_param_share_pct": round(100.0 * hdr_total_params / max(all_params, 1), 3),
            "learned_params": hdr.describe_parameters(),
            "class_names": self.class_names,
            "total_unseen_frames": len(self.frames),
            "groups": groups_meta,
        }

    def list_frames(self, group: str, query: str = "", page: int = 0, limit: int = 36) -> Dict[str, Any]:
        ids = self.groups.get(group, self.groups.get("all", []))
        q = query.strip().lower()
        if q:
            filtered = [
                self.frames_by_id[i]
                for i in ids
                if q in str(i) or q in self.frames_by_id[i]["stem"].lower()
            ]
        else:
            filtered = [self.frames_by_id[i] for i in ids]
        total = len(filtered)
        start = max(page, 0) * limit
        items = filtered[start : start + limit]
        return {
            "group": group,
            "total": total,
            "page": page,
            "limit": limit,
            "has_more": (start + limit) < total,
            "items": [
                {
                    k: v
                    for k, v in it.items()
                    if k not in {"tiff_path", "jpg_path"}
                }
                for it in items
            ],
        }

    def get_thumbnail(self, image_id: int) -> Optional[bytes]:
        if image_id in self._thumb_cache:
            return self._thumb_cache[image_id]
        fr = self.frames_by_id.get(image_id)
        if not fr:
            return None
        jpg_path = fr.get("jpg_path", "")
        img = cv2.imread(jpg_path, cv2.IMREAD_COLOR) if jpg_path and Path(jpg_path).exists() else None
        if img is None:
            raw = read_raw_thermal(fr["tiff_path"], require_high_bit=False)
            r_min, r_max = float(np.percentile(raw, 1)), float(np.percentile(raw, 99))
            g = np.clip((raw - r_min) / max(r_max - r_min, 1.0) * 255.0, 0, 255).astype(np.uint8)
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        thumb = cv2.resize(img, (160, 128), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return None
        data = buf.tobytes()
        if len(self._thumb_cache) > 512:
            self._thumb_cache.clear()
        self._thumb_cache[image_id] = data
        return data

    def _format_preds(self, pred: Dict[str, torch.Tensor], min_score: float = 0.05) -> List[Dict[str, Any]]:
        boxes = pred["boxes"].detach().cpu().numpy()
        scores = pred["scores"].detach().cpu().numpy()
        labels = pred["labels"].detach().cpu().numpy()
        out: List[Dict[str, Any]] = []
        for b, s, lbl in zip(boxes, scores, labels):
            if float(s) < min_score:
                continue
            cid = int(lbl) - 1
            cname = self.class_names[cid] if 0 <= cid < len(self.class_names) else f"cls_{int(lbl)}"
            out.append(
                {
                    "box": [round(float(v), 1) for v in b.tolist()],
                    "score": round(float(s), 4),
                    "label": int(lbl),
                    "class_name": cname,
                }
            )
        out.sort(key=lambda x: x["score"], reverse=True)
        return out

    @torch.no_grad()
    def inspect_raw_array(
        self,
        raw_f32: np.ndarray,
        *,
        jpg_rgb_u8: Optional[np.ndarray] = None,
        frame_meta: Optional[Dict[str, Any]] = None,
        gt_boxes: Optional[List[Dict[str, Any]]] = None,
        run_baseline: bool = True,
    ) -> Dict[str, Any]:
        h, w = int(raw_f32.shape[0]), int(raw_f32.shape[1])

        # Compute raw 16-bit histogram & robust statistics
        min_dn = float(raw_f32.min())
        max_dn = float(raw_f32.max())
        p0_5, p1, p50, p99, p99_5 = [
            float(v) for v in np.percentile(raw_f32, [0.5, 1.0, 50.0, 99.0, 99.5])
        ]
        dr_full = max_dn - min_dn
        dr_robust = p99_5 - p0_5
        body = max(p99 - p1, 1.0)
        hotspot_ratio = (max_dn - p99) / body

        hist_counts, hist_edges = np.histogram(raw_f32, bins=64, range=(min_dn, max(max_dn, min_dn + 1.0)))

        # Prepare baseline 8-bit image
        if jpg_rgb_u8 is not None:
            base_u8 = jpg_rgb_u8
            base_label = "8-bit Kamera AGC (JPG)"
        else:
            mm = to_8bit_minmax(raw_f32)  # [3, H, W]
            base_u8 = np.clip(np.rint(np.transpose(mm, (1, 2, 0)) * 255.0), 0, 255).astype(np.uint8)
            base_label = "8-bit Linear Min-Max"

        def _run_gpu_pass() -> Tuple[
            Dict[str, Any],
            Optional[torch.Tensor],
            List[Dict[str, Any]],
            List[Dict[str, Any]],
            List[Dict[str, Any]],
            float,
            float,
            Optional[float],
            Optional[float],
            Optional[float],
        ]:
            raw_t = torch.from_numpy(raw_f32).unsqueeze(0).unsqueeze(0).to(self.device)
            base_t = torch.from_numpy(np.transpose(base_u8.astype(np.float32) / 255.0, (2, 0, 1))).to(self.device)
            with torch.no_grad(), torch.amp.autocast(device_type=self.device.type, enabled=False):
                # 1) v5.1 pass
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                inter_v51 = self.hdr_model.hdr_layer.forward_with_intermediates(raw_t)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()

                z_rgb_v51 = inter_v51["z_rgb"][0]
                preds_v51_raw = self.hdr_model.detector([z_rgb_v51])[0]
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()

                h_ms = (t1 - t0) * 1000.0
                d_ms = (t2 - t1) * 1000.0

                # 2) v5.2 pass (if available) -> becomes primary pipeline intermediates
                p_v52_list: List[Dict[str, Any]] = []
                h52_ms: Optional[float] = None
                d52_ms: Optional[float] = None
                inter_primary = inter_v51
                z_rgb_v51_cpu: Optional[torch.Tensor] = z_rgb_v51.detach().cpu()

                if self.v52_model is not None:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    t52_0 = time.perf_counter()
                    inter_v52 = self.v52_model.hdr_layer.forward_with_intermediates(raw_t)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    t52_1 = time.perf_counter()

                    z_rgb_v52 = inter_v52["z_rgb"][0]
                    preds_v52_raw = self.v52_model.detector([z_rgb_v52])[0]
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    t52_2 = time.perf_counter()

                    h52_ms = (t52_1 - t52_0) * 1000.0
                    d52_ms = (t52_2 - t52_1) * 1000.0
                    p_v52_list = self._format_preds(preds_v52_raw, min_score=0.05)
                    inter_primary = inter_v52

                # 3) 8-bit baseline pass
                p_base_list: List[Dict[str, Any]] = []
                b_ms: Optional[float] = None
                if run_baseline and self.baseline_model is not None:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    tb0 = time.perf_counter()
                    preds_base_raw = self.baseline_model([base_t])[0]
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    tb1 = time.perf_counter()
                    b_ms = (tb1 - tb0) * 1000.0
                    p_base_list = self._format_preds(preds_base_raw, min_score=0.05)

                p_v51_list = self._format_preds(preds_v51_raw, min_score=0.05)
                inter_cpu = {
                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                    for k, v in inter_primary.items()
                }
                return inter_cpu, z_rgb_v51_cpu, p_v52_list, p_v51_list, p_base_list, h_ms, d_ms, h52_ms, d52_ms, b_ms

        (
            inter,
            z_rgb_v51_cpu,
            preds_v52_list,
            preds_v51_list,
            preds_base_list,
            hdr_ms,
            det_v51_ms,
            hdr_v52_ms,
            det_v52_ms,
            base_ms,
        ) = self._gpu_exec.submit(_run_gpu_pass).result()
        z_rgb = inter["z_rgb"][0]
        total_v51_ms = hdr_ms + det_v51_ms
        total_v52_ms = (hdr_v52_ms + det_v52_ms) if (hdr_v52_ms is not None and det_v52_ms is not None) else None

        # Render every pipeline stage as crisp visual image
        # Step 0: True raw 16-bit view (uint16 / 65535 -> genuinely dark/near-black screen!)
        raw_black_u8 = _to_u8_gray(np.clip(raw_f32 / 65535.0, 0.0, 1.0))
        raw_14bit_u8 = _to_u8_gray(np.clip(raw_f32 / 16383.0, 0.0, 1.0))

        # Step 1: gamma-CDF
        gamma_u8 = _to_u8_gray(inter["x_norm_pre_dde"][0, 0].cpu().numpy())

        # Step 2: 16-bit Multi-scale DDE
        dde_u8 = _to_u8_gray(inter["x_norm_dde"][0, 0].cpu().numpy())

        # Step 3: 10-channel spectral features (8 bandpass + highlight tail + log)
        bands_np = inter["bands"][0].cpu().numpy()  # [8, H, W]
        hi_tail_np = (
            inter["x_hi_tail"][0, 0].cpu().numpy()
            if inter["x_hi_tail"] is not None
            else np.zeros((h, w), dtype=np.float32)
        )
        log_np = (
            inter["x_log"][0, 0].cpu().numpy()
            if inter["x_log"] is not None
            else np.zeros((h, w), dtype=np.float32)
        )
        b_eff = inter["stats"]["b_eff"]
        spectral_channels: List[Dict[str, Any]] = []
        mosaic_tiles: List[np.ndarray] = []
        tile_w, tile_h = 256, 204
        for idx in range(bands_np.shape[0]):
            ch_u8 = _to_u8_gray(bands_np[idx])
            spectral_channels.append(
                {
                    "id": f"band_{idx + 1}",
                    "label": f"Bant {idx + 1} (b={b_eff[idx]:.2f})",
                    "kind": "bandpass",
                    "image": _encode_png_b64(ch_u8, as_jpeg=True, quality=88),
                }
            )
            tile = cv2.resize(cv2.cvtColor(ch_u8, cv2.COLOR_GRAY2RGB), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"B{idx+1} b={b_eff[idx]:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 158, 11), 1, cv2.LINE_AA)
            mosaic_tiles.append(tile)

        hi_u8 = _to_u8_gray(hi_tail_np)
        log_u8 = _to_u8_gray(log_np)
        spectral_channels.append(
            {
                "id": "hi_tail",
                "label": "Highlight Tail (>P99)",
                "kind": "highlight",
                "image": _encode_png_b64(hi_u8, as_jpeg=True, quality=90),
            }
        )
        spectral_channels.append(
            {
                "id": "log_branch",
                "label": "Global Log Branch",
                "kind": "log",
                "image": _encode_png_b64(log_u8, as_jpeg=True, quality=88),
            }
        )
        t_hi = cv2.resize(cv2.cvtColor(hi_u8, cv2.COLOR_GRAY2RGB), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.putText(t_hi, "Highlight >P99", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (239, 68, 68), 1, cv2.LINE_AA)
        t_log = cv2.resize(cv2.cvtColor(log_u8, cv2.COLOR_GRAY2RGB), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.putText(t_log, "Log Branch", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (6, 182, 212), 1, cv2.LINE_AA)
        mosaic_tiles.extend([t_hi, t_log])

        row1 = np.hstack(mosaic_tiles[:5])
        row2 = np.hstack(mosaic_tiles[5:10])
        mosaic_rgb = np.vstack([row1, row2])

        # Step 4: SpatialHDRUNet local modulation maps
        if inter["gain_mod"] is not None:
            gain_delta = (inter["gain_mod"][0].mean(dim=0) - 1.0).cpu().numpy()
            offset_delta = inter["offset_mod"][0].mean(dim=0).cpu().numpy()
            gain_map_rgb = _diverging_heatmap(gain_delta, vmax=0.35)
            offset_map_rgb = _diverging_heatmap(offset_delta, vmax=0.22)
        else:
            gain_map_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            offset_map_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        base_rgb_u8 = _robust_stretch_rgb(inter["base_rgb"][0])

        # Step 5: Final Pseudo-RGB (primary + v5.1/v5.2 explicit)
        pseudo_rgb_u8 = _to_u8_rgb(z_rgb)
        pseudo_rgb_v51_u8 = _to_u8_rgb(z_rgb_v51_cpu) if z_rgb_v51_cpu is not None else pseudo_rgb_u8
        pseudo_rgb_v52_u8 = pseudo_rgb_u8 if self.v52_model is not None else None

        # 8-bit MinMax bonus image
        mm_u8 = np.clip(np.rint(np.transpose(to_8bit_minmax(raw_f32), (1, 2, 0)) * 255.0), 0, 255).astype(np.uint8)

        images_payload: Dict[str, str] = {
            "step0_raw_black": _encode_png_b64(raw_black_u8),
            "step0_raw_14bit": _encode_png_b64(raw_14bit_u8),
            "step1_gamma_cdf": _encode_png_b64(gamma_u8, as_jpeg=True, quality=93),
            "step2_dde": _encode_png_b64(dde_u8, as_jpeg=True, quality=93),
            "step3_mosaic": _encode_png_b64(mosaic_rgb, as_jpeg=True, quality=90),
            "step4_gain_map": _encode_png_b64(gain_map_rgb, as_jpeg=True, quality=92),
            "step4_offset_map": _encode_png_b64(offset_map_rgb, as_jpeg=True, quality=92),
            "step4_base_rgb": _encode_png_b64(base_rgb_u8, as_jpeg=True, quality=93),
            "step5_pseudo_rgb": _encode_png_b64(pseudo_rgb_u8, as_jpeg=True, quality=95),
            "step5_pseudo_rgb_v51": _encode_png_b64(pseudo_rgb_v51_u8, as_jpeg=True, quality=95),
            "baseline_8bit_jpg": _encode_png_b64(base_u8, as_jpeg=True, quality=95),
            "baseline_8bit_minmax": _encode_png_b64(mm_u8, as_jpeg=True, quality=93),
        }
        if pseudo_rgb_v52_u8 is not None:
            images_payload["step5_pseudo_rgb_v52"] = _encode_png_b64(pseudo_rgb_v52_u8, as_jpeg=True, quality=95)

        return {
            "width": w,
            "height": h,
            "frame": frame_meta or {"image_id": -1, "stem": "uploaded_16bit.tiff", "tags": ["Harici 16-bit"]},
            "baseline_label": base_label,
            "v52_available": self.v52_model is not None,
            "v52_short": self.v52_short,
            "v52_label": self.v52_label,
            "timing": {
                "hdr_ms": round(hdr_v52_ms if hdr_v52_ms is not None else hdr_ms, 2),
                "det_v51_ms": round(det_v51_ms, 2),
                "total_v51_ms": round(total_v51_ms, 2),
                "fps_v51": round(1000.0 / max(total_v51_ms, 0.01), 1),
                "hdr_v52_ms": round(hdr_v52_ms, 2) if hdr_v52_ms is not None else None,
                "det_v52_ms": round(det_v52_ms, 2) if det_v52_ms is not None else None,
                "total_v52_ms": round(total_v52_ms, 2) if total_v52_ms is not None else None,
                "fps_v52": round(1000.0 / max(total_v52_ms, 0.01), 1) if total_v52_ms is not None else None,
                "base_ms": round(base_ms, 2) if base_ms is not None else None,
                "fps_base": round(1000.0 / max(base_ms, 0.01), 1) if base_ms is not None else None,
            },
            "raw_stats": {
                "min_dn": round(min_dn, 1),
                "p0_5": round(p0_5, 1),
                "p1": round(p1, 1),
                "p50": round(p50, 1),
                "p99": round(p99, 1),
                "p99_5": round(p99_5, 1),
                "max_dn": round(max_dn, 1),
                "dr_full": round(dr_full, 1),
                "dr_robust": round(dr_robust, 1),
                "hotspot_ratio": round(hotspot_ratio, 2),
                "brightness_16bit_pct": round(100.0 * p50 / 65535.0, 1),
                "is_narrow_dr": dr_robust < 700.0,
                "is_high_dr": dr_robust >= 1435.0,
            },
            "histogram": {
                "counts": [int(c) for c in hist_counts.tolist()],
                "edges": [round(float(e), 1) for e in hist_edges.tolist()],
            },
            "layer_stats": inter["stats"],
            "images": images_payload,
            "spectral_channels": spectral_channels,
            "detections": {
                "v52": preds_v52_list,
                "v51": preds_v51_list,
                "baseline": preds_base_list,
                "gt": gt_boxes or [],
            },
        }

    def inspect_by_id(self, image_id: int, run_baseline: bool = True) -> Dict[str, Any]:
        fr = self.frames_by_id.get(image_id)
        if not fr:
            raise KeyError(f"Unknown unseen validation image_id: {image_id}")
        raw_f32 = read_raw_thermal(fr["tiff_path"], require_high_bit=True)
        jpg_rgb_u8 = None
        if fr.get("jpg_path") and Path(fr["jpg_path"]).exists():
            bgr = cv2.imread(fr["jpg_path"], cv2.IMREAD_COLOR)
            if bgr is not None:
                jpg_rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        meta = {k: v for k, v in fr.items() if k not in {"tiff_path", "jpg_path"}}
        return self.inspect_raw_array(
            raw_f32,
            jpg_rgb_u8=jpg_rgb_u8,
            frame_meta=meta,
            gt_boxes=self.gts_by_id.get(image_id, []),
            run_baseline=run_baseline,
        )


def make_handler(engine: HDRInspectorEngine):
    class InspectorHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep terminal output concise
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.end_headers()

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data: bytes, content_type: str, cache: str = "no-store") -> None:
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in {"/", "/index.html"}:
                html_bytes = UI_HTML_PATH.read_bytes()
                self._send_bytes(html_bytes, "text/html; charset=utf-8")
                return

            if path == "/api/meta":
                self._send_json(engine.get_meta())
                return

            if path == "/api/frames":
                group = qs.get("group", ["hdr_wins"])[0]
                q = qs.get("q", [""])[0]
                page = int(qs.get("page", ["0"])[0])
                limit = int(qs.get("limit", ["36"])[0])
                self._send_json(engine.list_frames(group=group, query=q, page=page, limit=limit))
                return

            if path.startswith("/api/thumb/"):
                try:
                    img_id = int(path.split("/")[-1])
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid image_id")
                    return
                thumb = engine.get_thumbnail(img_id)
                if thumb is None:
                    self.send_error(HTTPStatus.NOT_FOUND, "Thumbnail not found")
                    return
                self._send_bytes(thumb, "image/jpeg", cache="public, max-age=3600")
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""

            if parsed.path == "/api/inspect":
                try:
                    req = json.loads(raw_body.decode("utf-8"))
                    image_id = int(req["image_id"])
                    run_baseline = bool(req.get("run_baseline", True))
                    res = engine.inspect_by_id(image_id, run_baseline=run_baseline)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if parsed.path == "/api/inspect_upload":
                try:
                    qs = urllib.parse.parse_qs(parsed.query)
                    filename = qs.get("filename", ["uploaded.tiff"])[0]
                    suffix = Path(filename).suffix or ".tiff"
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                        tmp.write(raw_body)
                        tmp_path = Path(tmp.name)
                    try:
                        raw_f32 = read_raw_thermal(tmp_path, require_high_bit=True)
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    res = engine.inspect_raw_array(
                        raw_f32,
                        jpg_rgb_u8=None,
                        frame_meta={"image_id": -1, "stem": filename, "short_name": filename[:18], "tags": ["Harici 16-bit"]},
                        gt_boxes=[],
                        run_baseline=True,
                    )
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    return InspectorHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="TermalHDR Live Studio — Interactive 16-bit Inspector")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--v52-config", type=Path, default=DEFAULT_V52_CONFIG)
    parser.add_argument("--hdr-ckpt", type=Path, default=DEFAULT_HDR_CKPT)
    parser.add_argument("--v52-ckpt", type=Path, default=DEFAULT_V52_CKPT)
    parser.add_argument("--baseline-ckpt", type=Path, default=DEFAULT_BASE_CKPT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--hdr-cache", type=Path, default=DEFAULT_HDR_CACHE)
    parser.add_argument("--v52-cache", type=Path, default=DEFAULT_V52_CACHE)
    parser.add_argument("--baseline-cache", type=Path, default=DEFAULT_BASE_CACHE)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    engine = HDRInspectorEngine(
        config_path=args.config,
        hdr_ckpt=args.hdr_ckpt,
        baseline_ckpt=args.baseline_ckpt,
        data_dir=args.data_dir,
        val_csv=args.val_csv,
        hdr_cache=args.hdr_cache,
        baseline_cache=args.baseline_cache,
        v52_config_path=args.v52_config,
        v52_ckpt=args.v52_ckpt,
        v52_cache=args.v52_cache,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"\n[TermalHDR Live Studio] Ready at {url}\n")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[TermalHDR Live Studio] Shutting down...")
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
