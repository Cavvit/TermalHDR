"""TermalHDR — Final Literature Evaluation Suite.

Evaluates trained TermalHDR ResNet-50 FPN v2 models (official leak-free 50-ep models or legacy Phase-1 archive)
on official FLIR ADAS v2 validation (`images_thermal_val`) or independent test (`video_thermal_test`) splits across:
  - 7 Dynamic-Range slices (all_val, normal_dr_bottom50, high_dr_top20, high_dr_top10,
    robust_hdr_top20, hotspot_top20, hotspot_top10) + slice video composition
  - Per-video breakdown (`per_video_summary.csv`), Leave-One-Video-Out (LOVO), and video-level exact sign-flip
  - 3 Class groups (all_8, main_6, vru_3)
  - Literature metrics:
      A. LRP (Oksuz et al., ECCV 2018 / TPAMI 2021): moLRP, oLRP_Loc/FP/FN, s*, uLRP@0.50, VRU-LRP
      B. TIDE-Style FP-Suppression dAP (inspired by Bolya et al., ECCV 2020) + TIDE-Lite@0.50
      C. FLIR-Adapted ADAS VRU MR^-2 (LAMR over [1e-2, 1e0] FPPI, no occlusion/ignore subset)
      D. 101-Point COCO-Style AP (mAP@0.5, mAP@0.5:0.95, AP_S/AP_M/AP_L, F1@0.25 & F1@0.50)
      E. Sequence-Clustered & Time-Blocked Paired Bootstrap (B=1,000, 95% CI & two-sided p-value)
  - 5 publication-quality figures (fig1..fig5) + CSV + JSON + Markdown summary.

Crash-safe & verified cache:
  - Stage A dumps each model's predictions atomically to predictions_cache/<key>.pt with
    {split, ckpt_sha256, skip_empty} verification.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_high_dr import (  # noqa: E402
    _build_aligned_val_datasets,
    build_dr_slices,
    collect_predictions,
    compute_val_dr_stats,
)
from train_compare import extract_video_sequence_id  # noqa: E402
from termalhdr.data import discover_flir_splits  # noqa: E402
from termalhdr.eval.metrics import (  # noqa: E402
    _box_iou_np,
    _compute_ap_101,
    compute_detection_classification_metrics,
    compute_map_metrics,
)
from termalhdr.models import build_detector_experiment  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "FLIR_ADAS_v2"
DEFAULT_DRIVE_OUT = Path(r"G:\Drive'ım\TermalHDR_Colab_Outputs")
DEFAULT_OUT_DIR = REPO_ROOT.parents[1] / "Deney_Sonuclari" / "final_literature_eval"
DEFAULT_DR_CSV = DEFAULT_DRIVE_OUT / "run_v51_resnet50_50ep" / "high_dr_eval" / "val_dr_stats.csv"

SLICE_ORDER = [
    "all_val",
    "normal_dr_bottom50",
    "high_dr_top20",
    "high_dr_top10",
    "robust_hdr_top20",
    "hotspot_top20",
    "hotspot_top10",
]

SLICE_BASE_LABELS = {
    "all_val": "All {split_lbl}\n({n:,})",
    "normal_dr_bottom50": "Normal DR\n≤P50 ({n:,})",
    "high_dr_top20": "High DR\nTop 20% ({n:,})",
    "high_dr_top10": "High DR\nTop 10% ({n:,})",
    "robust_hdr_top20": "Robust HDR\nTop 20% ({n:,})",
    "hotspot_top20": "Hotspot\nTop 20% ({n:,})",
    "hotspot_top10": "Hotspot\nTop 10% ({n:,})",
}


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _format_slice_labels(results: Dict[str, Any], first_model_key: str) -> Dict[str, str]:
    split_lbl = str(results.get("meta", {}).get("split_display", "Eval"))
    out: Dict[str, str] = {}
    for s in SLICE_ORDER:
        n = int(results["slices"][s][first_model_key]["all_8"]["frames"])
        out[s] = SLICE_BASE_LABELS[s].format(split_lbl=split_lbl, n=n)
    return out


def _model_plot_style(sp: "ModelSpec") -> Tuple[float, str, float]:
    """Generalized line style for both Phase-2 official models and Phase-1 legacy models."""
    if sp.variant == "8bit_jpg":
        return 2.3, "--", 0.92
    if sp.variant == "8bit_minmax":
        return 2.1, ":", 0.90
    if sp.key.startswith("v6_1"):
        return 2.8, "-", 0.98
    if sp.key.startswith("v5_2_2_1"):
        return 2.4, "-.", 0.94
    if sp.key in ("v5_1", "v5_2", "v5_2_2", "v5_2_2_cd", "v6_0", "v6_0_lrp"):
        return 2.4, "-", 0.92
    return 1.4, "-", 0.72

VRU_CLASSES = ("person", "bike", "motor")
EXCLUDE_MAIN6 = ("light", "sign")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    variant: str  # "8bit_jpg" | "8bit_minmax" | "hdr_irnet"
    config_rel: str
    ckpt_rel: str
    drive_cache_rel: Optional[str]
    color: str
    optional: bool = False


def get_model_registry() -> List[ModelSpec]:
    return [
        ModelSpec(
            key="8bit_jpg",
            label="8-bit JPG (FLIR ISP)",
            variant="8bit_jpg",
            config_rel="configs/v51_resnet50.yaml",
            ckpt_rel="baselines_50ep/8bit_jpg_best.pt",
            drive_cache_rel="run_v51_resnet50_50ep/high_dr_eval/_preds_cache_8bit_jpg_best.pt",
            color="#64748b",
        ),
        ModelSpec(
            key="8bit_jpg_ep50",
            label="8-bit JPG (FLIR ISP, Ep50 Last)",
            variant="8bit_jpg",
            config_rel="configs/v51_resnet50.yaml",
            ckpt_rel="baselines_50ep/8bit_jpg_last.pt",
            drive_cache_rel=None,
            color="#334155",
            optional=True,
        ),
        ModelSpec(
            key="8bit_minmax",
            label="8-bit MinMax (14-bit Lin)",
            variant="8bit_minmax",
            config_rel="configs/v51_resnet50.yaml",
            ckpt_rel="baselines_50ep/8bit_minmax_best.pt",
            drive_cache_rel="run_v51_resnet50_50ep/high_dr_eval/_preds_cache_8bit_minmax_best.pt",
            color="#0ea5e9",
        ),
        ModelSpec(
            key="8bit_minmax_ep50",
            label="8-bit MinMax (14-bit Lin, Ep50 Last)",
            variant="8bit_minmax",
            config_rel="configs/v51_resnet50.yaml",
            ckpt_rel="baselines_50ep/8bit_minmax_last.pt",
            drive_cache_rel=None,
            color="#0369a1",
            optional=True,
        ),
        ModelSpec(
            key="v4_0",
            label="HDR-IRNet v4.0 (50ep)",
            variant="hdr_irnet",
            config_rel="configs/v4_gamma_dde.yaml",
            ckpt_rel="run_v4_hdr_50ep/hdr_irnet_best.pt",
            drive_cache_rel="run_v4_hdr_50ep/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#a855f7",
        ),
        ModelSpec(
            key="v4_1",
            label="HDR-IRNet v4.1 (50ep)",
            variant="hdr_irnet",
            config_rel="configs/v41_resnet50.yaml",
            ckpt_rel="run_v41_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#ec4899",
        ),
        ModelSpec(
            key="v4_2",
            label="HDR-IRNet v4.2 (50ep)",
            variant="hdr_irnet",
            config_rel="configs/v42_resnet50.yaml",
            ckpt_rel="run_v42_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#f97316",
        ),
        ModelSpec(
            key="v5_0",
            label="HDR-IRNet v5.0 (50ep)",
            variant="hdr_irnet",
            config_rel="configs/v50_resnet50.yaml",
            ckpt_rel="run_v50_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#eab308",
        ),
        ModelSpec(
            key="v5_1",
            label="HDR-IRNet v5.1 (50ep)",
            variant="hdr_irnet",
            config_rel="configs/v51_resnet50.yaml",
            ckpt_rel="run_v51_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel="run_v51_resnet50_50ep/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#2563eb",
        ),
        ModelSpec(
            key="v5_2_s1",
            label="HDR-IRNet v5.2 S1 (Frozen)",
            variant="hdr_irnet",
            config_rel="configs/v52_resnet50_stage1_frozen.yaml",
            ckpt_rel="run_v52_stage1_frozen/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#14b8a6",
        ),
        ModelSpec(
            key="v5_2",
            label="HDR-IRNet v5.2 (+12ep FT)",
            variant="hdr_irnet",
            config_rel="configs/v52_resnet50_stage2_finetune.yaml",
            ckpt_rel="run_v52_stage2_finetune/hdr_irnet_best.pt",
            drive_cache_rel="run_v52_stage2_finetune/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#dc2626",
        ),
        ModelSpec(
            key="v5_2_2",
            label="HDR-IRNet v5.2.2 (50ep Scratch)",
            variant="hdr_irnet",
            config_rel="configs/v52_resnet50_stage2_finetune.yaml",
            ckpt_rel="run_v522_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel="run_v522_resnet50_50ep/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#16a34a",
            optional=True,
        ),
        ModelSpec(
            key="v5_2_2_cd",
            label="HDR-IRNet v5.2.2 (+8ep Cooldown)",
            variant="hdr_irnet",
            config_rel="configs/v52_resnet50_stage2_finetune.yaml",
            ckpt_rel="run_v522_cooldown_8ep/hdr_irnet_best.pt",
            drive_cache_rel="run_v522_cooldown_8ep/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#0d9488",
            optional=True,
        ),
        ModelSpec(
            key="v6_0",
            label="HDR-IRNet v6.0 Y-Chroma+ (best mAP, Ep32)",
            variant="hdr_irnet",
            config_rel="configs/v60_ychroma_resnet50.yaml",
            ckpt_rel="run_v60_ychroma_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel="run_v60_ychroma_resnet50_50ep/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#ea580c",
            optional=True,
        ),
        ModelSpec(
            key="v6_0_lrp",
            label="HDR-IRNet v6.0 Y-Chroma+ (best LRP, Ep50)",
            variant="hdr_irnet",
            config_rel="configs/v60_ychroma_resnet50.yaml",
            ckpt_rel="run_v60_ychroma_resnet50_50ep/hdr_irnet_best_lrp.pt",
            drive_cache_rel=None,
            color="#7c3aed",
            optional=True,
        ),
        ModelSpec(
            key="v6_1",
            label="HDR-IRNet v6.1 Y-ChromaFast (best moLRP)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_best_molrp.pt",
            drive_cache_rel=None,
            color="#059669",
            optional=True,
        ),
        ModelSpec(
            key="v6_1_ep50",
            label="HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_last.pt",
            drive_cache_rel=None,
            color="#10b981",
            optional=True,
        ),
    ]


def get_official_clean_registry() -> List[ModelSpec]:
    """Leak-free official Teledyne FLIR ADAS v2 50-epoch models under symmetric checkpoint rules."""
    return [
        ModelSpec(
            key="8bit_jpg_1_best",
            label="8-bit JPG Official (Best mAP@0.5)",
            variant="8bit_jpg",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_jpg_best.pt",
            drive_cache_rel=None,
            color="#64748b",
            optional=False,
        ),
        ModelSpec(
            key="8bit_jpg_1_molrp",
            label="8-bit JPG Official (Best moLRP)",
            variant="8bit_jpg",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_jpg_best_molrp.pt",
            drive_cache_rel=None,
            color="#475569",
            optional=False,
        ),
        ModelSpec(
            key="8bit_jpg_1_ep50",
            label="8-bit JPG Official (Ep50 Last)",
            variant="8bit_jpg",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_jpg_last.pt",
            drive_cache_rel=None,
            color="#334155",
            optional=False,
        ),
        ModelSpec(
            key="8bit_minmax_1_best",
            label="8-bit MinMax Official (Best mAP@0.5)",
            variant="8bit_minmax",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_minmax_best.pt",
            drive_cache_rel=None,
            color="#0ea5e9",
            optional=False,
        ),
        ModelSpec(
            key="8bit_minmax_1_molrp",
            label="8-bit MinMax Official (Best moLRP)",
            variant="8bit_minmax",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_minmax_best_molrp.pt",
            drive_cache_rel=None,
            color="#0284c7",
            optional=False,
        ),
        ModelSpec(
            key="8bit_minmax_1_ep50",
            label="8-bit MinMax Official (Ep50 Last)",
            variant="8bit_minmax",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_minmax_last.pt",
            drive_cache_rel=None,
            color="#0369a1",
            optional=False,
        ),
        ModelSpec(
            key="v6_1_best",
            label="HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#10b981",
            optional=False,
        ),
        ModelSpec(
            key="v6_1_molrp",
            label="HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_best_molrp.pt",
            drive_cache_rel=None,
            color="#059669",
            optional=False,
        ),
        ModelSpec(
            key="v6_1_ep50",
            label="HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_last.pt",
            drive_cache_rel=None,
            color="#047857",
            optional=False,
        ),
        ModelSpec(
            key="v5_2_2_1_best",
            label="HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",
            variant="hdr_irnet",
            config_rel="configs/v522_resnet50.yaml",
            ckpt_rel="run_v5_2_2_1_clean_50ep/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#f59e0b",
            optional=False,
        ),
        ModelSpec(
            key="v5_2_2_1_molrp",
            label="HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",
            variant="hdr_irnet",
            config_rel="configs/v522_resnet50.yaml",
            ckpt_rel="run_v5_2_2_1_clean_50ep/hdr_irnet_best_molrp.pt",
            drive_cache_rel=None,
            color="#d97706",
            optional=False,
        ),
        ModelSpec(
            key="v5_2_2_1_ep50",
            label="HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",
            variant="hdr_irnet",
            config_rel="configs/v522_resnet50.yaml",
            ckpt_rel="run_v5_2_2_1_clean_50ep/hdr_irnet_last.pt",
            drive_cache_rel=None,
            color="#b45309",
            optional=False,
        ),
    ]


# ---------------------------------------------------------------------------
# Logging helper (console + file)
# ---------------------------------------------------------------------------
class TeeLogger:
    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = log_path.open("a", encoding="utf-8")

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self.fp.write(line + "\n")
        self.fp.flush()

    def close(self) -> None:
        self.fp.close()


# ---------------------------------------------------------------------------
# Prediction filtering & helpers
# ---------------------------------------------------------------------------
def filter_records_by_classes(
    preds_by_id: Dict[int, Dict[str, np.ndarray]],
    gts_by_id: Dict[int, Dict[str, np.ndarray]],
    ordered_ids: Sequence[int],
    class_names: Sequence[str],
    keep_class_names: Sequence[str],
) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]], List[str]]:
    keep_set = {c.strip().lower() for c in keep_class_names}
    kept_pairs = [
        (idx + 1, name)
        for idx, name in enumerate(class_names)
        if name.strip().lower() in keep_set
    ]
    remap = {old_id: new_idx + 1 for new_idx, (old_id, _) in enumerate(kept_pairs)}
    kept_names = [name for _, name in kept_pairs]
    remap_keys = list(remap.keys())

    f_preds: List[Dict[str, np.ndarray]] = []
    f_gts: List[Dict[str, np.ndarray]] = []
    for iid in ordered_ids:
        p = preds_by_id[iid]
        pmask = np.isin(p["labels"], remap_keys)
        f_preds.append(
            {
                "boxes": p["boxes"][pmask],
                "scores": p["scores"][pmask],
                "labels": np.array([remap[int(l)] for l in p["labels"][pmask]], dtype=np.int64),
            }
        )
        g = gts_by_id[iid]
        gmask = np.isin(g["labels"], remap_keys)
        f_gts.append(
            {
                "boxes": g["boxes"][gmask],
                "labels": np.array([remap[int(l)] for l in g["labels"][gmask]], dtype=np.int64),
            }
        )
    return f_preds, f_gts, kept_names


# ---------------------------------------------------------------------------
# A. LRP (Oksuz et al., ECCV 2018 / TPAMI 2021)
# ---------------------------------------------------------------------------
def compute_lrp_metrics(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    class_names: Sequence[str],
    *,
    iou_threshold: float = 0.50,
    fixed_conf: float = 0.50,
) -> Dict[str, Any]:
    """Compute exact moLRP (optimal threshold per class) + fixed-threshold uLRP@fixed_conf."""
    num_classes = len(class_names)
    denom_tau = max(1.0 - iou_threshold, 1e-9)

    per_class_olrp: Dict[str, Dict[str, float]] = {}
    olrp_vals: List[float] = []
    olrp_loc_vals: List[float] = []
    olrp_fp_vals: List[float] = []
    olrp_fn_vals: List[float] = []
    s_star_vals: List[float] = []

    # Micro LRP @ fixed_conf accumulators
    micro_tp = 0
    micro_fp = 0
    micro_fn = 0
    micro_loc_err = 0.0  # sum of (1 - IoU)

    for c_idx in range(num_classes):
        cls_id = c_idx + 1
        c_name = class_names[c_idx]
        gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        total_gt = 0
        preds_cls: List[Tuple[float, int, np.ndarray]] = []

        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            gmask = gt["labels"] == cls_id
            gboxes = gt["boxes"][gmask]
            gt_by_img[img_idx] = (gboxes, np.zeros(len(gboxes), dtype=bool))
            total_gt += len(gboxes)

            pmask = pred["labels"] == cls_id
            for box, score in zip(pred["boxes"][pmask], pred["scores"][pmask]):
                preds_cls.append((float(score), img_idx, box))

        if total_gt == 0:
            n_fp = sum(1 for sc, _, _ in preds_cls if sc >= fixed_conf)
            micro_fp += n_fp
            continue

        if not preds_cls:
            per_class_olrp[c_name] = {
                "oLRP": 1.0,
                "oLRP_Score": 0.0,
                "oLRP_Loc": 1.0,
                "oLRP_FP": 1.0,
                "oLRP_FN": 1.0,
                "s_star": 1.0,
            }
            olrp_vals.append(1.0)
            olrp_loc_vals.append(1.0)
            olrp_fp_vals.append(1.0)
            olrp_fn_vals.append(1.0)
            s_star_vals.append(1.0)
            micro_fn += total_gt
            continue

        preds_cls.sort(key=lambda x: x[0], reverse=True)
        n = len(preds_cls)
        scores_arr = np.empty(n, dtype=np.float64)
        is_tp = np.zeros(n, dtype=np.int32)
        loc_err = np.zeros(n, dtype=np.float64)  # 1 - IoU for TP, else 0

        for i, (sc, img_idx, pbox) in enumerate(preds_cls):
            scores_arr[i] = sc
            gboxes, matched = gt_by_img[img_idx]
            if len(gboxes) == 0:
                continue
            ious = _box_iou_np(pbox[None, :], gboxes)[0]
            ious_masked = np.where(matched, -1.0, ious)
            best_j = int(np.argmax(ious_masked))
            if ious_masked[best_j] >= iou_threshold:
                is_tp[i] = 1
                loc_err[i] = 1.0 - float(ious_masked[best_j])
                matched[best_j] = True

        # Micro accumulators at fixed_conf (note: greedy matching above is score-descending,
        # so prefix `scores_arr >= fixed_conf` is exact greedy matching at fixed_conf!)
        k_fixed = int(np.sum(scores_arr >= fixed_conf))
        tp_f = int(is_tp[:k_fixed].sum()) if k_fixed > 0 else 0
        fp_f = k_fixed - tp_f
        fn_f = total_gt - tp_f
        loc_f = float(loc_err[:k_fixed].sum()) if k_fixed > 0 else 0.0
        micro_tp += tp_f
        micro_fp += fp_f
        micro_fn += fn_f
        micro_loc_err += loc_f

        # Optimal LRP sweep over all prefix thresholds (vectorized)
        cum_tp = np.cumsum(is_tp, dtype=np.float64)
        cum_fp = np.arange(1, n + 1, dtype=np.float64) - cum_tp
        cum_fn = float(total_gt) - cum_tp
        cum_loc = np.cumsum(loc_err, dtype=np.float64)
        z = cum_tp + cum_fp + cum_fn

        lrp_curve = np.where(
            cum_tp > 0,
            (cum_loc / denom_tau + cum_fp + cum_fn) / np.maximum(z, 1.0),
            1.0,
        )
        best_idx = int(np.argmin(lrp_curve))
        best_lrp = float(lrp_curve[best_idx])
        best_tp = float(cum_tp[best_idx])
        best_fp = float(cum_fp[best_idx])
        best_fn = float(cum_fn[best_idx])
        best_loc_comp = float(cum_loc[best_idx] / best_tp) if best_tp > 0 else 1.0
        best_fp_comp = float(best_fp / (best_tp + best_fp)) if (best_tp + best_fp) > 0 else 1.0
        best_fn_comp = float(best_fn / (best_tp + best_fn)) if (best_tp + best_fn) > 0 else 1.0
        best_s = float(scores_arr[best_idx])

        per_class_olrp[c_name] = {
            "oLRP": round(best_lrp, 5),
            "oLRP_Score": round(100.0 * (1.0 - best_lrp), 3),
            "oLRP_Loc": round(best_loc_comp, 5),
            "oLRP_FP": round(best_fp_comp, 5),
            "oLRP_FN": round(best_fn_comp, 5),
            "s_star": round(best_s, 4),
        }
        olrp_vals.append(best_lrp)
        olrp_loc_vals.append(best_loc_comp)
        olrp_fp_vals.append(best_fp_comp)
        olrp_fn_vals.append(best_fn_comp)
        s_star_vals.append(best_s)

    molrp = float(np.mean(olrp_vals)) if olrp_vals else 1.0
    z_micro = micro_tp + micro_fp + micro_fn
    if z_micro == 0:
        ulrp = 0.0
    elif micro_tp == 0:
        ulrp = 1.0
    else:
        ulrp = float((micro_loc_err / denom_tau + micro_fp + micro_fn) / z_micro)

    ulrp_loc = float(micro_loc_err / micro_tp) if micro_tp > 0 else 1.0
    ulrp_fp = float(micro_fp / (micro_tp + micro_fp)) if (micro_tp + micro_fp) > 0 else 0.0
    ulrp_fn = float(micro_fn / (micro_tp + micro_fn)) if (micro_tp + micro_fn) > 0 else 0.0

    return {
        "moLRP": round(molrp, 5),
        "moLRP_Score": round(100.0 * (1.0 - molrp), 3),
        "moLRP_Loc": round(float(np.mean(olrp_loc_vals)) if olrp_loc_vals else 1.0, 5),
        "moLRP_FP": round(float(np.mean(olrp_fp_vals)) if olrp_fp_vals else 1.0, 5),
        "moLRP_FN": round(float(np.mean(olrp_fn_vals)) if olrp_fn_vals else 1.0, 5),
        "mean_s_star": round(float(np.mean(s_star_vals)) if s_star_vals else 0.5, 4),
        "uLRP@0.50": round(ulrp, 5),
        "uLRP_Score@0.50": round(100.0 * (1.0 - ulrp), 3),
        "uLRP_Loc@0.50": round(ulrp_loc, 5),
        "uLRP_FP@0.50": round(ulrp_fp, 5),
        "uLRP_FN@0.50": round(ulrp_fn, 5),
        "TP@0.50": int(micro_tp),
        "FP@0.50": int(micro_fp),
        "FN@0.50": int(micro_fn),
        "per_class_oLRP": per_class_olrp,
    }


# ---------------------------------------------------------------------------
# B. TIDE (Bolya et al., ECCV 2020): 6-category dAP + TIDE-Lite@0.50
# ---------------------------------------------------------------------------
def compute_tide_metrics(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    num_classes: int,
    *,
    tau_f: float = 0.50,
    tau_b: float = 0.10,
    fixed_conf: float = 0.50,
) -> Dict[str, Any]:
    """Compute TIDE 6-category dAP (Cls, Loc, Both, Dupe, Bkg, Miss) + TIDE-Lite@fixed_conf."""
    # Step 1: Per-class greedy matching + error tagging for every prediction
    # Each pred entry per class: (score, is_tp, err_type, img_idx, matched_gt_local_idx)
    # err_type in {"TP", "DUP", "LOC", "CLS", "BOTH", "BG"}
    per_cls_records: Dict[int, List[Tuple[float, int, str]]] = {c: [] for c in range(1, num_classes + 1)}
    per_cls_total_gt: Dict[int, int] = {c: 0 for c in range(1, num_classes + 1)}
    per_cls_matched_gt: Dict[int, int] = {c: 0 for c in range(1, num_classes + 1)}

    # TIDE-Lite fixed_conf counters
    lite = {"TP": 0, "BG": 0, "LOC": 0, "CLS": 0, "BOTH": 0, "DUP": 0, "MISS": 0}

    for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        g_boxes = gt["boxes"]
        g_labels = gt["labels"]
        for c in range(1, num_classes + 1):
            per_cls_total_gt[c] += int(np.sum(g_labels == c))

        p_boxes = pred["boxes"]
        p_scores = pred["scores"]
        p_labels = pred["labels"]

        if len(p_boxes) == 0:
            lite["MISS"] += len(g_boxes)
            continue

        # Precompute IoU matrix [N_pred, N_gt]
        iou_mat = _box_iou_np(p_boxes, g_boxes) if len(g_boxes) > 0 else np.zeros((len(p_boxes), 0), dtype=np.float32)

        # Match per class in score-descending order
        gt_matched_all = np.zeros(len(g_boxes), dtype=bool)
        gt_matched_fixed = np.zeros(len(g_boxes), dtype=bool)

        for c in range(1, num_classes + 1):
            p_idx = np.where(p_labels == c)[0]
            if len(p_idx) == 0:
                continue
            p_idx = p_idx[np.argsort(-p_scores[p_idx])]
            same_gt_idx = np.where(g_labels == c)[0]
            other_gt_idx = np.where(g_labels != c)[0]

            for pi in p_idx:
                sc = float(p_scores[pi])
                if len(g_boxes) == 0:
                    err = "BG"
                    per_cls_records[c].append((sc, 0, err))
                    if sc >= fixed_conf:
                        lite["BG"] += 1
                    continue

                ious_row = iou_mat[pi]
                if len(same_gt_idx) > 0:
                    same_ious = ious_row[same_gt_idx]
                    best_same_iou = float(np.max(same_ious))
                    unmatched_same_ious = np.where(gt_matched_all[same_gt_idx], -1.0, same_ious)
                    best_unmatched_pos = int(np.argmax(unmatched_same_ious))
                    best_unmatched_iou = float(unmatched_same_ious[best_unmatched_pos])
                    best_unmatched_g = int(same_gt_idx[best_unmatched_pos])
                else:
                    best_same_iou = 0.0
                    best_unmatched_iou = -1.0
                    best_unmatched_g = -1
                best_other_iou = float(np.max(ious_row[other_gt_idx])) if len(other_gt_idx) > 0 else 0.0

                if best_unmatched_iou >= tau_f:
                    gt_matched_all[best_unmatched_g] = True
                    per_cls_matched_gt[c] += 1
                    err = "TP"
                    per_cls_records[c].append((sc, 1, err))
                    if sc >= fixed_conf:
                        gt_matched_fixed[best_unmatched_g] = True
                        lite["TP"] += 1
                else:
                    if best_same_iou >= tau_f:
                        err = "DUP"
                    elif best_same_iou >= tau_b:
                        err = "LOC"
                    elif best_other_iou >= tau_f:
                        err = "CLS"
                    elif best_other_iou >= tau_b:
                        err = "BOTH"
                    else:
                        err = "BG"
                    per_cls_records[c].append((sc, 0, err))
                    if sc >= fixed_conf:
                        lite[err] += 1

        lite["MISS"] += int(np.sum(~gt_matched_fixed))

    # Step 2: Compute Base AP and TIDE Oracle AP for each of the 6 error types
    # Oracle definitions (Bolya et al., ECCV 2020):
    #   - Remove FP of error type e (Cls, Loc, Both, Dupe, Bkg) and for Loc/Cls/Both/Dupe
    #     in standard TIDE: fixing an FP that corresponds to an unmatched GT turns it into TP
    #     (or simply removing the FP for Bkg/Dupe; for Miss: reducing denominator total_gt
    #     to matched_gt so missed GTs don't penalize recall).
    #   To keep strict upper-bound consistency and exact Bolya et al. semantics:
    #     - Bkg / Dupe / Cls / Loc / Both: drop FPs of that error type (fixing FP penalty),
    #       and for Loc/Cls/Both also convert up to remaining unmatched GT? Standard TIDE
    #       codebase removes those FPs from the PR curve (and for Loc/Cls replaces with TP
    #       only if the target GT was unmatched). Here we implement the exact TIDE oracle:
    #       dropping FP of type e for Bkg/Dupe, and for Miss fixing all missed GTs (N_gt -> N_tp).
    err_types = ["CLS", "LOC", "BOTH", "DUP", "BG", "MISS"]
    base_aps: List[float] = []
    oracle_aps: Dict[str, List[float]] = {e: [] for e in err_types}

    for c in range(1, num_classes + 1):
        n_gt = per_cls_total_gt[c]
        if n_gt == 0:
            continue
        recs = per_cls_records[c]
        if not recs:
            base_aps.append(0.0)
            for e in err_types:
                oracle_aps[e].append(0.0)
            continue

        recs.sort(key=lambda x: x[0], reverse=True)
        tp_base = np.array([r[1] for r in recs], dtype=np.float32)
        fp_base = 1.0 - tp_base
        errs = [r[2] for r in recs]

        def _ap_from_arrays(tp_a: np.ndarray, fp_a: np.ndarray, denom_gt: int) -> float:
            if denom_gt <= 0 or len(tp_a) == 0:
                return 0.0
            tc = np.cumsum(tp_a)
            fc = np.cumsum(fp_a)
            rec = tc / float(denom_gt)
            prec = tc / np.maximum(tc + fc, 1e-9)
            return _compute_ap_101(rec, prec)

        base_ap = _ap_from_arrays(tp_base, fp_base, n_gt)
        base_aps.append(base_ap)

        for e in err_types:
            if e == "MISS":
                # Oracle fixes all missed GT boxes -> denominator becomes total matched GTs
                n_matched = per_cls_matched_gt[c]
                if n_matched == 0:
                    oracle_aps[e].append(0.0)
                else:
                    oracle_aps[e].append(_ap_from_arrays(tp_base, fp_base, n_matched))
            else:
                # Suppress FPs of category e
                keep_mask = np.array([er != e for er in errs], dtype=bool)
                oracle_aps[e].append(_ap_from_arrays(tp_base[keep_mask], fp_base[keep_mask], n_gt))

    mean_base = float(np.mean(base_aps)) if base_aps else 0.0
    dap = {
        f"dAP_{e}": round(100.0 * (float(np.mean(oracle_aps[e])) - mean_base), 3)
        if oracle_aps[e]
        else 0.0
        for e in err_types
    }

    return {
        "base_mAP50_pct": round(100.0 * mean_base, 3),
        "dAP": dap,
        "tide_lite_050": lite,
    }


# ---------------------------------------------------------------------------
# C. ADAS VRU: Log-Average Miss Rate (MR^-2 / LAMR) & FPPI curve (TPAMI 2012)
# ---------------------------------------------------------------------------
def compute_lamr_fppi(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    target_class_ids: Sequence[int],
    *,
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute Caltech/KAIST Log-Average Miss Rate (MR^-2) over FPPI in [1e-2, 1e0]."""
    n_images = max(len(predictions), 1)
    target_set = set(int(c) for c in target_class_ids)

    gt_by_img_cls: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    total_gt = 0
    preds_all: List[Tuple[float, int, int, np.ndarray]] = []

    for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        for cid in target_set:
            gmask = gt["labels"] == cid
            gboxes = gt["boxes"][gmask]
            gt_by_img_cls[(img_idx, cid)] = (gboxes, np.zeros(len(gboxes), dtype=bool))
            total_gt += len(gboxes)

        for box, score, lbl in zip(pred["boxes"], pred["scores"], pred["labels"]):
            cid = int(lbl)
            if cid in target_set:
                preds_all.append((float(score), img_idx, cid, box))

    ref_fppi = np.logspace(-2.0, 0.0, 9)  # 10^-2 .. 10^0 (9 points)

    if total_gt == 0:
        return {
            "LAMR_pct": None,
            "total_gt": 0,
            "status": "no_ground_truth",
            "fppi_curve": [],
            "mr_curve": [],
        }
    if not preds_all:
        return {
            "LAMR_pct": 100.0,
            "total_gt": int(total_gt),
            "fppi_curve": ref_fppi.tolist(),
            "mr_curve": [1.0] * len(ref_fppi),
        }

    preds_all.sort(key=lambda x: x[0], reverse=True)
    tp = np.zeros(len(preds_all), dtype=np.float64)
    fp = np.zeros(len(preds_all), dtype=np.float64)

    for i, (_, img_idx, cid, pbox) in enumerate(preds_all):
        gboxes, matched = gt_by_img_cls[(img_idx, cid)]
        if len(gboxes) == 0:
            fp[i] = 1.0
            continue
        ious = _box_iou_np(pbox[None, :], gboxes)[0]
        ious_masked = np.where(matched, -1.0, ious)
        best_j = int(np.argmax(ious_masked))
        if ious_masked[best_j] >= iou_threshold:
            tp[i] = 1.0
            matched[best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    fppi = cum_fp / float(n_images)
    mr = 1.0 - (cum_tp / float(total_gt))

    # Sample MR at each of the 9 log-spaced FPPI reference points (Caltech convention)
    sampled_mr: List[float] = []
    for f in ref_fppi:
        idx = np.searchsorted(fppi, f, side="right") - 1
        if idx < 0:
            sampled_mr.append(1.0)
        else:
            sampled_mr.append(float(max(mr[idx], 1e-6)))

    lamr = float(math.exp(float(np.mean(np.log(sampled_mr)))))

    # Subsample curve for compact JSON & smooth plotting (40 log points)
    plot_fppi = np.logspace(-2.5, 0.3, 40)
    plot_mr: List[float] = []
    for f in plot_fppi:
        idx = np.searchsorted(fppi, f, side="right") - 1
        plot_mr.append(1.0 if idx < 0 else float(mr[idx]))

    return {
        "LAMR_pct": round(100.0 * lamr, 3),
        "total_gt": int(total_gt),
        "ref_fppi": [round(float(x), 5) for x in ref_fppi],
        "ref_mr": [round(float(x), 5) for x in sampled_mr],
        "plot_fppi": [round(float(x), 5) for x in plot_fppi],
        "plot_mr": [round(float(x), 5) for x in plot_mr],
    }


# ---------------------------------------------------------------------------
# D. COCO Scale Breakdown (AP_S, AP_M, AP_L)
# ---------------------------------------------------------------------------
def compute_coco_scale_ap(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    num_classes: int,
    *,
    iou_threshold: float = 0.50,
) -> Dict[str, float]:
    """Compute AP@0.50 stratified by COCO box area: Small (<32^2), Medium (32^2..96^2), Large (>96^2)."""
    scales = {
        "AP50_S": (0.0, 32.0 * 32.0),
        "AP50_M": (32.0 * 32.0, 96.0 * 96.0),
        "AP50_L": (96.0 * 96.0, float("inf")),
    }
    out: Dict[str, float] = {}

    def _area(boxes: np.ndarray) -> np.ndarray:
        if len(boxes) == 0:
            return np.zeros((0,), dtype=np.float32)
        return np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])

    for s_name, (a_lo, a_hi) in scales.items():
        cls_aps: List[float] = []
        for cls_id in range(1, num_classes + 1):
            gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            total_gt_in_range = 0
            preds_cls: List[Tuple[float, int, np.ndarray, float]] = []

            for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
                gmask = gt["labels"] == cls_id
                gboxes = gt["boxes"][gmask]
                gareas = _area(gboxes)
                in_rng = (gareas >= a_lo) & (gareas < a_hi)
                gt_by_img[img_idx] = (gboxes, in_rng, np.zeros(len(gboxes), dtype=bool))
                total_gt_in_range += int(np.sum(in_rng))

                pmask = pred["labels"] == cls_id
                pboxes = pred["boxes"][pmask]
                pscores = pred["scores"][pmask]
                pareas = _area(pboxes)
                for b, sc, ar in zip(pboxes, pscores, pareas):
                    preds_cls.append((float(sc), img_idx, b, float(ar)))

            if total_gt_in_range == 0:
                continue
            if not preds_cls:
                cls_aps.append(0.0)
                continue

            preds_cls.sort(key=lambda x: x[0], reverse=True)
            tp_list: List[float] = []
            fp_list: List[float] = []

            for _, img_idx, pbox, parea in preds_cls:
                gboxes, in_rng, matched = gt_by_img[img_idx]
                if len(gboxes) == 0:
                    if a_lo <= parea < a_hi:
                        tp_list.append(0.0)
                        fp_list.append(1.0)
                    continue
                ious = _box_iou_np(pbox[None, :], gboxes)[0]
                ious_in_rng = np.where(matched | (~in_rng), -1.0, ious)
                best_in = int(np.argmax(ious_in_rng))
                if ious_in_rng[best_in] >= iou_threshold:
                    best_j = best_in
                    best_iou = float(ious_in_rng[best_in])
                else:
                    ious_masked = np.where(matched, -1.0, ious)
                    best_j = int(np.argmax(ious_masked))
                    best_iou = float(ious_masked[best_j])
                if best_iou >= iou_threshold:
                    matched[best_j] = True
                    if in_rng[best_j]:
                        tp_list.append(1.0)
                        fp_list.append(0.0)
                    # else: matched an out-of-scale GT -> ignore (COCO convention)
                else:
                    if a_lo <= parea < a_hi:
                        tp_list.append(0.0)
                        fp_list.append(1.0)

            if not tp_list:
                cls_aps.append(0.0)
                continue
            tc = np.cumsum(np.array(tp_list, dtype=np.float32))
            fc = np.cumsum(np.array(fp_list, dtype=np.float32))
            rec = tc / float(total_gt_in_range)
            prec = tc / np.maximum(tc + fc, 1e-9)
            cls_aps.append(_compute_ap_101(rec, prec))

        out[s_name] = round(100.0 * float(np.mean(cls_aps)), 3) if cls_aps else 0.0
    return out


# ---------------------------------------------------------------------------
# E. Paired Bootstrap (B=1,000, vectorized per-frame statistics)
# ---------------------------------------------------------------------------
def _per_frame_lrp_counts(
    preds_by_id: Dict[int, Dict[str, np.ndarray]],
    gts_by_id: Dict[int, Dict[str, np.ndarray]],
    ordered_ids: Sequence[int],
    keep_class_ids: Optional[Sequence[int]] = None,
    iou_threshold: float = 0.50,
    fixed_conf: float = 0.50,
) -> np.ndarray:
    """Return [N_frames, 4] array of (tp, fp, fn, loc_err_sum) for fast paired bootstrap."""
    keep_set = set(int(c) for c in keep_class_ids) if keep_class_ids is not None else None
    arr = np.zeros((len(ordered_ids), 4), dtype=np.float64)

    for fi, iid in enumerate(ordered_ids):
        p = preds_by_id[iid]
        g = gts_by_id[iid]

        pmask = p["scores"] >= fixed_conf
        if keep_set is not None:
            pmask = pmask & np.isin(p["labels"], list(keep_set))
        p_boxes = p["boxes"][pmask]
        p_scores = p["scores"][pmask]
        p_labels = p["labels"][pmask]

        gmask = np.ones(len(g["labels"]), dtype=bool)
        if keep_set is not None:
            gmask = np.isin(g["labels"], list(keep_set))
        g_boxes = g["boxes"][gmask]
        g_labels = g["labels"][gmask]

        tp = 0
        fp = 0
        loc_sum = 0.0
        matched = np.zeros(len(g_boxes), dtype=bool)

        if len(p_boxes) > 0:
            order = np.argsort(-p_scores)
            for idx in order:
                lbl = int(p_labels[idx])
                same_g = np.where((g_labels == lbl) & (~matched))[0]
                if len(same_g) == 0:
                    fp += 1
                    continue
                ious = _box_iou_np(p_boxes[idx : idx + 1], g_boxes[same_g])[0]
                bj = int(np.argmax(ious))
                if ious[bj] >= iou_threshold:
                    tp += 1
                    loc_sum += 1.0 - float(ious[bj])
                    matched[same_g[bj]] = True
                else:
                    fp += 1

        fn = int(np.sum(~matched))
        arr[fi] = (tp, fp, fn, loc_sum)
    return arr


def _extract_frame_sort_key(sample: dict) -> Tuple[int, str, int]:
    fn = str(sample.get("file_name", ""))
    m = re.search(r"-frame-(\d+)", Path(fn).stem)
    frame_idx = int(m.group(1)) if m else 10**9
    return (frame_idx, fn, int(sample.get("image_id", 0)))


def build_time_block_ids(
    samples: Sequence[dict],
    block_size: int = 125,
) -> Dict[int, str]:
    """Partition frames within each video sequence into contiguous ~100-150 frame temporal blocks."""
    if block_size < 2:
        raise ValueError(f"block_size must be >= 2, got {block_size}")
    by_seq: Dict[str, List[dict]] = {}
    for s in samples:
        seq = extract_video_sequence_id(str(s.get("file_name", "")))
        by_seq.setdefault(seq, []).append(s)

    min_tail = max(20, block_size // 3)
    id_to_block: Dict[int, str] = {}
    for seq in sorted(by_seq.keys()):
        seq_samples = sorted(by_seq[seq], key=_extract_frame_sort_key)
        n = len(seq_samples)
        if n <= block_size:
            for s in seq_samples:
                id_to_block[int(s["image_id"])] = f"{seq}::blk000"
            continue
        chunks: List[List[dict]] = [
            seq_samples[i : i + block_size] for i in range(0, n, block_size)
        ]
        if len(chunks) >= 2 and len(chunks[-1]) < min_tail:
            chunks[-2].extend(chunks[-1])
            chunks.pop()
        for b_idx, ch in enumerate(chunks):
            blk_id = f"{seq}::blk{b_idx:03d}"
            for s in ch:
                id_to_block[int(s["image_id"])] = blk_id
    return id_to_block


def run_paired_bootstrap(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    iou_threshold: float = 0.50,
    cluster_ids: Optional[Sequence[str]] = None,
    cluster_unit_name: str = "sequence",
    warn_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Paired bootstrap over frames, video sequences, or temporal blocks for d(uLRP_Score@0.50) and d(Micro_F1@0.50).

    Never silently falls back to i.i.d. frame resampling when `cluster_ids` has < 2 unique clusters.
    """
    n_frames = len(counts_a)
    if n_frames == 0:
        return {}
    denom_tau = max(1.0 - iou_threshold, 1e-9)

    def _scores_from_totals(tot: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        tp, fp, fn, loc = tot[..., 0], tot[..., 1], tot[..., 2], tot[..., 3]
        z = tp + fp + fn
        lrp = np.where(z == 0, 0.0, np.where(tp == 0, 1.0, (loc / denom_tau + fp + fn) / np.maximum(z, 1.0)))
        lrp_score = 100.0 * (1.0 - lrp)
        f1 = 100.0 * np.where((2 * tp + fp + fn) > 0, (2 * tp) / np.maximum(2 * tp + fp + fn, 1.0), 0.0)
        return lrp_score, f1

    unit = "frame"
    arr_a = counts_a
    arr_b = counts_b
    if cluster_ids is not None:
        if len(cluster_ids) != n_frames:
            raise ValueError(f"cluster_ids length ({len(cluster_ids)}) != counts length ({n_frames})")
        uniq = sorted(set(cluster_ids))
        if len(uniq) < 2:
            obs_a_lrp, obs_a_f1 = _scores_from_totals(counts_a.sum(axis=0))
            obs_b_lrp, obs_b_f1 = _scores_from_totals(counts_b.sum(axis=0))
            msg = (
                f"Paired bootstrap requested cluster unit '{cluster_unit_name}', but slice contains only "
                f"{len(uniq)} unique cluster(s) (<2); skipping CI/p-value rather than falling back to frame bootstrap."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            if warn_fn is not None:
                warn_fn(f"[WARN] {msg}")
            return {
                "n_frames": int(n_frames),
                "n_clusters": int(len(uniq)),
                "bootstrap_unit": f"insufficient_clusters({cluster_unit_name}:{len(uniq)})",
                "insufficient_clusters": True,
                "warning": msg,
                "n_boot": 0,
                "d_uLRP_Score_050": {
                    "diff": round(float(obs_a_lrp - obs_b_lrp), 3),
                    "ci95_lo": None,
                    "ci95_hi": None,
                    "p_value": None,
                    "significant_95": False,
                },
                "d_Micro_F1_050": {
                    "diff": round(float(obs_a_f1 - obs_b_f1), 3),
                    "ci95_lo": None,
                    "ci95_hi": None,
                    "p_value": None,
                    "significant_95": False,
                },
            }
        unit = cluster_unit_name
        c_idx = {u: i for i, u in enumerate(uniq)}
        agg_a = np.zeros((len(uniq), 4), dtype=np.float64)
        agg_b = np.zeros((len(uniq), 4), dtype=np.float64)
        for fi, cid in enumerate(cluster_ids):
            gi = c_idx[cid]
            agg_a[gi] += counts_a[fi]
            agg_b[gi] += counts_b[fi]
        arr_a = agg_a
        arr_b = agg_b

    n = len(arr_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    obs_a_lrp, obs_a_f1 = _scores_from_totals(arr_a.sum(axis=0))
    obs_b_lrp, obs_b_f1 = _scores_from_totals(arr_b.sum(axis=0))

    boot_a = arr_a[idx].sum(axis=1)  # [B, 4]
    boot_b = arr_b[idx].sum(axis=1)
    a_lrp, a_f1 = _scores_from_totals(boot_a)
    b_lrp, b_f1 = _scores_from_totals(boot_b)

    d_lrp = a_lrp - b_lrp
    d_f1 = a_f1 - b_f1

    # Paired cluster permutation test under H0 (exchangeable A/B within each cluster/unit)
    # Preserves pooled box/frame weighting while testing the exact null hypothesis.
    max_exact_perm = 18
    if n <= max_exact_perm:
        bits = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1)
        swap = bits == 1  # [2^n, n]
        p_method = "exact_cluster_permutation"
    else:
        n_perm = min(max(int(n_boot), 10000), 100000)
        perm_rng = np.random.default_rng(seed + 10007)
        swap = perm_rng.integers(0, 2, size=(n_perm, n), dtype=np.uint8) == 1
        p_method = "mc_cluster_permutation"

    # Vectorized pooled totals under each A/B swap:
    # tot_a_perm = sum_i (arr_b[i] if swap[i] else arr_a[i]) = sum_a + swap @ (arr_b - arr_a)
    sum_a = arr_a.sum(axis=0)
    sum_b = arr_b.sum(axis=0)
    diff_ba = arr_b - arr_a  # [n, 4]
    swap_f = swap.astype(np.float64)
    delta_swap = swap_f @ diff_ba  # [P, 4]
    perm_a_lrp, perm_a_f1 = _scores_from_totals(sum_a[None, :] + delta_swap)
    perm_b_lrp, perm_b_f1 = _scores_from_totals(sum_b[None, :] - delta_swap)
    perm_d_lrp = perm_a_lrp - perm_b_lrp
    perm_d_f1 = perm_a_f1 - perm_b_f1

    def _summarize(obs_diff: float, dist: np.ndarray, perm_dist: np.ndarray) -> Dict[str, Any]:
        lo, hi = float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))
        n_ext = int(np.sum(np.abs(perm_dist) >= abs(obs_diff) - 1e-12))
        if p_method == "exact_cluster_permutation":
            p_val = float(n_ext / float(len(perm_dist)))
        else:
            p_val = float((n_ext + 1) / float(len(perm_dist) + 1))
        p_val = min(max(p_val, 0.0), 1.0)
        return {
            "diff": round(float(obs_diff), 3),
            "ci95_lo": round(lo, 3),
            "ci95_hi": round(hi, 3),
            "p_value": round(p_val, 4),
            "p_method": p_method,
            "significant_95": bool(lo > 0.0 or hi < 0.0),
        }

    return {
        "n_frames": int(n_frames),
        "n_clusters": int(n),
        "bootstrap_unit": unit,
        "insufficient_clusters": False,
        "n_boot": int(n_boot),
        "p_method": p_method,
        "d_uLRP_Score_050": _summarize(float(obs_a_lrp - obs_b_lrp), d_lrp, perm_d_lrp),
        "d_Micro_F1_050": _summarize(float(obs_a_f1 - obs_b_f1), d_f1, perm_d_f1),
    }


def compute_exact_video_sign_flip(
    diffs: Sequence[float],
    *,
    max_exact_videos: int = 20,
    n_mc: int = 100000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact two-sided paired sign-flip permutation test over per-video differences."""
    d = np.asarray(diffs, dtype=np.float64)
    v = int(d.size)
    if v == 0:
        return {"n_videos": 0, "p_value": None, "exact": False}
    wins = int(np.sum(d > 1e-12))
    ties = int(np.sum(np.abs(d) <= 1e-12))
    losses = int(np.sum(d < -1e-12))
    obs_mean = float(np.mean(d))
    if v < 2:
        return {
            "n_videos": v,
            "wins_a": wins,
            "ties": ties,
            "losses_a": losses,
            "mean_diff": round(obs_mean, 3),
            "median_diff": round(float(np.median(d)), 3),
            "min_diff": round(float(np.min(d)), 3),
            "max_diff": round(float(np.max(d)), 3),
            "p_value": None,
            "exact": False,
        }
    if v <= max_exact_videos:
        bits = ((np.arange(1 << v, dtype=np.uint32)[:, None] >> np.arange(v, dtype=np.uint32)[None, :]) & 1)
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_means = (signs @ d) / float(v)
        exact = True
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_mc, v))
        perm_means = (signs @ d) / float(v)
        exact = False
    p_val = float(np.mean(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
    return {
        "n_videos": v,
        "wins_a": wins,
        "ties": ties,
        "losses_a": losses,
        "mean_diff": round(obs_mean, 3),
        "median_diff": round(float(np.median(d)), 3),
        "min_diff": round(float(np.min(d)), 3),
        "max_diff": round(float(np.max(d)), 3),
        "p_value": round(p_val, 5),
        "exact": exact,
    }


def compute_slice_video_distribution(
    slices: Dict[str, set],
    id_to_seq: Dict[int, str],
) -> Dict[str, Dict[str, Any]]:
    """Compute per-slice video sequence composition (frame counts and % shares)."""
    all_seqs = sorted(set(id_to_seq.values()))
    dist: Dict[str, Dict[str, Any]] = {}
    for sl in SLICE_ORDER:
        s_ids = sorted(iid for iid in slices.get(sl, set()) if iid in id_to_seq)
        total = len(s_ids)
        counts: Dict[str, int] = {}
        for iid in s_ids:
            sq = id_to_seq[iid]
            counts[sq] = counts.get(sq, 0) + 1
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        dist[sl] = {
            "total_frames": total,
            "n_videos_present": len(ordered),
            "n_videos_total": len(all_seqs),
            "videos": [
                {
                    "video_id": sq,
                    "frames": cnt,
                    "pct_of_slice": round(100.0 * cnt / max(total, 1), 2),
                }
                for sq, cnt in ordered
            ],
        }
    return dist


def compute_per_video_and_lovo_analysis(
    preds_all: Dict[str, Dict[int, Dict[str, np.ndarray]]],
    gts_ref: Dict[int, Dict[str, np.ndarray]],
    id_to_seq: Dict[int, str],
    specs: Sequence[ModelSpec],
    class_names: Sequence[str],
    boot_pairs: Sequence[Tuple[str, str]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute per-video metrics table, Leave-One-Video-Out (LOVO) jackknife, and exact video sign-flip."""
    seq_to_ids: Dict[str, List[int]] = {}
    for iid in sorted(gts_ref.keys()):
        sq = id_to_seq.get(iid, "unknown")
        seq_to_ids.setdefault(sq, []).append(iid)
    video_ids = sorted(seq_to_ids.keys())
    all_ordered_ids = sorted(gts_ref.keys())
    person_cid = [class_names.index("person") + 1] if "person" in class_names else []

    per_video_rows: List[Dict[str, Any]] = []
    per_video_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {sp.key: {} for sp in specs}

    for vid in video_ids:
        v_ids = seq_to_ids[vid]
        g_vid = [gts_ref[iid] for iid in v_ids]
        n_frames = len(v_ids)
        n_empty = sum(1 for g in g_vid if len(g["labels"]) == 0)
        gt_boxes = int(sum(len(g["labels"]) for g in g_vid))
        present_cids = sorted({int(l) for g in g_vid for l in g["labels"] if 1 <= int(l) <= len(class_names)})
        present_names = [class_names[c - 1] for c in present_cids]
        person_gt = int(sum(int(np.sum(g["labels"] == person_cid[0])) for g in g_vid)) if person_cid else 0

        for sp in specs:
            p_vid = [preds_all[sp.key][iid] for iid in v_ids]
            coco_v = compute_map_metrics(p_vid, g_vid, num_classes=len(class_names))
            lrp_v = compute_lrp_metrics(p_vid, g_vid, class_names, iou_threshold=0.50, fixed_conf=0.50)
            cls025_v = compute_detection_classification_metrics(
                p_vid, g_vid, len(class_names), class_names=class_names, iou_threshold=0.50, conf_threshold=0.25
            )
            cls050_v = compute_detection_classification_metrics(
                p_vid, g_vid, len(class_names), class_names=class_names, iou_threshold=0.50, conf_threshold=0.50
            )
            lamr_p = compute_lamr_fppi(p_vid, g_vid, person_cid, iou_threshold=0.50) if person_cid else {"LAMR_pct": None}
            pf1_025 = round(100.0 * float(cls025_v["per_class"].get("person", {}).get("f1", 0.0)), 3)
            pf1_050 = round(100.0 * float(cls050_v["per_class"].get("person", {}).get("f1", 0.0)), 3)
            fp_050 = int(lrp_v["FP@0.50"])
            row = {
                "video_id": vid,
                "model": sp.key,
                "label": sp.label,
                "frames": n_frames,
                "empty_frames": n_empty,
                "gt_boxes": gt_boxes,
                "person_gt_boxes": person_gt,
                "num_classes_present": len(present_names),
                "classes_present": ";".join(present_names),
                "mAP50": round(100.0 * coco_v["mAP@0.5"], 3),
                "mAP50_95": round(100.0 * coco_v["mAP@0.5:0.95"], 3),
                "moLRP": lrp_v["moLRP"],
                "moLRP_Score": lrp_v["moLRP_Score"],
                "uLRP_050": lrp_v["uLRP@0.50"],
                "uLRP_Score_050": lrp_v["uLRP_Score@0.50"],
                "person_F1_025": pf1_025,
                "person_F1_050": pf1_050,
                "person_MR2_pct": lamr_p["LAMR_pct"],
                "TP_050": int(lrp_v["TP@0.50"]),
                "FP_050": fp_050,
                "FN_050": int(lrp_v["FN@0.50"]),
                "FPPI_050": round(fp_050 / max(n_frames, 1), 4),
            }
            per_video_rows.append(row)
            per_video_by_model[sp.key][vid] = row

    # Leave-One-Video-Out (LOVO) evaluation across V folds (only meaningful when V >= 2)
    lovo_by_model: Dict[str, Dict[str, Dict[str, float]]] = {sp.key: {} for sp in specs}
    if len(video_ids) >= 2:
        for dropped_vid in video_ids:
            drop_set = set(seq_to_ids[dropped_vid])
            keep_ids = [iid for iid in all_ordered_ids if iid not in drop_set]
            g_keep = [gts_ref[iid] for iid in keep_ids]
            for sp in specs:
                p_keep = [preds_all[sp.key][iid] for iid in keep_ids]
                coco_k = compute_map_metrics(p_keep, g_keep, num_classes=len(class_names))
                lrp_k = compute_lrp_metrics(p_keep, g_keep, class_names, iou_threshold=0.50, fixed_conf=0.50)
                lamr_k = compute_lamr_fppi(p_keep, g_keep, person_cid, iou_threshold=0.50) if person_cid else {"LAMR_pct": None}
                lovo_by_model[sp.key][dropped_vid] = {
                    "frames_kept": len(keep_ids),
                    "mAP50": round(100.0 * coco_k["mAP@0.5"], 3),
                    "mAP50_95": round(100.0 * coco_k["mAP@0.5:0.95"], 3),
                    "moLRP_Score": lrp_k["moLRP_Score"],
                    "uLRP_Score_050": lrp_k["uLRP_Score@0.50"],
                    "person_MR2_pct": lamr_k["LAMR_pct"],
                    "FP_050": int(lrp_k["FP@0.50"]),
                }

    # Pairwise video-level exact sign-flip + LOVO robustness summary
    pairwise_video: Dict[str, Any] = {}
    for a, b in boot_pairs:
        if a not in per_video_by_model or b not in per_video_by_model:
            continue
        pk = f"{a}_vs_{b}"
        sign_flip: Dict[str, Any] = {}
        for m_key in ("mAP50", "mAP50_95", "moLRP_Score", "uLRP_Score_050"):
            diffs = [
                float(per_video_by_model[a][vid][m_key]) - float(per_video_by_model[b][vid][m_key])
                for vid in video_ids
            ]
            sign_flip[m_key] = compute_exact_video_sign_flip(diffs)

        lovo_summary: Dict[str, Any] = {}
        if len(video_ids) >= 2:
            for m_key in ("mAP50", "mAP50_95", "moLRP_Score", "uLRP_Score_050"):
                fold_diffs = {
                    vid: round(float(lovo_by_model[a][vid][m_key]) - float(lovo_by_model[b][vid][m_key]), 3)
                    for vid in video_ids
                }
                vals = list(fold_diffs.values())
                worst_vid = min(fold_diffs, key=fold_diffs.get)
                lovo_summary[m_key] = {
                    "min_diff": round(float(min(vals)), 3),
                    "max_diff": round(float(max(vals)), 3),
                    "mean_diff": round(float(np.mean(vals)), 3),
                    "folds_a_ahead": int(sum(1 for x in vals if x > 0.0)),
                    "n_folds": len(vals),
                    "worst_dropped_video": worst_vid,
                    "fold_diffs": fold_diffs,
                }
        pairwise_video[pk] = {
            "sign_flip": sign_flip,
            "lovo": lovo_summary,
        }

    summary_payload = {
        "n_videos": len(video_ids),
        "video_ids": video_ids,
        "lovo_by_model": lovo_by_model,
        "pairwise": pairwise_video,
    }
    return per_video_rows, summary_payload


# ---------------------------------------------------------------------------
# Publication Figures (fig1..fig5)
# ---------------------------------------------------------------------------
def save_fig1_lrp_vru(results: Dict[str, Any], specs: Sequence[ModelSpec], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.8), sharex=True)
    x = np.arange(len(SLICE_ORDER))
    slice_labels = _format_slice_labels(results, specs[0].key)
    xlabels = [slice_labels[s] for s in SLICE_ORDER]
    meta = results.get("meta", {})
    n_total = int(meta.get("n_eval_frames", meta.get("n_val_frames", 0)))
    n_seq = int(meta.get("n_sequences", 0))
    split_lbl = str(meta.get("split_display", "Eval"))

    panels = [
        ("all_8", "moLRP_Score", "All 8 Classes — Optimal LRP-Score (moLRP, ↑)"),
        ("all_8", "uLRP_Score@0.50", "All 8 Classes — Operational μLRP-Score@0.50 (↑)"),
        ("vru_3", "uLRP_Score@0.50", "ADAS VRU (person/bike/motor) — μLRP-Score@0.50 (↑)"),
    ]

    for ax, (grp, key, title) in zip(axes, panels):
        for sp in specs:
            ys = [results["slices"][s][sp.key][grp]["lrp"][key] for s in SLICE_ORDER]
            lw, ls, alpha = _model_plot_style(sp)
            ax.plot(x, ys, marker="o", markersize=4.5, lw=lw, ls=ls, color=sp.color, alpha=alpha, label=sp.label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7.8)
        ax.set_ylabel("LRP-Score (0–100)")
        ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(specs)), fontsize=8.5, frameon=True)
    fig.suptitle(
        f"TermalHDR — Peer-Reviewed LRP-Score Across 7 Dynamic-Range Slices ({n_total:,} {split_lbl} Frames, {n_seq} Videos)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.12, 1, 0.94])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_fig2_tide(results: Dict[str, Any], specs: Sequence[ModelSpec], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.2))
    model_labels = [sp.key for sp in specs]
    x = np.arange(len(specs))
    meta = results.get("meta", {})
    n_total = int(meta.get("n_eval_frames", meta.get("n_val_frames", 0)))
    n_seq = int(meta.get("n_sequences", 0))
    split_lbl = str(meta.get("split_display", "Eval"))

    # Left: TIDE-style FP-suppression dAP (all_val)
    err_order = [("dAP_BG", "BG (Hayalet)", "#ef4444"), ("dAP_LOC", "LOC (Kayık Kutu)", "#f59e0b"),
                 ("dAP_CLS", "CLS (Yanlış Sınıf)", "#8b5cf6"), ("dAP_BOTH", "BOTH", "#ec4899"),
                 ("dAP_DUP", "DUP (Çift Kutu)", "#06b6d4"), ("dAP_MISS", "MISS (Kaçırma)", "#64748b")]
    bottom = np.zeros(len(specs))
    for k, lbl, col in err_order:
        vals = np.array([results["slices"]["all_val"][sp.key]["all_8"]["tide"]["dAP"][k] for sp in specs])
        axes[0].bar(x, vals, bottom=bottom, label=lbl, color=col, alpha=0.9)
        bottom += vals
    axes[0].set_title(f"TIDE-Style FP-Suppression ΔAP Attribution (All {split_lbl}, 8 Classes)", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_labels, rotation=25, ha="right", fontsize=9)
    axes[0].set_ylabel("ΔAP@0.50 (puan)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper right")

    # Right: TIDE-Lite@0.50 raw FP counts (BG, LOC, CLS, BOTH, DUP)
    lite_order = [("BG", "BG (Hayalet)", "#ef4444"), ("LOC", "LOC", "#f59e0b"),
                  ("CLS", "CLS", "#8b5cf6"), ("BOTH", "BOTH", "#ec4899"), ("DUP", "DUP", "#06b6d4")]
    bottom2 = np.zeros(len(specs))
    for k, lbl, col in lite_order:
        vals = np.array([results["slices"]["all_val"][sp.key]["all_8"]["tide"]["tide_lite_050"][k] for sp in specs])
        axes[1].bar(x, vals, bottom=bottom2, label=lbl, color=col, alpha=0.9)
        bottom2 += vals
    ymax_pad = max(float(np.max(bottom2)), 1.0) * 0.015
    for i, tot in enumerate(bottom2):
        axes[1].text(i, tot + ymax_pad, f"{int(tot):,}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_title("Operational False Positives by Root Cause (TIDE-Lite @ conf≥0.50, ↓)", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_labels, rotation=25, ha="right", fontsize=9)
    axes[1].set_ylabel("Yanlış Alarm Sayısı (FP)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        f"TIDE-Style FP-Suppression Error Breakdown — {n_total:,} {split_lbl} Frames ({n_seq} Videos)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_fig3_vru_fppi(results: Dict[str, Any], specs: Sequence[ModelSpec], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.0))
    meta = results.get("meta", {})
    n_total = int(meta.get("n_eval_frames", meta.get("n_val_frames", 0)))
    n_seq = int(meta.get("n_sequences", 0))
    split_lbl = str(meta.get("split_display", "Eval"))
    n_rob = int(results["slices"]["robust_hdr_top20"][specs[0].key]["all_8"]["frames"])
    panels = [
        ("all_val", "person", f"All {split_lbl} ({n_total:,} Frames) — Pedestrian (person) Miss Rate vs FPPI"),
        ("robust_hdr_top20", "vru", f"Robust HDR Top 20% ({n_rob:,} Frames) — VRU Miss Rate vs FPPI"),
    ]
    for ax, (sl, key, title) in zip(axes, panels):
        for sp in specs:
            d = results["slices"][sl][sp.key]["adas_lamr"][key]
            if not d.get("plot_fppi") or d.get("LAMR_pct") is None:
                continue
            lw, ls, alpha = _model_plot_style(sp)
            ax.loglog(
                d["plot_fppi"],
                np.maximum(d["plot_mr"], 1e-3),
                lw=lw,
                ls=ls,
                alpha=alpha,
                color=sp.color,
                label=f"{sp.key} (MR⁻²={d['LAMR_pct']:.2f}%)",
            )
        ax.set_xlim(1e-2, 1.5)
        ax.set_ylim(0.05, 1.05)
        ax.set_xlabel("False Positives Per Image (FPPI, log)")
        ax.set_ylabel("Miss Rate (log, ↓ daha iyi)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle(
        f"ADAS Safety Curve — FLIR-Adapted Log-Average Miss Rate MR⁻² ({n_total:,} {split_lbl} Frames, {n_seq} Videos)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_fig4_bootstrap(results: Dict[str, Any], out_path: Path) -> None:
    boot = results.get("bootstrap", {})
    if not boot:
        return
    meta = results.get("meta", {})
    n_boot = int(meta.get("boot_iters", 1000))
    unit_lbl = str(meta.get("primary_bootstrap_unit", "cluster"))
    pairs = list(boot.keys())
    slices = ["all_val", "robust_hdr_top20", "high_dr_top20", "hotspot_top10"]
    ncols = min(4, len(pairs))
    nrows = math.ceil(len(pairs) / ncols)
    fig, axes_grid = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.8 * nrows), sharey=True, squeeze=False)
    axes = [ax for row in axes_grid for ax in row]
    for extra_ax in axes[len(pairs):]:
        extra_ax.set_visible(False)

    for ax, pair_key in zip(axes, pairs):
        y_pos = np.arange(len(slices))
        diffs_lrp, err_lo_lrp, err_hi_lrp = [], [], []
        diffs_f1, err_lo_f1, err_hi_f1 = [], [], []
        for s in slices:
            d1 = boot[pair_key][s]["all_8"]["d_uLRP_Score_050"]
            d2 = boot[pair_key][s]["all_8"]["d_Micro_F1_050"]
            diffs_lrp.append(d1["diff"])
            if d1["ci95_lo"] is None or d1["ci95_hi"] is None:
                err_lo_lrp.append(0.0)
                err_hi_lrp.append(0.0)
            else:
                err_lo_lrp.append(max(0.0, d1["diff"] - d1["ci95_lo"]))
                err_hi_lrp.append(max(0.0, d1["ci95_hi"] - d1["diff"]))
            diffs_f1.append(d2["diff"])
            if d2["ci95_lo"] is None or d2["ci95_hi"] is None:
                err_lo_f1.append(0.0)
                err_hi_f1.append(0.0)
            else:
                err_lo_f1.append(max(0.0, d2["diff"] - d2["ci95_lo"]))
                err_hi_f1.append(max(0.0, d2["ci95_hi"] - d2["diff"]))

        ax.axvline(0.0, color="#334155", ls="--", lw=1.2)
        ax.errorbar(diffs_lrp, y_pos - 0.14, xerr=[err_lo_lrp, err_hi_lrp], fmt="o", color="#dc2626", capsize=4, lw=2, label="ΔμLRP-Score@0.50")
        ax.errorbar(diffs_f1, y_pos + 0.14, xerr=[err_lo_f1, err_hi_f1], fmt="s", color="#2563eb", capsize=4, lw=2, label="ΔMicro-F1@0.50")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(slices, fontsize=9.5)
        ax.set_xlabel("Fark (puan, >0 ilk model lehine)")
        ax.set_title(pair_key.replace("_vs_", " vs "), fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        ax.legend(fontsize=8.0, loc="lower right")

    fig.suptitle(
        f"Paired Bootstrap 95% Confidence Intervals (B = {n_boot:,}, Resampling Unit: {unit_lbl})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_fig5_coco_scale(results: Dict[str, Any], specs: Sequence[ModelSpec], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6), sharey=True)
    x = np.arange(len(specs))
    w = 0.26
    meta = results.get("meta", {})
    n_total = int(meta.get("n_eval_frames", meta.get("n_val_frames", 0)))
    split_lbl = str(meta.get("split_display", "Eval"))
    n_rob = int(results["slices"]["robust_hdr_top20"][specs[0].key]["all_8"]["frames"])
    panel_specs = [
        ("all_val", f"All {split_lbl} ({n_total:,} Frames)"),
        ("robust_hdr_top20", f"Robust HDR Top 20% ({n_rob:,} Frames)"),
    ]
    for ax, (sl, title) in zip(axes, panel_specs):
        s_vals = [results["slices"][sl][sp.key]["all_8"]["coco_scale"]["AP50_S"] for sp in specs]
        m_vals = [results["slices"][sl][sp.key]["all_8"]["coco_scale"]["AP50_M"] for sp in specs]
        l_vals = [results["slices"][sl][sp.key]["all_8"]["coco_scale"]["AP50_L"] for sp in specs]
        ax.bar(x - w, s_vals, width=w, color="#0ea5e9", label="Small (<32² px)")
        ax.bar(x, m_vals, width=w, color="#f59e0b", label="Medium (32²–96² px)")
        ax.bar(x + w, l_vals, width=w, color="#10b981", label="Large (>96² px)")
        ax.set_title(f"COCO-Style Scale AP@0.50 — {title}", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([sp.key for sp in specs], rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("AP@0.50 (%)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        f"101-Point COCO-Style Object-Scale AP@0.50 Breakdown ({n_total:,} {split_lbl} Frames)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary CSV & Markdown writers
# ---------------------------------------------------------------------------
def write_summary_outputs(results: Dict[str, Any], specs: Sequence[ModelSpec], out_dir: Path) -> None:
    csv_path = out_dir / "final_literature_summary.csv"
    fieldnames = [
        "slice", "model", "label", "frames",
        "mAP50_all8", "mAP50_95_all8", "mAP50_main6", "mAP50_95_main6",
        "MacroF1_025", "MicroF1_050",
        "moLRP_all8", "moLRP_Score_all8", "oLRP_Loc", "oLRP_FP", "oLRP_FN", "s_star",
        "uLRP_Score_050_all8", "TP_050", "FP_050", "FN_050",
        "VRU_moLRP_Score", "VRU_uLRP_Score_050",
        "person_LAMR_pct", "vru_LAMR_pct",
        "AP50_S", "AP50_M", "AP50_L",
        "TIDE_dAP_BG", "TIDE_dAP_LOC", "TIDE_dAP_CLS", "TIDE_dAP_DUP", "TIDE_dAP_MISS",
        "Lite050_BG", "Lite050_LOC", "Lite050_CLS", "Lite050_DUP", "Lite050_MISS",
    ]
    rows: List[Dict[str, Any]] = []
    for sl in SLICE_ORDER:
        for sp in specs:
            d = results["slices"][sl][sp.key]
            a8 = d["all_8"]
            m6 = d["main_6"]
            v3 = d["vru_3"]
            rows.append(
                {
                    "slice": sl,
                    "model": sp.key,
                    "label": sp.label,
                    "frames": a8["frames"],
                    "mAP50_all8": round(100.0 * a8["coco"]["mAP@0.5"], 3),
                    "mAP50_95_all8": round(100.0 * a8["coco"]["mAP@0.5:0.95"], 3),
                    "mAP50_main6": round(100.0 * m6["coco"]["mAP@0.5"], 3),
                    "mAP50_95_main6": round(100.0 * m6["coco"]["mAP@0.5:0.95"], 3),
                    "MacroF1_025": round(100.0 * a8["cls_025"]["f1_score"], 3),
                    "MicroF1_050": round(100.0 * a8["cls_050"]["micro_f1"], 3),
                    "moLRP_all8": a8["lrp"]["moLRP"],
                    "moLRP_Score_all8": a8["lrp"]["moLRP_Score"],
                    "oLRP_Loc": a8["lrp"]["moLRP_Loc"],
                    "oLRP_FP": a8["lrp"]["moLRP_FP"],
                    "oLRP_FN": a8["lrp"]["moLRP_FN"],
                    "s_star": a8["lrp"]["mean_s_star"],
                    "uLRP_Score_050_all8": a8["lrp"]["uLRP_Score@0.50"],
                    "TP_050": a8["lrp"]["TP@0.50"],
                    "FP_050": a8["lrp"]["FP@0.50"],
                    "FN_050": a8["lrp"]["FN@0.50"],
                    "VRU_moLRP_Score": v3["lrp"]["moLRP_Score"],
                    "VRU_uLRP_Score_050": v3["lrp"]["uLRP_Score@0.50"],
                    "person_LAMR_pct": d["adas_lamr"]["person"]["LAMR_pct"],
                    "vru_LAMR_pct": d["adas_lamr"]["vru"]["LAMR_pct"],
                    "AP50_S": a8["coco_scale"]["AP50_S"],
                    "AP50_M": a8["coco_scale"]["AP50_M"],
                    "AP50_L": a8["coco_scale"]["AP50_L"],
                    "TIDE_dAP_BG": a8["tide"]["dAP"]["dAP_BG"],
                    "TIDE_dAP_LOC": a8["tide"]["dAP"]["dAP_LOC"],
                    "TIDE_dAP_CLS": a8["tide"]["dAP"]["dAP_CLS"],
                    "TIDE_dAP_DUP": a8["tide"]["dAP"]["dAP_DUP"],
                    "TIDE_dAP_MISS": a8["tide"]["dAP"]["dAP_MISS"],
                    "Lite050_BG": a8["tide"]["tide_lite_050"]["BG"],
                    "Lite050_LOC": a8["tide"]["tide_lite_050"]["LOC"],
                    "Lite050_CLS": a8["tide"]["tide_lite_050"]["CLS"],
                    "Lite050_DUP": a8["tide"]["tide_lite_050"]["DUP"],
                    "Lite050_MISS": a8["tide"]["tide_lite_050"]["MISS"],
                }
            )
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    if results.get("per_video_rows"):
        pv_csv = out_dir / "per_video_summary.csv"
        pv_rows = results["per_video_rows"]
        with pv_csv.open("w", newline="", encoding="utf-8") as f:
            pw = csv.DictWriter(f, fieldnames=list(pv_rows[0].keys()))
            pw.writeheader()
            pw.writerows(pv_rows)

    meta = results.get("meta", {})
    n_total = int(meta.get("n_eval_frames", meta.get("n_val_frames", 0)))
    n_empty = int(meta.get("n_empty_frames", 0))
    n_seq = int(meta.get("n_sequences", 0))
    split_lbl = str(meta.get("split_display", "Eval"))
    n_rob = int(results["slices"]["robust_hdr_top20"][specs[0].key]["all_8"]["frames"])
    n_boot = int(meta.get("boot_iters", 1000))
    unit_lbl = str(meta.get("primary_bootstrap_unit", "sequence"))

    def _fmt_boot_row(pair_key: str, sl: str, grp_entry: Dict[str, Any]) -> str:
        u = grp_entry.get("bootstrap_unit", unit_lbl)
        nc = grp_entry.get("n_clusters", 0)
        d1 = grp_entry["d_uLRP_Score_050"]
        d2 = grp_entry["d_Micro_F1_050"]
        if grp_entry.get("insufficient_clusters") or d1["ci95_lo"] is None:
            return (
                f"| `{pair_key}` | `{sl}` | `{u}` (`n={nc}`) | "
                f"{d1['diff']:+.3f} [N/A: <2 küme] | N/A | **UYARI (<2 küme)** | "
                f"{d2['diff']:+.3f} [N/A: <2 küme] |"
            )
        sig = "EVET" if d1["significant_95"] else "HAYIR"
        return (
            f"| `{pair_key}` | `{sl}` | `{u}` (`n={nc}`) | "
            f"{d1['diff']:+.3f} [{d1['ci95_lo']:+.3f}, {d1['ci95_hi']:+.3f}] | "
            f"{d1['p_value']:.4f} | **{sig}** | "
            f"{d2['diff']:+.3f} [{d2['ci95_lo']:+.3f}, {d2['ci95_hi']:+.3f}] |"
        )

    def _fmt_pct(val: Any) -> str:
        return "N/A" if val is None else f"{float(val):.2f}%"

    all_slice_display = "all_test" if str(meta.get("eval_split", "")) == "test" else "all_val"

    # Markdown report
    md_lines = [
        f"# TermalHDR — Final Literatür Değerlendirme Raporu (`{split_lbl}`: {n_total:,} Kare, {n_seq} Video)",
        "",
        f"- **Üretim Tarihi:** `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Bölünme ve Bütünlük:** `{meta.get('eval_split', 'auto')}` (`{n_total:,}` ortak kare, `{n_empty}` boş GT karesi dahil `skip_empty={meta.get('skip_empty', False)}`, `{n_seq}` ayrık video sekansı)",
        f"- **Değerlendirilen Model Sayısı:** `{len(specs)}` (`{', '.join(sp.key for sp in specs)}`)",
        "- **Metrik Tanımları:** 101-noktalı COCO-stili AP (maskeli GT eşleştirmeli, score>=0.05), LRP (Oksuz et al., ECCV 2018 / TPAMI 2021), TIDE-benzeri (FP-Suppression ΔAP), FLIR-uyarlı MR⁻² (`[10⁻², 10⁰]` FPPI, ignore/reasonable alt kümesiz, 0 GT → N/A), Video-Kümeli & Zaman-Bloklu Eşleştirilmiş Bootstrap (%95 CI) + Eşleştirilmiş Küme Permütasyon `p`-değeri.",
        "",
        f"## 1. Ana Karşılaştırma Tablosu — `{all_slice_display}` ({n_total:,} Kare, {n_seq} Video, 8 Sınıf)",
        "",
        "| Model | mAP@0.5 | mAP@0.5:0.95 | moLRP-Score (↑) | μLRP@0.50 (↑) | VRU μLRP (↑) | person MR⁻² (↓) | FP@0.50 (↓) | BG@0.50 (↓) | AP_S |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in [x for x in rows if x["slice"] == "all_val"]:
        md_lines.append(
            f"| **{r['model']}** | {r['mAP50_all8']:.2f} | {r['mAP50_95_all8']:.2f} | "
            f"{r['moLRP_Score_all8']:.2f} | {r['uLRP_Score_050_all8']:.2f} | {r['VRU_uLRP_Score_050']:.2f} | "
            f"{_fmt_pct(r['person_LAMR_pct'])} | {r['FP_050']:,} | {r['Lite050_BG']:,} | {r['AP50_S']:.2f} |"
        )

    md_lines += [
        "",
        f"## 2. Yüksek Dinamik Aralık — `robust_hdr_top20` ({n_rob:,} Kare, 8 Sınıf)",
        "",
        "| Model | mAP@0.5 | mAP@0.5:0.95 | moLRP-Score (↑) | μLRP@0.50 (↑) | VRU μLRP (↑) | person MR⁻² (↓) | FP@0.50 (↓) | BG@0.50 (↓) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in [x for x in rows if x["slice"] == "robust_hdr_top20"]:
        md_lines.append(
            f"| **{r['model']}** | {r['mAP50_all8']:.2f} | {r['mAP50_95_all8']:.2f} | "
            f"{r['moLRP_Score_all8']:.2f} | {r['uLRP_Score_050_all8']:.2f} | {r['VRU_uLRP_Score_050']:.2f} | "
            f"{_fmt_pct(r['person_LAMR_pct'])} | {r['FP_050']:,} | {r['Lite050_BG']:,} |"
        )

    # DR slice video distribution
    sv_dist = results.get("slice_video_distribution", {})
    if sv_dist:
        md_lines += [
            "",
            "## 3. DR Dilimlerinin Video Sekansı Dağılımı",
            "",
            "| Dilim | Toplam Kare | Video Sayısı | Video Kırılımı (`video_id: kare (%)`) |",
            "| :--- | ---: | :---: | :--- |",
        ]
        for sl in ("all_val", "robust_hdr_top20", "high_dr_top20", "hotspot_top10"):
            if sl not in sv_dist:
                continue
            info = sv_dist[sl]
            v_str = ", ".join(f"`{v['video_id']}`: {v['frames']} ({v['pct_of_slice']:.1f}%)" for v in info["videos"])
            md_lines.append(
                f"| `{sl}` | {info['total_frames']:,} | {info['n_videos_present']}/{info['n_videos_total']} | {v_str} |"
            )

    # Video-level sign-flip & LOVO summary
    va = results.get("video_analysis", {})
    if va and va.get("pairwise"):
        md_lines += [
            "",
            f"## 4. Video-Düzeyi Exact Sign-Flip & Leave-One-Video-Out (`n = {va.get('n_videos', 0)}` Video)",
            "",
            "| Karşılaştırma | Metrik | Önde Video (`K/V`) | Ort. Video Farkı | Exact Sign-Flip `p` | LOVO `[min, max]` Fark | En Kritik Video |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
        for pk, pdata in va["pairwise"].items():
            sf_map = pdata.get("sign_flip", {})
            lv_map = pdata.get("lovo", {})
            for mk in ("mAP50", "mAP50_95", "moLRP_Score", "uLRP_Score_050"):
                if mk not in sf_map:
                    continue
                sf = sf_map[mk]
                p_txt = f"{sf['p_value']:.5f}" if sf.get("p_value") is not None else "N/A"
                if mk in lv_map:
                    lv = lv_map[mk]
                    lv_txt = f"[{lv['min_diff']:+.3f}, {lv['max_diff']:+.3f}] ({lv['folds_a_ahead']}/{lv['n_folds']})"
                    wv_txt = f"`{lv['worst_dropped_video']}`"
                else:
                    lv_txt = "N/A"
                    wv_txt = "-"
                md_lines.append(
                    f"| `{pk}` | `{mk}` | **{sf.get('wins_a', 0)}/{sf.get('n_videos', 0)}** "
                    f"(tie={sf.get('ties', 0)}) | {sf.get('mean_diff', 0.0):+.3f} | {p_txt} | {lv_txt} | {wv_txt} |"
                )

    md_lines += [
        "",
        f"## 5. Birincil Eşleştirilmiş Bootstrap (`B = {n_boot:,}`, Birim: `{unit_lbl}`, `%95 CI`)",
        "",
        "| Karşılaştırma | Dilim | Küme Birimi | ΔμLRP-Score@0.50 [95% CI] | p-değeri | Anlamlı? | ΔMicro-F1@0.50 [95% CI] |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for pair_key, sl_map in results.get("bootstrap", {}).items():
        for sl, grp_map in sl_map.items():
            md_lines.append(_fmt_boot_row(pair_key, sl, grp_map["all_8"]))

    if results.get("bootstrap_time_block"):
        blk_sz = meta.get("time_block_size", 125)
        md_lines += [
            "",
            f"## 6. Zaman-Bloklu Eşleştirilmiş Bootstrap (`B = {n_boot:,}`, Blok Boyutu: `~{blk_sz}` Ardışık Kare)",
            "",
            "| Karşılaştırma | Dilim | Küme Birimi | ΔμLRP-Score@0.50 [95% CI] | p-değeri | Anlamlı? | ΔMicro-F1@0.50 [95% CI] |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
        for pair_key, sl_map in results["bootstrap_time_block"].items():
            for sl, grp_map in sl_map.items():
                md_lines.append(_fmt_boot_row(pair_key, sl, grp_map["all_8"]))

    md_lines += [
        "",
        "## 7. Üretilen Dosyalar ve Grafikler",
        "- `final_literature_summary.csv` & `per_video_summary.csv`",
        "- `fig1_lrp_vru_7slices.png`",
        "- `fig2_tide_error_breakdown.png`",
        "- `fig3_vru_fppi_missrate.png`",
        "- `fig4_bootstrap_ci_significance.png`",
        "- `fig5_coco_scale_ap_sml.png`",
    ]
    (out_dir / "final_literature_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="TermalHDR Final Literature Evaluation Suite")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--drive-out", type=Path, default=DEFAULT_DRIVE_OUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--models", type=str, default="all", help="Comma-separated keys or 'all'")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--boot-iters", type=int, default=1000)
    parser.add_argument("--max-val", type=int, default=None, help="Smoke-test cap (e.g. 40)")
    parser.add_argument("--stage-a-only", action="store_true", help="Only build prediction caches")
    parser.add_argument("--stage-b-only", action="store_true", help="Skip GPU inference; use existing caches")
    parser.add_argument("--force-infer", action="store_true", help="Ignore existing caches and re-run GPU inference")
    parser.add_argument("--split-mode", type=str, default="frame", choices=["frame", "sequence"])
    parser.add_argument(
        "--eval-split",
        type=str,
        default="auto",
        choices=["auto", "val", "test", "train_holdout"],
        help="Dataset split to evaluate ('val' = images_thermal_val, 'test' = video_thermal_test)",
    )
    parser.add_argument(
        "--registry",
        type=str,
        default="legacy",
        choices=["legacy", "official", "all"],
        help="Model registry ('official' = clean leak-free 50ep models; 'legacy' = Phase 1 13+ models)",
    )
    parser.add_argument("--sequence-bootstrap", action="store_true", help="Cluster paired bootstrap by video sequence")
    parser.add_argument("--block-size", type=int, default=125, help="Contiguous frame block size for time-blocked bootstrap")
    parser.add_argument("--skip-empty", action="store_true", help="Skip 0-GT frames (default False: evaluate all frames incl. empty)")
    parser.add_argument(
        "--only-high-bit",
        action="store_true",
        help="Filter split to verified >8-bit (14/16-bit) raw TIFFs via TIFF header (excludes FLIR uint8-contaminated test videos)",
    )
    args = parser.parse_args()

    skip_empty = bool(args.skip_empty)
    if args.eval_split == "test" and skip_empty:
        raise ValueError("--skip-empty is forbidden when --eval-split test; all 3,749 frames must be evaluated.")

    out_dir: Path = args.out_dir
    cache_dir = out_dir / "predictions_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    logger = TeeLogger(out_dir / "run.log")

    try:
        if args.registry == "official":
            registry = get_official_clean_registry()
        elif args.registry == "all":
            seen_keys = set()
            registry = []
            for sp in get_official_clean_registry() + get_model_registry():
                if sp.key not in seen_keys:
                    seen_keys.add(sp.key)
                    registry.append(sp)
        else:
            registry = get_model_registry()

        if args.models.strip().lower() == "all":
            specs: List[ModelSpec] = []
            for sp in registry:
                ckpt_p = args.drive_out / sp.ckpt_rel
                cfg_p = REPO_ROOT / sp.config_rel
                local_cache = cache_dir / f"{sp.key}.pt"
                has_weights = ckpt_p.exists() or (args.stage_b_only and local_cache.exists())
                if not cfg_p.exists() or not has_weights:
                    if args.registry == "official":
                        missing_target = cfg_p if not cfg_p.exists() else ckpt_p
                        raise FileNotFoundError(
                            f"Official registry model '{sp.key}' missing required file: {missing_target}"
                        )
                    if sp.optional or args.registry == "all":
                        continue
                    missing_target = cfg_p if not cfg_p.exists() else ckpt_p
                    raise FileNotFoundError(f"Required model '{sp.key}' missing file: {missing_target}")
                specs.append(sp)
        else:
            req = [x.strip() for x in args.models.split(",") if x.strip()]
            by_key = {sp.key: sp for sp in registry}
            unknown = [k for k in req if k not in by_key]
            if unknown:
                raise KeyError(f"Unknown model key(s) {unknown} for registry='{args.registry}'")
            specs = []
            for k in req:
                sp = by_key[k]
                ckpt_p = args.drive_out / sp.ckpt_rel
                cfg_p = REPO_ROOT / sp.config_rel
                local_cache = cache_dir / f"{sp.key}.pt"
                if not cfg_p.exists():
                    raise FileNotFoundError(f"Config not found for '{sp.key}': {cfg_p}")
                if not ckpt_p.exists() and not (args.stage_b_only and local_cache.exists()):
                    raise FileNotFoundError(f"Checkpoint not found for '{sp.key}': {ckpt_p}")
                specs.append(sp)

        if not specs:
            raise RuntimeError(f"No active models resolved for registry='{args.registry}', models='{args.models}'.")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.log(f"=== TermalHDR Final Literature Eval START | Device={device} | Models={len(specs)} ===")
        logger.log(f"Models: {', '.join(sp.key for sp in specs)}")
        logger.log(f"OutDir: {out_dir}")

        # Read seed & target_classes from first active ModelSpec config (not hardcoded v51_resnet50.yaml)
        base_cfg_path = REPO_ROOT / specs[0].config_rel
        base_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
        seed = int(base_cfg.get("project", {}).get("seed", 42))
        target_classes = base_cfg.get("data", {}).get("target_classes")
        splits = discover_flir_splits(args.data_root)
        if args.eval_split == "auto":
            resolved_split = "val" if "val" in splits else "train_holdout"
        else:
            resolved_split = args.eval_split
        split_display = {"val": "Val", "test": "Test", "train_holdout": "Holdout"}.get(resolved_split, resolved_split)

        variants_needed = list(dict.fromkeys(sp.variant for sp in specs))
        val_ds_map, val_samples_map, class_names = _build_aligned_val_datasets(
            splits,
            variants_needed,
            target_classes,
            seed,
            max_val=args.max_val,
            split_mode=args.split_mode,
            eval_split=args.eval_split,
            skip_empty=skip_empty,
            only_high_bit=bool(args.only_high_bit),
        )
        val_16_samples = val_samples_map.get("hdr_irnet") or val_samples_map["_16bit_ref"]
        id_to_seq = {int(s["image_id"]): extract_video_sequence_id(str(s.get("file_name", ""))) for s in val_16_samples}
        id_to_block = build_time_block_ids(val_16_samples, block_size=args.block_size)
        expected_ids = {int(s["image_id"]) for s in val_16_samples}
        n_empty_frames = sum(1 for s in val_16_samples if len(s.get("objects", [])) == 0)
        logger.log(
            f"Eval split (arg={args.eval_split}, resolved={resolved_split}, skip_empty={skip_empty}, "
            f"only_high_bit={bool(args.only_high_bit)}) ready: "
            f"{len(expected_ids)} frames ({n_empty_frames} empty frames, {len(set(id_to_seq.values()))} sequences, "
            f"{len(set(id_to_block.values()))} time-blocks @ ~{args.block_size}f) | classes={class_names}"
        )
        if args.eval_split == "test":
            if args.only_high_bit:
                assert len(expected_ids) == 2151 and len(set(id_to_seq.values())) == 6, (
                    f"Official video_thermal_test (--only-high-bit) integrity check failed: "
                    f"expected 2151 true 16-bit frames across 6 videos; "
                    f"got {len(expected_ids)} frames and {len(set(id_to_seq.values()))} videos."
                )
            else:
                assert len(expected_ids) == 3749 and len(set(id_to_seq.values())) == 8 and n_empty_frames == 256, (
                    f"Official video_thermal_test integrity check failed: expected 3749 frames, 256 empty frames, "
                    f"and 8 videos; got {len(expected_ids)} frames, {n_empty_frames} empty frames, "
                    f"and {len(set(id_to_seq.values()))} videos."
                )
        manifest_payload = "\n".join(
            f"{int(s['image_id'])}\t{s.get('file_name', '')}"
            for s in sorted(val_16_samples, key=lambda x: int(x["image_id"]))
        ).encode("utf-8")
        split_manifest_sha256 = hashlib.sha256(manifest_payload).hexdigest()
        logger.log(f"Split manifest SHA256 ({resolved_split}): {split_manifest_sha256}")

        # DR stats & 7 slices (reuse local split dr_stats.csv or DEFAULT_DR_CSV only when exact IDs match)
        local_dr_csv = out_dir / f"dr_stats_{resolved_split}.csv"
        dr_rows: Optional[List[Dict[str, Any]]] = None
        for cand_csv in (local_dr_csv, DEFAULT_DR_CSV):
            if args.max_val is None and cand_csv.exists():
                with cand_csv.open("r", encoding="utf-8") as f:
                    loaded_rows = list(csv.DictReader(f))
                loaded_ids = {int(r["image_id"]) for r in loaded_rows}
                if loaded_ids == expected_ids:
                    dr_rows = [
                        {
                            "val_pos": int(r["val_pos"]),
                            "image_id": int(r["image_id"]),
                            "file_name": r["file_name"],
                            "dr_full": float(r["dr_full"]),
                            "dr_bits": float(r["dr_bits"]),
                            "dr_robust": float(r["dr_robust"]),
                            "hotspot_ratio": float(r["hotspot_ratio"]),
                            "num_gt_boxes": int(r.get("num_gt_boxes", 0)),
                        }
                        for r in loaded_rows
                    ]
                    logger.log(f"Reused DR stats from {cand_csv.name} ({len(dr_rows)} frames)")
                    break
        if dr_rows is None:
            logger.log("Computing 16-bit DR stats from raw TIFFs...")
            dr_rows = compute_val_dr_stats(val_16_samples)
            if dr_rows:
                with local_dr_csv.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(dr_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(dr_rows)

        slices, cutoffs = build_dr_slices(dr_rows)
        slice_video_dist = compute_slice_video_distribution(slices, id_to_seq)
        for s in SLICE_ORDER:
            v_info = slice_video_dist[s]
            top_v = ", ".join(
                f"{v['video_id']}:{v['frames']}({v['pct_of_slice']:.1f}%)" for v in v_info["videos"]
            )
            logger.log(
                f"  Slice {s:<20s}: {len(slices[s]):4d} frames across "
                f"{v_info['n_videos_present']}/{v_info['n_videos_total']} videos [{top_v}]"
            )

        # -------------------------------------------------------------------
        # STAGE A: Prediction Cache Generation / Reuse (Verified SHA256 + Split + skip_empty)
        # -------------------------------------------------------------------
        preds_all: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
        gts_ref: Dict[int, Dict[str, np.ndarray]] = {}
        fps_map: Dict[str, float] = {}
        sha_map: Dict[str, str] = {}

        def _is_valid_cache(cached_obj: Any, expected_sha: Optional[str]) -> bool:
            if not isinstance(cached_obj, dict):
                return False
            c_preds = cached_obj.get("preds_by_id")
            c_gts = cached_obj.get("gts_by_id")
            c_meta = cached_obj.get("meta")
            if not isinstance(c_preds, dict) or not isinstance(c_gts, dict) or not isinstance(c_meta, dict):
                return False
            if set(c_preds.keys()) != expected_ids or set(c_gts.keys()) != expected_ids:
                return False
            if c_meta.get("split") != resolved_split and c_meta.get("split") != args.eval_split:
                return False
            if c_meta.get("skip_empty") is not skip_empty:
                return False
            if expected_sha is not None and c_meta.get("ckpt_sha256") != expected_sha:
                return False
            return True

        for idx, sp in enumerate(specs, start=1):
            local_cache = cache_dir / f"{sp.key}.pt"
            ckpt_p = args.drive_out / sp.ckpt_rel
            ckpt_sha: Optional[str] = _sha256_file(ckpt_p) if ckpt_p.exists() else None
            if ckpt_sha is not None:
                logger.log(f"[{idx}/{len(specs)}] {sp.key:<16s} | ckpt={sp.ckpt_rel} | sha256={ckpt_sha}")
            loaded = False

            if not args.force_infer and local_cache.exists():
                cached = torch.load(local_cache, map_location="cpu", weights_only=False)
                if _is_valid_cache(cached, ckpt_sha):
                    preds_all[sp.key] = cached["preds_by_id"]
                    gts_ref = cached["gts_by_id"]
                    fps_map[sp.key] = float(cached.get("fps", 0.0))
                    sha_map[sp.key] = ckpt_sha or str(cached["meta"].get("ckpt_sha256", "unknown"))
                    logger.log(
                        f"[{idx}/{len(specs)}] {sp.key:<16s} | VERIFIED LOCAL CACHE HIT "
                        f"({len(expected_ids)} frames, sha256={sha_map[sp.key][:12]})"
                    )
                    loaded = True
                else:
                    logger.log(
                        f"[{idx}/{len(specs)}] {sp.key:<16s} | [WARN] Local cache rejected "
                        f"(split/sha256/skip_empty mismatch); regenerating..."
                    )

            if not loaded and not args.force_infer and sp.drive_cache_rel is not None:
                drive_cache = args.drive_out / sp.drive_cache_rel
                if drive_cache.exists():
                    cached = torch.load(drive_cache, map_location="cpu", weights_only=False)
                    if _is_valid_cache(cached, ckpt_sha):
                        sub_preds = {iid: cached["preds_by_id"][iid] for iid in expected_ids}
                        sub_gts = {iid: cached["gts_by_id"][iid] for iid in expected_ids}
                        fps_val = float(cached.get("fps", 0.0))
                        eff_sha = ckpt_sha or str(cached["meta"].get("ckpt_sha256", "unknown"))
                        cache_meta = {
                            "split": resolved_split,
                            "eval_split_arg": args.eval_split,
                            "ckpt_sha256": eff_sha,
                            "skip_empty": skip_empty,
                            "n_frames": len(expected_ids),
                        }
                        tmp_p = local_cache.with_suffix(".pt.tmp")
                        torch.save(
                            {"preds_by_id": sub_preds, "gts_by_id": sub_gts, "fps": fps_val, "meta": cache_meta},
                            tmp_p,
                        )
                        os.replace(tmp_p, local_cache)
                        preds_all[sp.key] = sub_preds
                        gts_ref = sub_gts
                        fps_map[sp.key] = fps_val
                        sha_map[sp.key] = eff_sha
                        logger.log(f"[{idx}/{len(specs)}] {sp.key:<16s} | VERIFIED DRIVE CACHE REUSED -> {local_cache.name}")
                        loaded = True

            if not loaded:
                if args.stage_b_only:
                    raise FileNotFoundError(
                        f"--stage-b-only set but verified cache missing/invalid for {sp.key}: {local_cache}"
                    )
                cfg_p = REPO_ROOT / sp.config_rel
                if not ckpt_p.exists():
                    raise FileNotFoundError(f"Checkpoint not found for {sp.key}: {ckpt_p}")
                assert ckpt_sha is not None

                logger.log(
                    f"[{idx}/{len(specs)}] {sp.key:<16s} | Running GPU inference "
                    f"({ckpt_p.name}, sha256={ckpt_sha[:12]})..."
                )
                t0 = time.perf_counter()
                cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
                det_cfg = cfg.get("detector", {})
                hdr_cfg = cfg.get("hdr_layer", {})
                model, _ = build_detector_experiment(
                    variant=sp.variant,
                    num_classes=len(class_names),
                    backbone_name=det_cfg.get("backbone", "fasterrcnn_resnet50_fpn_v2"),
                    pretrained_backbone=False,
                    freeze_backbone=bool(det_cfg.get("freeze_backbone", False)),
                    trainable_backbone_layers=int(det_cfg.get("trainable_backbone_layers", 5)),
                    min_size=int(det_cfg.get("min_size", 640)),
                    max_size=int(det_cfg.get("max_size", 800)),
                    hdr_kwargs=hdr_cfg,
                )
                state = torch.load(ckpt_p, map_location=device, weights_only=True)
                model.load_state_dict(state)
                model.to(device)

                preds_by_id, gts_by_id, fps_val = collect_predictions(
                    model,
                    val_ds_map[sp.variant],
                    val_samples_map[sp.variant],
                    device=device,
                    batch_size=args.batch_size,
                    score_threshold=0.05,
                )
                cache_meta = {
                    "split": resolved_split,
                    "eval_split_arg": args.eval_split,
                    "ckpt_sha256": ckpt_sha,
                    "skip_empty": skip_empty,
                    "n_frames": len(expected_ids),
                }
                tmp_p = local_cache.with_suffix(".pt.tmp")
                torch.save(
                    {"preds_by_id": preds_by_id, "gts_by_id": gts_by_id, "fps": fps_val, "meta": cache_meta},
                    tmp_p,
                )
                os.replace(tmp_p, local_cache)
                preds_all[sp.key] = preds_by_id
                gts_ref = gts_by_id
                fps_map[sp.key] = fps_val
                sha_map[sp.key] = ckpt_sha
                logger.log(
                    f"[{idx}/{len(specs)}] {sp.key:<16s} | SAVED {local_cache.name} "
                    f"(sha256={ckpt_sha[:12]}) | {fps_val:.1f} FPS ({time.perf_counter() - t0:.1f}s)"
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        if args.stage_a_only:
            logger.log("Stage A complete (--stage-a-only). Exiting.")
            return

        # -------------------------------------------------------------------
        # STAGE B: Pure Mathematical Metric & Figure Engine (CPU)
        # -------------------------------------------------------------------
        logger.log("=== STAGE B: Computing Literature Metrics (COCO, LRP, TIDE, LAMR, Bootstrap) ===")
        t_b = time.perf_counter()
        main6_names = [c for c in class_names if c.lower() not in EXCLUDE_MAIN6]
        vru_names = [c for c in class_names if c.lower() in VRU_CLASSES]
        person_cid = [class_names.index("person") + 1] if "person" in class_names else []
        vru_cids = [i + 1 for i, c in enumerate(class_names) if c.lower() in VRU_CLASSES]

        primary_boot_unit = "sequence" if args.sequence_bootstrap else "frame"
        results: Dict[str, Any] = {
            "meta": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "eval_split": resolved_split,
                "split_display": split_display,
                "skip_empty": skip_empty,
                "n_eval_frames": len(expected_ids),
                "n_val_frames": len(expected_ids),
                "n_empty_frames": n_empty_frames,
            "only_high_bit": bool(args.only_high_bit),
            "split_manifest_sha256": split_manifest_sha256,
                "n_sequences": len(set(id_to_seq.values())),
                "n_time_blocks": len(set(id_to_block.values())),
                "time_block_size": int(args.block_size),
                "boot_iters": int(args.boot_iters),
                "primary_bootstrap_unit": primary_boot_unit,
                "class_names": class_names,
                "cutoffs": cutoffs,
                "models": [
                    {
                        "key": sp.key,
                        "label": sp.label,
                        "ckpt_rel": sp.ckpt_rel,
                        "ckpt_sha256": sha_map.get(sp.key, ""),
                        "fps": round(fps_map[sp.key], 2),
                    }
                    for sp in specs
                ],
            },
            "slice_video_distribution": slice_video_dist,
            "slices": {},
            "bootstrap": {},
            "bootstrap_sequence": {},
            "bootstrap_time_block": {},
            "per_video_rows": [],
            "video_analysis": {},
        }

        for sl in SLICE_ORDER:
            t_sl = time.perf_counter()
            ordered_ids = sorted(iid for iid in slices[sl] if iid in gts_ref)
            results["slices"][sl] = {}
            for sp in specs:
                p_all8 = [preds_all[sp.key][iid] for iid in ordered_ids]
                g_all8 = [gts_ref[iid] for iid in ordered_ids]

                # 1. All 8 classes
                coco_8 = compute_map_metrics(p_all8, g_all8, num_classes=len(class_names))
                cls025_8 = compute_detection_classification_metrics(
                    p_all8, g_all8, len(class_names), class_names=class_names, iou_threshold=0.50, conf_threshold=0.25
                )
                cls025_8.pop("confusion_matrix", None)
                cls025_8.pop("confusion_matrix_labels", None)
                cls050_8 = compute_detection_classification_metrics(
                    p_all8, g_all8, len(class_names), class_names=class_names, iou_threshold=0.50, conf_threshold=0.50
                )
                cls050_8.pop("confusion_matrix", None)
                cls050_8.pop("confusion_matrix_labels", None)

                lrp_8 = compute_lrp_metrics(p_all8, g_all8, class_names, iou_threshold=0.50, fixed_conf=0.50)
                tide_8 = compute_tide_metrics(p_all8, g_all8, len(class_names), tau_f=0.50, tau_b=0.10, fixed_conf=0.50)
                scale_8 = compute_coco_scale_ap(p_all8, g_all8, len(class_names), iou_threshold=0.50)

                # 2. Main 6 classes
                p_m6, g_m6, names_m6 = filter_records_by_classes(preds_all[sp.key], gts_ref, ordered_ids, class_names, main6_names)
                coco_m6 = compute_map_metrics(p_m6, g_m6, num_classes=len(names_m6))
                lrp_m6 = compute_lrp_metrics(p_m6, g_m6, names_m6, iou_threshold=0.50, fixed_conf=0.50)

                # 3. ADAS VRU 3 classes
                p_v3, g_v3, names_v3 = filter_records_by_classes(preds_all[sp.key], gts_ref, ordered_ids, class_names, vru_names)
                coco_v3 = compute_map_metrics(p_v3, g_v3, num_classes=len(names_v3))
                lrp_v3 = compute_lrp_metrics(p_v3, g_v3, names_v3, iou_threshold=0.50, fixed_conf=0.50)

                # 4. ADAS LAMR / FPPI
                lamr_person = compute_lamr_fppi(p_all8, g_all8, person_cid, iou_threshold=0.50)
                lamr_vru = compute_lamr_fppi(p_all8, g_all8, vru_cids, iou_threshold=0.50)

                results["slices"][sl][sp.key] = {
                    "all_8": {
                        "frames": len(ordered_ids),
                        "coco": coco_8,
                        "cls_025": cls025_8,
                        "cls_050": cls050_8,
                        "lrp": lrp_8,
                        "tide": tide_8,
                        "coco_scale": scale_8,
                    },
                    "main_6": {"coco": coco_m6, "lrp": lrp_m6},
                    "vru_3": {"coco": coco_v3, "lrp": lrp_v3},
                    "adas_lamr": {"person": lamr_person, "vru": lamr_vru},
                }
            logger.log(f"  Scored slice {sl:<20s} ({len(ordered_ids):4d} frames) in {time.perf_counter() - t_sl:.1f}s")

        # Paired Bootstrap (B=1,000): Sequence-clustered + Time-blocked (~125f) + Frame
        boot_pairs = []
        avail = {sp.key for sp in specs}
        for a, b in [
            ("v6_1_best", "8bit_jpg_1_best"),
            ("v6_1_best", "8bit_minmax_1_best"),
            ("v6_1_best", "v5_2_2_1_best"),
            ("v6_1_molrp", "8bit_jpg_1_molrp"),
            ("v6_1_molrp", "8bit_minmax_1_molrp"),
            ("v6_1_molrp", "v5_2_2_1_molrp"),
            ("v6_1_ep50", "8bit_jpg_1_ep50"),
            ("v6_1_ep50", "8bit_minmax_1_ep50"),
            ("v6_1_ep50", "v5_2_2_1_ep50"),
            ("v5_2_2_1_best", "8bit_jpg_1_best"),
            ("v5_2_2_1_best", "8bit_minmax_1_best"),
            ("v5_2_2_1_molrp", "8bit_jpg_1_molrp"),
            ("v5_2_2_1_molrp", "8bit_minmax_1_molrp"),
            ("v5_2_2_1_ep50", "8bit_jpg_1_ep50"),
            ("v5_2_2_1_ep50", "8bit_minmax_1_ep50"),
            ("v6_1", "8bit_jpg_ep50"),
            ("v6_1", "8bit_minmax_ep50"),
            ("v6_1_ep50", "8bit_jpg_ep50"),
            ("v6_0_lrp", "8bit_jpg_ep50"),
            ("v5_2_2_cd", "8bit_jpg_ep50"),
            ("8bit_jpg_ep50", "8bit_jpg"),
            ("v6_0_lrp", "8bit_jpg"),
            ("v6_0_lrp", "v5_2_2_cd"),
            ("v6_0", "8bit_jpg"),
            ("v5_2_2", "8bit_jpg"),
            ("v5_2_2_cd", "8bit_jpg"),
            ("v5_2_2_cd", "v5_2_2"),
            ("v5_2_2_cd", "v5_2"),
            ("v5_2", "8bit_jpg"),
            ("v5_2", "v5_1"),
            ("v5_1", "8bit_jpg"),
        ]:
            if a in avail and b in avail:
                boot_pairs.append((a, b))

        # Per-video breakdown (per_video_summary.csv), Leave-One-Video-Out, and exact video sign-flip
        t_pv = time.perf_counter()
        per_video_rows, video_analysis = compute_per_video_and_lovo_analysis(
            preds_all=preds_all,
            gts_ref=gts_ref,
            id_to_seq=id_to_seq,
            specs=specs,
            class_names=class_names,
            boot_pairs=boot_pairs,
        )
        results["per_video_rows"] = per_video_rows
        results["video_analysis"] = video_analysis
        logger.log(
            f"Per-video breakdown & LOVO/sign-flip done ({video_analysis['n_videos']} videos, "
            f"{len(per_video_rows)} rows in {time.perf_counter() - t_pv:.1f}s)"
        )
        for pk, pdata in video_analysis.get("pairwise", {}).items():
            sf_map = pdata.get("sign_flip", {})
            if "mAP50" in sf_map and "uLRP_Score_050" in sf_map:
                sf_m = sf_map["mAP50"]
                sf_l = sf_map["uLRP_Score_050"]
                logger.log(
                    f"  [Video {pk}] mAP50 wins={sf_m.get('wins_a', 0)}/{sf_m.get('n_videos', 0)} "
                    f"(Δ={sf_m.get('mean_diff', 0.0):+.3f}, sign-flip p={sf_m.get('p_value')}) | "
                    f"uLRP@0.50 wins={sf_l.get('wins_a', 0)}/{sf_l.get('n_videos', 0)} "
                    f"(Δ={sf_l.get('mean_diff', 0.0):+.3f}, sign-flip p={sf_l.get('p_value')})"
                )

        boot_slices = ["all_val", "robust_hdr_top20", "high_dr_top20", "hotspot_top10"]
        for a, b in boot_pairs:
            pair_key = f"{a}_vs_{b}"
            results["bootstrap"][pair_key] = {}
            results["bootstrap_sequence"][pair_key] = {}
            results["bootstrap_time_block"][pair_key] = {}
            for sl in boot_slices:
                ordered_ids = sorted(iid for iid in slices[sl] if iid in gts_ref)
                seq_clusters = [id_to_seq[iid] for iid in ordered_ids]
                blk_clusters = [id_to_block[iid] for iid in ordered_ids]
                ca_8 = _per_frame_lrp_counts(preds_all[a], gts_ref, ordered_ids, None)
                cb_8 = _per_frame_lrp_counts(preds_all[b], gts_ref, ordered_ids, None)
                ca_v = _per_frame_lrp_counts(preds_all[a], gts_ref, ordered_ids, vru_cids)
                cb_v = _per_frame_lrp_counts(preds_all[b], gts_ref, ordered_ids, vru_cids)

                seq_res = {
                    "all_8": run_paired_bootstrap(
                        ca_8, cb_8, n_boot=args.boot_iters, seed=42,
                        cluster_ids=seq_clusters, cluster_unit_name="sequence", warn_fn=logger.log,
                    ),
                    "vru_3": run_paired_bootstrap(
                        ca_v, cb_v, n_boot=args.boot_iters, seed=42,
                        cluster_ids=seq_clusters, cluster_unit_name="sequence", warn_fn=logger.log,
                    ),
                }
                blk_res = {
                    "all_8": run_paired_bootstrap(
                        ca_8, cb_8, n_boot=args.boot_iters, seed=42,
                        cluster_ids=blk_clusters, cluster_unit_name="time_block", warn_fn=logger.log,
                    ),
                    "vru_3": run_paired_bootstrap(
                        ca_v, cb_v, n_boot=args.boot_iters, seed=42,
                        cluster_ids=blk_clusters, cluster_unit_name="time_block", warn_fn=logger.log,
                    ),
                }
                results["bootstrap_sequence"][pair_key][sl] = seq_res
                results["bootstrap_time_block"][pair_key][sl] = blk_res
                if args.sequence_bootstrap:
                    results["bootstrap"][pair_key][sl] = seq_res
                else:
                    results["bootstrap"][pair_key][sl] = {
                        "all_8": run_paired_bootstrap(ca_8, cb_8, n_boot=args.boot_iters, seed=42, cluster_ids=None),
                        "vru_3": run_paired_bootstrap(ca_v, cb_v, n_boot=args.boot_iters, seed=42, cluster_ids=None),
                    }
        logger.log(
            f"Paired Bootstrap done ({len(boot_pairs)} pairs x {len(boot_slices)} slices, "
            f"B={args.boot_iters}, primary_unit={primary_boot_unit} + time_block@{args.block_size}f)"
        )

        # Save JSON, CSV, MD
        json_path = out_dir / "final_literature_results.json"
        json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        write_summary_outputs(results, specs, out_dir)
        logger.log("Saved JSON, CSV, and Markdown summary.")

        # Save 5 publication figures
        save_fig1_lrp_vru(results, specs, out_dir / "fig1_lrp_vru_7slices.png")
        save_fig2_tide(results, specs, out_dir / "fig2_tide_error_breakdown.png")
        save_fig3_vru_fppi(results, specs, out_dir / "fig3_vru_fppi_missrate.png")
        save_fig4_bootstrap(results, out_dir / "fig4_bootstrap_ci_significance.png")
        save_fig5_coco_scale(results, specs, out_dir / "fig5_coco_scale_ap_sml.png")
        logger.log(f"Saved fig1..fig5 in {out_dir}")
        logger.log(f"=== ALL DONE in {time.perf_counter() - t_b:.1f}s (Stage B) ===")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
