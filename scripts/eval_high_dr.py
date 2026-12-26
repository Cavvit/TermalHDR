"""Evaluate existing TermalHDR checkpoints across Dynamic-Range (High-DR & Hotspot) val slices.

No retraining required: loads saved `{variant}_{tag}.pt` checkpoints, runs a single inference pass
per variant over the exact deterministic validation split from `train_compare.py`, and slices
predictions across 16-bit dynamic-range regimes (All Val, Normal-DR, High-DR Top 20%/10%,
Robust High-DR Top 20%, and Hotspot Top 20%/10%).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from termalhdr.data import FLIRThermalDataset, discover_flir_splits
from termalhdr.data.flir_adas import detection_collate_fn
from termalhdr.data.tiff_io import read_raw_thermal
from termalhdr.eval.metrics import (
    compute_detection_classification_metrics,
    compute_map_metrics,
)
from termalhdr.models import build_detector_experiment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_compare import extract_video_sequence_id, split_ids_by_sequence  # noqa: E402


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_high_bit_tiff_header(path: Path) -> bool:
    """Fast header-only TIFF bit-depth check (no pixel decompression needed)."""
    import tifffile

    try:
        with tifffile.TiffFile(str(path)) as tf:
            bps = tf.pages[0].bitspersample
            if isinstance(bps, (tuple, list)):
                return int(bps[0]) > 8
            return int(bps) > 8
    except Exception:
        raw = read_raw_thermal(path, require_high_bit=False)
        return float(raw.max()) > 255.0


def _build_aligned_val_datasets(
    splits: Dict[str, Any],
    variants: Sequence[str],
    target_classes: Optional[Sequence[str]],
    seed: int,
    max_val: Optional[int] = None,
    split_mode: str = "frame",
    eval_split: str = "auto",
    skip_empty: bool = False,
    only_high_bit: bool = False,
) -> Tuple[Dict[str, torch.utils.data.Dataset], Dict[str, List[dict]], List[str]]:
    """Replicate exact common-image_id validation/test split logic from scripts/train_compare.py."""
    unique_modes = list(dict.fromkeys(("16bit" if v == "hdr_irnet" else v) for v in variants))
    if "16bit" not in unique_modes:
        unique_modes.append("16bit")

    if eval_split == "auto":
        split_key = "val" if "val" in splits else "train"
    elif eval_split == "train_holdout":
        if "train" not in splits:
            raise FileNotFoundError("Requested eval_split='train_holdout' but 'train' split is missing.")
        split_key = "train"
    elif eval_split in {"val", "test"}:
        if eval_split not in splits:
            raise FileNotFoundError(
                f"Requested eval_split='{eval_split}' not found in dataset splits {sorted(splits.keys())}."
            )
        split_key = eval_split
    else:
        raise ValueError(f"Unsupported eval_split='{eval_split}'. Choose from auto, val, test, train_holdout.")

    if "8bit_jpg" not in unique_modes and splits[split_key].jpg_dir is not None:
        unique_modes.append("8bit_jpg")

    full_by_mode: Dict[str, FLIRThermalDataset] = {}
    class_names: List[str] = []
    requested_modes = {("16bit" if v == "hdr_irnet" else v) for v in variants} | {"16bit"}
    for dm in unique_modes:
        try:
            ds = FLIRThermalDataset(
                splits[split_key].split_dir,
                mode=dm,
                target_classes=class_names if class_names else target_classes,
                max_samples=None,
                skip_empty=skip_empty,
                tiff_dir=splits[split_key].tiff_dir,
                coco_json=splits[split_key].coco_json,
            )
        except RuntimeError:
            if dm not in requested_modes:
                continue
            raise
        class_names = list(ds.class_names)
        full_by_mode[dm] = ds

    common_ids = sorted(
        set.intersection(*({int(s["image_id"]) for s in ds.samples} for ds in full_by_mode.values()))
    )
    if only_high_bit:
        high_bit_ids = {
            int(s["image_id"])
            for s in full_by_mode["16bit"].samples
            if _is_high_bit_tiff_header(Path(s["path"]))
        }
        common_ids = [iid for iid in common_ids if iid in high_bit_ids]
    if split_key in {"val", "test"}:
        val_ids = common_ids
    elif split_mode == "sequence":
        id_to_fn = {
            int(s["image_id"]): str(s.get("file_name", ""))
            for s in full_by_mode["16bit"].samples
        }
        _, val_ids, _, _ = split_ids_by_sequence(id_to_fn, common_ids, val_ratio=0.15, seed=seed)
    else:
        perm = torch.randperm(len(common_ids), generator=torch.Generator().manual_seed(seed)).tolist()
        n_val = max(1, int(0.15 * len(perm)))
        val_ids = [common_ids[i] for i in perm[:n_val]]

    if max_val is not None:
        val_ids = val_ids[:max_val]

    val_ds_map: Dict[str, torch.utils.data.Dataset] = {}
    val_samples_map: Dict[str, List[dict]] = {}
    for v in variants:
        dm = "16bit" if v == "hdr_irnet" else v
        base_ds = full_by_mode[dm]
        id_to_idx = {int(s["image_id"]): idx for idx, s in enumerate(base_ds.samples)}
        indices = [id_to_idx[iid] for iid in val_ids]
        val_ds_map[v] = Subset(base_ds, indices)
        val_samples_map[v] = [base_ds.samples[i] for i in indices]

    if "hdr_irnet" not in val_samples_map:
        base_16 = full_by_mode["16bit"]
        id_to_idx_16 = {int(s["image_id"]): idx for idx, s in enumerate(base_16.samples)}
        val_samples_map["_16bit_ref"] = [base_16.samples[id_to_idx_16[iid]] for iid in val_ids]

    return val_ds_map, val_samples_map, class_names


def compute_val_dr_stats(val_16_samples: Sequence[dict]) -> List[Dict[str, Any]]:
    """Compute per-frame 16-bit dynamic range and hotspot statistics."""
    rows: List[Dict[str, Any]] = []
    for pos, rec in enumerate(val_16_samples):
        raw = read_raw_thermal(rec["path"], require_high_bit=True).astype(np.float64)
        min_dn = float(raw.min())
        max_dn = float(raw.max())
        p0_5, p1, p50, p99, p99_5 = [
            float(v) for v in np.percentile(raw, [0.5, 1.0, 50.0, 99.0, 99.5])
        ]
        std_dn = float(raw.std())
        dr_full = max_dn - min_dn
        dr_bits = math.log2(max(dr_full, 0.0) + 1.0)
        dr_robust = p99_5 - p0_5
        hotspot_tail = max_dn - p99
        hotspot_ratio = hotspot_tail / max(p99 - p1, 1.0)
        rows.append(
            {
                "val_pos": pos,
                "image_id": int(rec["image_id"]),
                "file_name": str(rec["file_name"]),
                "min_dn": round(min_dn, 2),
                "p0_5": round(p0_5, 2),
                "p1": round(p1, 2),
                "p50": round(p50, 2),
                "p99": round(p99, 2),
                "p99_5": round(p99_5, 2),
                "max_dn": round(max_dn, 2),
                "std_dn": round(std_dn, 2),
                "dr_full": round(dr_full, 2),
                "dr_bits": round(dr_bits, 3),
                "dr_robust": round(dr_robust, 2),
                "hotspot_tail": round(hotspot_tail, 2),
                "hotspot_ratio": round(hotspot_ratio, 4),
                "num_gt_boxes": len(rec["objects"]),
            }
        )
    return rows


def build_dr_slices(dr_rows: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, set], Dict[str, Any]]:
    """Build named image_id subsets for DR regimes plus cutoff metadata."""
    dr_full = np.array([r["dr_full"] for r in dr_rows], dtype=np.float64)
    dr_robust = np.array([r["dr_robust"] for r in dr_rows], dtype=np.float64)
    hotspot_ratio = np.array([r["hotspot_ratio"] for r in dr_rows], dtype=np.float64)

    cutoffs = {
        "dr_full_p50": float(np.percentile(dr_full, 50)),
        "dr_full_p80": float(np.percentile(dr_full, 80)),
        "dr_full_p90": float(np.percentile(dr_full, 90)),
        "dr_robust_p80": float(np.percentile(dr_robust, 80)),
        "hotspot_ratio_p80": float(np.percentile(hotspot_ratio, 80)),
        "hotspot_ratio_p90": float(np.percentile(hotspot_ratio, 90)),
    }

    slices = {
        "all_val": {r["image_id"] for r in dr_rows},
        "normal_dr_bottom50": {r["image_id"] for r in dr_rows if r["dr_full"] <= cutoffs["dr_full_p50"]},
        "high_dr_top20": {r["image_id"] for r in dr_rows if r["dr_full"] >= cutoffs["dr_full_p80"]},
        "high_dr_top10": {r["image_id"] for r in dr_rows if r["dr_full"] >= cutoffs["dr_full_p90"]},
        "robust_hdr_top20": {r["image_id"] for r in dr_rows if r["dr_robust"] >= cutoffs["dr_robust_p80"]},
        "hotspot_top20": {r["image_id"] for r in dr_rows if r["hotspot_ratio"] >= cutoffs["hotspot_ratio_p80"]},
        "hotspot_top10": {r["image_id"] for r in dr_rows if r["hotspot_ratio"] >= cutoffs["hotspot_ratio_p90"]},
    }
    return slices, cutoffs


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    val_ds: torch.utils.data.Dataset,
    val_samples: Sequence[dict],
    device: torch.device,
    batch_size: int,
    score_threshold: float = 0.05,
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, Dict[str, np.ndarray]], float]:
    """Run a single inference pass and return predictions & GT keyed by image_id."""
    model.eval()
    loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )
    preds_by_id: Dict[int, Dict[str, np.ndarray]] = {}
    gts_by_id: Dict[int, Dict[str, np.ndarray]] = {}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    cursor = 0
    total_frames = len(val_samples)
    next_log = 300
    for images, targets in loader:
        dev_images = [img.to(device, non_blocking=True) for img in images]
        outputs = model(dev_images)
        for out, tgt in zip(outputs, targets):
            img_id = int(val_samples[cursor]["image_id"])
            cursor += 1
            keep = out["scores"] >= score_threshold
            preds_by_id[img_id] = {
                "boxes": out["boxes"][keep].detach().cpu().numpy(),
                "scores": out["scores"][keep].detach().cpu().numpy(),
                "labels": out["labels"][keep].detach().cpu().numpy(),
            }
            gts_by_id[img_id] = {
                "boxes": tgt["boxes"].detach().cpu().numpy(),
                "labels": tgt["labels"].detach().cpu().numpy(),
            }
        if cursor >= next_log and cursor < total_frames:
            dt = max(time.perf_counter() - t0, 1e-6)
            print(f"    ... {cursor}/{total_frames} kare ({cursor / dt:.1f} FPS)", flush=True)
            next_log += 300

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    fps = float(cursor / elapsed)
    return preds_by_id, gts_by_id, fps


def score_slice(
    preds_by_id: Dict[int, Dict[str, np.ndarray]],
    gts_by_id: Dict[int, Dict[str, np.ndarray]],
    image_ids: set,
    class_names: Sequence[str],
    exclude_classes: Sequence[str] = ("light", "sign"),
) -> Dict[str, Any]:
    """Compute 8-class and filtered 6-class mAP/P/R/F1 metrics for a subset of image_ids."""
    ordered_ids = sorted(iid for iid in image_ids if iid in preds_by_id and iid in gts_by_id)
    preds = [preds_by_id[iid] for iid in ordered_ids]
    gts = [gts_by_id[iid] for iid in ordered_ids]

    m_all = compute_map_metrics(preds, gts, num_classes=len(class_names))
    m_all.update(
        compute_detection_classification_metrics(
            preds,
            gts,
            num_classes=len(class_names),
            class_names=class_names,
            iou_threshold=0.50,
            conf_threshold=0.25,
        )
    )
    m_all.pop("confusion_matrix", None)
    m_all.pop("confusion_matrix_labels", None)
    m_all["frames"] = len(ordered_ids)
    m_all["gt_boxes"] = int(sum(len(g["labels"]) for g in gts))

    # Main classes (exclude light, sign)
    excluded = {c.strip().lower() for c in exclude_classes}
    kept_pairs = [
        (idx + 1, name)
        for idx, name in enumerate(class_names)
        if name.strip().lower() not in excluded
    ]
    remap = {old_id: new_idx + 1 for new_idx, (old_id, _) in enumerate(kept_pairs)}
    kept_names = [name for _, name in kept_pairs]

    def _filter(records: Sequence[Dict[str, np.ndarray]], has_scores: bool) -> List[Dict[str, np.ndarray]]:
        out = []
        for rec in records:
            labels = rec["labels"]
            mask = np.isin(labels, list(remap.keys()))
            new_labels = np.array([remap[int(l)] for l in labels[mask]], dtype=labels.dtype)
            item = {"boxes": rec["boxes"][mask], "labels": new_labels}
            if has_scores:
                item["scores"] = rec["scores"][mask]
            out.append(item)
        return out

    f_preds = _filter(preds, has_scores=True)
    f_gts = _filter(gts, has_scores=False)
    m_main = compute_map_metrics(f_preds, f_gts, num_classes=len(kept_names))
    m_main.update(
        compute_detection_classification_metrics(
            f_preds,
            f_gts,
            num_classes=len(kept_names),
            class_names=kept_names,
            iou_threshold=0.50,
            conf_threshold=0.25,
        )
    )
    m_main.pop("confusion_matrix", None)
    m_main.pop("confusion_matrix_labels", None)
    m_main["frames"] = len(ordered_ids)
    m_main["gt_boxes"] = int(sum(len(g["labels"]) for g in f_gts))

    return {"all_8": m_all, "main_6": m_main}


def save_dr_distribution_plot(
    dr_rows: Sequence[Dict[str, Any]],
    cutoffs: Dict[str, float],
    out_path: Path,
) -> None:
    dr_full = [r["dr_full"] for r in dr_rows]
    dr_bits = [r["dr_bits"] for r in dr_rows]
    dr_robust = [r["dr_robust"] for r in dr_rows]
    hotspot = [min(r["hotspot_ratio"], np.percentile([x["hotspot_ratio"] for x in dr_rows], 99)) for r in dr_rows]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.0))
    axes[0].hist(dr_full, bins=40, color="#2b6cb0", alpha=0.85)
    axes[0].axvline(cutoffs["dr_full_p50"], color="gray", ls="--", label=f"P50={cutoffs['dr_full_p50']:.0f}")
    axes[0].axvline(cutoffs["dr_full_p80"], color="orange", ls="--", label=f"P80={cutoffs['dr_full_p80']:.0f}")
    axes[0].axvline(cutoffs["dr_full_p90"], color="red", ls="--", label=f"P90={cutoffs['dr_full_p90']:.0f}")
    axes[0].set_title("Full DR (max - min DN)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].hist(dr_bits, bins=30, color="#2f855a", alpha=0.85)
    axes[1].axvline(8.0, color="red", ls="--", label="8-bit tavanı (256)")
    axes[1].set_title("Effective Bit Depth log2(DR+1)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].hist(dr_robust, bins=40, color="#6b46c1", alpha=0.85)
    axes[2].axvline(cutoffs["dr_robust_p80"], color="orange", ls="--", label=f"P80={cutoffs['dr_robust_p80']:.0f}")
    axes[2].set_title("Robust DR (P99.5 - P0.5)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    axes[3].hist(hotspot, bins=40, color="#c53030", alpha=0.85)
    axes[3].axvline(cutoffs["hotspot_ratio_p80"], color="orange", ls="--", label=f"P80={cutoffs['hotspot_ratio_p80']:.2f}")
    axes[3].axvline(cutoffs["hotspot_ratio_p90"], color="black", ls="--", label=f"P90={cutoffs['hotspot_ratio_p90']:.2f}")
    axes[3].set_title("Hotspot Ratio (max-P99)/(P99-P1)")
    axes[3].legend(fontsize=8)
    axes[3].grid(alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_slice_comparison_plot(
    results: Dict[str, Dict[str, Any]],
    variants: Sequence[str],
    slice_order: Sequence[str],
    tag: str,
    out_path: Path,
) -> None:
    colors = {"8bit_jpg": "#718096", "8bit_minmax": "#3182ce", "hdr_irnet": "#e53e3e"}
    x = np.arange(len(slice_order))
    width = 0.25

    fig, axes = plt.subplots(2, 3, figsize=(18, 8.5), sharex=True)
    specs = [
        ("all_8", "mAP@0.5", "All 8 Classes — mAP@0.5"),
        ("all_8", "mAP@0.5:0.95", "All 8 Classes — mAP@0.5:0.95"),
        ("all_8", "f1_score", "All 8 Classes — F1"),
        ("main_6", "mAP@0.5", "Main 6 Classes — mAP@0.5"),
        ("main_6", "mAP@0.5:0.95", "Main 6 Classes — mAP@0.5:0.95"),
        ("main_6", "f1_score", "Main 6 Classes — F1"),
    ]
    for ax, (grp, metric_key, title) in zip(axes.flat, specs):
        for i, v in enumerate(variants):
            vals = [results[s][v][grp][metric_key] for s in slice_order]
            offset = (i - (len(variants) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width=width, label=v, color=colors.get(v, None), alpha=0.9)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0.0, min(1.0, max(0.75, ax.get_ylim()[1] + 0.08)))
        ax.grid(axis="y", alpha=0.25)
        ax.set_xticks(x)
        ax.set_xticklabels(slice_order, rotation=28, ha="right", fontsize=8.5)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(f"TermalHDR Dynamic-Range Slice Evaluation ({tag} checkpoints)", fontsize=13, y=0.995)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def save_visual_examples(
    dr_rows: Sequence[Dict[str, Any]],
    val_ds_map: Dict[str, torch.utils.data.Dataset],
    val_id_to_pos: Dict[str, Dict[int, int]],
    preds_map: Dict[str, Dict[int, Dict[str, np.ndarray]]],
    gts_map: Dict[int, Dict[str, np.ndarray]],
    hdr_model: Optional[torch.nn.Module],
    class_names: Sequence[str],
    device: torch.device,
    out_path: Path,
    conf_thr: float = 0.35,
) -> None:
    """Plot 2 highest-DR + 2 highest-hotspot frames with GT vs model detections."""
    variants_order = [v for v in ("8bit_jpg", "8bit_minmax", "hdr_irnet") if v in val_ds_map]
    eligible = [
        r for r in dr_rows
        if r["image_id"] in gts_map and all(r["image_id"] in val_id_to_pos[v] for v in variants_order)
    ]
    by_dr = sorted(eligible, key=lambda r: r["dr_full"], reverse=True)
    by_hot = sorted(eligible, key=lambda r: r["hotspot_ratio"], reverse=True)

    picked: List[Tuple[str, Dict[str, Any]]] = []
    seen: set = set()
    for r in by_dr:
        if r["num_gt_boxes"] >= 3 and r["image_id"] not in seen:
            picked.append(("High-DR", r))
            seen.add(r["image_id"])
            if len(picked) == 2:
                break
    for r in by_hot:
        if r["num_gt_boxes"] >= 3 and r["image_id"] not in seen:
            picked.append(("Hotspot", r))
            seen.add(r["image_id"])
            if len(picked) == 4:
                break

    if not picked:
        return

    fig, axes = plt.subplots(
        len(picked),
        len(variants_order),
        figsize=(6.0 * len(variants_order), 4.4 * len(picked)),
        squeeze=False,
    )

    for row_idx, (kind, r) in enumerate(picked):
        iid = r["image_id"]
        gt = gts_map[iid]
        for col_idx, v in enumerate(variants_order):
            ax = axes[row_idx, col_idx]
            pos = val_id_to_pos[v][iid]
            img_t, _ = val_ds_map[v][pos]
            if v == "hdr_irnet" and hdr_model is not None:
                pseudo = hdr_model.encode_pseudo_rgb([img_t.to(device)])[0].detach().cpu().numpy()
                img_np = np.clip(pseudo.transpose(1, 2, 0), 0.0, 1.0)
            else:
                img_np = np.clip(img_t.numpy().transpose(1, 2, 0), 0.0, 1.0)
            ax.imshow(img_np)

            # GT boxes (green dashed)
            for box in gt["boxes"]:
                x1, y1, x2, y2 = box
                ax.add_patch(
                    patches.Rectangle(
                        (x1, y1), x2 - x1, y2 - y1, linewidth=1.2, edgecolor="#00ff88", facecolor="none", linestyle="--"
                    )
                )
            # Predicted boxes (red/yellow solid)
            pr = preds_map[v][iid]
            keep = pr["scores"] >= conf_thr
            n_pred = int(keep.sum())
            for box, lbl, sc in zip(pr["boxes"][keep], pr["labels"][keep], pr["scores"][keep]):
                x1, y1, x2, y2 = box
                cname = class_names[int(lbl) - 1] if 1 <= int(lbl) <= len(class_names) else str(lbl)
                ax.add_patch(
                    patches.Rectangle(
                        (x1, y1), x2 - x1, y2 - y1, linewidth=1.3, edgecolor="#ff3b30", facecolor="none"
                    )
                )
                ax.text(
                    x1, max(y1 - 2, 6), f"{cname}:{sc:.2f}",
                    color="white", fontsize=6.5,
                    bbox=dict(facecolor="#ff3b30", alpha=0.65, pad=0.8, edgecolor="none"),
                )

            if col_idx == 0:
                ax.set_ylabel(
                    f"[{kind}] id={iid}\nDR={r['dr_full']:.0f} ({r['dr_bits']:.1f}b)\nHot={r['hotspot_ratio']:.2f} | GT={len(gt['boxes'])}",
                    fontsize=8.5,
                )
            ax.set_title(f"{v} (pred={n_pred}, GT={len(gt['boxes'])})", fontsize=9.5)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Green dashed = GT | Red solid = Predictions (conf >= 0.35)", fontsize=11, y=0.995)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def format_markdown_summary(
    results: Dict[str, Dict[str, Any]],
    variants: Sequence[str],
    slice_order: Sequence[str],
    cutoffs: Dict[str, float],
    tag: str,
    eval_split: str = "val",
) -> str:
    lines = [
        f"# TermalHDR High-DR Alt-Küme Değerlendirmesi (`*_{tag}.pt`, split=`{eval_split}`)",
        "",
        f"## Dinamik Aralık Eşikleri (16-bit `{eval_split}` Seti)",
        f"- `dr_full = max - min`: P50=`{cutoffs['dr_full_p50']:.0f}`, P80 (Top %20)=`{cutoffs['dr_full_p80']:.0f}`, P90 (Top %10)=`{cutoffs['dr_full_p90']:.0f}` DN",
        f"- `dr_robust = P99.5 - P0.5`: P80 (Top %20)=`{cutoffs['dr_robust_p80']:.0f}` DN",
        f"- `hotspot_ratio = (max - P99)/(P99 - P1)`: P80 (Top %20)=`{cutoffs['hotspot_ratio_p80']:.3f}`, P90 (Top %10)=`{cutoffs['hotspot_ratio_p90']:.3f}`",
        "",
    ]

    for grp, grp_title in [("all_8", "Tüm 8 Sınıf"), ("main_6", "Ana 6 Sınıf (light, sign hariç)")]:
        lines.extend([
            f"## {grp_title}",
            "| Dilim | Kare | GT Kutu | `8bit_jpg` mAP@0.5 / F1 | `8bit_minmax` mAP@0.5 / F1 | `hdr_irnet` mAP@0.5 / F1 | `Δ mAP@0.5` (HDR-MinMax) | `Δ mAP@0.5:0.95` (HDR-MinMax) | `Δ F1` (HDR-MinMax) |",
            "| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |",
        ])
        for s in slice_order:
            s_res = results[s]
            ref_v = variants[0]
            frames = s_res[ref_v][grp]["frames"]
            gt_boxes = s_res[ref_v][grp]["gt_boxes"]

            def _cell(v: str) -> str:
                if v not in s_res:
                    return "-"
                m = s_res[v][grp]
                return f"`{m['mAP@0.5']:.4f}` / `{m['f1_score']:.4f}`"

            if "hdr_irnet" in s_res and "8bit_minmax" in s_res:
                mh = s_res["hdr_irnet"][grp]
                mm = s_res["8bit_minmax"][grp]
                d_map50 = f"{mh['mAP@0.5'] - mm['mAP@0.5']:+.4f}"
                d_map95 = f"{mh['mAP@0.5:0.95'] - mm['mAP@0.5:0.95']:+.4f}"
                d_f1 = f"{mh['f1_score'] - mm['f1_score']:+.4f}"
            else:
                d_map50 = d_map95 = d_f1 = "-"

            lines.append(
                f"| `{s}` | {frames} | {gt_boxes} | {_cell('8bit_jpg')} | {_cell('8bit_minmax')} | {_cell('hdr_irnet')} | {d_map50} | {d_map95} | {d_f1} |"
            )
        lines.append("")

        # mAP@0.5:0.95 dedicated mini-table
        lines.extend([
            f"### {grp_title} — `mAP@0.5:0.95` Detayı",
            "| Dilim | `8bit_jpg` | `8bit_minmax` | `hdr_irnet` | Lider |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ])
        for s in slice_order:
            s_res = results[s]
            vals = {v: s_res[v][grp]["mAP@0.5:0.95"] for v in variants if v in s_res}
            leader = max(vals, key=vals.get) if vals else "-"
            lines.append(
                f"| `{s}` | {vals.get('8bit_jpg', 0.0):.4f} | {vals.get('8bit_minmax', 0.0):.4f} | {vals.get('hdr_irnet', 0.0):.4f} | **{leader}** |"
            )
        lines.append("")

    # Per-class F1 breakdown on high_dr_top20 and hotspot_top20
    for focus_slice in ("high_dr_top20", "hotspot_top20"):
        if focus_slice not in results:
            continue
        lines.extend([
            f"## Sınıf Bazlı F1 — `{focus_slice}`",
            "| Sınıf | `8bit_jpg` F1 | `8bit_minmax` F1 | `hdr_irnet` F1 | `Δ` (HDR-MinMax) | Destek (GT) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        ref_pc = results[focus_slice][variants[0]]["all_8"]["per_class"]
        for cname in ref_pc.keys():
            f_jpg = results[focus_slice].get("8bit_jpg", {}).get("all_8", {}).get("per_class", {}).get(cname, {}).get("f1", 0.0)
            f_mm = results[focus_slice].get("8bit_minmax", {}).get("all_8", {}).get("per_class", {}).get(cname, {}).get("f1", 0.0)
            f_hdr = results[focus_slice].get("hdr_irnet", {}).get("all_8", {}).get("per_class", {}).get(cname, {}).get("f1", 0.0)
            sup = ref_pc[cname]["support"]
            lines.append(
                f"| `{cname}` | {f_jpg:.4f} | {f_mm:.4f} | {f_hdr:.4f} | {f_hdr - f_mm:+.4f} | {sup} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_high_dr_eval(
    *,
    dataset_root: Path,
    ckpt_dir: Path,
    out_dir: Path,
    config_path: Path,
    variants: Sequence[str] = ("8bit_jpg", "8bit_minmax", "hdr_irnet"),
    ckpt_tags: Sequence[str] = ("last", "best"),
    batch_size: int = 16,
    max_val: Optional[int] = None,
    baseline_ckpt_dir: Optional[Path] = None,
    split_mode: str = "sequence",
    eval_split: str = "auto",
    skip_empty: bool = False,
) -> None:
    if eval_split == "test" and skip_empty:
        raise ValueError("skip_empty=True is forbidden when eval_split='test'; all 3,749 frames must be evaluated.")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    proj_cfg = cfg.get("project", {})
    data_cfg = cfg.get("data", {})
    det_cfg = cfg.get("detector", {})
    hdr_cfg = cfg.get("hdr_layer", {})

    seed = int(proj_cfg.get("seed", 42))
    target_classes = data_cfg.get("target_classes")
    backbone_name = det_cfg.get("backbone", "fasterrcnn_resnet50_fpn_v2")
    freeze_backbone = bool(det_cfg.get("freeze_backbone", False))
    trainable_backbone_layers = int(det_cfg.get("trainable_backbone_layers", 5))
    min_size = int(det_cfg.get("min_size", 640))
    max_size = int(det_cfg.get("max_size", 800))

    splits = discover_flir_splits(dataset_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Device={device} | eval_split={eval_split} | ckpt_dir={ckpt_dir} | out_dir={out_dir}")
    print("[INFO] 16-bit değerlendirme seti dinamik aralık istatistikleri hesaplanıyor...")

    val_ds_map, val_samples_map, class_names = _build_aligned_val_datasets(
        splits,
        variants,
        target_classes,
        seed,
        max_val=max_val,
        split_mode=split_mode,
        eval_split=eval_split,
        skip_empty=skip_empty,
    )
    val_id_to_pos: Dict[str, Dict[int, int]] = {
        v: {int(s["image_id"]): idx for idx, s in enumerate(samples)}
        for v, samples in val_samples_map.items()
        if not v.startswith("_")
    }

    # Ensure we always compute DR stats from 16bit samples
    val_16_samples = val_samples_map.get("hdr_irnet") or val_samples_map["_16bit_ref"]
    expected_ids = {int(s["image_id"]) for s in val_16_samples}
    id_to_seq = {
        int(s["image_id"]): extract_video_sequence_id(str(s.get("file_name", "")))
        for s in val_16_samples
    }
    n_empty_frames = sum(1 for s in val_16_samples if len(s.get("objects", [])) == 0)
    print(
        f"[INFO] Split='{eval_split}' (skip_empty={skip_empty}): {len(expected_ids)} kare "
        f"({n_empty_frames} boş kare, {len(set(id_to_seq.values()))} video sekansı)"
    )
    if eval_split == "test":
        assert len(expected_ids) == 3749 and len(set(id_to_seq.values())) == 8, (
            f"Official video_thermal_test integrity check failed: expected 3749 frames and 8 videos, "
            f"got {len(expected_ids)} frames and {len(set(id_to_seq.values()))} videos."
        )

    dr_rows = compute_val_dr_stats(val_16_samples)
    slices, cutoffs = build_dr_slices(dr_rows)
    slice_order = [
        "all_val",
        "normal_dr_bottom50",
        "high_dr_top20",
        "high_dr_top10",
        "robust_hdr_top20",
        "hotspot_top20",
        "hotspot_top10",
    ]

    # Save val_dr_stats.csv & distribution plot
    csv_path = out_dir / "val_dr_stats.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dr_rows[0].keys()))
        writer.writeheader()
        writer.writerows(dr_rows)
    save_dr_distribution_plot(dr_rows, cutoffs, out_dir / "dr_distribution.png")
    print(f"[OK] {len(dr_rows)} val karesi tarandı -> {csv_path.name}, dr_distribution.png")
    for s in slice_order:
        print(f"     slice={s:<20s} -> {len(slices[s]):4d} kare")

    for tag in ckpt_tags:
        print(f"\n==================== CHECKPOINT: *_{tag}.pt ====================")
        preds_map: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
        gts_ref: Dict[int, Dict[str, np.ndarray]] = {}
        fps_map: Dict[str, float] = {}
        hdr_model_for_vis: Optional[torch.nn.Module] = None

        for v in variants:
            ckpt_path = ckpt_dir / f"{v}_{tag}.pt"
            if not ckpt_path.exists() and v != "hdr_irnet" and baseline_ckpt_dir is not None:
                alt = baseline_ckpt_dir / f"{v}_{tag}.pt"
                if alt.exists():
                    ckpt_path = alt
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint bulunamadı: {ckpt_path} (baseline_ckpt_dir={baseline_ckpt_dir})"
                )

            ckpt_sha256 = _sha256_file(ckpt_path)
            cache_meta = {
                "eval_split": eval_split,
                "ckpt_sha256": ckpt_sha256,
                "skip_empty": bool(skip_empty),
                "n_frames": len(expected_ids),
            }
            pred_cache_path = out_dir / f"_preds_cache_{v}_{tag}.pt"
            model, _ = build_detector_experiment(
                variant=v,
                num_classes=len(class_names),
                backbone_name=backbone_name,
                pretrained_backbone=False,
                freeze_backbone=freeze_backbone,
                trainable_backbone_layers=trainable_backbone_layers,
                min_size=min_size,
                max_size=max_size,
                hdr_kwargs=hdr_cfg,
            )
            state = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(state)
            model.to(device)

            cache_valid = False
            if pred_cache_path.exists():
                cached = torch.load(pred_cache_path, map_location="cpu", weights_only=False)
                c_preds = cached.get("preds_by_id", {}) if isinstance(cached, dict) else {}
                c_gts = cached.get("gts_by_id", {}) if isinstance(cached, dict) else {}
                c_meta = cached.get("meta") if isinstance(cached, dict) else None
                if (
                    isinstance(c_meta, dict)
                    and set(c_preds.keys()) == expected_ids
                    and set(c_gts.keys()) == expected_ids
                    and c_meta.get("eval_split") == eval_split
                    and c_meta.get("ckpt_sha256") == ckpt_sha256
                    and c_meta.get("skip_empty") is bool(skip_empty)
                ):
                    preds_by_id = c_preds
                    gts_by_id = c_gts
                    fps = float(cached["fps"])
                    cache_valid = True
                    print(
                        f"  [{v}_{tag}] önbellekten yüklendi (sha256={ckpt_sha256[:12]}): "
                        f"{len(preds_by_id)} kare | {fps:.1f} FPS",
                        flush=True,
                    )
                else:
                    print(
                        f"  [WARN] [{v}_{tag}] önbellek meta/ID uyuşmazlığı, yeniden hesaplanıyor...",
                        flush=True,
                    )

            if not cache_valid:
                t0 = time.perf_counter()
                preds_by_id, gts_by_id, fps = collect_predictions(
                    model,
                    val_ds_map[v],
                    val_samples_map[v],
                    device=device,
                    batch_size=batch_size,
                )
                torch.save(
                    {"preds_by_id": preds_by_id, "gts_by_id": gts_by_id, "fps": fps, "meta": cache_meta},
                    pred_cache_path,
                )
                print(
                    f"  [{v}_{tag}] inference bitti (sha256={ckpt_sha256[:12]}): "
                    f"{len(preds_by_id)} kare | {fps:.1f} FPS ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

            preds_map[v] = preds_by_id
            gts_ref = gts_by_id
            fps_map[v] = fps

            if v == "hdr_irnet":
                hdr_model_for_vis = model
            else:
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        slice_results: Dict[str, Dict[str, Any]] = {}
        for s in slice_order:
            slice_results[s] = {}
            for v in variants:
                slice_results[s][v] = score_slice(
                    preds_map[v], gts_ref, slices[s], class_names=class_names
                )
                slice_results[s][v]["fps"] = round(fps_map[v], 2)

        payload = {
            "checkpoint_tag": tag,
            "variants": list(variants),
            "classes": class_names,
            "cutoffs": cutoffs,
            "slices": slice_results,
        }
        (out_dir / f"high_dr_results_{tag}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        summary_md = format_markdown_summary(
            slice_results, variants, slice_order, cutoffs, tag, eval_split=eval_split
        )
        (out_dir / f"high_dr_summary_{tag}.md").write_text(summary_md, encoding="utf-8")
        save_slice_comparison_plot(
            slice_results, variants, slice_order, tag, out_dir / f"high_dr_comparison_{tag}.png"
        )
        save_visual_examples(
            dr_rows,
            val_ds_map,
            val_id_to_pos,
            preds_map,
            gts_ref,
            hdr_model_for_vis,
            class_names,
            device,
            out_dir / f"high_dr_visual_examples_{tag}.png",
        )
        if hdr_model_for_vis is not None:
            del hdr_model_for_vis
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print("\n" + summary_md)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="High-DR & Hotspot slice evaluation for TermalHDR checkpoints")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--root", type=Path, default=None, help="FLIR dataset root")
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="Directory with {variant}_{tag}.pt checkpoints")
    parser.add_argument(
        "--baseline-ckpt-dir",
        type=Path,
        default=None,
        help="Optional fallback directory for reusable 8bit_* baseline checkpoints",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: <ckpt-dir>/high_dr_eval)")
    parser.add_argument("--variants", nargs="+", default=["8bit_jpg", "8bit_minmax", "hdr_irnet"])
    parser.add_argument(
        "--tags",
        nargs="+",
        default=["last", "best"],
        choices=["last", "best", "best_lrp", "best_molrp"],
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default="auto",
        choices=["auto", "val", "test", "train_holdout"],
        help="Evaluation split ('val' for official images_thermal_val, 'test' for video_thermal_test)",
    )
    parser.add_argument("--split-mode", type=str, default="sequence", choices=["sequence", "frame"])
    parser.add_argument("--skip-empty", action="store_true", help="Skip 0-GT frames (default False: keep empty frames)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-val", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    dataset_root = args.root or Path(cfg.get("data", {}).get("dataset_root", "data/FLIR_ADAS_v2"))
    out_dir = args.out or (args.ckpt_dir / "high_dr_eval")

    run_high_dr_eval(
        dataset_root=dataset_root,
        ckpt_dir=args.ckpt_dir,
        out_dir=out_dir,
        config_path=args.config,
        variants=args.variants,
        ckpt_tags=args.tags,
        batch_size=args.batch_size,
        max_val=args.max_val,
        baseline_ckpt_dir=args.baseline_ckpt_dir,
        split_mode=args.split_mode,
        eval_split=args.eval_split,
        skip_empty=bool(args.skip_empty),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
