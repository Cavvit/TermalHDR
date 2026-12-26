"""Paired video-cluster bootstrap (95% CI) and exact cluster permutation test for mAP@0.5:0.95 & mAP@0.5.

Operates directly on saved `predictions_cache/*.pt` files produced by `eval_literature_final.py --stage-a-only`
and the corresponding FLIR COCO JSON (`video_thermal_test/coco.json` or `images_thermal_val/coco.json`).

Fast precomputation:
    Matches predictions against GT once per (video, class, IoU threshold in 0.50:0.05:0.95), then resamples
    whole video clusters (B=2000 bootstrap + exact 2^n cluster permutation for n <= 18).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from termalhdr.eval.metrics import _box_iou_np  # noqa: E402
from train_compare import extract_video_sequence_id  # noqa: E402

IOU_THRESHOLDS = np.round(np.arange(0.50, 0.96, 0.05), 2)
RECALL_GRID = np.linspace(0.0, 1.0, 101)


def _match_video_class_all_ious(
    preds_vid: Sequence[Dict[str, np.ndarray]],
    gts_vid: Sequence[Dict[str, np.ndarray]],
    num_classes: int,
) -> Tuple[List[List[Tuple[np.ndarray, np.ndarray]]], np.ndarray]:
    """Precompute per-class (scores[N], tp[N, 10]) and gt_count[C] for one video.

    Uses exact COCO masked greedy matching (~matched) per image and IoU threshold.
    """
    n_t = len(IOU_THRESHOLDS)
    gt_counts = np.zeros(num_classes, dtype=np.int64)
    per_cls_scores: List[List[np.ndarray]] = [[] for _ in range(num_classes)]
    per_cls_tp: List[List[np.ndarray]] = [[] for _ in range(num_classes)]

    for pred, gt in zip(preds_vid, gts_vid):
        p_boxes = np.asarray(pred["boxes"], dtype=np.float32)
        p_scores = np.asarray(pred["scores"], dtype=np.float32)
        p_labels = np.asarray(pred["labels"], dtype=np.int64)
        g_boxes = np.asarray(gt["boxes"], dtype=np.float32)
        g_labels = np.asarray(gt["labels"], dtype=np.int64)

        for c in range(1, num_classes + 1):
            c_idx = c - 1
            gmask = g_labels == c
            gb = g_boxes[gmask]
            n_g = len(gb)
            gt_counts[c_idx] += n_g

            pmask = p_labels == c
            if not np.any(pmask):
                continue
            pb = p_boxes[pmask]
            ps = p_scores[pmask]
            order = np.argsort(-ps, kind="mergesort")
            pb = pb[order]
            ps = ps[order]
            tp_mat = np.zeros((len(ps), n_t), dtype=np.uint8)

            if n_g > 0:
                ious = _box_iou_np(pb, gb)  # [N_p, N_g]
                for ti, thr in enumerate(IOU_THRESHOLDS):
                    matched = np.zeros(n_g, dtype=bool)
                    for pi in range(len(ps)):
                        row = np.where(matched, -1.0, ious[pi])
                        best_j = int(np.argmax(row))
                        if row[best_j] >= float(thr):
                            tp_mat[pi, ti] = 1
                            matched[best_j] = True

            per_cls_scores[c_idx].append(ps)
            per_cls_tp[c_idx].append(tp_mat)

    out_cls: List[Tuple[np.ndarray, np.ndarray]] = []
    for c_idx in range(num_classes):
        if per_cls_scores[c_idx]:
            sc = np.concatenate(per_cls_scores[c_idx], axis=0)
            tp = np.concatenate(per_cls_tp[c_idx], axis=0)
            order = np.argsort(-sc, kind="mergesort")
            out_cls.append((sc[order], tp[order]))
        else:
            out_cls.append((np.zeros((0,), dtype=np.float32), np.zeros((0, n_t), dtype=np.uint8)))
    return out_cls, gt_counts


def _ap101_from_sorted_tp(tp_col: np.ndarray, total_gt: int, weights: np.ndarray | None = None) -> float:
    if total_gt <= 0:
        return float("nan")
    if len(tp_col) == 0:
        return 0.0
    if weights is None:
        tp_f = tp_col.astype(np.float64)
        fp_f = 1.0 - tp_f
    else:
        tp_f = tp_col.astype(np.float64) * weights
        fp_f = (1.0 - tp_col.astype(np.float64)) * weights
    cum_tp = np.cumsum(tp_f)
    cum_fp = np.cumsum(fp_f)
    rec = cum_tp / float(total_gt)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    # Monotone precision envelope
    mprec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, RECALL_GRID, side="left")
    ap = float(np.mean(np.where(idx < len(mprec), mprec[np.minimum(idx, len(mprec) - 1)], 0.0)))
    return ap


def _eval_weighted_videos(
    vid_cls_data: Sequence[Sequence[Tuple[np.ndarray, np.ndarray]]],
    vid_gt_counts: np.ndarray,
    vid_weights: np.ndarray,
) -> Tuple[float, float]:
    """Compute (mAP@0.5_pct, mAP@0.5:0.95_pct) for integer video multiplicities `vid_weights`."""
    n_v, num_classes = vid_gt_counts.shape
    n_t = len(IOU_THRESHOLDS)
    active = [v for v in range(n_v) if vid_weights[v] > 0]
    if not active:
        return 0.0, 0.0

    ap50_list: List[float] = []
    ap5095_list: List[float] = []
    for c_idx in range(num_classes):
        tot_gt = int(sum(int(vid_gt_counts[v, c_idx]) * int(vid_weights[v]) for v in active))
        if tot_gt <= 0:
            continue
        sc_parts = []
        tp_parts = []
        wt_parts = []
        for v in active:
            sc, tp = vid_cls_data[v][c_idx]
            if len(sc) == 0:
                continue
            sc_parts.append(sc)
            tp_parts.append(tp)
            wt_parts.append(np.full(len(sc), float(vid_weights[v]), dtype=np.float64))
        if not sc_parts:
            ap50_list.append(0.0)
            ap5095_list.append(0.0)
            continue
        sc_all = np.concatenate(sc_parts, axis=0)
        tp_all = np.concatenate(tp_parts, axis=0)
        wt_all = np.concatenate(wt_parts, axis=0)
        order = np.argsort(-sc_all, kind="mergesort")
        tp_all = tp_all[order]
        wt_all = wt_all[order]
        aps = [_ap101_from_sorted_tp(tp_all[:, ti], tot_gt, wt_all) for ti in range(n_t)]
        ap50_list.append(aps[0])
        ap5095_list.append(float(np.mean(aps)))

    map50 = 100.0 * float(np.mean(ap50_list)) if ap50_list else 0.0
    map5095 = 100.0 * float(np.mean(ap5095_list)) if ap5095_list else 0.0
    return map50, map5095


def run_video_map_bootstrap(
    preds_a: Dict[int, Dict[str, np.ndarray]],
    preds_b: Dict[int, Dict[str, np.ndarray]],
    gts: Dict[int, Dict[str, np.ndarray]],
    id_to_seq: Dict[int, str],
    *,
    num_classes: int = 8,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired video-cluster bootstrap (95% CI) + exact/MC paired cluster permutation for mAP50 and mAP50:95."""
    common_ids = sorted(set(preds_a.keys()) & set(preds_b.keys()) & set(gts.keys()) & set(id_to_seq.keys()))
    seq_to_ids: Dict[str, List[int]] = {}
    for iid in common_ids:
        seq_to_ids.setdefault(id_to_seq[iid], []).append(iid)
    video_ids = sorted(seq_to_ids.keys())
    n_v = len(video_ids)
    if n_v < 2:
        raise ValueError(f"Need >= 2 videos for cluster bootstrap, got {n_v}")

    vid_a: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    vid_b: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    vid_gt = np.zeros((n_v, num_classes), dtype=np.int64)
    per_video_diffs_50: List[float] = []
    per_video_diffs_95: List[float] = []

    for vi, vid in enumerate(video_ids):
        v_ids = seq_to_ids[vid]
        g_v = [gts[i] for i in v_ids]
        pa_v = [preds_a[i] for i in v_ids]
        pb_v = [preds_b[i] for i in v_ids]
        cls_a, gc = _match_video_class_all_ious(pa_v, g_v, num_classes)
        cls_b, _ = _match_video_class_all_ious(pb_v, g_v, num_classes)
        vid_a.append(cls_a)
        vid_b.append(cls_b)
        vid_gt[vi] = gc

        w_one = np.zeros(n_v, dtype=np.int64)
        w_one[vi] = 1
        a50, a95 = _eval_weighted_videos(vid_a[: vi + 1], vid_gt[: vi + 1], w_one[: vi + 1])
        b50, b95 = _eval_weighted_videos(vid_b[: vi + 1], vid_gt[: vi + 1], w_one[: vi + 1])
        per_video_diffs_50.append(a50 - b50)
        per_video_diffs_95.append(a95 - b95)

    w_all = np.ones(n_v, dtype=np.int64)
    obs_a50, obs_a95 = _eval_weighted_videos(vid_a, vid_gt, w_all)
    obs_b50, obs_b95 = _eval_weighted_videos(vid_b, vid_gt, w_all)
    obs_d50 = obs_a50 - obs_b50
    obs_d95 = obs_a95 - obs_b95

    # LOVO range
    lovo_d50: List[float] = []
    lovo_d95: List[float] = []
    for drop_i in range(n_v):
        w_lovo = np.ones(n_v, dtype=np.int64)
        w_lovo[drop_i] = 0
        la50, la95 = _eval_weighted_videos(vid_a, vid_gt, w_lovo)
        lb50, lb95 = _eval_weighted_videos(vid_b, vid_gt, w_lovo)
        lovo_d50.append(la50 - lb50)
        lovo_d95.append(la95 - lb95)

    # Paired video-cluster bootstrap
    rng = np.random.default_rng(seed)
    boot_d50 = np.empty(n_boot, dtype=np.float64)
    boot_d95 = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        sampled = rng.integers(0, n_v, size=n_v)
        w = np.bincount(sampled, minlength=n_v)
        ba50, ba95 = _eval_weighted_videos(vid_a, vid_gt, w)
        bb50, bb95 = _eval_weighted_videos(vid_b, vid_gt, w)
        boot_d50[bi] = ba50 - bb50
        boot_d95[bi] = ba95 - bb95

    # Exact (n <= 12) or MC paired cluster permutation test under H0
    if n_v <= 12:
        n_perm = 1 << n_v
        p_method = "exact_cluster_permutation"
        swaps = [((mask >> np.arange(n_v)) & 1) == 1 for mask in range(n_perm)]
    else:
        n_perm = min(max(n_boot, 2000), 10000)
        p_method = "mc_cluster_permutation"
        perm_rng = np.random.default_rng(seed + 10007)
        swaps = [perm_rng.integers(0, 2, size=n_v) == 1 for _ in range(n_perm)]

    perm_d50 = np.empty(len(swaps), dtype=np.float64)
    perm_d95 = np.empty(len(swaps), dtype=np.float64)
    for pi, sw in enumerate(swaps):
        pa_swap = [vid_b[i] if sw[i] else vid_a[i] for i in range(n_v)]
        pb_swap = [vid_a[i] if sw[i] else vid_b[i] for i in range(n_v)]
        pa50, pa95 = _eval_weighted_videos(pa_swap, vid_gt, w_all)
        pb50, pb95 = _eval_weighted_videos(pb_swap, vid_gt, w_all)
        perm_d50[pi] = pa50 - pb50
        perm_d95[pi] = pa95 - pb95

    def _pack(obs_a: float, obs_b: float, obs_d: float, b_dist: np.ndarray, p_dist: np.ndarray, pv_d: List[float], lovo: List[float]) -> Dict[str, Any]:
        lo, hi = float(np.percentile(b_dist, 2.5)), float(np.percentile(b_dist, 97.5))
        n_ext = int(np.sum(np.abs(p_dist) >= abs(obs_d) - 1e-12))
        pval = float(n_ext / float(len(p_dist))) if p_method == "exact_cluster_permutation" else float((n_ext + 1) / float(len(p_dist) + 1))
        decision = "A_superior" if lo > 0.0 else ("B_superior" if hi < 0.0 else "inconclusive_CI_includes_0")
        return {
            "model_a": round(obs_a, 3),
            "model_b": round(obs_b, 3),
            "diff": round(obs_d, 3),
            "ci95_lo": round(lo, 3),
            "ci95_hi": round(hi, 3),
            "p_value": round(pval, 4),
            "p_method": p_method,
            "decision": decision,
            "video_wins_a": int(sum(1 for x in pv_d if x > 1e-12)),
            "video_losses_a": int(sum(1 for x in pv_d if x < -1e-12)),
            "lovo_min_diff": round(float(min(lovo)), 3),
            "lovo_max_diff": round(float(max(lovo)), 3),
            "lovo_positive_folds": int(sum(1 for x in lovo if x > 0.0)),
        }

    return {
        "n_frames": len(common_ids),
        "n_videos": n_v,
        "n_boot": n_boot,
        "seed": seed,
        "mAP50_95": _pack(obs_a95, obs_b95, obs_d95, boot_d95, perm_d95, per_video_diffs_95, lovo_d95),
        "mAP50": _pack(obs_a50, obs_b50, obs_d50, boot_d50, perm_d50, per_video_diffs_50, lovo_d50),
    }


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Paired video-cluster bootstrap & exact permutation for mAP50:95.")
    parser.add_argument("--a", type=Path, required=True, help="Model A predictions_cache/*.pt")
    parser.add_argument("--b", type=Path, required=True, help="Model B predictions_cache/*.pt")
    parser.add_argument("--coco", type=Path, required=True, help="Path to split coco.json (for video sequence IDs)")
    parser.add_argument("--num-classes", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    coco = json.loads(args.coco.read_text(encoding="utf-8"))
    id_to_seq = {int(im["id"]): extract_video_sequence_id(str(im.get("file_name", ""))) for im in coco.get("images", [])}

    ca = torch.load(args.a, map_location="cpu", weights_only=False)
    cb = torch.load(args.b, map_location="cpu", weights_only=False)
    res = run_video_map_bootstrap(
        ca["preds_by_id"],
        cb["preds_by_id"],
        ca["gts_by_id"],
        id_to_seq,
        num_classes=args.num_classes,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    res["model_a_path"] = str(args.a)
    res["model_b_path"] = str(args.b)
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
