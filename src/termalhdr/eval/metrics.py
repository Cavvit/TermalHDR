"""Pure-PyTorch/NumPy detection evaluator (mAP@0.5, mAP@0.5:0.95, F1, Confusion Matrix, FPS)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader


def _box_iou_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between [N, 4] and [M, 4] xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
    return inter / union


def _compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO 101-point interpolated Average Precision."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    recall_levels = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(mrec, recall_levels, side="left")
    vals = np.array([mpre[i] if i < mpre.size else 0.0 for i in idx], dtype=np.float32)
    return float(vals.mean())


def compute_map_metrics(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    num_classes: int,
) -> Dict[str, float]:
    """Compute 101-point COCO-style mAP@0.5 and mAP@0.5:0.95 over predicted & GT boxes."""
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    aps_by_thr: List[List[float]] = [[] for _ in range(len(iou_thresholds))]

    for cls_id in range(1, num_classes + 1):
        gt_len_by_img: Dict[int, int] = {}
        iou_mat_by_img: Dict[int, np.ndarray] = {}
        total_gt = 0
        preds_for_cls: List[Tuple[float, int, int]] = []

        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            gt_mask = gt["labels"] == cls_id
            gt_boxes = gt["boxes"][gt_mask]
            n_g = len(gt_boxes)
            gt_len_by_img[img_idx] = n_g
            total_gt += n_g

            pred_mask = pred["labels"] == cls_id
            p_boxes = pred["boxes"][pred_mask]
            p_scores = pred["scores"][pred_mask]
            if len(p_boxes) > 0:
                if n_g > 0:
                    iou_mat_by_img[img_idx] = _box_iou_np(p_boxes, gt_boxes)
                for local_pi, score in enumerate(p_scores):
                    preds_for_cls.append((float(score), img_idx, local_pi))

        if total_gt == 0:
            continue

        if not preds_for_cls:
            for t_idx in range(len(iou_thresholds)):
                aps_by_thr[t_idx].append(0.0)
            continue

        preds_for_cls.sort(key=lambda x: x[0], reverse=True)
        n_preds = len(preds_for_cls)

        for t_idx, iou_thr in enumerate(iou_thresholds):
            matched_by_img = {
                img_idx: np.zeros(n_g, dtype=bool)
                for img_idx, n_g in gt_len_by_img.items()
                if n_g > 0
            }
            tp = np.zeros(n_preds, dtype=np.float32)
            fp = np.zeros(n_preds, dtype=np.float32)

            for i, (_, img_idx, local_pi) in enumerate(preds_for_cls):
                if gt_len_by_img[img_idx] == 0:
                    fp[i] = 1.0
                    continue
                matched = matched_by_img[img_idx]
                ious = iou_mat_by_img[img_idx][local_pi]
                ious_masked = np.where(matched, -1.0, ious)
                best_j = int(np.argmax(ious_masked))
                if ious_masked[best_j] >= iou_thr:
                    tp[i] = 1.0
                    matched[best_j] = True
                else:
                    fp[i] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / max(total_gt, 1)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            aps_by_thr[t_idx].append(_compute_ap_101(recalls, precisions))

    aps_per_iou = [float(np.mean(c_aps)) if c_aps else 0.0 for c_aps in aps_by_thr]
    return {
        "mAP@0.5": float(aps_per_iou[0]) if aps_per_iou else 0.0,
        "mAP@0.5:0.95": float(np.mean(aps_per_iou)) if aps_per_iou else 0.0,
        "evaluated_classes": len(aps_by_thr[0]),
    }


def compute_lrp_metrics(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    class_names: Sequence[str],
    *,
    iou_threshold: float = 0.50,
    fixed_conf: float = 0.50,
    vru_classes: Sequence[str] = ("person", "bike", "motor"),
) -> Dict[str, Any]:
    """Compute exact moLRP-Score, fixed-threshold uLRP@0.50, and VRU uLRP@0.50 (Oksuz et al., TPAMI 2021)."""
    num_classes = len(class_names)
    denom_tau = max(1.0 - iou_threshold, 1e-9)
    vru_set = {c.strip().lower() for c in vru_classes}

    olrp_vals: List[float] = []
    micro_tp = 0
    micro_fp = 0
    micro_fn = 0
    micro_loc_err = 0.0

    vru_tp = 0
    vru_fp = 0
    vru_fn = 0
    vru_loc_err = 0.0

    for c_idx in range(num_classes):
        cls_id = c_idx + 1
        c_name = class_names[c_idx]
        is_vru = c_name.strip().lower() in vru_set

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
            if is_vru:
                vru_fp += n_fp
            continue

        if not preds_cls:
            olrp_vals.append(1.0)
            micro_fn += total_gt
            if is_vru:
                vru_fn += total_gt
            continue

        preds_cls.sort(key=lambda x: x[0], reverse=True)
        n = len(preds_cls)
        scores_arr = np.empty(n, dtype=np.float64)
        is_tp = np.zeros(n, dtype=np.int32)
        loc_err = np.zeros(n, dtype=np.float64)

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

        k_fixed = int(np.sum(scores_arr >= fixed_conf))
        tp_f = int(is_tp[:k_fixed].sum()) if k_fixed > 0 else 0
        fp_f = k_fixed - tp_f
        fn_f = total_gt - tp_f
        loc_f = float(loc_err[:k_fixed].sum()) if k_fixed > 0 else 0.0

        micro_tp += tp_f
        micro_fp += fp_f
        micro_fn += fn_f
        micro_loc_err += loc_f

        if is_vru:
            vru_tp += tp_f
            vru_fp += fp_f
            vru_fn += fn_f
            vru_loc_err += loc_f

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
        olrp_vals.append(float(np.min(lrp_curve)))

    molrp = float(np.mean(olrp_vals)) if olrp_vals else 1.0

    def _micro_lrp(tp: int, fp: int, fn: int, loc_sum: float) -> float:
        z_m = tp + fp + fn
        if z_m == 0:
            return 0.0
        if tp == 0:
            return 1.0
        return float((loc_sum / denom_tau + fp + fn) / z_m)

    ulrp = _micro_lrp(micro_tp, micro_fp, micro_fn, micro_loc_err)
    vru_ulrp = _micro_lrp(vru_tp, vru_fp, vru_fn, vru_loc_err)

    return {
        "moLRP": round(molrp, 5),
        "moLRP_Score": round(100.0 * (1.0 - molrp), 3),
        "uLRP@0.50": round(ulrp, 5),
        "uLRP_Score@0.50": round(100.0 * (1.0 - ulrp), 3),
        "vru_uLRP_Score@0.50": round(100.0 * (1.0 - vru_ulrp), 3),
        "FP@0.50": int(micro_fp),
        "lrp_fixed_conf": round(float(fixed_conf), 4),
    }


def compute_detection_classification_metrics(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    num_classes: int,
    *,
    class_names: Optional[Sequence[str]] = None,
    iou_threshold: float = 0.50,
    conf_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Compute Precision, Recall, F1 (macro/micro/per-class) and (K+1)x(K+1) Confusion Matrix."""
    if class_names is not None and len(class_names) == num_classes:
        names = [str(n) for n in class_names]
    else:
        names = [f"class_{i}" for i in range(1, num_classes + 1)]
    labels = names + ["background"]

    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)
    bg_idx = num_classes

    for pred, gt in zip(predictions, ground_truths):
        gt_boxes = gt["boxes"]
        gt_labels = gt["labels"]
        matched_gt = np.zeros(len(gt_boxes), dtype=bool)

        scores = pred["scores"]
        keep = scores >= conf_threshold
        p_boxes = pred["boxes"][keep]
        p_labels = pred["labels"][keep]
        p_scores = scores[keep]

        order = np.argsort(-p_scores) if len(p_scores) > 0 else np.array([], dtype=np.int64)
        for idx in order:
            p_cls = int(p_labels[idx]) - 1
            if p_cls < 0 or p_cls >= num_classes:
                continue

            if len(gt_boxes) == 0:
                cm[bg_idx, p_cls] += 1
                continue

            ious = _box_iou_np(p_boxes[idx : idx + 1], gt_boxes)[0]
            # Prefer highest-IoU unmatched GT box
            ious_masked = np.where(matched_gt, -1.0, ious)
            best_j = int(np.argmax(ious_masked))
            if ious_masked[best_j] >= iou_threshold:
                gt_cls = int(gt_labels[best_j]) - 1
                if 0 <= gt_cls < num_classes:
                    cm[gt_cls, p_cls] += 1
                matched_gt[best_j] = True
            else:
                cm[bg_idx, p_cls] += 1

        for j, is_matched in enumerate(matched_gt):
            if not is_matched:
                gt_cls = int(gt_labels[j]) - 1
                if 0 <= gt_cls < num_classes:
                    cm[gt_cls, bg_idx] += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    macro_p: List[float] = []
    macro_r: List[float] = []
    macro_f1: List[float] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for c_idx, c_name in enumerate(names):
        tp = int(cm[c_idx, c_idx])
        fp = int(cm[:, c_idx].sum() - tp)
        fn = int(cm[c_idx, :].sum() - tp)
        support = int(cm[c_idx, :].sum())

        p = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        r = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

        per_class[c_name] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn
        if support > 0:
            macro_p.append(p)
            macro_r.append(r)
            macro_f1.append(f1)

    micro_p = float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    micro_r = float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = float(2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    return {
        "precision": float(np.mean(macro_p)) if macro_p else 0.0,
        "recall": float(np.mean(macro_r)) if macro_r else 0.0,
        "f1_score": float(np.mean(macro_f1)) if macro_f1 else 0.0,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "eval_conf_threshold": float(conf_threshold),
        "eval_iou_threshold": float(iou_threshold),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": labels,
    }


def save_confusion_matrix_plot(
    cm: Sequence[Sequence[int]],
    labels: Sequence[str],
    out_path: Path,
    *,
    title: str = "Detection Confusion Matrix",
) -> None:
    """Render and save a detection confusion matrix heatmap (counts + row-normalized %)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mat = np.asarray(cm, dtype=np.float32)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = np.divide(mat, np.maximum(row_sums, 1.0))

    n = len(labels)
    fig_size = max(6.5, 0.75 * n + 2.0)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Ratio")

    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=10)
    ax.set_ylabel("True Class", fontsize=10)
    ax.set_title(title, fontsize=11, pad=10)

    for i in range(n):
        for j in range(n):
            count = int(mat[i, j])
            ratio = norm[i, j]
            text_color = "white" if ratio > 0.55 else "black"
            cell_txt = f"{count}\n({ratio*100:.0f}%)" if row_sums[i, 0] > 0 else f"{count}"
            ax.text(j, i, cell_txt, ha="center", va="center", color=text_color, fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate_detector(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    *,
    score_threshold: float = 0.05,
    class_names: Optional[Sequence[str]] = None,
    conf_threshold: float = 0.25,
    lrp_conf_threshold: float = 0.50,
    iou_threshold: float = 0.50,
    exclude_classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run inference over dataloader and return mAP, F1/Precision/Recall, Confusion Matrix, and FPS."""
    model.eval()
    preds: List[Dict[str, np.ndarray]] = []
    gts: List[Dict[str, np.ndarray]] = []

    total_frames = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for images, targets in dataloader:
        dev_images = [img.to(device, non_blocking=True) for img in images]
        outputs = model(dev_images)
        total_frames += len(dev_images)

        for out, tgt in zip(outputs, targets):
            keep = out["scores"] >= score_threshold
            preds.append(
                {
                    "boxes": out["boxes"][keep].detach().cpu().numpy(),
                    "scores": out["scores"][keep].detach().cpu().numpy(),
                    "labels": out["labels"][keep].detach().cpu().numpy(),
                }
            )
            gts.append(
                {
                    "boxes": tgt["boxes"].detach().cpu().numpy(),
                    "labels": tgt["labels"].detach().cpu().numpy(),
                }
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)

    metrics: Dict[str, Any] = compute_map_metrics(preds, gts, num_classes=num_classes)
    cls_metrics = compute_detection_classification_metrics(
        preds,
        gts,
        num_classes=num_classes,
        class_names=class_names,
        iou_threshold=iou_threshold,
        conf_threshold=conf_threshold,
    )
    metrics.update(cls_metrics)
    lrp_names = list(class_names) if class_names else [f"class_{i}" for i in range(1, num_classes + 1)]
    lrp_metrics = compute_lrp_metrics(
        preds,
        gts,
        class_names=lrp_names,
        iou_threshold=iou_threshold,
        fixed_conf=lrp_conf_threshold,
    )
    metrics.update(lrp_metrics)
    metrics["fps"] = float(total_frames / elapsed)
    metrics["latency_ms"] = float(1000.0 * elapsed / max(total_frames, 1))
    metrics["frames"] = total_frames

    if exclude_classes and class_names:
        excluded = {c.strip().lower() for c in exclude_classes}
        kept_pairs = [
            (idx + 1, name)
            for idx, name in enumerate(class_names)
            if name.strip().lower() not in excluded
        ]
        if 0 < len(kept_pairs) < len(class_names):
            remap = {old_id: new_idx + 1 for new_idx, (old_id, _) in enumerate(kept_pairs)}
            kept_names = [name for _, name in kept_pairs]

            def _filter_records(records: Sequence[Dict[str, np.ndarray]], has_scores: bool) -> List[Dict[str, np.ndarray]]:
                filtered = []
                for rec in records:
                    labels = rec["labels"]
                    mask = np.isin(labels, list(remap.keys()))
                    new_labels = np.array([remap[int(l)] for l in labels[mask]], dtype=labels.dtype)
                    item = {"boxes": rec["boxes"][mask], "labels": new_labels}
                    if has_scores:
                        item["scores"] = rec["scores"][mask]
                    filtered.append(item)
                return filtered

            f_preds = _filter_records(preds, has_scores=True)
            f_gts = _filter_records(gts, has_scores=False)
            fm: Dict[str, Any] = compute_map_metrics(f_preds, f_gts, num_classes=len(kept_names))
            fm.update(
                compute_detection_classification_metrics(
                    f_preds,
                    f_gts,
                    num_classes=len(kept_names),
                    class_names=kept_names,
                    iou_threshold=iou_threshold,
                    conf_threshold=conf_threshold,
                )
            )
            metrics["filtered_metrics"] = fm

    return metrics


def verify_hdr_gradient_flow(
    model: torch.nn.Module,
    sample_images: List[torch.Tensor],
    sample_targets: List[Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, float]:
    """Verify backpropagation reaches HDR-IRNet learnable frontend parameters."""
    if not hasattr(model, "hdr_layer"):
        return {"has_hdr_layer": False}

    model.train()
    model.zero_grad(set_to_none=True)
    dev_images = [im.to(device) for im in sample_images]
    dev_targets = [{k: v.to(device) for k, v in t.items()} for t in sample_targets]

    loss_dict = model(dev_images, dev_targets)
    total_loss = sum(loss_dict.values())
    total_loss.backward()

    grad_norms: Dict[str, float] = {}
    for name, param in model.hdr_layer.named_parameters():
        grad_norms[f"grad_{name}"] = float(param.grad.norm().item()) if param.grad is not None else 0.0

    model.zero_grad(set_to_none=True)
    grad_norms["has_hdr_layer"] = True
    grad_norms["total_loss"] = float(total_loss.item())
    return grad_norms
