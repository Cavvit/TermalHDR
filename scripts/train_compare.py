"""Train & compare 8-bit Baseline vs HDR-IRNet on identical FLIR ADAS splits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_visual_gallery import save_single_diagnostic_card, save_visual_gallery
from termalhdr.data import FLIRThermalDataset, discover_flir_splits
from termalhdr.data.flir_adas import detection_collate_fn
from termalhdr.eval import evaluate_detector, save_confusion_matrix_plot, verify_hdr_gradient_flow
from termalhdr.models import build_detector_experiment


def extract_video_sequence_id(file_name: str) -> str:
    """Extract FLIR video sequence prefix (e.g. 'video-57kWWRyeWEHs38LUZ') from file_name.

    Falls back to file stem for synthetic or non-video filenames so every frame is its own group.
    """
    stem = Path(file_name).stem
    m = re.match(r"^(video-[A-Za-z0-9_]+)-frame-", stem)
    if m:
        return m.group(1)
    return stem


def split_ids_by_sequence(
    id_to_file_name: Dict[int, str],
    common_ids: Sequence[int],
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[str], List[str]]:
    """Deterministically partition image_ids into sequence-disjoint train/val sets (0% leakage)."""
    seq_to_ids: Dict[str, List[int]] = {}
    for iid in common_ids:
        seq = extract_video_sequence_id(id_to_file_name.get(iid, str(iid)))
        seq_to_ids.setdefault(seq, []).append(iid)

    all_seqs = sorted(seq_to_ids.keys())
    if len(all_seqs) <= 1:
        # Degenerate single-sequence fallback
        perm = torch.randperm(len(common_ids), generator=torch.Generator().manual_seed(seed)).tolist()
        n_val = max(1, int(val_ratio * len(perm)))
        val_ids = sorted(common_ids[i] for i in perm[:n_val])
        train_ids = sorted(common_ids[i] for i in perm[n_val:])
        return train_ids, val_ids, all_seqs, all_seqs

    rng = random.Random(seed)
    shuffled_seqs = list(all_seqs)
    rng.shuffle(shuffled_seqs)

    target_val_frames = max(1, int(round(val_ratio * len(common_ids))))
    val_seqs: List[str] = []
    train_seqs: List[str] = []
    val_count = 0
    for idx, seq in enumerate(shuffled_seqs):
        remaining_seqs = len(shuffled_seqs) - idx
        # Always keep at least 1 sequence in train and 1 in val
        if len(val_seqs) == 0 or (val_count < target_val_frames and remaining_seqs > 1):
            val_seqs.append(seq)
            val_count += len(seq_to_ids[seq])
        else:
            train_seqs.append(seq)

    train_seq_set = set(train_seqs)
    val_seq_set = set(val_seqs)
    assert len(train_seq_set & val_seq_set) == 0, "Sequence leakage detected in sequence-disjoint split!"

    train_ids = sorted(iid for s in train_seqs for iid in seq_to_ids[s])
    val_ids = sorted(iid for s in val_seqs for iid in seq_to_ids[s])
    return train_ids, val_ids, sorted(train_seqs), sorted(val_seqs)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_accum: int = 1,
) -> float:
    model.train()
    grad_accum = max(int(grad_accum), 1)
    total_steps = len(loader)
    losses: List[float] = []
    optimizer.zero_grad(set_to_none=True)

    for step_idx, (images, targets) in enumerate(loader, start=1):
        dev_images = [im.to(device, non_blocking=True) for im in images]
        dev_targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            loss_dict = model(dev_images, dev_targets)
            raw_loss = sum(loss_dict.values())
            if hasattr(model, "hdr_layer") and hasattr(model.hdr_layer, "regularization_loss"):
                reg_loss = model.hdr_layer.regularization_loss()
                if getattr(model.hdr_layer, "reg_loss_is_prescaled", False):
                    raw_loss = raw_loss + reg_loss
                else:
                    raw_loss = raw_loss + 0.01 * reg_loss

        # Exact divisor for final partial accumulation chunk
        rem = total_steps % grad_accum
        in_last_partial = rem != 0 and step_idx > (total_steps - rem)
        accum_div = rem if in_last_partial else grad_accum
        scaled_loss = raw_loss / float(accum_div)

        if use_amp:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        losses.append(float(raw_loss.item()))

        if (step_idx % grad_accum == 0) or (step_idx == total_steps):
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return float(np.mean(losses)) if losses else 0.0


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    warmup = max(0, min(int(warmup_epochs), max(epochs - 1, 0)))
    if warmup > 0 and epochs > warmup:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup,
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs - warmup, 1),
            eta_min=1e-6,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup],
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )


ANSI_CYAN = "\033[96m"
ANSI_RESET = "\033[0m"


def _write_epoch_csv(csv_path: Path, epoch_history: Sequence[dict]) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "loss",
                "mAP@0.5",
                "mAP@0.5:0.95",
                "precision",
                "recall",
                "f1_score",
                "fps",
                "epoch_time_sec",
                "moLRP_Score",
                "uLRP_Score@0.50",
                "vru_uLRP_Score@0.50",
                "FP@0.50",
            ]
        )
        for rec in epoch_history:
            writer.writerow(
                [
                    rec["epoch"],
                    rec["loss"],
                    rec["mAP@0.5"],
                    rec["mAP@0.5:0.95"],
                    rec["precision"],
                    rec["recall"],
                    rec["f1_score"],
                    rec["fps"],
                    rec.get("epoch_time_sec", 0.0),
                    rec.get("moLRP_Score", ""),
                    rec.get("uLRP_Score@0.50", ""),
                    rec.get("vru_uLRP_Score@0.50", ""),
                    rec.get("FP@0.50", ""),
                ]
            )


@torch.no_grad()
def save_visual_diagnostics(
    hdr_model: torch.nn.Module,
    val_16_ds: torch.utils.data.Dataset,
    val_8_ds: torch.utils.data.Dataset,
    out_path: Path,
    device: torch.device,
) -> None:
    """Save 8-bit Min-Max vs HDR-IRNet Pseudo-RGB and learned S-curves figure."""
    hdr_model.eval()
    raw_img, _ = val_16_ds[0]
    mm_img, _ = val_8_ds[0]
    pseudo_rgb = hdr_model.encode_pseudo_rgb([raw_img.to(device)])[0].detach().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].imshow(mm_img.numpy().transpose(1, 2, 0))
    axes[0].set_title("8-bit Linear Min-Max Baseline")
    axes[0].axis("off")

    axes[1].imshow(np.clip(pseudo_rgb.transpose(1, 2, 0), 0.0, 1.0))
    axes[1].set_title("HDR-IRNet Learnable Pseudo-RGB")
    axes[1].axis("off")

    if hasattr(hdr_model.hdr_layer, "eval_palette_curve"):
        x_np, act_rgb, base_rgb = hdr_model.hdr_layer.eval_palette_curve(200, device=device)
        for ch_i, (ch_name, ch_col) in enumerate([("R", "red"), ("G", "green"), ("B", "blue")]):
            axes[2].plot(x_np, act_rgb[ch_i], color=ch_col, linewidth=1.8, label=f"{ch_name} (learned)")
            axes[2].plot(x_np, base_rgb[ch_i], color=ch_col, linestyle="--", alpha=0.45, linewidth=1.0)
        axes[2].set_title("Learned Y-Chroma+ Palette Curve (RGB)")
        axes[2].set_xlabel("Normalized 16-bit CDF (t)")
        axes[2].set_ylabel("Channel Response")
        axes[2].legend(fontsize=8)
        axes[2].grid(alpha=0.3)
    else:
        x_grid = torch.linspace(0.0, 1.0, 200, device=device).view(1, 1, 1, 200)
        k = hdr_model.hdr_layer.slopes().view(1, -1, 1, 1)
        if hasattr(hdr_model.hdr_layer, "thresholds"):
            b = hdr_model.hdr_layer.thresholds().view(1, -1, 1, 1)
        else:
            b = hdr_model.hdr_layer.b.view(1, -1, 1, 1)
        curves = torch.sigmoid(k * (x_grid - b)).squeeze(0).squeeze(1).detach().cpu().numpy()
        x_np = x_grid.view(-1).cpu().numpy()
        for idx in range(curves.shape[0]):
            axes[2].plot(x_np, curves[idx], label=f"Band {idx+1}")
        axes[2].set_title("Learned S-Curves (k_c, bounded b_c)")
        axes[2].set_xlabel("Normalized Body DN (P1-P99)")
        axes[2].set_ylabel("Response")
        axes[2].grid(alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def run_comparison(
    *,
    dataset_root: Path,
    output_dir: Path,
    variants: Sequence[str] = ("8bit_minmax", "hdr_irnet"),
    backbone_name: str = "fasterrcnn_resnet50_fpn_v2",
    pretrained_backbone: bool = True,
    freeze_backbone: bool = False,
    freeze_detector: bool = False,
    init_detector_from: Optional[Path] = None,
    init_full_from: Optional[Path] = None,
    trainable_backbone_layers: int = 5,
    min_size: int = 640,
    max_size: int = 800,
    epochs: int = 20,
    batch_size: int = 8,
    grad_accum: int = 1,
    warmup_epochs: int = 2,
    use_augment: bool = True,
    lr_hdr: float = 0.01,
    lr_spatial_unet: Optional[float] = None,
    lr_detector: float = 0.0002,
    weight_decay: float = 0.0001,
    num_workers: int = 0,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    target_classes: Optional[Sequence[str]] = None,
    seed: int = 42,
    use_amp: bool = True,
    hdr_kwargs: Optional[dict] = None,
    eval_only: bool = False,
    eval_every_epoch: bool = False,
    resume: bool = False,
    baseline_ckpt_dir: Optional[Path] = None,
    snapshot_every_epoch: bool = True,
    stop_after_epoch: Optional[int] = None,
    extend_lr_scale: float = 0.1,
    split_mode: str = "sequence",
) -> Dict[str, dict]:
    splits = discover_flir_splits(dataset_root)
    if "train" not in splits:
        raise RuntimeError(f"Expected train split in {dataset_root}, found {list(splits.keys())}")
    has_val_split = "val" in splits
    if not has_val_split:
        print(f"[INFO] 'val' split bulunamadı; 'train' seti deterministik %85/%15 (seed={seed}) bölünecek.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")
    pin_mem = device.type == "cuda"
    output_dir.mkdir(parents=True, exist_ok=True)
    if baseline_ckpt_dir is not None:
        baseline_ckpt_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, dict] = {}
    prev_results_path = output_dir / "comparison_results.json"
    prev_results: Dict[str, dict] = {}
    if (eval_only or resume) and prev_results_path.exists():
        prev_results = json.loads(prev_results_path.read_text(encoding="utf-8"))
    models_cache: Dict[str, torch.nn.Module] = {}
    val_ds_cache: Dict[str, torch.utils.data.Dataset] = {}

    def _subset_by_ids(ds: FLIRThermalDataset, ordered_ids: Sequence[int]) -> Subset:
        id_to_idx = {int(s["image_id"]): idx for idx, s in enumerate(ds.samples)}
        indices = [id_to_idx[iid] for iid in ordered_ids if iid in id_to_idx]
        return Subset(ds, indices)

    # Always anchor the image_id intersection across ("16bit", "8bit_jpg") whenever JPEGs exist,
    # even if --variants only requests hdr_irnet. This guarantees single-variant runs and reusable
    # 8-bit baseline runs ALWAYS train & validate on 100% identical frames (e.g., 8302 / 1465).
    variant_modes = [("16bit" if v == "hdr_irnet" else v) for v in variants]
    align_modes = list(dict.fromkeys(variant_modes))
    if "16bit" not in align_modes and splits["train"].tiff_dir is not None:
        align_modes.append("16bit")
    has_jpg_available = splits["train"].jpg_dir is not None and (
        not has_val_split or splits["val"].jpg_dir is not None
    )
    if "8bit_jpg" not in align_modes and has_jpg_available:
        align_modes.append("8bit_jpg")

    shared_train_ids: List[int] = []
    shared_val_ids: List[int] = []
    class_names: List[str] = []
    used_align_modes: List[str] = []

    if has_val_split:
        train_id_sets = []
        val_id_sets = []
        for dm in align_modes:
            try:
                tr_probe = FLIRThermalDataset(
                    splits["train"].split_dir,
                    mode=dm,
                    target_classes=class_names if class_names else target_classes,
                    max_samples=None,
                    tiff_dir=splits["train"].tiff_dir,
                    coco_json=splits["train"].coco_json,
                )
                class_names = list(tr_probe.class_names)
                va_probe = FLIRThermalDataset(
                    splits["val"].split_dir,
                    mode=dm,
                    target_classes=class_names,
                    max_samples=None,
                    tiff_dir=splits["val"].tiff_dir,
                    coco_json=splits["val"].coco_json,
                )
            except RuntimeError:
                if dm not in variant_modes:
                    continue
                raise
            train_id_sets.append({int(s["image_id"]) for s in tr_probe.samples})
            val_id_sets.append({int(s["image_id"]) for s in va_probe.samples})
            used_align_modes.append(dm)
        shared_train_ids = sorted(set.intersection(*train_id_sets))
        shared_val_ids = sorted(set.intersection(*val_id_sets))
        if max_train is not None:
            shared_train_ids = shared_train_ids[:max_train]
        if max_val is not None:
            shared_val_ids = shared_val_ids[:max_val]
    else:
        full_id_sets = []
        id_to_file_name: Dict[int, str] = {}
        for dm in align_modes:
            try:
                probe = FLIRThermalDataset(
                    splits["train"].split_dir,
                    mode=dm,
                    target_classes=class_names if class_names else target_classes,
                    max_samples=None,
                    tiff_dir=splits["train"].tiff_dir,
                    coco_json=splits["train"].coco_json,
                )
            except RuntimeError:
                if dm not in variant_modes:
                    continue
                raise
            class_names = list(probe.class_names)
            full_id_sets.append({int(s["image_id"]) for s in probe.samples})
            for s in probe.samples:
                id_to_file_name.setdefault(int(s["image_id"]), str(s.get("file_name", "")))
            used_align_modes.append(dm)
        common_ids = sorted(set.intersection(*full_id_sets))
        if split_mode == "sequence":
            shared_train_ids, shared_val_ids, tr_seqs, va_seqs = split_ids_by_sequence(
                id_to_file_name, common_ids, val_ratio=0.15, seed=seed
            )
            overlap_cnt = len(set(tr_seqs) & set(va_seqs))
            print(
                f"[INFO] Sequence-disjoint split (seed={seed}): "
                f"train_seqs={len(tr_seqs)} ({len(shared_train_ids)} frames) | "
                f"val_seqs={len(va_seqs)} ({len(shared_val_ids)} frames) | overlap={overlap_cnt}"
            )
            (output_dir / "split_manifest.json").write_text(
                json.dumps(
                    {
                        "split_mode": "sequence",
                        "seed": seed,
                        "train_sequences": tr_seqs,
                        "val_sequences": va_seqs,
                        "overlap_sequences": overlap_cnt,
                        "n_train": len(shared_train_ids),
                        "n_val": len(shared_val_ids),
                        "train_ids": shared_train_ids,
                        "val_ids": shared_val_ids,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            perm = torch.randperm(len(common_ids), generator=torch.Generator().manual_seed(seed)).tolist()
            n_val = max(1, int(0.15 * len(perm)))
            shared_val_ids = [common_ids[i] for i in perm[:n_val]]
            shared_train_ids = [common_ids[i] for i in perm[n_val:]]
        if max_train is not None:
            shared_train_ids = shared_train_ids[:max_train]
        if max_val is not None:
            shared_val_ids = shared_val_ids[:max_val]

    print(
        f"[INFO] Ortak image_id hizalaması ({used_align_modes}): "
        f"train={len(shared_train_ids)} | val={len(shared_val_ids)} | "
        f"res={min_size}x{max_size} | backbone_layers={trainable_backbone_layers} | "
        f"aug={use_augment} | bs={batch_size}x{grad_accum}={batch_size * grad_accum} | "
        f"warmup={warmup_epochs}ep | workers={num_workers}"
    )

    def _build_val_subset_for_mode(dm: str) -> Subset:
        sp = splits["val"] if has_val_split else splits["train"]
        ds = FLIRThermalDataset(
            sp.split_dir,
            mode=dm,
            target_classes=class_names,
            max_samples=None,
            tiff_dir=sp.tiff_dir,
            coco_json=sp.coco_json,
            augment=False,
        )
        return _subset_by_ids(ds, shared_val_ids)

    # Helper to guarantee visual reference datasets (8bit_minmax & optional 8bit_jpg)
    # exist even when training only --variants hdr_irnet.
    def _ensure_vis_ref_datasets() -> None:
        if "8bit_minmax" not in val_ds_cache:
            val_ds_cache["8bit_minmax"] = _build_val_subset_for_mode("8bit_minmax")
        if "8bit_jpg" not in val_ds_cache and "8bit_jpg" in used_align_modes:
            try:
                val_ds_cache["8bit_jpg"] = _build_val_subset_for_mode("8bit_jpg")
            except Exception:
                pass

    for variant in variants:
        set_seed(seed)
        ds_mode = "16bit" if variant == "hdr_irnet" else variant

        # Separate train (augment=use_augment) and val (augment=False) instances so val is NEVER augmented!
        if has_val_split:
            train_full = FLIRThermalDataset(
                splits["train"].split_dir,
                mode=ds_mode,
                target_classes=class_names,
                max_samples=None,
                tiff_dir=splits["train"].tiff_dir,
                coco_json=splits["train"].coco_json,
                augment=use_augment,
            )
            val_full = FLIRThermalDataset(
                splits["val"].split_dir,
                mode=ds_mode,
                target_classes=class_names,
                max_samples=None,
                tiff_dir=splits["val"].tiff_dir,
                coco_json=splits["val"].coco_json,
                augment=False,
            )
            train_ds = _subset_by_ids(train_full, shared_train_ids)
            val_ds = _subset_by_ids(val_full, shared_val_ids)
        else:
            train_full = FLIRThermalDataset(
                splits["train"].split_dir,
                mode=ds_mode,
                target_classes=class_names,
                max_samples=None,
                tiff_dir=splits["train"].tiff_dir,
                coco_json=splits["train"].coco_json,
                augment=use_augment,
            )
            val_full = FLIRThermalDataset(
                splits["train"].split_dir,
                mode=ds_mode,
                target_classes=class_names,
                max_samples=None,
                tiff_dir=splits["train"].tiff_dir,
                coco_json=splits["train"].coco_json,
                augment=False,
            )
            train_ds = _subset_by_ids(train_full, shared_train_ids)
            val_ds = _subset_by_ids(val_full, shared_val_ids)
        val_ds_cache[variant] = val_ds

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            collate_fn=detection_collate_fn,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
            collate_fn=detection_collate_fn,
        )

        # Check reusable baseline checkpoint BEFORE training non-HDR variants
        reused_baseline_ckpt: Optional[Path] = None
        if variant != "hdr_irnet" and baseline_ckpt_dir is not None and not eval_only:
            cand_best = baseline_ckpt_dir / f"{variant}_best.pt"
            cand_last = baseline_ckpt_dir / f"{variant}_last.pt"
            if cand_best.exists():
                reused_baseline_ckpt = cand_best
            elif cand_last.exists():
                reused_baseline_ckpt = cand_last

        model, _ = build_detector_experiment(
            variant=variant,
            num_classes=len(class_names),
            backbone_name=backbone_name,
            pretrained_backbone=(
                pretrained_backbone
                and (reused_baseline_ckpt is None)
                and (not eval_only)
                and not (variant == "hdr_irnet" and (init_detector_from is not None or init_full_from is not None))
            ),
            freeze_backbone=freeze_backbone,
            freeze_detector=freeze_detector if variant == "hdr_irnet" else False,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
            hdr_kwargs=hdr_kwargs,
        )
        if variant == "hdr_irnet" and init_full_from is not None and not eval_only:
            if not init_full_from.exists():
                raise FileNotFoundError(f"--init-full-from checkpoint not found: {init_full_from}")
            full_sd = torch.load(init_full_from, map_location="cpu", weights_only=True)
            res_load = model.load_state_dict(full_sd, strict=False)
            print(
                f"[INFO] [{variant}] Tam model warm-start yüklendi: {init_full_from} "
                f"| freeze_detector={freeze_detector} "
                f"| yeni/eksik={list(res_load.missing_keys)} | fazla={list(res_load.unexpected_keys)}"
            )
        elif variant == "hdr_irnet" and init_detector_from is not None and not eval_only:
            if not init_detector_from.exists():
                raise FileNotFoundError(f"--init-detector-from checkpoint not found: {init_detector_from}")
            raw_sd = torch.load(init_detector_from, map_location="cpu", weights_only=True)
            if any(k.startswith("detector.") for k in raw_sd.keys()):
                det_sd = {k[len("detector.") :]: v for k, v in raw_sd.items() if k.startswith("detector.")}
            else:
                det_sd = raw_sd
            model.detector.load_state_dict(det_sd, strict=True)
            print(
                f"[INFO] [{variant}] Dedektör ağırlıkları yüklendi: {init_detector_from} "
                f"| freeze_detector={freeze_detector}"
            )
        model.to(device)
        models_cache[variant] = model

        ckpt_path = output_dir / f"{variant}_last.pt"
        best_ckpt_path = output_dir / f"{variant}_best.pt"
        best_lrp_ckpt_path = output_dir / f"{variant}_best_lrp.pt"
        best_molrp_ckpt_path = output_dir / f"{variant}_best_molrp.pt"
        resume_path = output_dir / f"{variant}_resume.pt"
        epoch_history: List[dict] = []
        loss_history: List[float] = []
        grad_check: dict = {}
        best_map50: float = -1.0
        best_epoch: int = 0
        best_ulrp50: float = -1.0
        best_lrp_epoch: int = 0
        best_molrp: float = -1.0
        best_molrp_epoch: int = 0
        epoch_csv_path = output_dir / f"epoch_metrics_{variant}.csv"
        epoch_json_path = output_dir / f"epoch_history_{variant}.json"
        reused_from_baseline = False

        if eval_only:
            load_target = best_ckpt_path if best_ckpt_path.exists() else ckpt_path
            if not load_target.exists():
                raise FileNotFoundError(f"Checkpoint not found for --eval-only: {load_target}")
            model.load_state_dict(torch.load(load_target, map_location=device, weights_only=True))
            grad_check = prev_results.get(variant, {}).get("grad_check", {})
            loss_history = prev_results.get(variant, {}).get("loss_history", [])
            epoch_history = prev_results.get(variant, {}).get("epoch_history", [])
            best_epoch = int(prev_results.get(variant, {}).get("best_epoch", 0))
            print(f"\n=== [{variant}] eval-only from {load_target.name} | val={len(val_ds)} ===")

        elif reused_baseline_ckpt is not None:
            reused_from_baseline = True
            model.load_state_dict(torch.load(reused_baseline_ckpt, map_location=device, weights_only=True))
            # Mirror cached baseline logs/weights to output_dir so plots & eval_high_dr work seamlessly
            for suffix in (f"epoch_metrics_{variant}.csv", f"epoch_history_{variant}.json"):
                src_f = baseline_ckpt_dir / suffix
                if src_f.exists():
                    shutil.copy2(src_f, output_dir / suffix)
            if epoch_json_path.exists():
                epoch_history = json.loads(epoch_json_path.read_text(encoding="utf-8"))
                loss_history = [float(r["loss"]) for r in epoch_history]
                if epoch_history:
                    best_rec = max(epoch_history, key=lambda r: float(r.get("mAP@0.5", -1.0)))
                    best_epoch = int(best_rec["epoch"])
                    best_map50 = float(best_rec["mAP@0.5"])
            print(
                f"\n=== [{variant}] SABİT BASELINE YÜKLENDİ (eğitim atlandı): {reused_baseline_ckpt} "
                f"| best_ep={best_epoch} | val={len(val_ds)} ==="
            )

        else:
            if variant == "hdr_irnet":
                _ensure_vis_ref_datasets()
                sample_imgs, sample_tgts = next(iter(train_loader))
                grad_check = verify_hdr_gradient_flow(model, sample_imgs[:2], sample_tgts[:2], device)

            optimizer = torch.optim.AdamW(
                model.parameter_groups(
                    lr_hdr=lr_hdr,
                    lr_detector=lr_detector,
                    lr_spatial_unet=lr_spatial_unet,
                ),
                weight_decay=weight_decay,
            )
            base_group_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
            scheduler = _build_scheduler(optimizer, epochs=epochs, warmup_epochs=warmup_epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

            start_epoch = 1
            if resume and resume_path.exists():
                state = torch.load(resume_path, map_location=device, weights_only=False)
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                saved_sched = state.get("scheduler", {})
                prev_total_epochs = None
                if isinstance(saved_sched, dict):
                    if "_schedulers" in saved_sched and saved_sched["_schedulers"]:
                        last_sub = saved_sched["_schedulers"][-1]
                        milestones = saved_sched.get("_milestones", [0])
                        if isinstance(last_sub, dict) and "T_max" in last_sub:
                            prev_total_epochs = int(last_sub["T_max"]) + int(milestones[-1] if milestones else 0)
                    elif "T_max" in saved_sched:
                        prev_total_epochs = int(saved_sched["T_max"])
                saved_ep = int(state["epoch"])
                if (
                    prev_total_epochs is not None
                    and epochs > prev_total_epochs
                    and saved_ep >= prev_total_epochs
                ):
                    remaining = max(epochs - saved_ep, 1)
                    for pg, base_lr in zip(optimizer.param_groups, base_group_lrs):
                        new_lr = max(base_lr * float(extend_lr_scale), 1e-6)
                        pg["lr"] = new_lr
                        pg["initial_lr"] = new_lr
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=remaining, eta_min=1e-6
                    )
                    print(
                        f"[EXTEND] [{variant}] {prev_total_epochs} -> {epochs} epoch uzatma algılandı | "
                        f"gentle CosineLR (scale={extend_lr_scale}, T_max={remaining}, "
                        f"lr_det={optimizer.param_groups[-1]['lr']:.2e} -> 1e-06)"
                    )
                else:
                    scheduler.load_state_dict(saved_sched)
                if amp_enabled and "scaler" in state and state["scaler"]:
                    scaler.load_state_dict(state["scaler"])
                start_epoch = int(state["epoch"]) + 1
                best_map50 = float(state.get("best_map50", -1.0))
                best_epoch = int(state.get("best_epoch", 0))
                best_ulrp50 = float(state.get("best_ulrp50", -1.0))
                best_lrp_epoch = int(state.get("best_lrp_epoch", 0))
                best_molrp = float(state.get("best_molrp", -1.0))
                best_molrp_epoch = int(state.get("best_molrp_epoch", 0))
                loss_history = list(state.get("loss_history", []))
                if epoch_json_path.exists():
                    loaded_hist = json.loads(epoch_json_path.read_text(encoding="utf-8"))
                    epoch_history = [r for r in loaded_hist if int(r["epoch"]) <= int(state["epoch"])]
                    if eval_every_epoch:
                        _write_epoch_csv(epoch_csv_path, epoch_history)
                print(
                    f"\n=== [{variant}] RESUME -> Epoch {start_epoch}/{epochs} "
                    f"(önceki best_mAP@0.5={best_map50:.4f} @ Ep {best_epoch}) ==="
                )
            elif resume and epoch_json_path.exists() and best_ckpt_path.exists():
                loaded_hist = json.loads(epoch_json_path.read_text(encoding="utf-8"))
                if len(loaded_hist) >= epochs:
                    epoch_history = loaded_hist
                    loss_history = [float(r["loss"]) for r in epoch_history]
                    best_rec = max(epoch_history, key=lambda r: float(r.get("mAP@0.5", -1.0)))
                    best_epoch = int(best_rec["epoch"])
                    best_map50 = float(best_rec["mAP@0.5"])
                    start_epoch = epochs + 1
                    print(f"\n=== [{variant}] RESUME -> Zaten {len(epoch_history)}/{epochs} epoch tamamlanmış, atlanıyor ===")
            else:
                if eval_every_epoch:
                    _write_epoch_csv(epoch_csv_path, [])

            if start_epoch <= epochs:
                print(
                    f"\n=== [{variant}] device={device.type} train={len(train_ds)} val={len(val_ds)} "
                    f"epochs={start_epoch}..{epochs} ==="
                )

            for ep in range(start_epoch, epochs + 1):
                ep_t0 = time.perf_counter()
                cur_lr = optimizer.param_groups[-1]["lr"]
                avg_loss = _train_one_epoch(
                    model, train_loader, optimizer, scaler, device, amp_enabled, grad_accum=grad_accum
                )
                scheduler.step()
                loss_history.append(round(avg_loss, 4))

                if eval_every_epoch:
                    ep_metrics = evaluate_detector(
                        model,
                        val_loader,
                        device,
                        num_classes=len(class_names),
                        class_names=class_names,
                    )
                    ep_sec = round(time.perf_counter() - ep_t0, 1)
                    ep_record = {
                        "epoch": ep,
                        "loss": round(avg_loss, 4),
                        "lr_detector": round(float(cur_lr), 7),
                        "mAP@0.5": round(float(ep_metrics["mAP@0.5"]), 4),
                        "mAP@0.5:0.95": round(float(ep_metrics["mAP@0.5:0.95"]), 4),
                        "precision": round(float(ep_metrics["precision"]), 4),
                        "recall": round(float(ep_metrics["recall"]), 4),
                        "f1_score": round(float(ep_metrics["f1_score"]), 4),
                        "fps": round(float(ep_metrics["fps"]), 2),
                        "epoch_time_sec": ep_sec,
                        "moLRP_Score": round(float(ep_metrics.get("moLRP_Score", 0.0)), 2),
                        "uLRP_Score@0.50": round(float(ep_metrics.get("uLRP_Score@0.50", 0.0)), 2),
                        "vru_uLRP_Score@0.50": round(float(ep_metrics.get("vru_uLRP_Score@0.50", 0.0)), 2),
                        "FP@0.50": int(ep_metrics.get("FP@0.50", 0)),
                        "per_class": ep_metrics["per_class"],
                        "confusion_matrix": ep_metrics["confusion_matrix"],
                    }
                    epoch_history.append(ep_record)
                    _write_epoch_csv(epoch_csv_path, epoch_history)
                    epoch_json_path.write_text(json.dumps(epoch_history, indent=2), encoding="utf-8")
                    torch.save(model.state_dict(), ckpt_path)

                    # Save best checkpoint strictly by mAP@0.5 (legacy) + best_lrp by uLRP_Score@0.50 (v5.3)
                    is_best = float(ep_metrics["mAP@0.5"]) >= best_map50
                    if is_best:
                        best_map50 = float(ep_metrics["mAP@0.5"])
                        best_epoch = ep
                        torch.save(model.state_dict(), best_ckpt_path)

                    cur_ulrp50 = float(ep_metrics.get("uLRP_Score@0.50", -1.0))
                    is_best_lrp = cur_ulrp50 >= best_ulrp50
                    if is_best_lrp:
                        best_ulrp50 = cur_ulrp50
                        best_lrp_epoch = ep
                        torch.save(model.state_dict(), best_lrp_ckpt_path)

                    cur_molrp = float(ep_metrics.get("moLRP_Score", -1.0))
                    is_best_molrp = cur_molrp >= best_molrp
                    if is_best_molrp:
                        best_molrp = cur_molrp
                        best_molrp_epoch = ep
                        torch.save(model.state_dict(), best_molrp_ckpt_path)

                    best_tag = " *BEST*" if is_best else ""
                    lrp_best_tag = " *BEST-LRP*" if is_best_lrp else ""
                    molrp_best_tag = " *BEST-moLRP*" if is_best_molrp else ""
                    lit_str = (
                        f"{ANSI_CYAN}"
                        f"moLRP={ep_record['moLRP_Score']:.2f}{molrp_best_tag} "
                        f"uLRP@50={ep_record['uLRP_Score@0.50']:.2f} "
                        f"VRU={ep_record['vru_uLRP_Score@0.50']:.2f} "
                        f"FP={ep_record['FP@0.50']}"
                        f"{lrp_best_tag}{ANSI_RESET}"
                    )
                    print(
                        f"  Epoch {ep}/{epochs} | lr={cur_lr:.2e} | loss={avg_loss:.4f} | "
                        f"mAP@0.5={ep_record['mAP@0.5']:.4f} mAP@.5:.95={ep_record['mAP@0.5:0.95']:.4f} | "
                        f"P={ep_record['precision']:.4f} R={ep_record['recall']:.4f} F1={ep_record['f1_score']:.4f} | "
                        f"{ep_sec:.1f}s ({ep_sec/60:.2f}dk){best_tag} | {lit_str}"
                    )
                else:
                    ep_sec = round(time.perf_counter() - ep_t0, 1)
                    torch.save(model.state_dict(), ckpt_path)
                    print(
                        f"  Epoch {ep}/{epochs} | lr={cur_lr:.2e} | loss={avg_loss:.4f} | "
                        f"{ep_sec:.1f}s ({ep_sec/60:.2f}dk)"
                    )

                # Save full resumable state atomically after every epoch (protects against Colab disconnects / manual Stop)
                resume_tmp = resume_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "epoch": ep,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict() if amp_enabled else {},
                        "best_map50": best_map50,
                        "best_epoch": best_epoch,
                        "best_ulrp50": best_ulrp50,
                        "best_lrp_epoch": best_lrp_epoch,
                        "best_molrp": best_molrp,
                        "best_molrp_epoch": best_molrp_epoch,
                        "loss_history": loss_history,
                    },
                    resume_tmp,
                )
                resume_tmp.replace(resume_path)

                # Save visual progress snapshots directly to Drive after EVERY epoch
                should_snap = snapshot_every_epoch or (ep in {1, 5, 10, 15, 20, epochs})
                if variant == "hdr_irnet" and should_snap and len(val_ds) > 0:
                    snap_dir = output_dir / "epoch_progress"
                    mm_ds = val_ds_cache.get("8bit_minmax")
                    jpg_ds = val_ds_cache.get("8bit_jpg")

                    def _to_minmax_rgb(raw_t: torch.Tensor) -> torch.Tensor:
                        t = raw_t.float()
                        t_min, t_max = t.amin(), t.amax()
                        norm = (t - t_min) / torch.clamp(t_max - t_min, min=1e-6)
                        return norm.expand(3, -1, -1).contiguous()

                    anchor_idx = 0
                    raw_a, _ = val_ds[anchor_idx]
                    mm_a = mm_ds[anchor_idx][0] if mm_ds is not None else _to_minmax_rgb(raw_a)
                    jpg_a = jpg_ds[anchor_idx][0] if (jpg_ds is not None and len(jpg_ds) == len(val_ds)) else None
                    save_single_diagnostic_card(
                        model,
                        raw_a,
                        mm_a,
                        snap_dir / f"ep{ep:02d}_anchor.png",
                        device,
                        jpg_img=jpg_a,
                        title_prefix=f"Epoch {ep}/{epochs} [Anchor val_idx=0]",
                    )
                    if len(val_ds) > 1:
                        r_idx = random.Random(seed + ep * 31).randrange(1, len(val_ds))
                        raw_r, _ = val_ds[r_idx]
                        mm_r = mm_ds[r_idx][0] if mm_ds is not None else _to_minmax_rgb(raw_r)
                        jpg_r = jpg_ds[r_idx][0] if (jpg_ds is not None and len(jpg_ds) == len(val_ds)) else None
                        save_single_diagnostic_card(
                            model,
                            raw_r,
                            mm_r,
                            snap_dir / f"ep{ep:02d}_rand_idx{r_idx:04d}.png",
                            device,
                            jpg_img=jpg_r,
                            title_prefix=f"Epoch {ep}/{epochs} [Random val_idx={r_idx}]",
                        )

                if stop_after_epoch is not None and ep >= stop_after_epoch and ep < epochs:
                    print(
                        f"\n=== [{variant}] --stop-after-epoch {stop_after_epoch} hedefine ulaşıldı. "
                        f"Kalan epochlar ({ep + 1}..{epochs}) için --resume ile devam edebilirsiniz. ==="
                    )
                    break

            # Save final last.pt and archive reusable baseline if requested
            torch.save(model.state_dict(), ckpt_path)
            if not best_ckpt_path.exists():
                shutil.copy2(ckpt_path, best_ckpt_path)
                best_epoch = epochs

            if variant != "hdr_irnet" and baseline_ckpt_dir is not None:
                for src_file in (best_ckpt_path, best_lrp_ckpt_path, best_molrp_ckpt_path, ckpt_path, epoch_csv_path, epoch_json_path):
                    if src_file.exists():
                        shutil.copy2(src_file, baseline_ckpt_dir / src_file.name)
                print(f"  [CACHE] {variant} kalıcı baseline klasörüne kaydedildi -> {baseline_ckpt_dir}")

        # Evaluate final reported metrics on BEST checkpoint (matches v1.1 reporting & avoids late overfit bias)
        evaluated_tag = "best"
        if not eval_only and not reused_from_baseline and best_ckpt_path.exists():
            model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
        elif not best_ckpt_path.exists() and not reused_from_baseline:
            evaluated_tag = "last"

        metrics = evaluate_detector(
            model,
            val_loader,
            device,
            num_classes=len(class_names),
            class_names=class_names,
            exclude_classes=("light", "sign"),
        )
        save_confusion_matrix_plot(
            metrics["confusion_matrix"],
            metrics["confusion_matrix_labels"],
            output_dir / f"confusion_matrix_{variant}.png",
            title=f"Confusion Matrix — {variant} ({evaluated_tag}, Ep {best_epoch or epochs}, IoU>=0.50, conf>=0.25)",
        )
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        last_ep_summary = None
        if epoch_history:
            last_rec = epoch_history[-1]
            last_ep_summary = {
                k: last_rec[k]
                for k in ("epoch", "loss", "mAP@0.5", "mAP@0.5:0.95", "precision", "recall", "f1_score", "fps")
                if k in last_rec
            }

        entry = {
            "variant": variant,
            "dataset_mode": ds_mode,
            "backbone": backbone_name,
            "freeze_backbone": freeze_backbone,
            "trainable_backbone_layers": trainable_backbone_layers,
            "input_size": [min_size, max_size],
            "augment": use_augment,
            "effective_batch_size": batch_size * grad_accum,
            "reused_from_baseline": reused_from_baseline,
            "evaluated_checkpoint": evaluated_tag,
            "best_epoch": best_epoch,
            "best_lrp_epoch": best_lrp_epoch,
            "best_molrp_epoch": best_molrp_epoch,
            "split_mode": "official_val" if has_val_split else split_mode,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "classes": class_names,
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "loss_history": loss_history,
            "epoch_history": epoch_history,
            "last_epoch_summary": last_ep_summary,
            "metrics": metrics,
            "grad_check": grad_check,
        }
        if hasattr(model, "hdr_layer"):
            entry["hdr_params"] = model.hdr_layer.describe_parameters()

        results[variant] = entry

    if "hdr_irnet" in models_cache:
        _ensure_vis_ref_datasets()
        if "8bit_minmax" in val_ds_cache:
            save_visual_diagnostics(
                models_cache["hdr_irnet"],
                val_ds_cache["hdr_irnet"],
                val_ds_cache["8bit_minmax"],
                output_dir / "hdr_vs_8bit_diagnostics.png",
                device,
            )
            save_visual_gallery(
                models_cache["hdr_irnet"],
                val_ds_cache["hdr_irnet"],
                val_ds_cache["8bit_minmax"],
                output_dir,
                device,
                val_jpg_ds=val_ds_cache.get("8bit_jpg"),
                num_random=6,
                num_high_dr=3,
                num_hotspot=3,
                seed=seed,
            )

    report_json = output_dir / "comparison_results.json"
    report_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write Markdown summary table (primary: best checkpoint, plus Last Ep mAP@0.5 column)
    lines = [
        "| Model / Mod | Veri Modu | Best Ep | mAP@0.5 (Best) | mAP@0.5:0.95 | Precision | Recall | F1 | Son Ep mAP@0.5 | FPS | Son Loss |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in results.items():
        m = r["metrics"]
        last_loss = f"{r['loss_history'][-1]:.4f}" if r.get("loss_history") else "-"
        last_map = f"{r['last_epoch_summary']['mAP@0.5']:.4f}" if r.get("last_epoch_summary") else "-"
        ep_label = f"Ep {r['best_epoch']}" if r.get("best_epoch") else "-"
        if r.get("reused_from_baseline"):
            ep_label += " (cache)"
        lines.append(
            f"| {name} | {r['dataset_mode']} | {ep_label} | {m['mAP@0.5']:.4f} | {m['mAP@0.5:0.95']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | "
            f"{last_map} | {m['fps']:.2f} | {last_loss} |"
        )
    if any("filtered_metrics" in r["metrics"] for r in results.values()):
        lines.extend([
            "",
            "### Ana Sınıflar Raporu (light, sign hariç — Best Checkpoint)",
            "| Model / Mod | Sınıflar | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, r in results.items():
            fm = r["metrics"].get("filtered_metrics")
            if fm:
                lines.append(
                    f"| {name} | {fm['evaluated_classes']} sınıf | {fm['mAP@0.5']:.4f} | {fm['mAP@0.5:0.95']:.4f} | "
                    f"{fm['precision']:.4f} | {fm['recall']:.4f} | {fm['f1_score']:.4f} |"
                )
    summary_md = "\n".join(lines)
    (output_dir / "comparison_table.md").write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md)
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="8-bit Baseline vs HDR-IRNet training & comparison")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["8bit_minmax", "hdr_irnet"],
        choices=["8bit_jpg", "8bit_minmax", "8bit_clahe", "hdr_irnet"],
        help="Model/data variants to train and compare",
    )
    parser.add_argument("--root", type=Path, default=None, help="Override FLIR dataset root")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps (e.g. bs=4 x 2 = eff 8)")
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--trainable-backbone-layers", type=int, default=None)
    parser.add_argument("--min-size", type=int, default=None)
    parser.add_argument("--max-size", type=int, default=None)
    parser.add_argument("--no-augment", action="store_true", help="Disable thermal-safe geometric augmentation")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument(
        "--freeze-detector",
        action="store_true",
        help="Freeze entire detector weights (train HDR frontend only, N-AGC plug-and-play mode)",
    )
    parser.add_argument(
        "--init-detector-from",
        type=Path,
        default=None,
        help="Initialize hdr_irnet detector weights from an existing baseline checkpoint (e.g. 8bit_jpg_best.pt)",
    )
    parser.add_argument(
        "--lr-spatial-unet",
        type=float,
        default=None,
        help="Override learning rate for SpatialHDRUNet conv parameters (default: train.lr_spatial_unet or min(lr_hdr, 1e-3))",
    )
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing checkpoints without retraining")
    parser.add_argument("--eval-every-epoch", action="store_true", help="Evaluate and log metrics after every epoch")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training from *_resume.pt")
    parser.add_argument(
        "--baseline-ckpt-dir",
        type=Path,
        default=None,
        help="Reusable baseline directory: loads 8bit_* checkpoints if present, else trains & caches them here",
    )
    parser.add_argument(
        "--no-snapshot-every-epoch",
        action="store_true",
        help="Only save epoch_progress snapshots on milestone epochs instead of every epoch",
    )
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help="Stop cleanly after this epoch while preserving the full epochs LR schedule for --resume",
    )
    parser.add_argument(
        "--extend-lr-scale",
        type=float,
        default=0.1,
        help="When --resume extends past a completed CosineLR schedule (e.g. 50->65), scale base LR by this factor for gentle cosine fine-tuning",
    )
    parser.add_argument(
        "--init-full-from",
        type=Path,
        default=None,
        help="Warm-start full HDR-IRNet (hdr_layer + detector) from a prior checkpoint with strict=False (e.g. v5.1 -> v5.2)",
    )
    parser.add_argument(
        "--split-mode",
        type=str,
        default=None,
        choices=["sequence", "frame"],
        help="Validation split mode when official val split is absent ('sequence' prevents video leakage; 'frame' is legacy)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    proj_cfg = cfg.get("project", {})
    data_cfg = cfg.get("data", {})
    det_cfg = cfg.get("detector", {})
    train_cfg = cfg.get("train", {})
    hdr_cfg = cfg.get("hdr_layer", {})

    default_workers = 0 if os.name == "nt" else int(train_cfg.get("num_workers", 2))
    num_workers = args.num_workers if args.num_workers is not None else default_workers

    run_comparison(
        dataset_root=args.root or Path(data_cfg.get("dataset_root", "data/FLIR_ADAS_v2")),
        output_dir=args.out or Path(proj_cfg.get("output_dir", "outputs")),
        variants=args.variants,
        backbone_name=det_cfg.get("backbone", "fasterrcnn_resnet50_fpn_v2"),
        pretrained_backbone=False if args.no_pretrained else det_cfg.get("pretrained_backbone", True),
        freeze_backbone=args.freeze_backbone or det_cfg.get("freeze_backbone", False),
        freeze_detector=args.freeze_detector or bool(det_cfg.get("freeze_detector", False)),
        init_detector_from=args.init_detector_from,
        init_full_from=args.init_full_from,
        trainable_backbone_layers=(
            args.trainable_backbone_layers
            if args.trainable_backbone_layers is not None
            else int(det_cfg.get("trainable_backbone_layers", 5))
        ),
        min_size=args.min_size or int(det_cfg.get("min_size", 640)),
        max_size=args.max_size or int(det_cfg.get("max_size", 800)),
        epochs=args.epochs or int(train_cfg.get("epochs", 20)),
        batch_size=args.batch_size or int(train_cfg.get("batch_size", 8)),
        grad_accum=args.grad_accum or int(train_cfg.get("grad_accum", 1)),
        warmup_epochs=(
            args.warmup_epochs
            if args.warmup_epochs is not None
            else int(train_cfg.get("warmup_epochs", 2))
        ),
        use_augment=False if args.no_augment else bool(train_cfg.get("augment", True)),
        lr_hdr=float(train_cfg.get("lr_hdr", 0.01)),
        lr_spatial_unet=(
            args.lr_spatial_unet
            if args.lr_spatial_unet is not None
            else (
                float(train_cfg["lr_spatial_unet"])
                if train_cfg.get("lr_spatial_unet") is not None
                else None
            )
        ),
        lr_detector=float(train_cfg.get("lr_detector", 0.0002)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0001)),
        num_workers=num_workers,
        max_train=args.max_train,
        max_val=args.max_val,
        target_classes=data_cfg.get("target_classes"),
        seed=int(proj_cfg.get("seed", 42)),
        use_amp=bool(train_cfg.get("amp", True)),
        hdr_kwargs=hdr_cfg,
        eval_only=args.eval_only,
        eval_every_epoch=args.eval_every_epoch,
        resume=args.resume,
        baseline_ckpt_dir=args.baseline_ckpt_dir,
        snapshot_every_epoch=not args.no_snapshot_every_epoch,
        stop_after_epoch=args.stop_after_epoch,
        extend_lr_scale=args.extend_lr_scale,
        split_mode=args.split_mode or str(data_cfg.get("split_mode", "sequence")),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
