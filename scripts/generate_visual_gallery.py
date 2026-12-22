"""Generate multi-frame visual comparison gallery (8-bit JPG | 8-bit Min-Max | HDR-IRNet | S-Curves).

Can be called:
  1. Automatically from `train_compare.py` (epoch progress snapshots + end-of-run gallery).
  2. Standalone on any finished run (`run_v2_30ep`, `run_v3_30ep`, etc.) in ~15-30s without retraining.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from termalhdr.data import FLIRThermalDataset, discover_flir_splits
from termalhdr.data.tiff_io import read_raw_thermal
from termalhdr.models import build_detector_experiment


def _compute_raw_stats(raw_np: np.ndarray) -> Dict[str, float]:
    raw64 = raw_np.astype(np.float64)
    mn = float(raw64.min())
    mx = float(raw64.max())
    p1, p99 = [float(v) for v in np.percentile(raw64, [1.0, 99.0])]
    dr_full = mx - mn
    dr_bits = math.log2(max(dr_full, 0.0) + 1.0)
    hotspot_ratio = (mx - p99) / max(p99 - p1, 1.0)
    return {
        "dr_full": dr_full,
        "dr_bits": dr_bits,
        "hotspot_ratio": hotspot_ratio,
        "p1": p1,
        "p99": p99,
    }


@torch.no_grad()
def _extract_scurves_for_frame(
    hdr_layer: torch.nn.Module,
    raw_tensor: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Return (x_grid, active_curves [C, N], base_curves_or_None [C, N])."""
    if hasattr(hdr_layer, "eval_palette_curve"):
        return hdr_layer.eval_palette_curve(200, device=device)

    x_grid = torch.linspace(0.0, 1.0, 200, device=device).view(1, 1, 1, 200)
    k_base = hdr_layer.slopes().view(1, -1, 1, 1)
    if hasattr(hdr_layer, "thresholds"):
        b_base = hdr_layer.thresholds().view(1, -1, 1, 1)
    else:
        b_base = hdr_layer.b.view(1, -1, 1, 1)

    if hasattr(hdr_layer, "_compute_bands"):
        base_curves = hdr_layer._compute_bands(x_grid, k_base, b_base).squeeze(0).squeeze(1).detach().cpu().numpy()
    else:
        base_curves = torch.sigmoid(k_base * (x_grid - b_base)).squeeze(0).squeeze(1).detach().cpu().numpy()
    x_np = x_grid.view(-1).cpu().numpy()

    # If v3 scene_mlp is active, compute the exact frame-adapted S-curves for this frame
    if getattr(hdr_layer, "scene_mlp", None) is not None and hasattr(hdr_layer, "_frame_stats"):
        x = raw_tensor.to(device).float()
        if x.ndim == 3:
            x = x.unsqueeze(0)
        x_min, x_max, q_lo, q_mid, q_hi = hdr_layer._frame_stats(x)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)
        dr_bits_norm = torch.log2(torch.clamp(full_span, min=0.0) + 1.0) / 14.0
        robust_bits_norm = torch.log2(torch.clamp(body_span, min=0.0) + 1.0) / 14.0
        hotspot_ratio = torch.clamp((x_max - q_hi) / body_span, 0.0, 50.0)
        hotspot_log = torch.log1p(hotspot_ratio) / math.log1p(50.0)
        median_rel = torch.clamp((q_mid - q_lo) / body_span, 0.0, 1.0)
        stats_vec = torch.cat(
            [
                dr_bits_norm.view(-1, 1),
                robust_bits_norm.view(-1, 1),
                hotspot_log.view(-1, 1),
                median_rel.view(-1, 1),
            ],
            dim=1,
        )
        mod = hdr_layer.scene_mlp(stats_vec)
        delta_b, delta_k = mod.chunk(2, dim=1)
        b_eff = torch.clamp(b_base + 0.15 * torch.tanh(delta_b).unsqueeze(-1).unsqueeze(-1), 0.02, 0.98)
        k_eff = k_base * torch.exp(0.35 * torch.tanh(delta_k).unsqueeze(-1).unsqueeze(-1))
        if hasattr(hdr_layer, "_compute_bands"):
            active_curves = hdr_layer._compute_bands(x_grid, k_eff, b_eff).squeeze(0).squeeze(1).detach().cpu().numpy()
        else:
            active_curves = torch.sigmoid(k_eff * (x_grid - b_eff)).squeeze(0).squeeze(1).detach().cpu().numpy()
        return x_np, active_curves, base_curves

    return x_np, base_curves, None


@torch.no_grad()
def save_single_diagnostic_card(
    hdr_model: torch.nn.Module,
    raw_img: torch.Tensor,
    mm_img: torch.Tensor,
    out_path: Path,
    device: torch.device,
    *,
    jpg_img: Optional[torch.Tensor] = None,
    title_prefix: str = "",
) -> None:
    """Save 3- or 4-panel comparison card: [8-bit JPG] | 8-bit Min-Max | HDR-IRNet | S-Curves."""
    hdr_model.eval()
    pseudo_rgb = hdr_model.encode_pseudo_rgb([raw_img.to(device)])[0].detach().cpu().numpy()
    raw_np = raw_img.squeeze(0).detach().cpu().numpy()
    st = _compute_raw_stats(raw_np)
    x_np, active_curves, base_curves = _extract_scurves_for_frame(hdr_model.hdr_layer, raw_img, device)

    show_luma = (
        hasattr(hdr_model.hdr_layer, "encode_luma")
        and (getattr(hdr_model.hdr_layer, "norm_mode", "") == "gamma_cdf" or getattr(hdr_model.hdr_layer, "use_dde", False))
    )
    luma_np = None
    if show_luma:
        luma_t = hdr_model.hdr_layer.encode_luma(raw_img.to(device).unsqueeze(0))
        luma_np = np.clip(luma_t[0, 0].detach().cpu().numpy(), 0.0, 1.0)

    has_jpg = jpg_img is not None
    n_cols = 3 + (1 if has_jpg else 0) + (1 if show_luma else 0)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.5 * n_cols, 4.3))

    col = 0
    if has_jpg:
        axes[col].imshow(np.clip(jpg_img.numpy().transpose(1, 2, 0), 0.0, 1.0))
        axes[col].set_title("8-bit Camera AGC (JPG)", fontsize=10)
        axes[col].axis("off")
        col += 1

    axes[col].imshow(np.clip(mm_img.numpy().transpose(1, 2, 0), 0.0, 1.0))
    axes[col].set_title("8-bit Linear Min-Max", fontsize=10)
    axes[col].axis("off")
    col += 1

    if show_luma and luma_np is not None:
        axes[col].imshow(luma_np, cmap="gray", vmin=0.0, vmax=1.0)
        axes[col].set_title("Learned Luma (γ-CDF + DDE)", fontsize=10)
        axes[col].axis("off")
        col += 1

    axes[col].imshow(np.clip(pseudo_rgb.transpose(1, 2, 0), 0.0, 1.0))
    axes[col].set_title("HDR-IRNet Pseudo-RGB", fontsize=10)
    axes[col].axis("off")
    col += 1

    ax_c = axes[col]
    for idx in range(active_curves.shape[0]):
        line, = ax_c.plot(x_np, active_curves[idx], linewidth=1.6, label=f"B{idx+1}")
        if base_curves is not None:
            ax_c.plot(x_np, base_curves[idx], linestyle="--", alpha=0.30, color=line.get_color(), linewidth=1.0)
    band_mode = getattr(hdr_model.hdr_layer, "band_mode", "sigmoid")
    ax_c.set_title(f"Learned Bands ({band_mode})", fontsize=10)
    ax_c.set_xlabel("Normalized Body DN")
    ax_c.set_ylabel("Response")
    ax_c.set_ylim(-0.03, 1.03)
    ax_c.grid(alpha=0.3)

    if hasattr(hdr_model.hdr_layer, "describe_parameters"):
        pinfo = hdr_model.hdr_layer.describe_parameters()
        notes = []
        if "gamma" in pinfo:
            notes.append(f"γ={pinfo['gamma'][0]:.3f}")
        if "detail_gain" in pinfo:
            notes.append(f"DDE={pinfo['detail_gain'][0]:.3f}")
        if "noise_floor_ratio" in pinfo:
            notes.append(f"NF={pinfo['noise_floor_ratio'][0]:.3f}")
        if notes:
            ax_c.text(
                0.97, 0.04, " | ".join(notes),
                transform=ax_c.transAxes, ha="right", va="bottom", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85),
            )

    meta_str = f"DR={st['dr_full']:.0f} DN ({st['dr_bits']:.1f} bit) | Hotspot={st['hotspot_ratio']:.2f}"
    suptitle = f"{title_prefix} — {meta_str}" if title_prefix else meta_str
    fig.suptitle(suptitle, fontsize=10.5, y=0.99)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def _select_gallery_indices(
    val_16_ds: Dataset,
    *,
    num_random: int = 6,
    num_high_dr: int = 3,
    num_hotspot: int = 3,
    seed: int = 42,
) -> List[Tuple[str, int, Dict[str, float]]]:
    """Pick diverse validation indices: random + highest DR + highest hotspot ratio."""
    n = len(val_16_ds)
    if n == 0:
        return []

    # Fast scan of up to 400 evenly spaced frames (or all frames if <=400) for DR/hotspot picks
    scan_step = max(1, n // 400)
    scan_indices = list(range(0, n, scan_step))
    stats_by_idx: Dict[int, Dict[str, float]] = {}
    for idx in scan_indices:
        raw_t, _ = val_16_ds[idx]
        stats_by_idx[idx] = _compute_raw_stats(raw_t.squeeze(0).numpy())

    selected: List[Tuple[str, int, Dict[str, float]]] = []
    used: set = set()

    for idx in sorted(scan_indices, key=lambda i: stats_by_idx[i]["hotspot_ratio"], reverse=True):
        if len([x for x in selected if x[0] == "Hotspot"]) >= num_hotspot:
            break
        if idx not in used:
            selected.append(("Hotspot", idx, stats_by_idx[idx]))
            used.add(idx)

    for idx in sorted(scan_indices, key=lambda i: stats_by_idx[i]["dr_full"], reverse=True):
        if len([x for x in selected if x[0] == "High-DR"]) >= num_high_dr:
            break
        if idx not in used:
            selected.append(("High-DR", idx, stats_by_idx[idx]))
            used.add(idx)

    rng = random.Random(seed)
    pool = [i for i in range(n) if i not in used]
    rng.shuffle(pool)
    for idx in pool[:num_random]:
        raw_t, _ = val_16_ds[idx]
        st = _compute_raw_stats(raw_t.squeeze(0).numpy())
        selected.append(("Random", idx, st))
        used.add(idx)

    return selected


@torch.no_grad()
def save_visual_gallery(
    hdr_model: torch.nn.Module,
    val_16_ds: Dataset,
    val_mm_ds: Dataset,
    out_dir: Path,
    device: torch.device,
    *,
    val_jpg_ds: Optional[Dataset] = None,
    num_random: int = 6,
    num_high_dr: int = 3,
    num_hotspot: int = 3,
    seed: int = 42,
    collage_rows: int = 6,
) -> List[Path]:
    """Save individual comparison cards in `out_dir/visual_gallery/` plus 1 compact overview collage."""
    hdr_model.eval()
    picks = _select_gallery_indices(
        val_16_ds,
        num_random=num_random,
        num_high_dr=num_high_dr,
        num_hotspot=num_hotspot,
        seed=seed,
    )
    gallery_dir = out_dir / "visual_gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    has_jpg = val_jpg_ds is not None and len(val_jpg_ds) == len(val_16_ds)
    collage_items: List[Tuple[str, int, Dict[str, float], np.ndarray, np.ndarray, Optional[np.ndarray]]] = []

    for order_idx, (kind, ds_idx, st) in enumerate(picks, start=1):
        raw_t, _ = val_16_ds[ds_idx]
        mm_t, _ = val_mm_ds[ds_idx]
        jpg_t = val_jpg_ds[ds_idx][0] if has_jpg else None

        card_path = gallery_dir / f"{order_idx:02d}_{kind.lower().replace('-', '')}_idx{ds_idx:04d}.png"
        save_single_diagnostic_card(
            hdr_model,
            raw_t,
            mm_t,
            card_path,
            device,
            jpg_img=jpg_t,
            title_prefix=f"#{order_idx:02d} [{kind}] val_idx={ds_idx}",
        )
        saved_paths.append(card_path)

        if len(collage_items) < collage_rows:
            pseudo = hdr_model.encode_pseudo_rgb([raw_t.to(device)])[0].detach().cpu().numpy()
            collage_items.append(
                (
                    kind,
                    ds_idx,
                    st,
                    np.clip(mm_t.numpy().transpose(1, 2, 0), 0.0, 1.0),
                    np.clip(pseudo.transpose(1, 2, 0), 0.0, 1.0),
                    np.clip(jpg_t.numpy().transpose(1, 2, 0), 0.0, 1.0) if jpg_t is not None else None,
                )
            )

    # Build compact multi-row overview collage (2 Hotspot + 2 High-DR + 2 Random)
    if collage_items:
        n_rows = len(collage_items)
        n_cols = 3 if has_jpg else 2
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 3.6 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)
        for r, (kind, ds_idx, st, mm_np, hdr_np, jpg_np) in enumerate(collage_items):
            c = 0
            if has_jpg and jpg_np is not None:
                axes[r, c].imshow(jpg_np)
                if r == 0:
                    axes[r, c].set_title("8-bit Camera AGC (JPG)", fontsize=11)
                axes[r, c].set_ylabel(
                    f"[{kind}] idx={ds_idx}\nDR={st['dr_full']:.0f} ({st['dr_bits']:.1f}b)\nHot={st['hotspot_ratio']:.2f}",
                    fontsize=9,
                )
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
                c += 1

            axes[r, c].imshow(mm_np)
            if r == 0:
                axes[r, c].set_title("8-bit Linear Min-Max", fontsize=11)
            if c == 0:
                axes[r, c].set_ylabel(
                    f"[{kind}] idx={ds_idx}\nDR={st['dr_full']:.0f} ({st['dr_bits']:.1f}b)\nHot={st['hotspot_ratio']:.2f}",
                    fontsize=9,
                )
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            c += 1

            axes[r, c].imshow(hdr_np)
            if r == 0:
                axes[r, c].set_title("HDR-IRNet Pseudo-RGB (S-Eğrisi + Log)", fontsize=11)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

        fig.suptitle("TermalHDR Çoklu Karşılaştırma Galerisi (Hotspot + High-DR + Random)", fontsize=12.5, y=0.995)
        plt.tight_layout()
        collage_path = out_dir / "hdr_vs_8bit_gallery.png"
        plt.savefig(collage_path, dpi=140)
        plt.close(fig)
        saved_paths.insert(0, collage_path)

    return saved_paths


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate multi-frame HDR vs 8-bit visual gallery from checkpoint")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--root", type=Path, default=None, help="FLIR dataset root")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to hdr_irnet_{last,best}.pt")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: ckpt parent)")
    parser.add_argument("--num-random", type=int, default=6)
    parser.add_argument("--num-high-dr", type=int, default=3)
    parser.add_argument("--num-hotspot", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    proj_cfg = cfg.get("project", {})
    data_cfg = cfg.get("data", {})
    det_cfg = cfg.get("detector", {})
    hdr_cfg = cfg.get("hdr_layer", {})

    dataset_root = args.root or Path(data_cfg.get("dataset_root", "data/FLIR_ADAS_v2"))
    out_dir = args.out or args.ckpt.parent
    seed = int(proj_cfg.get("seed", 42))
    target_classes = data_cfg.get("target_classes")

    splits = discover_flir_splits(dataset_root)
    split_key = "val" if "val" in splits else "train"
    ds_16 = FLIRThermalDataset(
        splits[split_key].split_dir,
        mode="16bit",
        target_classes=target_classes,
        tiff_dir=splits[split_key].tiff_dir,
        coco_json=splits[split_key].coco_json,
    )
    ds_mm = FLIRThermalDataset(
        splits[split_key].split_dir,
        mode="8bit_minmax",
        target_classes=ds_16.class_names,
        tiff_dir=splits[split_key].tiff_dir,
        coco_json=splits[split_key].coco_json,
    )
    ds_jpg = None
    try:
        ds_jpg = FLIRThermalDataset(
            splits[split_key].split_dir,
            mode="8bit_jpg",
            target_classes=ds_16.class_names,
            tiff_dir=splits[split_key].tiff_dir,
            coco_json=splits[split_key].coco_json,
        )
    except Exception:
        ds_jpg = None

    # Align on common image_ids and take exact deterministic val split
    id_sets = [{int(s["image_id"]) for s in ds_16.samples}, {int(s["image_id"]) for s in ds_mm.samples}]
    if ds_jpg is not None:
        id_sets.append({int(s["image_id"]) for s in ds_jpg.samples})
    common_ids = sorted(set.intersection(*id_sets))
    if split_key == "val":
        val_ids = common_ids
    else:
        perm = torch.randperm(len(common_ids), generator=torch.Generator().manual_seed(seed)).tolist()
        val_ids = [common_ids[i] for i in perm[: max(1, int(0.15 * len(perm)))]]

    def _sub(ds: FLIRThermalDataset) -> Subset:
        m = {int(s["image_id"]): i for i, s in enumerate(ds.samples)}
        return Subset(ds, [m[iid] for iid in val_ids])

    val_16 = _sub(ds_16)
    val_mm = _sub(ds_mm)
    val_jpg = _sub(ds_jpg) if ds_jpg is not None else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = build_detector_experiment(
        variant="hdr_irnet",
        num_classes=len(ds_16.class_names),
        backbone_name=det_cfg.get("backbone", "fasterrcnn_resnet50_fpn_v2"),
        pretrained_backbone=False,
        freeze_backbone=bool(det_cfg.get("freeze_backbone", False)),
        trainable_backbone_layers=int(det_cfg.get("trainable_backbone_layers", 5)),
        min_size=int(det_cfg.get("min_size", 640)),
        max_size=int(det_cfg.get("max_size", 800)),
        hdr_kwargs=hdr_cfg,
    )
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.to(device)

    paths = save_visual_gallery(
        model,
        val_16,
        val_mm,
        out_dir,
        device,
        val_jpg_ds=val_jpg,
        num_random=args.num_random,
        num_high_dr=args.num_high_dr,
        num_hotspot=args.num_hotspot,
        seed=args.seed,
    )
    print(f"[OK] {len(paths)} görsel kaydedildi -> {out_dir / 'hdr_vs_8bit_gallery.png'} ve {out_dir / 'visual_gallery'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
