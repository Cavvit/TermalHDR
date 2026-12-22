"""16-bit -> 8-bit RGB DR-Adaptive Bypass Visual Comparison (No Detector / No Training).

Compares side-by-side on unseen FLIR ADAS v2 validation frames:
  1) 16-bit Raw Histogram (showing boxcar Narrow-DR vs long-tail High-DR)
  2) Real 8-bit JPG (FLIR Camera ISP)
  3) v5.2 LearnableHDRLayer (Pseudo-RGB)
  4) v5.2.2_cd LearnableHDRLayer (Pseudo-RGB)
  5) Proposed DR-Adaptive Bypass (Clean Denoised Luma-AGC in Narrow-DR -> 3-Ch HDR in High-DR)

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\preview_dr_bypass_rgb.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from termalhdr.data.tiff_io import read_raw_thermal
from termalhdr.models.hdr_layer import LearnableHDRLayer

DEFAULT_CONFIG = REPO_ROOT / "configs" / "v52_resnet50_stage2_finetune.yaml"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "FLIR_ADAS_v2" / "images_thermal_train"
DEFAULT_DRIVE_OUT = Path(r"G:\Drive'ım\TermalHDR_Colab_Outputs")
DEFAULT_V52_CKPT = DEFAULT_DRIVE_OUT / "run_v52_stage2_finetune" / "hdr_irnet_best.pt"
DEFAULT_V522_CD_CKPT = DEFAULT_DRIVE_OUT / "run_v522_cooldown_8ep" / "hdr_irnet_best.pt"
DEFAULT_VAL_CSV = DEFAULT_DRIVE_OUT / "run_v51_resnet50_50ep" / "high_dr_eval" / "val_dr_stats.csv"
DEFAULT_OUT_DIR = REPO_ROOT.parents[1] / "Deney_Sonuclari" / "dr_bypass_preview"


class PerceptualYChromaHDR(nn.Module):
    """16-bit -> 8-bit RGB via Y (Sharp Structure) + Smooth Monotonic 3-Ch Chroma.

    - All 3 RGB channels move together smoothly along a continuous perceptual
      thermal trajectory (~800+ distinct intermediate 8-bit RGB levels instead
      of 256 gray steps), so objects never split into harsh red/green patches.
    - All sharpness (plateau gamma-CDF + gentle CLAHE + noise-gated 16-bit DDE)
      lives strictly in Luminance (Y), keeping edges crisp even in Narrow-DR.
    """

    # Smooth monotonic Soft-Ironbow / Inferno-Natural anchors in RGB [0, 1]
    # (No blue<->yellow complementary inversion; harmonious dark->warm->bright):
    # Deep charcoal -> muted plum -> warm copper -> golden amber -> bright ivory
    _PALETTE_ANCHORS = np.array(
        [
            [0.05, 0.04, 0.10],  # 0.00: coldest background (deep charcoal)
            [0.24, 0.11, 0.28],  # 0.20: cool shadow / sky (muted plum)
            [0.52, 0.22, 0.26],  # 0.40: mid-cool structure (warm burgundy)
            [0.78, 0.42, 0.22],  # 0.60: mid-warm body (soft copper)
            [0.94, 0.72, 0.34],  # 0.80: warm targets (golden amber)
            [0.99, 0.96, 0.88],  # 1.00: hottest spots (bright ivory)
        ],
        dtype=np.float32,
    )
    _PALETTE_POS = np.array([0.0, 0.20, 0.40, 0.60, 0.80, 1.0], dtype=np.float32)

    def __init__(
        self,
        *,
        luma_gamma: float = 0.68,
        luma_plateau_max: float = 0.05,
        clahe_clip: float = 1.8,
        clahe_mix: float = 0.42,
        dde_gain: float = 0.15,
        chroma_narrow: float = 0.72,
        chroma_high: float = 0.96,
        tau_dn: float = 900.0,
        slope_dn: float = 250.0,
    ) -> None:
        super().__init__()
        self.luma_gamma = float(luma_gamma)
        self.luma_plateau_max = float(luma_plateau_max)
        self.clahe_clip = float(clahe_clip)
        self.clahe_mix = float(clahe_mix)
        self.dde_gain = float(dde_gain)
        self.chroma_narrow = float(chroma_narrow)
        self.chroma_high = float(chroma_high)
        self.tau_dn = float(tau_dn)
        self.slope_dn = float(slope_dn)

    @classmethod
    def _eval_smooth_palette(cls, t_01: np.ndarray) -> np.ndarray:
        """Evaluate continuous smooth 3-channel RGB curve for t in [0, 1]."""
        t = np.clip(t_01, 0.0, 1.0).astype(np.float32)
        out = np.empty((*t.shape, 3), dtype=np.float32)
        for ch in range(3):
            out[..., ch] = np.interp(t, cls._PALETTE_POS, cls._PALETTE_ANCHORS[:, ch])
        return out

    def _plateau_gamma_cdf(self, x_lin: torch.Tensor, nb: int = 128) -> torch.Tensor:
        hist = torch.histc(x_lin, bins=nb, min=0.0, max=1.0)
        pmf = hist / torch.clamp(hist.sum(), min=1.0)
        pmf = torch.clamp(pmf, max=self.luma_plateau_max)
        p_g = torch.pow(pmf + 1e-5, self.luma_gamma)
        p_g = p_g / torch.clamp(p_g.sum(), min=1e-8)
        cdf = torch.cat([p_g.new_zeros(1), torch.cumsum(p_g, dim=0)])
        cdf = torch.clamp(cdf / torch.clamp(cdf[-1], min=1e-8), 0.0, 1.0)
        scaled = x_lin * float(nb)
        idx0 = torch.clamp(scaled.long(), 0, nb - 1)
        frac = scaled - idx0.to(scaled.dtype)
        return cdf[idx0] + frac * (cdf[idx0 + 1] - cdf[idx0])

    @torch.no_grad()
    def forward(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        x = x_raw.float()
        flat = x.flatten(2)
        qs = torch.tensor([0.005, 0.01, 0.99, 0.995], device=x.device, dtype=x.dtype)
        q_vals = torch.quantile(flat, qs, dim=-1)
        q005 = q_vals[0].unsqueeze(-1).unsqueeze(-1)
        q01 = q_vals[1].unsqueeze(-1).unsqueeze(-1)
        q99 = q_vals[2].unsqueeze(-1).unsqueeze(-1)
        q995 = q_vals[3].unsqueeze(-1).unsqueeze(-1)
        body_span = torch.clamp(q99 - q01, min=1.0)
        g_dr = torch.sigmoid((body_span - self.tau_dn) / self.slope_dn)

        outs: List[torch.Tensor] = []
        for b in range(x.shape[0]):
            frame = x[b, 0]
            bs_val = float(body_span[b].item())
            g_val = float(g_dr[b].item())

            # 1) Robust [P0.5, P99.5] linear base + plateau gamma-CDF
            lo_b = q005[b, 0, 0, 0]
            hi_b = q995[b, 0, 0, 0]
            span_b = torch.clamp(hi_b - lo_b, min=1.0)
            x_lin = torch.clamp((frame - lo_b) / span_b, 0.0, 1.0)
            base_cdf = self._plateau_gamma_cdf(x_lin)

            # 2) Sharp Luminance (Y): gentle CLAHE + noise-gated 16-bit DDE (no edge blur!)
            cdf_u8 = np.clip(np.round(base_cdf.detach().cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
            clahe_01 = clahe.apply(cdf_u8).astype(np.float32) / 255.0
            y_np = (1.0 - self.clahe_mix) * base_cdf.detach().cpu().numpy() + self.clahe_mix * clahe_01
            y_t = torch.from_numpy(y_np).to(device=x.device, dtype=x.dtype)

            d_in = frame.unsqueeze(0).unsqueeze(0)
            blur_fine = F.avg_pool2d(d_in, kernel_size=3, stride=1, padding=1)
            blur_mid = F.avg_pool2d(F.avg_pool2d(d_in, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
            local_sq = F.avg_pool2d(F.avg_pool2d(d_in * d_in, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
            local_std = torch.sqrt(torch.clamp(local_sq - blur_mid * blur_mid, min=0.0) + 1e-6)
            floor = max(bs_val * 0.045, 7.0)
            detail = 0.55 * torch.tanh(1.8 * (d_in - blur_fine) / (local_std + floor)) + \
                     0.45 * torch.tanh(1.4 * (blur_fine - blur_mid) / (local_std + floor))
            y_sharp = torch.clamp(y_t + self.dde_gain * detail[0, 0], 0.0, 1.0)

            # Robust final Y stretch
            y_lo = torch.quantile(y_sharp.reshape(-1), 0.005)
            y_hi = torch.quantile(y_sharp.reshape(-1), 0.995)
            y_sharp = torch.clamp((y_sharp - y_lo) / torch.clamp(y_hi - y_lo, min=1e-4), 0.0, 1.0)
            y_sharp_np = y_sharp.detach().cpu().numpy().astype(np.float32)

            # 3) Smooth 3-Channel Chrominance from lightly smoothed 16-bit thermal CDF
            t_smooth = cv2.GaussianBlur(base_cdf.detach().cpu().numpy().astype(np.float32), (3, 3), 0.8)
            pal_rgb = self._eval_smooth_palette(t_smooth)  # [H, W, 3] in [0, 1]

            # Transfer crisp Y_sharp onto smooth (Cr, Cb) in YCrCb space
            pal_ycrcb = cv2.cvtColor(pal_rgb, cv2.COLOR_RGB2YCrCb)
            chroma_scale = self.chroma_narrow + (self.chroma_high - self.chroma_narrow) * g_val
            cr = 0.5 + chroma_scale * (pal_ycrcb[..., 1] - 0.5)
            cb = 0.5 + chroma_scale * (pal_ycrcb[..., 2] - 0.5)
            merged_ycrcb = np.stack([y_sharp_np, np.clip(cr, 0.0, 1.0), np.clip(cb, 0.0, 1.0)], axis=-1).astype(np.float32)
            out_rgb = np.clip(cv2.cvtColor(merged_ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)

            outs.append(torch.from_numpy(out_rgb).permute(2, 0, 1).to(device=x.device, dtype=x.dtype))

        info = {
            "body_span_dn": float(body_span[0].item()),
            "g_blend": float(g_dr[0].item()),
            "chroma_scale": float(self.chroma_narrow + (self.chroma_high - self.chroma_narrow) * float(g_dr[0].item())),
        }
        return torch.stack(outs, dim=0), info


def load_hdr_layer_only(cfg_path: Path, ckpt_path: Path, device: torch.device) -> LearnableHDRLayer:
    """Load only LearnableHDRLayer weights from a full Faster R-CNN checkpoint."""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    hdr_cfg = dict(cfg.get("hdr_layer", {}))
    layer = LearnableHDRLayer(**hdr_cfg)

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    hdr_state = {
        k[len("hdr_layer."):]: v
        for k, v in state.items()
        if k.startswith("hdr_layer.")
    }
    if not hdr_state:
        raise RuntimeError(f"No 'hdr_layer.*' keys found in {ckpt_path}")
    layer.load_state_dict(hdr_state, strict=True)
    layer.to(device).eval()
    return layer


def tensor_to_uint8_rgb(t: torch.Tensor) -> np.ndarray:
    """Convert [1, 3, H, W] float tensor in [0, 1] -> [H, W, 3] uint8 RGB."""
    arr = t[0].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return np.round(arr * 255.0).astype(np.uint8)


def select_representative_frames(
    val_csv: Path,
    data_dir: Path,
    custom_stems: List[str] | None = None,
) -> List[Dict[str, Any]]:
    """Select 3 Narrow-DR + 2 Robust-HDR + 1 Hotspot unseen validation frames."""
    tiff_dir = data_dir / "analyticsData"
    jpg_dir = data_dir / "data"
    rows: List[Dict[str, Any]] = []
    with open(val_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stem = Path(r["file_name"]).stem
            tp = tiff_dir / f"{stem}.tiff"
            if not tp.exists():
                tp = tiff_dir / f"{stem}.tif"
            jp = jpg_dir / f"{stem}.jpg"
            if not tp.exists() or not jp.exists():
                continue
            rows.append({
                "stem": stem,
                "short": stem.split("-frame-")[-1][:12] if "-frame-" in stem else stem[:14],
                "tiff_path": tp,
                "jpg_path": jp,
                "dr_full": float(r["dr_full"]),
                "dr_robust": float(r["dr_robust"]),
                "hotspot_ratio": float(r["hotspot_ratio"]),
                "num_gt": int(r["num_gt_boxes"]),
            })

    if custom_stems:
        picked = []
        for s in custom_stems:
            matches = [r for r in rows if s in r["stem"]]
            if matches:
                m = dict(matches[0])
                m["group"] = "Custom"
                picked.append(m)
        return picked

    picked: List[Dict[str, Any]] = []
    used = set()

    def _pick(candidates: List[Dict[str, Any]], label: str, idx: int = 0) -> None:
        filt = [c for c in candidates if c["stem"] not in used]
        if not filt:
            return
        chosen = dict(filt[min(idx, len(filt) - 1)])
        chosen["group"] = label
        used.add(chosen["stem"])
        picked.append(chosen)

    # 1) Very narrow DR (boxcar histogram, rich objects)
    narrow_very = sorted(
        [r for r in rows if r["dr_robust"] < 480 and r["num_gt"] >= 6],
        key=lambda x: x["dr_robust"],
    )
    _pick(narrow_very, "Dar-DR (Çok Dar)", idx=len(narrow_very) // 4)

    # 2) Typical normal_dr_bottom50 (~500-680 DN, rich objects)
    narrow_mid = sorted(
        [r for r in rows if 500 <= r["dr_robust"] <= 680 and r["num_gt"] >= 8],
        key=lambda x: x["num_gt"],
        reverse=True,
    )
    _pick(narrow_mid, "Dar-DR (Normal)", idx=0)

    # 3) Transition normal_dr (~700-880 DN)
    narrow_hi = sorted(
        [r for r in rows if 700 <= r["dr_robust"] <= 880 and r["num_gt"] >= 8],
        key=lambda x: x["num_gt"],
        reverse=True,
    )
    _pick(narrow_hi, "Geçiş-DR (Orta)", idx=0)

    # 4 & 5) Robust HDR Top-20 (>= 1435 DN)
    hdr_cands = sorted(
        [r for r in rows if r["dr_robust"] >= 1435 and r["num_gt"] >= 8],
        key=lambda x: x["dr_robust"],
        reverse=True,
    )
    _pick(hdr_cands, "Yüksek-DR (HDR #1)", idx=2)
    _pick(hdr_cands, "Yüksek-DR (HDR #2)", idx=len(hdr_cands) // 3)

    # 6) Extreme Hotspot Top-10
    hs_cands = sorted(
        [r for r in rows if r["hotspot_ratio"] >= 5.5 and r["num_gt"] >= 6],
        key=lambda x: x["hotspot_ratio"],
        reverse=True,
    )
    _pick(hs_cands, "Hotspot (Aşırı Parlama)", idx=1)

    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="16-bit -> 8-bit RGB DR-Adaptive Bypass Visual Comparison")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--v52-ckpt", type=Path, default=DEFAULT_V52_CKPT)
    parser.add_argument("--v522-cd-ckpt", type=Path, default=DEFAULT_V522_CD_CKPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tau", type=float, default=900.0, help="DR-Bypass gate center in DN (body_span P99-P1)")
    parser.add_argument("--slope", type=float, default=220.0, help="DR-Bypass gate smoothness in DN")
    parser.add_argument("--stems", nargs="*", default=None, help="Optional specific frame stem substrings")
    parser.add_argument("--save-individual", action="store_true", help="Save individual 8-bit PNGs per method")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Preview] Device: {device}")
    print(f"[Preview] Loading v5.2 HDR layer from {args.v52_ckpt} ...")
    hdr_v52 = load_hdr_layer_only(args.config, args.v52_ckpt, device)
    print(f"[Preview] Loading v5.2.2_cd HDR layer from {args.v522_cd_ckpt} ...")
    hdr_v522_cd = load_hdr_layer_only(args.config, args.v522_cd_ckpt, device)

    proposed = PerceptualYChromaHDR(
        tau_dn=args.tau,
        slope_dn=args.slope,
    ).to(device).eval()

    frames = select_representative_frames(args.val_csv, args.data_dir, args.stems)
    if not frames:
        raise RuntimeError("No matching frames found.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_individual:
        (args.out_dir / "frames").mkdir(parents=True, exist_ok=True)

    n = len(frames)
    fig, axes = plt.subplots(n, 5, figsize=(23, 3.6 * n), gridspec_kw={"width_ratios": [1.05, 1.25, 1.25, 1.25, 1.25]})
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "16-bit Ham Histogram\n(Gövde & Kuyruk Dağılımı)",
        "8-bit JPG\n(FLIR Kamera ISP)",
        "v5.2 (Pseudo-RGB)\n[Mevcut Model]",
        "v5.2.2_cd (Pseudo-RGB)\n[Mevcut Lider]",
        "Önerilen: Y-Netlik + Ara-Renk\n(Pürüzsüz Monotonik 3-Kanal)",
    ]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=11, fontweight="bold", pad=10)

    print(f"\n{'Grup':24s} | {'Kare':12s} | {'dr_rob':>7s} | {'body_P99-P1':>11s} | {'chroma':>6s}")
    print("-" * 74)

    for r_idx, fr in enumerate(frames):
        raw_f32 = read_raw_thermal(fr["tiff_path"], require_high_bit=True)
        jpg_bgr = cv2.imread(str(fr["jpg_path"]), cv2.IMREAD_COLOR)
        jpg_rgb = cv2.cvtColor(jpg_bgr, cv2.COLOR_BGR2RGB)

        x_t = torch.from_numpy(raw_f32).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            rgb_v52 = tensor_to_uint8_rgb(hdr_v52(x_t))
            rgb_v522_cd = tensor_to_uint8_rgb(hdr_v522_cd(x_t))
            out_prop, info = proposed(x_t)
            rgb_prop = tensor_to_uint8_rgb(out_prop)

        bs = info["body_span_dn"]
        cs = info["chroma_scale"]
        print(f"{fr['group']:24s} | {fr['short']:12s} | {fr['dr_robust']:7.1f} | {bs:11.1f} | {cs:6.2f}")

        if args.save_individual:
            fdir = args.out_dir / "frames"
            tag = f"{r_idx+1:02d}_{fr['short']}"
            cv2.imwrite(str(fdir / f"{tag}_1_8bit_jpg.png"), cv2.cvtColor(jpg_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(fdir / f"{tag}_2_v52.png"), cv2.cvtColor(rgb_v52, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(fdir / f"{tag}_3_v522_cd.png"), cv2.cvtColor(rgb_v522_cd, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(fdir / f"{tag}_4_y_chroma.png"), cv2.cvtColor(rgb_prop, cv2.COLOR_RGB2BGR))

        # Col 0: Raw 16-bit histogram
        ax_h = axes[r_idx, 0]
        p05, p995 = np.percentile(raw_f32, [0.5, 99.5])
        ax_h.hist(raw_f32.ravel(), bins=80, color="#3b82f6", alpha=0.82, edgecolor="none")
        ax_h.axvline(p05, color="#ef4444", linestyle="--", linewidth=1.1, label="P0.5/P99.5")
        ax_h.axvline(p995, color="#ef4444", linestyle="--", linewidth=1.1)
        ax_h.set_yticks([])
        ax_h.tick_params(axis="x", labelsize=8)
        ax_h.set_facecolor("#f8fafc")
        ax_h.text(
            0.03, 0.94,
            f"{fr['group']}\n"
            f"DR_rob: {fr['dr_robust']:.0f} DN | Full: {fr['dr_full']:.0f}\n"
            f"Chroma: {cs:.2f} | GT: {fr['num_gt']}\n"
            f"Kare: {fr['short']}",
            transform=ax_h.transAxes,
            va="top", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
        )

        # Col 1..4: Images
        for c_idx, img in enumerate([jpg_rgb, rgb_v52, rgb_v522_cd, rgb_prop], start=1):
            ax = axes[r_idx, c_idx]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1")
                spine.set_linewidth(0.8)

    plt.tight_layout(pad=1.0, w_pad=0.6, h_pad=0.9)
    out_png = args.out_dir / "y_chroma_rgb_comparison.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Preview] Saved comparison sheet -> {out_png}")


if __name__ == "__main__":
    main()
