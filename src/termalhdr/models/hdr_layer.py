"""Differentiable 14/16-bit -> Pseudo-RGB front-end layer for HDR-IRNet (SAYZEK Konu 47).

v3 Upgrades (data-driven from run_v2_30ep High-DR & Hotspot analysis):
  1. Robust per-frame quantile body normalization (default P1-P99) so extreme hot spots
     (headlights, exhausts, sun glare) never compress the thermal contrast of the scene body.
  2. Dedicated differentiable highlight-tail log branch (>P99) + optional full-range log branch
     so high-temperature objects retain detail instead of flat-clipping.
  3. Hard-bounded learnable thresholds `b_c in [b_min, b_max]` (default `[0.05, 0.95]`) via
     sigmoid reparametrization + diversity spread regularizer, eliminating channel saturation.
  4. Lightweight scene-adaptive modulation MLP reading 4 frame-level radiometric statistics
     (`[dr_bits, robust_bits, hotspot_log, median_rel]`) to adapt `(b_c, k_c)` to bimodal
     narrow-DR vs wide-DR thermal scenes.
  5. Robust `[P0.5, P99.5]` output channel scaling so single outlier pixels never crush
     the final Pseudo-RGB contrast.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _logit(p: torch.Tensor) -> torch.Tensor:
    p_safe = torch.clamp(p, 1e-4, 1.0 - 1e-4)
    return torch.log(p_safe / (1.0 - p_safe))


class _ConvGNAct(nn.Module):
    """3x3 Conv + GroupNorm + GELU block (batch-size & frozen-detector safe)."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while g > 1 and (out_ch % g) != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DSConvGNAct(nn.Module):
    """Depthwise-Separable 3x3 + 1x1 Conv + GroupNorm + GELU (MobileNet-style ultra-light block)."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while g > 1 and (out_ch % g) != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpatialHDRUNet(nn.Module):
    """Lightweight 3-level spatial U-Net producing pixel-wise (band_attn, gain, offset).

    Zero-initialized output head guarantees Epoch-0 identity behavior (starts strictly as v4.2).
    Uses bilinear upsampling matched to skip spatial sizes so arbitrary crop dimensions work.
    v5.1 adds optional `downsample_factor` (e.g. 2 -> 256x320), `depthwise=True` (MobileNet DW+PW),
    and `use_amp=True` (FP16 Tensor Core execution) cutting compute by ~70x (<0.4 GFLOPs).
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        *,
        downsample_factor: int = 1,
        depthwise: bool = False,
        use_amp: bool = False,
    ) -> None:
        super().__init__()
        c = int(base_channels)
        self.in_channels = int(in_channels)
        self.downsample_factor = max(1, int(downsample_factor))
        self.depthwise = bool(depthwise)
        self.use_amp = bool(use_amp)

        blk = _DSConvGNAct if self.depthwise else _ConvGNAct
        self.enc1 = nn.Sequential(blk(in_channels, c), blk(c, c))
        self.enc2 = nn.Sequential(blk(c, 2 * c), blk(2 * c, 2 * c))
        self.enc3 = nn.Sequential(blk(2 * c, 4 * c), blk(4 * c, 4 * c))
        self.bottleneck = nn.Sequential(blk(4 * c, 4 * c), blk(4 * c, 4 * c))

        self.dec3 = blk(8 * c, 2 * c)
        self.dec2 = blk(4 * c, c)
        self.dec1 = blk(2 * c, c)

        # Output: [band_attn (C_in), local_gain (3), local_offset (3)]
        self.out_head = nn.Conv2d(c, self.in_channels + 6, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_hw = feats.shape[-2:]
        amp_on = self.use_amp and feats.is_cuda
        with torch.amp.autocast(device_type=feats.device.type, enabled=amp_on):
            x = feats
            if self.downsample_factor > 1:
                x = F.avg_pool2d(
                    x,
                    kernel_size=self.downsample_factor,
                    stride=self.downsample_factor,
                    ceil_mode=True,
                )
            s1 = self.enc1(x)
            s2 = self.enc2(F.avg_pool2d(s1, kernel_size=2, stride=2, ceil_mode=True))
            s3 = self.enc3(F.avg_pool2d(s2, kernel_size=2, stride=2, ceil_mode=True))
            b = self.bottleneck(F.avg_pool2d(s3, kernel_size=2, stride=2, ceil_mode=True))

            u3 = F.interpolate(b, size=s3.shape[-2:], mode="bilinear", align_corners=False)
            d3 = self.dec3(torch.cat([u3, s3], dim=1))
            u2 = F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            d2 = self.dec2(torch.cat([u2, s2], dim=1))
            u1 = F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
            d1 = self.dec1(torch.cat([u1, s1], dim=1))

            out = self.out_head(d1)
            if out.shape[-2:] != orig_hw:
                out = F.interpolate(out, size=orig_hw, mode="bilinear", align_corners=False)

        out = out.float()
        band_attn = out[:, : self.in_channels]
        local_gain = out[:, self.in_channels : self.in_channels + 3]
        local_offset = out[:, self.in_channels + 3 : self.in_channels + 6]
        return band_attn, local_gain, local_offset


class LearnableHDRLayer(nn.Module):
    """Trainable multi-band dynamic range compression layer for 14/16-bit thermal frames."""

    VALID_NORM_MODES = {"minmax", "log_minmax", "sensor_max", "quantile", "quantile_dual", "gamma_cdf"}
    VALID_BAND_MODES = {"sigmoid", "bandpass", "hybrid"}
    VALID_INIT_PROJ_MODES = {"spectral", "luma"}

    def __init__(
        self,
        num_bands: int = 8,
        norm_mode: str = "quantile_dual",
        max_dn: float = 16383.0,
        use_log_branch: bool = True,
        use_residual_skip: bool = True,
        init_slope: float = 8.0,
        q_low: float = 0.01,
        q_high: float = 0.99,
        b_min: float = 0.05,
        b_max: float = 0.95,
        use_scene_adaptive: bool = True,
        robust_output_stretch: bool = True,
        min_band_gap: float = 0.05,
        init_gamma: float = 0.50,
        gamma_bins: int = 128,
        use_dde: bool = False,
        init_detail_gain: float = 0.20,
        init_noise_floor_ratio: float = 0.04,
        band_mode: str = "sigmoid",
        use_spatial_unet: bool = False,
        spatial_unet_channels: int = 32,
        spatial_unet_downsample: int = 1,
        spatial_unet_depthwise: bool = False,
        spatial_unet_amp: bool = False,
        init_proj_mode: str = "spectral",
        proj_decorr_weight: float = 0.5,
        rgb_corr_weight: float = 8.0,
        use_plateau_floor: bool = False,
        init_span_floor: float = 700.0,
        pmf_plateau_max: float = 0.08,
        use_dr_gate: bool = False,
        init_dr_gate_tau: float = 700.0,
        init_dr_gate_alpha: float = 1.0,
        dr_gate_min_scale: float = 0.25,
    ) -> None:
        super().__init__()
        if norm_mode not in self.VALID_NORM_MODES:
            raise ValueError(f"Invalid norm_mode: {norm_mode}. Choose from {sorted(self.VALID_NORM_MODES)}")
        if band_mode not in self.VALID_BAND_MODES:
            raise ValueError(f"Invalid band_mode: {band_mode}. Choose from {sorted(self.VALID_BAND_MODES)}")
        if init_proj_mode not in self.VALID_INIT_PROJ_MODES:
            raise ValueError(
                f"Invalid init_proj_mode: {init_proj_mode}. Choose from {sorted(self.VALID_INIT_PROJ_MODES)}"
            )
        if not (0.0 <= q_low < q_high <= 1.0):
            raise ValueError(f"Invalid quantile bounds: q_low={q_low}, q_high={q_high}")
        if not (0.0 <= b_min < b_max <= 1.0):
            raise ValueError(f"Invalid threshold bounds: b_min={b_min}, b_max={b_max}")

        self.num_bands = num_bands
        self.norm_mode = norm_mode
        self.band_mode = band_mode
        self.max_dn = float(max_dn)
        self.use_log_branch = use_log_branch
        self.use_residual_skip = use_residual_skip
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.b_min = float(b_min)
        self.b_max = float(b_max)
        self.use_scene_adaptive = bool(use_scene_adaptive)
        self.robust_output_stretch = bool(robust_output_stretch)
        self.min_band_gap = float(min_band_gap)
        self.gamma_bins = int(gamma_bins)
        self.use_dde = bool(use_dde)
        self.use_highlight_tail = norm_mode in {"quantile_dual", "gamma_cdf"}
        self.use_spatial_unet = bool(use_spatial_unet)
        self.spatial_unet_channels = int(spatial_unet_channels)
        self.spatial_unet_downsample = max(1, int(spatial_unet_downsample))
        self.spatial_unet_depthwise = bool(spatial_unet_depthwise)
        self.spatial_unet_amp = bool(spatial_unet_amp)
        self.init_proj_mode = str(init_proj_mode)
        self.proj_decorr_weight = float(proj_decorr_weight)
        self.rgb_corr_weight = float(rgb_corr_weight)
        self.use_plateau_floor = bool(use_plateau_floor)
        self.pmf_plateau_max = float(pmf_plateau_max)
        self.use_dr_gate = bool(use_dr_gate)
        self.dr_gate_min_scale = float(dr_gate_min_scale)

        if self.use_plateau_floor:
            sf_u = max(0.01, min(0.99, (float(init_span_floor) - 100.0) / 1400.0))
            self.raw_span_floor = nn.Parameter(_logit(torch.tensor(sf_u, dtype=torch.float32)))
        else:
            self.raw_span_floor = None

        if self.use_dr_gate:
            tau_u = max(0.01, min(0.99, (float(init_dr_gate_tau) - 250.0) / 1250.0))
            alp_u = max(0.01, min(0.99, (float(init_dr_gate_alpha) - 0.4) / 2.1))
            self.raw_dr_gate_tau = nn.Parameter(_logit(torch.tensor(tau_u, dtype=torch.float32)))
            self.raw_dr_gate_alpha = nn.Parameter(_logit(torch.tensor(alp_u, dtype=torch.float32)))
        else:
            self.raw_dr_gate_tau = None
            self.raw_dr_gate_alpha = None

        if norm_mode == "gamma_cdf":
            g_u = (float(init_gamma) - 0.05) / 0.90
            self.raw_gamma = nn.Parameter(_logit(torch.tensor(g_u, dtype=torch.float32)))
        else:
            self.raw_gamma = None

        if self.use_dde:
            dg_u = float(init_detail_gain) / 0.60
            nf_u = (float(init_noise_floor_ratio) - 0.01) / 0.15
            self.raw_detail_gain = nn.Parameter(_logit(torch.tensor(dg_u, dtype=torch.float32)))
            self.raw_noise_floor = nn.Parameter(_logit(torch.tensor(nf_u, dtype=torch.float32)))
            self.dde_mix = nn.Parameter(torch.tensor([0.65, 0.35], dtype=torch.float32))
        else:
            self.raw_detail_gain = None
            self.raw_noise_floor = None
            self.dde_mix = None

        # Inverse softplus initialization so initial k_c ~= init_slope
        init_raw_k = math.log(math.exp(max(init_slope - 0.5, 0.1)) - 1.0)
        self.raw_k = nn.Parameter(torch.full((1, num_bands, 1, 1), init_raw_k, dtype=torch.float32))

        # Parameter name `b` is kept for API/test compatibility; stored in logit space and
        # mapped into [b_min, b_max] by `self.thresholds()` so channels cannot saturate.
        target_b = torch.linspace(b_min + 0.04, b_max - 0.04, steps=num_bands, dtype=torch.float32)
        u_init = (target_b - b_min) / max(b_max - b_min, 1e-6)
        self.b = nn.Parameter(_logit(u_init).view(1, num_bands, 1, 1))

        if self.use_scene_adaptive:
            self.scene_mlp = nn.Sequential(
                nn.Linear(4, 16),
                nn.GELU(),
                nn.Linear(16, 2 * num_bands),
            )
            # Near-zero init so training starts cleanly from base S-curves with step-1 gradients
            nn.init.normal_(self.scene_mlp[2].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.scene_mlp[2].bias)
        else:
            self.scene_mlp = None

        if use_residual_skip:
            self.local_contrast = nn.Sequential(
                nn.Conv2d(num_bands, num_bands, kernel_size=3, padding=1, groups=num_bands, bias=True),
                nn.GELU(),
            )
            nn.init.zeros_(self.local_contrast[0].weight)
            nn.init.zeros_(self.local_contrast[0].bias)
        else:
            self.local_contrast = None

        extra_channels = (1 if self.use_highlight_tail else 0) + (1 if use_log_branch else 0)
        in_proj_channels = num_bands + extra_channels
        self.proj = nn.Conv2d(in_proj_channels, 3, kernel_size=1, bias=True)
        init_res = 1.0 if self.init_proj_mode == "luma" else 0.15
        self.residual_weight = nn.Parameter(torch.tensor(init_res, dtype=torch.float32))
        self._last_rgb_corr_loss: Optional[torch.Tensor] = None
        self._last_spatial_stats: Dict[str, float] = {}
        if self.use_spatial_unet:
            self.spatial_unet: Optional[SpatialHDRUNet] = SpatialHDRUNet(
                in_channels=in_proj_channels,
                base_channels=self.spatial_unet_channels,
                downsample_factor=self.spatial_unet_downsample,
                depthwise=self.spatial_unet_depthwise,
                use_amp=self.spatial_unet_amp,
            )
        else:
            self.spatial_unet = None
        self._init_projection(in_proj_channels)

    def _init_projection(self, in_channels: int) -> None:
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.zero_()
            n_b = min(self.num_bands, in_channels)
            if self.init_proj_mode == "luma":
                # Balanced grayscale-compatible init for frozen 8-bit AGC detector proof runs
                if n_b > 0:
                    self.proj.weight[:, :n_b, 0, 0] = 0.20 / float(n_b)
                idx = n_b
                if self.use_highlight_tail and idx < in_channels:
                    self.proj.weight[:, idx, 0, 0] = 0.08
                    idx += 1
                if self.use_log_branch and idx < in_channels:
                    self.proj.weight[:, idx, 0, 0] = 0.05
                return

            # Spectral-ordered initialization: Cold bands -> B, Mid bands -> G, Hot bands -> R
            if n_b > 0:
                pos = torch.linspace(0.0, 1.0, steps=n_b, dtype=torch.float32)
                centers = (0.88, 0.50, 0.12)  # R=hot, G=mid, B=cold
                sigma = 0.16
                for rgb_ch, c in enumerate(centers):
                    w = torch.exp(-0.5 * ((pos - c) / sigma) ** 2)
                    w = 1.5 * w / torch.clamp(w.sum(), min=1e-6)
                    self.proj.weight[rgb_ch, :n_b, 0, 0] = w
            idx = n_b
            if self.use_highlight_tail and idx < in_channels:
                # >P99 hotspots glow bright red-orange
                self.proj.weight[0, idx, 0, 0] = 0.50
                self.proj.weight[1, idx, 0, 0] = 0.15
                self.proj.weight[2, idx, 0, 0] = 0.00
                idx += 1
            if self.use_log_branch and idx < in_channels:
                # Subtle global log context without washing out spectral hues
                self.proj.weight[:, idx, 0, 0] = 0.03

    def slopes(self) -> torch.Tensor:
        return F.softplus(self.raw_k) + 0.5

    def thresholds(self) -> torch.Tensor:
        """Bounded S-curve thresholds strictly inside [b_min, b_max]."""
        return self.b_min + (self.b_max - self.b_min) * torch.sigmoid(self.b)

    def gamma_value(self) -> Optional[torch.Tensor]:
        """Learnable gamma in [0.05, 0.95] for gamma_cdf mode."""
        if self.raw_gamma is None:
            return None
        return 0.05 + 0.90 * torch.sigmoid(self.raw_gamma)

    def detail_gain(self) -> Optional[torch.Tensor]:
        """Learnable 16-bit DDE detail gain in (0, 0.60)."""
        if self.raw_detail_gain is None:
            return None
        return 0.60 * torch.sigmoid(self.raw_detail_gain)

    def noise_floor_ratio(self) -> Optional[torch.Tensor]:
        """Learnable DDE noise-floor ratio relative to body_span in [0.01, 0.16]."""
        if self.raw_noise_floor is None:
            return None
        return 0.01 + 0.15 * torch.sigmoid(self.raw_noise_floor)

    def span_floor_value(self) -> Optional[torch.Tensor]:
        """Learnable v5.2 minimum DN span floor in [100, 1500] DN."""
        if self.raw_span_floor is None:
            return None
        return 100.0 + 1400.0 * torch.sigmoid(self.raw_span_floor)

    def dr_gate_tau_value(self) -> Optional[torch.Tensor]:
        """Learnable v5.2 DR-gate midpoint threshold in [250, 1500] DN."""
        if self.raw_dr_gate_tau is None:
            return None
        return 250.0 + 1250.0 * torch.sigmoid(self.raw_dr_gate_tau)

    def dr_gate_alpha_value(self) -> Optional[torch.Tensor]:
        """Learnable v5.2 DR-gate slope bounded in [0.4, 2.5] to prevent flickering."""
        if self.raw_dr_gate_alpha is None:
            return None
        return 0.4 + 2.1 * torch.sigmoid(self.raw_dr_gate_alpha)

    def _compute_dr_gate(self, body_span: torch.Tensor) -> Optional[torch.Tensor]:
        """Compute smooth per-frame dynamic-range gate g_DR in (0, 1)."""
        if not self.use_dr_gate:
            return None
        tau = self.dr_gate_tau_value()
        alpha = self.dr_gate_alpha_value()
        assert tau is not None and alpha is not None
        return torch.sigmoid(alpha * (body_span - tau) / 250.0)

    def _gamma_cdf_normalize(self, x: torch.Tensor, x_min: torch.Tensor, full_span: torch.Tensor) -> torch.Tensor:
        """Differentiable per-frame gamma-CDF mapping to [0, 1] with optional v5.2 plateau floor."""
        if self.use_plateau_floor:
            sf = self.span_floor_value()
            assert sf is not None
            eff_span = torch.sqrt(full_span.pow(2) + sf.pow(2))
            x_mid = x_min + 0.5 * full_span
            x_lin = torch.clamp(0.5 + (x - x_mid) / eff_span, 0.0, 1.0)
        else:
            x_lin = torch.clamp((x - x_min) / full_span, 0.0, 1.0)
        g = self.gamma_value()
        assert g is not None
        nb = self.gamma_bins
        outs: List[torch.Tensor] = []
        for b_idx in range(x_lin.shape[0]):
            frame = x_lin[b_idx, 0]
            hist = torch.histc(frame.detach().float(), bins=nb, min=0.0, max=1.0)
            pmf = hist / torch.clamp(hist.sum(), min=1.0)
            if self.use_plateau_floor and self.pmf_plateau_max > 0.0:
                pmf = torch.clamp(pmf, max=self.pmf_plateau_max)
            p_gamma = torch.pow(pmf + 1e-4, g)
            p_gamma = p_gamma / torch.clamp(p_gamma.sum(), min=1e-8)
            cdf = torch.cat([p_gamma.new_zeros(1), torch.cumsum(p_gamma, dim=0)])
            cdf = torch.clamp(cdf / torch.clamp(cdf[-1], min=1e-8), 0.0, 1.0)
            scaled = frame * float(nb)
            idx0 = torch.clamp(scaled.long(), 0, nb - 1)
            frac = scaled - idx0.to(scaled.dtype)
            mapped = cdf[idx0] + frac * (cdf[idx0 + 1] - cdf[idx0])
            outs.append(mapped.unsqueeze(0).unsqueeze(0))
        return torch.cat(outs, dim=0)

    def _apply_learnable_dde(
        self,
        x: torch.Tensor,
        x_norm: torch.Tensor,
        body_span: torch.Tensor,
        g_dr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Differentiable multi-scale 16-bit local detail enhancement (DDE)."""
        blur_fine = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        blur_mid = F.avg_pool2d(F.avg_pool2d(x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_sq = F.avg_pool2d(F.avg_pool2d(x * x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_std = torch.sqrt(torch.clamp(local_sq - blur_mid * blur_mid, min=0.0) + 1e-6)
        nf_ratio = self.noise_floor_ratio()
        dg = self.detail_gain()
        assert nf_ratio is not None and dg is not None and self.dde_mix is not None
        if self.use_plateau_floor:
            sf = self.span_floor_value()
            assert sf is not None
            eff_body = torch.sqrt(body_span.pow(2) + sf.pow(2))
            floor = torch.clamp(eff_body * nf_ratio, min=4.0)
        else:
            floor = torch.clamp(body_span * nf_ratio, min=4.0)
        d_fine = torch.tanh(2.0 * (x - blur_fine) / (local_std + floor))
        d_mid = torch.tanh(1.5 * (blur_fine - blur_mid) / (local_std + floor))
        weights = F.softmax(self.dde_mix, dim=0)
        detail = weights[0] * d_fine + weights[1] * d_mid
        if g_dr is not None:
            mod_scale = self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr
            dg_eff = dg * mod_scale
        else:
            dg_eff = dg
        return torch.clamp(x_norm + dg_eff * detail, 0.0, 1.0)

    def _compute_bands(self, x_norm: torch.Tensor, k_eff: torch.Tensor, b_eff: torch.Tensor) -> torch.Tensor:
        """Compute multi-band responses (cumulative sigmoid, non-saturating bandpass, or hybrid)."""
        if self.band_mode == "bandpass":
            return torch.exp(-0.5 * (0.35 * k_eff * (x_norm - b_eff)).pow(2))
        if self.band_mode == "hybrid":
            sig = torch.sigmoid(k_eff * (x_norm - b_eff))
            bp = torch.exp(-0.5 * (0.35 * k_eff * (x_norm - b_eff)).pow(2))
            # Alternate cumulative & bell-shaped bands to keep ordering without white saturation
            mask = (torch.arange(self.num_bands, device=x_norm.device) % 2 == 0).view(1, -1, 1, 1)
            return torch.where(mask, sig, bp)
        return torch.sigmoid(k_eff * (x_norm - b_eff))

    def _frame_stats(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Compute per-frame min, max, q_low, q_mid, q_high in FP32 with shapes [B, 1, 1, 1]."""
        flat = x.flatten(2)  # [B, 1, H*W]
        x_min = flat.amin(dim=-1).unsqueeze(-1).unsqueeze(-1)
        x_max = flat.amax(dim=-1).unsqueeze(-1).unsqueeze(-1)
        qs = torch.tensor([self.q_low, 0.5, self.q_high], device=x.device, dtype=x.dtype)
        # torch.quantile returns [3, B, 1]
        q_vals = torch.quantile(flat, qs, dim=-1)
        q_lo = q_vals[0].unsqueeze(-1).unsqueeze(-1)
        q_mid = q_vals[1].unsqueeze(-1).unsqueeze(-1)
        q_hi = q_vals[2].unsqueeze(-1).unsqueeze(-1)
        return x_min, x_max, q_lo, q_mid, q_hi

    def normalize(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Differentiable per-frame or sensor-range normalization to [0, 1]."""
        x = x_raw.float()
        if self.norm_mode == "sensor_max":
            return torch.clamp(x / max(self.max_dn, 1.0), 0.0, 1.0)

        if self.norm_mode == "gamma_cdf":
            x_min = x.amin(dim=(-2, -1), keepdim=True)
            x_max = x.amax(dim=(-2, -1), keepdim=True)
            full_span = torch.clamp(x_max - x_min, min=1e-6)
            return self._gamma_cdf_normalize(x, x_min, full_span)

        if self.norm_mode in {"quantile", "quantile_dual"}:
            _, _, q_lo, _, q_hi = self._frame_stats(x)
            body_span = torch.clamp(q_hi - q_lo, min=1.0)
            return torch.clamp((x - q_lo) / body_span, 0.0, 1.0)

        x_min = x.amin(dim=(-2, -1), keepdim=True)
        x_max = x.amax(dim=(-2, -1), keepdim=True)
        if self.norm_mode == "log_minmax":
            shifted = torch.clamp(x - x_min, min=0.0)
            span = torch.clamp(x_max - x_min, min=1e-6)
            return torch.log1p(shifted) / torch.log1p(span)

        span = torch.clamp(x_max - x_min, min=1e-6)
        return (x - x_min) / span

    def regularization_loss(self) -> torch.Tensor:
        """Soft diversity penalty for S-curve thresholds and 8->3 RGB projection channels."""
        b_sorted, _ = torch.sort(self.thresholds().view(-1))
        if b_sorted.numel() > 1:
            gaps = b_sorted[1:] - b_sorted[:-1]
            gap_loss = F.relu(self.min_band_gap - gaps).pow(2).sum()
        else:
            gap_loss = b_sorted.new_tensor(0.0)

        # Weight-space row decorrelation + output-space positive RGB pixel decorrelation
        w_proj = self.proj.weight.view(3, -1)
        w_norm = F.normalize(w_proj, p=2, dim=1, eps=1e-6)
        gram = w_norm @ w_norm.t()
        eye = torch.eye(3, device=gram.device, dtype=gram.dtype)
        decorr_loss = ((gram - eye) ** 2).sum() * 0.5

        rgb_corr_loss = self._last_rgb_corr_loss
        self._last_rgb_corr_loss = None
        loss = gap_loss
        if self.proj_decorr_weight > 0.0:
            loss = loss + self.proj_decorr_weight * decorr_loss
        if rgb_corr_loss is not None and self.rgb_corr_weight > 0.0:
            loss = loss + self.rgb_corr_weight * rgb_corr_loss
        return loss

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Transform raw 14/16-bit tensor [B, 1, H, W] -> pseudo-RGB [B, 3, H, W] in [0, 1]."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_raw.shape[1] != 1:
            raise ValueError(f"LearnableHDRLayer expects 1 input channel, got {x_raw.shape}")

        x = x_raw.float()
        x_min, x_max, q_lo, q_mid, q_hi = self._frame_stats(x)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)
        g_dr = self._compute_dr_gate(body_span)

        if self.norm_mode == "sensor_max":
            x_norm = torch.clamp(x / max(self.max_dn, 1.0), 0.0, 1.0)
        elif self.norm_mode == "gamma_cdf":
            x_norm = self._gamma_cdf_normalize(x, x_min, full_span)
        elif self.norm_mode in {"quantile", "quantile_dual"}:
            x_norm = torch.clamp((x - q_lo) / body_span, 0.0, 1.0)
        elif self.norm_mode == "log_minmax":
            x_norm = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)
        else:
            x_norm = (x - x_min) / full_span

        if self.use_dde:
            x_norm = self._apply_learnable_dde(x, x_norm, body_span, g_dr=g_dr)

        k_eff = self.slopes()      # [1, C, 1, 1]
        b_eff = self.thresholds()  # [1, C, 1, 1]

        if self.scene_mlp is not None:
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
            )  # [B, 4]
            mod = self.scene_mlp(stats_vec)  # [B, 2*C]
            delta_b, delta_k = mod.chunk(2, dim=1)
            b_eff = torch.clamp(
                b_eff + 0.15 * torch.tanh(delta_b).unsqueeze(-1).unsqueeze(-1),
                0.02,
                0.98,
            )
            k_eff = k_eff * torch.exp(0.35 * torch.tanh(delta_k).unsqueeze(-1).unsqueeze(-1))

        bands = self._compute_bands(x_norm, k_eff, b_eff)

        if self.local_contrast is not None:
            bands = bands + 0.25 * self.local_contrast(bands)

        feat_list = [bands]
        if self.use_highlight_tail:
            # Smooth log detail above P99 so hot targets (headlights, engines) do not flat-clip
            hi_excess = F.relu(x - q_hi)
            hi_span = torch.clamp(x_max - q_hi, min=1.0)
            x_hi_tail = torch.log1p(hi_excess) / torch.log1p(hi_span)
            feat_list.append(x_hi_tail)

        if self.use_log_branch:
            x_log = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)
            feat_list.append(x_log)

        feats = torch.cat(feat_list, dim=1)
        res_scale = 0.85 if self.init_proj_mode == "luma" else 0.15
        res_w = res_scale * torch.tanh(self.residual_weight)
        if self.spatial_unet is not None:
            band_attn, local_gain, local_offset = self.spatial_unet(feats)
            mod_scale = (
                self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr
                if g_dr is not None
                else 1.0
            )
            attn_mod = 1.0 + 0.5 * mod_scale * torch.tanh(band_attn)
            gain_mod = 1.0 + 0.5 * mod_scale * torch.tanh(local_gain)
            offset_mod = 0.3 * mod_scale * torch.tanh(local_offset)
            base_rgb = self.proj(feats * attn_mod) + res_w * x_norm.expand(-1, 3, -1, -1)
            raw_rgb = gain_mod * base_rgb + offset_mod
            with torch.no_grad():
                self._last_spatial_stats = {
                    "mean_abs_attn": round(float((attn_mod - 1.0).abs().mean().item()), 4),
                    "mean_abs_gain": round(float((gain_mod - 1.0).abs().mean().item()), 4),
                    "mean_abs_offset": round(float(offset_mod.abs().mean().item()), 4),
                }
        else:
            raw_rgb = self.proj(feats) + res_w * x_norm.expand(-1, 3, -1, -1)

        if self.robust_output_stretch:
            # Per-channel robust [P0.5, P99.5] stretch prevents single outlier pixels from
            # flattening the entire Pseudo-RGB channel
            flat_rgb = raw_rgb.flatten(2)  # [B, 3, H*W]
            q_out = torch.tensor([0.005, 0.995], device=raw_rgb.device, dtype=raw_rgb.dtype)
            out_bounds = torch.quantile(flat_rgb, q_out, dim=-1)  # [2, B, 3]
            c_min = out_bounds[0].unsqueeze(-1).unsqueeze(-1)
            c_max = out_bounds[1].unsqueeze(-1).unsqueeze(-1)
            c_span = c_max - c_min
            if self.use_plateau_floor:
                out_floor = 0.02 + (0.25 * (1.0 - g_dr) if g_dr is not None else 0.05)
                eff_c_span = torch.sqrt(c_span.pow(2) + out_floor.pow(2) if isinstance(out_floor, torch.Tensor) else c_span.pow(2) + out_floor * out_floor)
                c_mid = 0.5 * (c_min + c_max)
                z_rgb = torch.clamp(0.5 + (raw_rgb - c_mid) / torch.clamp(eff_c_span, min=1e-4), 0.0, 1.0)
            else:
                z_rgb = torch.clamp((raw_rgb - c_min) / torch.clamp(c_span, min=1e-4), 0.0, 1.0)
        else:
            c_min = raw_rgb.amin(dim=(-2, -1), keepdim=True)
            c_max = raw_rgb.amax(dim=(-2, -1), keepdim=True)
            z_rgb = (raw_rgb - c_min) / torch.clamp(c_max - c_min, min=1e-6)

        if self.training:
            # Penalize positive off-diagonal RGB pixel correlation (>0.35) so channels stay multi-hue;
            # weighted by g_dr in v5.2 so narrow-DR scenes never fight the DR gate.
            flat_z = z_rgb.flatten(2)  # [B, 3, H*W]
            centered = flat_z - flat_z.mean(dim=-1, keepdim=True)
            normed = F.normalize(centered, p=2, dim=-1, eps=1e-6)
            corr = torch.bmm(normed, normed.transpose(1, 2))  # [B, 3, 3]
            off_mask = 1.0 - torch.eye(3, device=corr.device, dtype=corr.dtype).unsqueeze(0)
            per_sample = F.relu(corr * off_mask - 0.35).pow(2).sum(dim=(1, 2)) * 0.5
            if g_dr is not None:
                per_sample = per_sample * g_dr.view(-1)
            self._last_rgb_corr_loss = per_sample.mean()
        else:
            self._last_rgb_corr_loss = None
        return z_rgb

    @torch.no_grad()
    def encode_luma(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Return intermediate 1-channel [B, 1, H, W] front-end luma after normalization + DDE."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        x = x_raw.float()
        x_min, x_max, q_lo, _, q_hi = self._frame_stats(x)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)
        if self.norm_mode == "sensor_max":
            x_norm = torch.clamp(x / max(self.max_dn, 1.0), 0.0, 1.0)
        elif self.norm_mode == "gamma_cdf":
            x_norm = self._gamma_cdf_normalize(x, x_min, full_span)
        elif self.norm_mode in {"quantile", "quantile_dual"}:
            x_norm = torch.clamp((x - q_lo) / body_span, 0.0, 1.0)
        elif self.norm_mode == "log_minmax":
            x_norm = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)
        else:
            x_norm = (x - x_min) / full_span
        if self.use_dde:
            x_norm = self._apply_learnable_dde(x, x_norm, body_span)
        return x_norm

    @torch.no_grad()
    def forward_with_intermediates(self, x_raw: torch.Tensor) -> Dict[str, object]:
        """Run inference and capture every intermediate stage for interactive inspection."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_raw.shape[1] != 1:
            raise ValueError(f"LearnableHDRLayer expects 1 input channel, got {x_raw.shape}")

        x = x_raw.float()
        x_min, x_max, q_lo, q_mid, q_hi = self._frame_stats(x)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)
        g_dr = self._compute_dr_gate(body_span)

        if self.norm_mode == "sensor_max":
            x_norm_pre_dde = torch.clamp(x / max(self.max_dn, 1.0), 0.0, 1.0)
        elif self.norm_mode == "gamma_cdf":
            x_norm_pre_dde = self._gamma_cdf_normalize(x, x_min, full_span)
        elif self.norm_mode in {"quantile", "quantile_dual"}:
            x_norm_pre_dde = torch.clamp((x - q_lo) / body_span, 0.0, 1.0)
        elif self.norm_mode == "log_minmax":
            x_norm_pre_dde = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)
        else:
            x_norm_pre_dde = (x - x_min) / full_span

        x_norm_dde = (
            self._apply_learnable_dde(x, x_norm_pre_dde, body_span, g_dr=g_dr)
            if self.use_dde
            else x_norm_pre_dde
        )

        k_eff = self.slopes()
        b_eff = self.thresholds()
        if self.scene_mlp is not None:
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
            mod = self.scene_mlp(stats_vec)
            delta_b, delta_k = mod.chunk(2, dim=1)
            b_eff = torch.clamp(
                b_eff + 0.15 * torch.tanh(delta_b).unsqueeze(-1).unsqueeze(-1),
                0.02,
                0.98,
            )
            k_eff = k_eff * torch.exp(0.35 * torch.tanh(delta_k).unsqueeze(-1).unsqueeze(-1))

        bands = self._compute_bands(x_norm_dde, k_eff, b_eff)
        if self.local_contrast is not None:
            bands = bands + 0.25 * self.local_contrast(bands)

        feat_list = [bands]
        x_hi_tail = None
        if self.use_highlight_tail:
            hi_excess = F.relu(x - q_hi)
            hi_span = torch.clamp(x_max - q_hi, min=1.0)
            x_hi_tail = torch.log1p(hi_excess) / torch.log1p(hi_span)
            feat_list.append(x_hi_tail)

        x_log = None
        if self.use_log_branch:
            x_log = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)
            feat_list.append(x_log)

        feats = torch.cat(feat_list, dim=1)
        res_scale = 0.85 if self.init_proj_mode == "luma" else 0.15
        res_w = res_scale * torch.tanh(self.residual_weight)

        attn_mod = None
        gain_mod = None
        offset_mod = None
        if self.spatial_unet is not None:
            band_attn, local_gain, local_offset = self.spatial_unet(feats)
            mod_scale = (
                self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr
                if g_dr is not None
                else 1.0
            )
            attn_mod = 1.0 + 0.5 * mod_scale * torch.tanh(band_attn)
            gain_mod = 1.0 + 0.5 * mod_scale * torch.tanh(local_gain)
            offset_mod = 0.3 * mod_scale * torch.tanh(local_offset)
            base_rgb = self.proj(feats * attn_mod) + res_w * x_norm_dde.expand(-1, 3, -1, -1)
            raw_rgb = gain_mod * base_rgb + offset_mod
        else:
            base_rgb = self.proj(feats) + res_w * x_norm_dde.expand(-1, 3, -1, -1)
            raw_rgb = base_rgb

        if self.robust_output_stretch:
            flat_rgb = raw_rgb.flatten(2)
            q_out = torch.tensor([0.005, 0.995], device=raw_rgb.device, dtype=raw_rgb.dtype)
            out_bounds = torch.quantile(flat_rgb, q_out, dim=-1)
            c_min = out_bounds[0].unsqueeze(-1).unsqueeze(-1)
            c_max = out_bounds[1].unsqueeze(-1).unsqueeze(-1)
            c_span = c_max - c_min
            if self.use_plateau_floor:
                out_floor = 0.02 + (0.25 * (1.0 - g_dr) if g_dr is not None else 0.05)
                eff_c_span = torch.sqrt(c_span.pow(2) + out_floor.pow(2) if isinstance(out_floor, torch.Tensor) else c_span.pow(2) + out_floor * out_floor)
                c_mid = 0.5 * (c_min + c_max)
                z_rgb = torch.clamp(0.5 + (raw_rgb - c_mid) / torch.clamp(eff_c_span, min=1e-4), 0.0, 1.0)
            else:
                z_rgb = torch.clamp((raw_rgb - c_min) / torch.clamp(c_span, min=1e-4), 0.0, 1.0)
        else:
            c_min = raw_rgb.amin(dim=(-2, -1), keepdim=True)
            c_max = raw_rgb.amax(dim=(-2, -1), keepdim=True)
            z_rgb = (raw_rgb - c_min) / torch.clamp(c_max - c_min, min=1e-6)

        return {
            "raw": x,
            "x_norm_pre_dde": x_norm_pre_dde,
            "x_norm_dde": x_norm_dde,
            "bands": bands,
            "x_hi_tail": x_hi_tail,
            "x_log": x_log,
            "attn_mod": attn_mod,
            "gain_mod": gain_mod,
            "offset_mod": offset_mod,
            "base_rgb": base_rgb,
            "raw_rgb": raw_rgb,
            "z_rgb": z_rgb,
            "stats": {
                "x_min": float(x_min[0].item()),
                "x_max": float(x_max[0].item()),
                "q_lo": float(q_lo[0].item()),
                "q_mid": float(q_mid[0].item()),
                "q_hi": float(q_hi[0].item()),
                "gamma": float(self.gamma_value().item()) if self.gamma_value() is not None else None,
                "detail_gain": float(self.detail_gain().item()) if self.detail_gain() is not None else None,
                "noise_floor_ratio": (
                    float(self.noise_floor_ratio().item()) if self.noise_floor_ratio() is not None else None
                ),
                "residual_weight": float(res_w.item()),
                "b_eff": [round(float(v), 4) for v in b_eff[0, :, 0, 0].tolist()],
                "k_eff": [round(float(v), 2) for v in k_eff[0, :, 0, 0].tolist()],
                "mean_abs_attn": (
                    round(float((attn_mod - 1.0).abs().mean().item()), 4) if attn_mod is not None else 0.0
                ),
                "mean_abs_gain": (
                    round(float((gain_mod - 1.0).abs().mean().item()), 4) if gain_mod is not None else 0.0
                ),
                "mean_abs_offset": (
                    round(float(offset_mod.abs().mean().item()), 4) if offset_mod is not None else 0.0
                ),
            },
        }

    @torch.no_grad()
    def describe_parameters(self) -> Dict[str, List[float]]:
        info: Dict[str, List[float]] = {
            "slopes_k": [round(float(v), 4) for v in self.slopes().view(-1).cpu().tolist()],
            "thresholds_b": [round(float(v), 4) for v in self.thresholds().view(-1).cpu().tolist()],
            "residual_weight": [round(float(self.residual_weight.item()), 4)],
        }
        g = self.gamma_value()
        if g is not None:
            info["gamma"] = [round(float(g.item()), 4)]
        dg = self.detail_gain()
        if dg is not None:
            info["detail_gain"] = [round(float(dg.item()), 4)]
        nf = self.noise_floor_ratio()
        if nf is not None:
            info["noise_floor_ratio"] = [round(float(nf.item()), 4)]
        if self.dde_mix is not None:
            w = F.softmax(self.dde_mix, dim=0)
            info["dde_weights"] = [round(float(v), 4) for v in w.cpu().tolist()]
        if self.spatial_unet is not None:
            info["spatial_unet_params"] = [float(sum(p.numel() for p in self.spatial_unet.parameters()))]
            for k, v in self._last_spatial_stats.items():
                info[f"spatial_{k}"] = [v]
        sf = self.span_floor_value()
        if sf is not None:
            info["v52_span_floor_dn"] = [round(float(sf.item()), 1)]
        tau = self.dr_gate_tau_value()
        if tau is not None:
            info["v52_dr_gate_tau_dn"] = [round(float(tau.item()), 1)]
        alp = self.dr_gate_alpha_value()
        if alp is not None:
            info["v52_dr_gate_alpha"] = [round(float(alp.item()), 3)]
        return info


class LearnableYChromaHDR(nn.Module):
    """v6.0 Y-Chroma+: Pure-GPU Differentiable 16-bit -> Pseudo-RGB Frontend.

    Fuses the best components of v5.2.2 and Perceptual Y-Chroma:
      - 16-bit Plateau-Clipped gamma-CDF on robust [P0.5, P99.5] span
      - Multi-scale 16-bit DDE (3x3 + 5x5) with noise floor + DR-Gate
      - GPU 31x31 noise-gated local adaptive contrast (CLAHE-like) + DR-Gate
      - v5.2.2 highlight_tail (log P99+) injected cleanly into Luminance (Y)
      - Learnable bounded 6-anchor Soft-Ironbow 3D color curve (Cr, Cb)
        so all 3 RGB channels move harmoniously without splitting objects.
    ~30 learnable parameters (~8.5 ms on GTX 1660 Ti FP32; see LearnableYChromaHDRv61 for ~5.73 ms).
    """

    _SOFT_IRONBOW_ANCHORS = [
        [0.05, 0.04, 0.10],  # 0.00: deep charcoal
        [0.24, 0.11, 0.28],  # 0.20: muted plum
        [0.52, 0.22, 0.26],  # 0.40: warm burgundy
        [0.78, 0.42, 0.22],  # 0.60: soft copper
        [0.94, 0.72, 0.34],  # 0.80: golden amber
        [0.99, 0.96, 0.88],  # 1.00: bright ivory
    ]

    def __init__(
        self,
        *,
        gamma_bins: int = 128,
        init_gamma: float = 0.68,
        pmf_plateau_max: float = 0.05,
        init_span_floor: float = 500.0,
        init_dr_gate_tau: float = 750.0,
        init_dr_gate_alpha: float = 1.0,
        dr_gate_min_scale: float = 0.35,
        init_detail_gain: float = 0.15,
        init_noise_floor_ratio: float = 0.045,
        init_local_contrast_gain: float = 0.32,
        local_contrast_kernel: int = 31,
        init_highlight_gain: float = 0.08,
        init_chroma_narrow: float = 0.72,
        init_chroma_high: float = 0.95,
        palette_delta_max: float = 0.12,
        palette_reg_weight: float = 0.02,
        q_low: float = 0.01,
        q_high: float = 0.99,
        **_unused_kwargs,
    ) -> None:
        super().__init__()
        self.gamma_bins = int(gamma_bins)
        self.pmf_plateau_max = float(pmf_plateau_max)
        self.dr_gate_min_scale = float(dr_gate_min_scale)
        self.local_contrast_kernel = int(local_contrast_kernel)
        self.palette_delta_max = float(palette_delta_max)
        self.palette_reg_weight = float(palette_reg_weight)
        self.reg_loss_is_prescaled = True
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.spatial_unet = None  # Compatibility with HDRIRNetDetector.parameter_groups

        def _init_bounded(val: float, lo: float, hi: float) -> nn.Parameter:
            u = max(0.01, min(0.99, (float(val) - lo) / max(hi - lo, 1e-6)))
            return nn.Parameter(_logit(torch.tensor(u, dtype=torch.float32)))

        self.raw_gamma = _init_bounded(init_gamma, 0.15, 0.95)
        self.raw_span_floor = _init_bounded(init_span_floor, 100.0, 1500.0)
        self.raw_dr_gate_tau = _init_bounded(init_dr_gate_tau, 250.0, 1500.0)
        self.raw_dr_gate_alpha = _init_bounded(init_dr_gate_alpha, 0.4, 2.5)
        self.raw_detail_gain = _init_bounded(init_detail_gain, 0.0, 0.45)
        self.raw_noise_floor_ratio = _init_bounded(init_noise_floor_ratio, 0.01, 0.15)
        self.dde_mix = nn.Parameter(torch.tensor([0.2, 0.0], dtype=torch.float32))
        self.raw_local_contrast_gain = _init_bounded(init_local_contrast_gain, 0.0, 0.65)
        self.raw_highlight_gain = _init_bounded(init_highlight_gain, 0.0, 0.25)
        self.raw_chroma_narrow = _init_bounded(init_chroma_narrow, 0.35, 1.00)
        self.raw_chroma_high = _init_bounded(init_chroma_high, 0.50, 1.10)

        self.register_buffer(
            "base_palette",
            torch.tensor(self._SOFT_IRONBOW_ANCHORS, dtype=torch.float32),
        )
        self.palette_delta = nn.Parameter(torch.zeros((6, 3), dtype=torch.float32))

    def gamma_value(self) -> torch.Tensor:
        return 0.15 + 0.80 * torch.sigmoid(self.raw_gamma)

    def span_floor_value(self) -> torch.Tensor:
        return 100.0 + 1400.0 * torch.sigmoid(self.raw_span_floor)

    def dr_gate_tau_value(self) -> torch.Tensor:
        return 250.0 + 1250.0 * torch.sigmoid(self.raw_dr_gate_tau)

    def dr_gate_alpha_value(self) -> torch.Tensor:
        return 0.4 + 2.1 * torch.sigmoid(self.raw_dr_gate_alpha)

    def detail_gain_value(self) -> torch.Tensor:
        return 0.45 * torch.sigmoid(self.raw_detail_gain)

    def noise_floor_ratio_value(self) -> torch.Tensor:
        return 0.01 + 0.14 * torch.sigmoid(self.raw_noise_floor_ratio)

    def local_contrast_gain_value(self) -> torch.Tensor:
        return 0.65 * torch.sigmoid(self.raw_local_contrast_gain)

    def highlight_gain_value(self) -> torch.Tensor:
        return 0.25 * torch.sigmoid(self.raw_highlight_gain)

    def chroma_narrow_value(self) -> torch.Tensor:
        return 0.35 + 0.65 * torch.sigmoid(self.raw_chroma_narrow)

    def chroma_high_value(self) -> torch.Tensor:
        return 0.50 + 0.60 * torch.sigmoid(self.raw_chroma_high)

    def palette_anchors(self) -> torch.Tensor:
        return torch.clamp(
            self.base_palette + self.palette_delta_max * torch.tanh(self.palette_delta),
            0.0,
            1.0,
        )

    def _lookup_palette(self, t_01: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """Differentiable piecewise-linear lookup for t_01 [B, H, W] -> [B, H, W, 3].

        Uses triangular hat basis weights + matmul instead of fancy indexing
        (`anchors[idx0]`) to avoid massive CUDA atomicAdd contention during backward.
        """
        n_anc = anchors.shape[0]
        scaled = torch.clamp(t_01, 0.0, 1.0) * float(n_anc - 1)
        knots = torch.arange(n_anc, device=t_01.device, dtype=scaled.dtype)
        weights = F.relu(1.0 - (scaled.unsqueeze(-1) - knots).abs())
        return torch.matmul(weights, anchors.to(dtype=scaled.dtype))

    @torch.no_grad()
    def eval_palette_curve(self, n_points: int = 200, device: Optional[torch.device] = None):
        """Return (x_np [N], active_rgb [3, N], base_rgb [3, N]) for diagnostics."""
        dev = device if device is not None else self.base_palette.device
        t = torch.linspace(0.0, 1.0, n_points, device=dev).view(1, 1, n_points)
        act = self._lookup_palette(t, self.palette_anchors().to(dev))[0, 0].t().cpu().numpy()
        base = self._lookup_palette(t, self.base_palette.to(dev))[0, 0].t().cpu().numpy()
        return t.view(-1).cpu().numpy(), act, base

    def regularization_loss(self) -> torch.Tensor:
        """Keep learned palette smooth and close to monotonic Soft-Ironbow."""
        reg = self.palette_delta.pow(2).mean()
        # Encourage monotonically increasing luminance across the 6 palette anchors
        anc = self.palette_anchors()
        luma = 0.299 * anc[:, 0] + 0.587 * anc[:, 1] + 0.114 * anc[:, 2]
        mono_pen = F.relu(0.05 - (luma[1:] - luma[:-1])).pow(2).sum()
        return self.palette_reg_weight * (reg + 5.0 * mono_pen)

    def _plateau_gamma_cdf(self, x: torch.Tensor, q005: torch.Tensor, q995: torch.Tensor) -> torch.Tensor:
        sf = self.span_floor_value()
        raw_span = torch.clamp(q995 - q005, min=1.0)
        eff_span = torch.sqrt(raw_span.pow(2) + (0.40 * sf).pow(2))
        x_mid = 0.5 * (q005 + q995)
        x_lin = torch.clamp(0.5 + (x - x_mid) / eff_span, 0.0, 1.0)

        g = self.gamma_value()
        nb = self.gamma_bins
        outs: List[torch.Tensor] = []
        for b_idx in range(x_lin.shape[0]):
            frame = x_lin[b_idx, 0]
            hist = torch.histc(frame.detach().float(), bins=nb, min=0.0, max=1.0)
            pmf = hist / torch.clamp(hist.sum(), min=1.0)
            if self.pmf_plateau_max > 0.0:
                pmf = torch.clamp(pmf, max=self.pmf_plateau_max)
            p_g = torch.pow(pmf + 1e-5, g)
            p_g = p_g / torch.clamp(p_g.sum(), min=1e-8)
            cdf = torch.cat([p_g.new_zeros(1), torch.cumsum(p_g, dim=0)])
            cdf = torch.clamp(cdf / torch.clamp(cdf[-1], min=1e-8), 0.0, 1.0)
            scaled = frame * float(nb)
            idx0 = torch.clamp(scaled.long(), 0, nb - 1)
            frac = scaled - idx0.to(scaled.dtype)
            mapped = cdf[idx0] + frac * (cdf[idx0 + 1] - cdf[idx0])
            outs.append(mapped.unsqueeze(0).unsqueeze(0))
        return torch.cat(outs, dim=0)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Transform raw 14/16-bit tensor [B, 1, H, W] -> pseudo-RGB [B, 3, H, W] in [0, 1]."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_raw.shape[1] != 1:
            raise ValueError(f"LearnableYChromaHDR expects 1 input channel, got {x_raw.shape}")

        x = x_raw.float()
        flat = x.flatten(2)
        x_max = flat.amax(dim=-1).unsqueeze(-1).unsqueeze(-1)
        qs = torch.tensor([0.005, self.q_low, self.q_high, 0.995], device=x.device, dtype=x.dtype)
        qv = torch.quantile(flat, qs, dim=-1)
        q005 = qv[0].unsqueeze(-1).unsqueeze(-1)
        q_lo = qv[1].unsqueeze(-1).unsqueeze(-1)
        q_hi = qv[2].unsqueeze(-1).unsqueeze(-1)
        q995 = qv[3].unsqueeze(-1).unsqueeze(-1)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)

        tau = self.dr_gate_tau_value()
        alpha = self.dr_gate_alpha_value()
        g_dr = torch.sigmoid(alpha * (body_span - tau) / 250.0)
        mod_scale = self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr

        # 1) Plateau-clipped gamma-CDF base
        base_cdf = self._plateau_gamma_cdf(x, q005, q995)

        # 2) Multi-scale 16-bit DDE (3x3 + 5x5) with noise floor + DR-Gate
        blur_fine = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        blur_mid = F.avg_pool2d(F.avg_pool2d(x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_sq = F.avg_pool2d(F.avg_pool2d(x * x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_std = torch.sqrt(torch.clamp(local_sq - blur_mid * blur_mid, min=0.0) + 1e-6)
        sf = self.span_floor_value()
        eff_body = torch.sqrt(body_span.pow(2) + sf.pow(2))
        floor = torch.clamp(eff_body * self.noise_floor_ratio_value(), min=6.0)
        d_fine = torch.tanh(1.8 * (x - blur_fine) / (local_std + floor))
        d_mid = torch.tanh(1.4 * (blur_fine - blur_mid) / (local_std + floor))
        dde_w = F.softmax(self.dde_mix, dim=0)
        detail = dde_w[0] * d_fine + dde_w[1] * d_mid
        y_dde = (self.detail_gain_value() * mod_scale) * detail

        # 3) GPU 31x31 noise-gated local adaptive contrast (separable 1xK + Kx1 for fast CUDA backward)
        k_lc = self.local_contrast_kernel
        pad_lc = k_lc // 2
        loc_mean = F.avg_pool2d(
            F.avg_pool2d(base_cdf, kernel_size=(1, k_lc), stride=1, padding=(0, pad_lc)),
            kernel_size=(k_lc, 1),
            stride=1,
            padding=(pad_lc, 0),
        )
        loc_sq_c = F.avg_pool2d(
            F.avg_pool2d(base_cdf * base_cdf, kernel_size=(1, k_lc), stride=1, padding=(0, pad_lc)),
            kernel_size=(k_lc, 1),
            stride=1,
            padding=(pad_lc, 0),
        )
        loc_std_c = torch.sqrt(torch.clamp(loc_sq_c - loc_mean * loc_mean, min=0.0) + 1e-6)
        loc_delta = torch.tanh(2.5 * (base_cdf - loc_mean) / (loc_std_c + 0.08))
        y_local = (self.local_contrast_gain_value() * mod_scale) * loc_delta

        # 4) Highlight tail (log P99+) injected cleanly into Luminance Y
        hi_excess = F.relu(x - q_hi)
        hi_span = torch.clamp(x_max - q_hi, min=1.0)
        x_hi_tail = torch.log1p(hi_excess) / torch.log1p(hi_span)
        hi_g = self.highlight_gain_value()

        y_raw = torch.clamp((1.0 - hi_g) * (base_cdf + y_local + y_dde) + hi_g * x_hi_tail, 0.0, 1.0)

        # Robust [P0.5, P99.5] stretch on Y (small 0.02 floor prevents constant-frame blowup)
        flat_y = y_raw.flatten(2)
        q_out = torch.tensor([0.005, 0.995], device=x.device, dtype=x.dtype)
        yb = torch.quantile(flat_y, q_out, dim=-1)
        y_lo = yb[0].unsqueeze(-1).unsqueeze(-1)
        y_hi = yb[1].unsqueeze(-1).unsqueeze(-1)
        y_span = torch.sqrt((y_hi - y_lo).pow(2) + 0.02 * 0.02)
        y_mid = 0.5 * (y_lo + y_hi)
        y_sharp = torch.clamp(0.5 + (y_raw - y_mid) / torch.clamp(y_span, min=1e-4), 0.0, 1.0)

        # 5) Smooth 3-Channel Chrominance from lightly smoothed 16-bit CDF + learnable palette
        t_smooth = F.avg_pool2d(base_cdf, kernel_size=3, stride=1, padding=1)[:, 0]  # [B, H, W]
        pal_rgb = self._lookup_palette(t_smooth, self.palette_anchors())  # [B, H, W, 3]
        y_p = 0.299 * pal_rgb[..., 0] + 0.587 * pal_rgb[..., 1] + 0.114 * pal_rgb[..., 2]
        chroma_scale = (
            self.chroma_narrow_value()
            + (self.chroma_high_value() - self.chroma_narrow_value()) * g_dr
        ).squeeze(1)  # [B, 1, 1]
        cr = (pal_rgb[..., 0] - y_p) * 0.713 * chroma_scale
        cb = (pal_rgb[..., 2] - y_p) * 0.564 * chroma_scale

        ys = y_sharp[:, 0]
        r = torch.clamp(ys + 1.403 * cr, 0.0, 1.0)
        g = torch.clamp(ys - 0.714 * cr - 0.344 * cb, 0.0, 1.0)
        b = torch.clamp(ys + 1.773 * cb, 0.0, 1.0)
        return torch.stack([r, g, b], dim=1)

    @torch.no_grad()
    def encode_luma(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Return 1-channel [B, 1, H, W] luminance Y after gamma-CDF, DDE, local contrast, and highlight tail."""
        inter = self.forward_with_intermediates(x_raw)
        return inter["x_norm_dde"]  # type: ignore[return-value]

    @torch.no_grad()
    def forward_with_intermediates(self, x_raw: torch.Tensor) -> Dict[str, object]:
        """Capture intermediate tensors in a Live-Studio-compatible schema without altering state_dict."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        x = x_raw.float()
        flat = x.flatten(2)
        x_min = flat.amin(dim=-1).unsqueeze(-1).unsqueeze(-1)
        x_max = flat.amax(dim=-1).unsqueeze(-1).unsqueeze(-1)
        qs = torch.tensor([0.005, self.q_low, 0.5, self.q_high, 0.995], device=x.device, dtype=x.dtype)
        qv = torch.quantile(flat, qs, dim=-1)
        q005, q_lo, q_mid, q_hi, q995 = [qv[i].unsqueeze(-1).unsqueeze(-1) for i in range(5)]
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)

        g_dr = torch.sigmoid(self.dr_gate_alpha_value() * (body_span - self.dr_gate_tau_value()) / 250.0)
        mod_scale = self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr
        base_cdf = self._plateau_gamma_cdf(x, q005, q995)
        z_rgb = self.forward(x)
        y_luma = (0.299 * z_rgb[:, 0:1] + 0.587 * z_rgb[:, 1:2] + 0.114 * z_rgb[:, 2:3]).clamp(0.0, 1.0)
        hi_excess = F.relu(x - q_hi)
        x_hi_tail = torch.log1p(hi_excess) / torch.log1p(torch.clamp(x_max - q_hi, min=1.0))
        x_log = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)

        b_knots = torch.linspace(0.10, 0.90, steps=8, device=x.device, dtype=x.dtype).view(1, 8, 1, 1)
        pseudo_bands = torch.exp(-0.5 * ((base_cdf - b_knots) / 0.10).pow(2))
        return {
            "raw": x,
            "x_norm_pre_dde": base_cdf,
            "x_norm_dde": y_luma,
            "bands": pseudo_bands,
            "x_hi_tail": x_hi_tail,
            "x_log": x_log,
            "attn_mod": None,
            "gain_mod": None,
            "offset_mod": None,
            "base_rgb": z_rgb,
            "raw_rgb": z_rgb,
            "z_rgb": z_rgb,
            "stats": {
                "x_min": float(x_min[0].item()),
                "x_max": float(x_max[0].item()),
                "q_lo": float(q_lo[0].item()),
                "q_mid": float(q_mid[0].item()),
                "q_hi": float(q_hi[0].item()),
                "gamma": float(self.gamma_value().item()),
                "detail_gain": float(self.detail_gain_value().item()),
                "noise_floor_ratio": float(self.noise_floor_ratio_value().item()),
                "residual_weight": float(mod_scale[0].item()),
                "b_eff": [round(float(v), 4) for v in b_knots.view(-1).tolist()],
                "k_eff": [10.0] * 8,
                "mean_abs_attn": 0.0,
                "mean_abs_gain": 0.0,
                "mean_abs_offset": 0.0,
            },
        }

    @torch.no_grad()
    def describe_parameters(self) -> Dict[str, List[float]]:
        w = F.softmax(self.dde_mix, dim=0)
        return {
            "hdr_arch": [6.0],
            "gamma": [round(float(self.gamma_value().item()), 4)],
            "span_floor_dn": [round(float(self.span_floor_value().item()), 1)],
            "dr_gate_tau_dn": [round(float(self.dr_gate_tau_value().item()), 1)],
            "dr_gate_alpha": [round(float(self.dr_gate_alpha_value().item()), 3)],
            "detail_gain": [round(float(self.detail_gain_value().item()), 4)],
            "noise_floor_ratio": [round(float(self.noise_floor_ratio_value().item()), 4)],
            "dde_weights": [round(float(v), 4) for v in w.cpu().tolist()],
            "local_contrast_gain": [round(float(self.local_contrast_gain_value().item()), 4)],
            "highlight_gain": [round(float(self.highlight_gain_value().item()), 4)],
            "chroma_narrow": [round(float(self.chroma_narrow_value().item()), 4)],
            "chroma_high": [round(float(self.chroma_high_value().item()), 4)],
            "palette_max_delta": [round(float((self.palette_delta_max * torch.tanh(self.palette_delta)).abs().max().item()), 4)],
        }


class LearnableYChromaHDRv61(nn.Module):
    """v6.1 Y-Chroma+ (Bug-Fixed & Fast): Pure-GPU Differentiable 16-bit -> Pseudo-RGB Frontend.

    Fixes 4 verified bottlenecks from v6.0 audit:
      1. Removes dead 31x31 local_contrast_gain branch (converged to 0.0237 in v6.0).
      2. Removes destructive final [P0.5, P99.5] y_sharp re-stretch that undid span_floor_dn
         on narrow-DR frames and re-clipped >P99.5 hotspots; routes highlight_tail into
         both Luminance (Y) and Chrominance (Cr, Cb).
      3. Widens saturated parameter bounds (span_floor up to 2500 DN, detail_gain up to 0.65,
         dr_gate_tau in [150, 2500] DN) with calmer narrow-DR residual gating (min_scale=0.15).
      4. Vectorizes batched histogram/CDF (no Python batch loop / torch.histc) and uses
         4x4 strided subsampling for single-pass quantiles (~5.73 ms on GTX 1660 Ti at 512x640 FP32).
    29 learnable parameters; regularization_loss() is pre-scaled by palette_reg_weight.
    """

    _SOFT_IRONBOW_ANCHORS = LearnableYChromaHDR._SOFT_IRONBOW_ANCHORS

    def __init__(
        self,
        *,
        gamma_bins: int = 128,
        init_gamma: float = 0.60,
        pmf_plateau_max: float = 0.05,
        init_span_floor: float = 600.0,
        init_dr_gate_tau: float = 800.0,
        init_dr_gate_alpha: float = 1.0,
        dr_gate_min_scale: float = 0.15,
        init_detail_gain: float = 0.22,
        init_noise_floor_ratio: float = 0.045,
        init_highlight_gain: float = 0.10,
        init_chroma_narrow: float = 0.55,
        init_chroma_high: float = 0.95,
        palette_delta_max: float = 0.12,
        palette_reg_weight: float = 0.02,
        q_low: float = 0.01,
        q_high: float = 0.99,
        quantile_stride: int = 4,
        **_unused_kwargs,
    ) -> None:
        super().__init__()
        self.gamma_bins = int(gamma_bins)
        self.pmf_plateau_max = float(pmf_plateau_max)
        self.dr_gate_min_scale = float(dr_gate_min_scale)
        self.palette_delta_max = float(palette_delta_max)
        self.palette_reg_weight = float(palette_reg_weight)
        self.reg_loss_is_prescaled = True
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.quantile_stride = max(1, int(quantile_stride))
        self.spatial_unet = None  # Compatibility with HDRIRNetDetector.parameter_groups

        def _init_bounded(val: float, lo: float, hi: float) -> nn.Parameter:
            u = max(0.01, min(0.99, (float(val) - lo) / max(hi - lo, 1e-6)))
            return nn.Parameter(_logit(torch.tensor(u, dtype=torch.float32)))

        self.raw_gamma = _init_bounded(init_gamma, 0.15, 0.95)
        self.raw_span_floor = _init_bounded(init_span_floor, 100.0, 2500.0)
        self.raw_dr_gate_tau = _init_bounded(init_dr_gate_tau, 150.0, 2500.0)
        self.raw_dr_gate_alpha = _init_bounded(init_dr_gate_alpha, 0.4, 2.5)
        self.raw_detail_gain = _init_bounded(init_detail_gain, 0.0, 0.65)
        self.raw_noise_floor_ratio = _init_bounded(init_noise_floor_ratio, 0.01, 0.15)
        self.dde_mix = nn.Parameter(torch.tensor([0.2, 0.0], dtype=torch.float32))
        self.raw_highlight_gain = _init_bounded(init_highlight_gain, 0.0, 0.30)
        self.raw_chroma_narrow = _init_bounded(init_chroma_narrow, 0.25, 1.00)
        self.raw_chroma_high = _init_bounded(init_chroma_high, 0.45, 1.15)

        self.register_buffer(
            "base_palette",
            torch.tensor(self._SOFT_IRONBOW_ANCHORS, dtype=torch.float32),
        )
        self.palette_delta = nn.Parameter(torch.zeros((6, 3), dtype=torch.float32))

    def gamma_value(self) -> torch.Tensor:
        return 0.15 + 0.80 * torch.sigmoid(self.raw_gamma)

    def span_floor_value(self) -> torch.Tensor:
        return 100.0 + 2400.0 * torch.sigmoid(self.raw_span_floor)

    def dr_gate_tau_value(self) -> torch.Tensor:
        return 150.0 + 2350.0 * torch.sigmoid(self.raw_dr_gate_tau)

    def dr_gate_alpha_value(self) -> torch.Tensor:
        return 0.4 + 2.1 * torch.sigmoid(self.raw_dr_gate_alpha)

    def detail_gain_value(self) -> torch.Tensor:
        return 0.65 * torch.sigmoid(self.raw_detail_gain)

    def noise_floor_ratio_value(self) -> torch.Tensor:
        return 0.01 + 0.14 * torch.sigmoid(self.raw_noise_floor_ratio)

    def highlight_gain_value(self) -> torch.Tensor:
        return 0.30 * torch.sigmoid(self.raw_highlight_gain)

    def chroma_narrow_value(self) -> torch.Tensor:
        return 0.25 + 0.75 * torch.sigmoid(self.raw_chroma_narrow)

    def chroma_high_value(self) -> torch.Tensor:
        return 0.45 + 0.70 * torch.sigmoid(self.raw_chroma_high)

    def palette_anchors(self) -> torch.Tensor:
        return torch.clamp(
            self.base_palette + self.palette_delta_max * torch.tanh(self.palette_delta),
            0.0,
            1.0,
        )

    def _lookup_palette(self, t_01: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        n_anc = anchors.shape[0]
        scaled = torch.clamp(t_01, 0.0, 1.0) * float(n_anc - 1)
        knots = torch.arange(n_anc, device=t_01.device, dtype=scaled.dtype)
        weights = F.relu(1.0 - (scaled.unsqueeze(-1) - knots).abs())
        return torch.matmul(weights, anchors.to(dtype=scaled.dtype))

    @torch.no_grad()
    def eval_palette_curve(self, n_points: int = 200, device: Optional[torch.device] = None):
        dev = device if device is not None else self.base_palette.device
        t = torch.linspace(0.0, 1.0, n_points, device=dev).view(1, 1, n_points)
        act = self._lookup_palette(t, self.palette_anchors().to(dev))[0, 0].t().cpu().numpy()
        base = self._lookup_palette(t, self.base_palette.to(dev))[0, 0].t().cpu().numpy()
        return t.view(-1).cpu().numpy(), act, base

    def regularization_loss(self) -> torch.Tensor:
        reg = self.palette_delta.pow(2).mean()
        anc = self.palette_anchors()
        luma = 0.299 * anc[:, 0] + 0.587 * anc[:, 1] + 0.114 * anc[:, 2]
        mono_pen = F.relu(0.05 - (luma[1:] - luma[:-1])).pow(2).sum()
        return self.palette_reg_weight * (reg + 5.0 * mono_pen)

    def _plateau_gamma_cdf_batched(
        self, x: torch.Tensor, q005: torch.Tensor, q995: torch.Tensor, mix_weight: torch.Tensor
    ) -> torch.Tensor:
        bsz, _, h, w = x.shape
        sf = self.span_floor_value()
        raw_span = torch.clamp(q995 - q005, min=1.0)
        eff_span = torch.sqrt(raw_span.pow(2) + (0.40 * sf).pow(2))
        x_mid = 0.5 * (q005 + q995)
        x_lin = torch.clamp(0.5 + (x - x_mid) / eff_span, 0.0, 1.0)

        g = self.gamma_value()
        nb = self.gamma_bins
        flat_lin = x_lin.flatten(1)  # [B, H*W]
        bin_idx = torch.clamp((flat_lin.detach() * float(nb)).long(), 0, nb - 1)
        hist = torch.zeros((bsz, nb), device=x.device, dtype=torch.float32)
        hist.scatter_add_(1, bin_idx, torch.ones_like(bin_idx, dtype=torch.float32))

        pmf = hist / torch.clamp(hist.sum(dim=1, keepdim=True), min=1.0)
        if self.pmf_plateau_max > 0.0:
            pmf = torch.clamp(pmf, max=self.pmf_plateau_max)
        p_g = torch.pow(pmf + 1e-5, g)
        p_g = p_g / torch.clamp(p_g.sum(dim=1, keepdim=True), min=1e-8)
        cdf = torch.cat([p_g.new_zeros((bsz, 1)), torch.cumsum(p_g, dim=1)], dim=1)
        cdf = torch.clamp(cdf / torch.clamp(cdf[:, -1:], min=1e-8), 0.0, 1.0)  # [B, nb+1]

        scaled = flat_lin * float(nb)
        idx0 = torch.clamp(scaled.long(), 0, nb - 1)
        frac = scaled - idx0.to(scaled.dtype)
        c0 = torch.gather(cdf, 1, idx0)
        c1 = torch.gather(cdf, 1, idx0 + 1)
        cdf_mapped = (c0 + frac * (c1 - c0)).view(bsz, 1, h, w)
        # Identity-preserving DR-gated blend: calm span_floor linear on narrow DR, full gamma-CDF on high DR
        return (1.0 - mix_weight) * x_lin + mix_weight * cdf_mapped

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Transform raw 14/16-bit tensor [B, 1, H, W] -> pseudo-RGB [B, 3, H, W] in [0, 1]."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_raw.shape[1] != 1:
            raise ValueError(f"LearnableYChromaHDRv61 expects 1 input channel, got {x_raw.shape}")

        x = x_raw.float()
        x_max = x.amax(dim=(-2, -1), keepdim=True)
        s = self.quantile_stride
        x_sub = x[:, :, ::s, ::s] if (s > 1 and x.shape[-2] >= s * 4 and x.shape[-1] >= s * 4) else x
        flat_sub = x_sub.flatten(2)
        qs = torch.tensor([0.005, self.q_low, self.q_high, 0.995], device=x.device, dtype=x.dtype)
        qv = torch.quantile(flat_sub, qs, dim=-1)
        q005 = qv[0].unsqueeze(-1).unsqueeze(-1)
        q_lo = qv[1].unsqueeze(-1).unsqueeze(-1)
        q_hi = qv[2].unsqueeze(-1).unsqueeze(-1)
        q995 = qv[3].unsqueeze(-1).unsqueeze(-1)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)

        tau = self.dr_gate_tau_value()
        alpha = self.dr_gate_alpha_value()
        g_dr = torch.sigmoid(alpha * (body_span - tau) / 250.0)
        mod_scale = self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr

        # 1) Vectorized Plateau-clipped gamma-CDF base (DR-gated residual blend preserves calm narrow DR)
        base_cdf = self._plateau_gamma_cdf_batched(x, q005, q995, mod_scale)

        # 2) Multi-scale 16-bit DDE (3x3 + 5x5) with noise floor + DR-Gate
        blur_fine = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        blur_mid = F.avg_pool2d(F.avg_pool2d(x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_sq = F.avg_pool2d(F.avg_pool2d(x * x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_std = torch.sqrt(torch.clamp(local_sq - blur_mid * blur_mid, min=0.0) + 1e-6)
        sf = self.span_floor_value()
        eff_body = torch.sqrt(body_span.pow(2) + sf.pow(2))
        floor = torch.clamp(eff_body * self.noise_floor_ratio_value(), min=6.0)
        d_fine = torch.tanh(1.8 * (x - blur_fine) / (local_std + floor))
        d_mid = torch.tanh(1.4 * (blur_fine - blur_mid) / (local_std + floor))
        dde_w = F.softmax(self.dde_mix, dim=0)
        detail = dde_w[0] * d_fine + dde_w[1] * d_mid
        y_dde = (self.detail_gain_value() * mod_scale) * detail

        # 3) Highlight tail (log P99+) injected cleanly into BOTH Luminance Y and Chrominance source
        hi_excess = F.relu(x - q_hi)
        hi_span = torch.clamp(x_max - q_hi, min=1.0)
        x_hi_tail = torch.log1p(hi_excess) / torch.log1p(hi_span)
        hi_g = self.highlight_gain_value()

        y_final = torch.clamp((1.0 - hi_g) * (base_cdf + y_dde) + hi_g * x_hi_tail, 0.0, 1.0)

        # 4) Smooth 3-Channel Chrominance fed by base_cdf + highlight_tail (hotspots keep chromatic cue)
        t_src = torch.clamp((1.0 - hi_g) * base_cdf + hi_g * x_hi_tail, 0.0, 1.0)
        t_smooth = F.avg_pool2d(t_src, kernel_size=3, stride=1, padding=1)[:, 0]  # [B, H, W]
        pal_rgb = self._lookup_palette(t_smooth, self.palette_anchors())  # [B, H, W, 3]
        y_p = 0.299 * pal_rgb[..., 0] + 0.587 * pal_rgb[..., 1] + 0.114 * pal_rgb[..., 2]
        chroma_scale = (
            self.chroma_narrow_value()
            + (self.chroma_high_value() - self.chroma_narrow_value()) * g_dr
        ).squeeze(1)  # [B, 1, 1]
        cr = (pal_rgb[..., 0] - y_p) * 0.713 * chroma_scale
        cb = (pal_rgb[..., 2] - y_p) * 0.564 * chroma_scale

        ys = y_final[:, 0]
        r = torch.clamp(ys + 1.403 * cr, 0.0, 1.0)
        g = torch.clamp(ys - 0.714 * cr - 0.344 * cb, 0.0, 1.0)
        b = torch.clamp(ys + 1.773 * cb, 0.0, 1.0)
        return torch.stack([r, g, b], dim=1)

    @torch.no_grad()
    def encode_luma(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Return 1-channel [B, 1, H, W] luminance Y after DR-gated gamma-CDF, DDE, and highlight tail."""
        inter = self.forward_with_intermediates(x_raw)
        return inter["x_norm_dde"]  # type: ignore[return-value]

    @torch.no_grad()
    def forward_with_intermediates(self, x_raw: torch.Tensor) -> Dict[str, object]:
        """Capture v6.1 intermediate stages in a Live-Studio-compatible schema without altering state_dict."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        x = x_raw.float()
        x_min = x.amin(dim=(-2, -1), keepdim=True)
        x_max = x.amax(dim=(-2, -1), keepdim=True)
        s = self.quantile_stride
        x_sub = x[:, :, ::s, ::s] if (s > 1 and x.shape[-2] >= s * 4 and x.shape[-1] >= s * 4) else x
        qs = torch.tensor([0.005, self.q_low, 0.5, self.q_high, 0.995], device=x.device, dtype=x.dtype)
        qv = torch.quantile(x_sub.flatten(2), qs, dim=-1)
        q005, q_lo, q_mid, q_hi, q995 = [qv[i].unsqueeze(-1).unsqueeze(-1) for i in range(5)]
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)

        g_dr = torch.sigmoid(self.dr_gate_alpha_value() * (body_span - self.dr_gate_tau_value()) / 250.0)
        mod_scale = self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr
        base_cdf = self._plateau_gamma_cdf_batched(x, q005, q995, mod_scale)
        z_rgb = self.forward(x)
        y_luma = (0.299 * z_rgb[:, 0:1] + 0.587 * z_rgb[:, 1:2] + 0.114 * z_rgb[:, 2:3]).clamp(0.0, 1.0)
        hi_excess = F.relu(x - q_hi)
        x_hi_tail = torch.log1p(hi_excess) / torch.log1p(torch.clamp(x_max - q_hi, min=1.0))
        x_log = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)

        b_knots = torch.linspace(0.10, 0.90, steps=8, device=x.device, dtype=x.dtype).view(1, 8, 1, 1)
        pseudo_bands = torch.exp(-0.5 * ((base_cdf - b_knots) / 0.10).pow(2))
        return {
            "raw": x,
            "x_norm_pre_dde": base_cdf,
            "x_norm_dde": y_luma,
            "bands": pseudo_bands,
            "x_hi_tail": x_hi_tail,
            "x_log": x_log,
            "attn_mod": None,
            "gain_mod": None,
            "offset_mod": None,
            "base_rgb": z_rgb,
            "raw_rgb": z_rgb,
            "z_rgb": z_rgb,
            "stats": {
                "x_min": float(x_min[0].item()),
                "x_max": float(x_max[0].item()),
                "q_lo": float(q_lo[0].item()),
                "q_mid": float(q_mid[0].item()),
                "q_hi": float(q_hi[0].item()),
                "gamma": float(self.gamma_value().item()),
                "detail_gain": float(self.detail_gain_value().item()),
                "noise_floor_ratio": float(self.noise_floor_ratio_value().item()),
                "residual_weight": float(mod_scale[0].item()),
                "b_eff": [round(float(v), 4) for v in b_knots.view(-1).tolist()],
                "k_eff": [10.0] * 8,
                "mean_abs_attn": 0.0,
                "mean_abs_gain": 0.0,
                "mean_abs_offset": 0.0,
            },
        }

    @torch.no_grad()
    def describe_parameters(self) -> Dict[str, List[float]]:
        w = F.softmax(self.dde_mix, dim=0)
        return {
            "hdr_arch": [6.1],
            "gamma": [round(float(self.gamma_value().item()), 4)],
            "span_floor_dn": [round(float(self.span_floor_value().item()), 1)],
            "dr_gate_tau_dn": [round(float(self.dr_gate_tau_value().item()), 1)],
            "dr_gate_alpha": [round(float(self.dr_gate_alpha_value().item()), 3)],
            "detail_gain": [round(float(self.detail_gain_value().item()), 4)],
            "noise_floor_ratio": [round(float(self.noise_floor_ratio_value().item()), 4)],
            "dde_weights": [round(float(v), 4) for v in w.cpu().tolist()],
            "highlight_gain": [round(float(self.highlight_gain_value().item()), 4)],
            "chroma_narrow": [round(float(self.chroma_narrow_value().item()), 4)],
            "chroma_high": [round(float(self.chroma_high_value().item()), 4)],
            "palette_max_delta": [round(float((self.palette_delta_max * torch.tanh(self.palette_delta)).abs().max().item()), 4)],
        }


def build_hdr_layer(hdr_kwargs: Optional[dict] = None) -> nn.Module:
    """Factory that builds LearnableHDRLayer (v4/v5), LearnableYChromaHDR (v6.0), or LearnableYChromaHDRv61 (v6.1)."""
    kw = dict(hdr_kwargs or {})
    arch = str(kw.pop("hdr_arch", "bandpass_v5")).strip().lower()
    if arch in {"y_chroma_v61", "ychroma_v61", "v61", "v6.1"}:
        return LearnableYChromaHDRv61(**kw)
    if arch in {"y_chroma_v6", "ychroma_v6", "v6"}:
        return LearnableYChromaHDR(**kw)
    return LearnableHDRLayer(**kw)
