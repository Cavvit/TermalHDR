"""14/16-bit raw thermal TIFF reader and 8-bit baseline quantizers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import tifffile


@dataclass(frozen=True)
class ThermalFrameInfo:
    path: Path
    dtype: str
    shape: Tuple[int, int]
    min_dn: float
    max_dn: float
    dynamic_range: float
    inferred_bits: int


def read_raw_thermal(
    path: str | Path,
    *,
    require_high_bit: bool = True,
    return_info: bool = False,
) -> np.ndarray | Tuple[np.ndarray, ThermalFrameInfo]:
    """Read a 14/16-bit raw thermal TIFF without silent 8-bit truncation.

    Uses ``cv2.IMREAD_UNCHANGED`` first and falls back to ``tifffile.imread``.
    Raises ``ValueError`` if the image is 8-bit when ``require_high_bit=True``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Thermal image not found: {p}")

    arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if arr is None:
        arr = tifffile.imread(str(p))

    if arr is None:
        raise ValueError(f"Failed to decode thermal image: {p}")

    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[0] == 1:
            arr = arr[0]
        else:
            raise ValueError(
                f"Expected single-channel raw thermal frame, got shape {arr.shape} at {p}"
            )

    if require_high_bit and arr.dtype == np.uint8:
        raise ValueError(
            f"8-bit image rejected (require_high_bit=True): {p}. "
            "Check that you are pointing to 14/16-bit TIFF frames, not AGC JPEGs."
        )

    raw_f32 = arr.astype(np.float32)
    min_dn = float(raw_f32.min())
    max_dn = float(raw_f32.max())
    inferred_bits = 8 if arr.dtype == np.uint8 else (14 if max_dn <= 16383.0 else 16)

    if not return_info:
        return raw_f32

    info = ThermalFrameInfo(
        path=p,
        dtype=str(arr.dtype),
        shape=(int(raw_f32.shape[0]), int(raw_f32.shape[1])),
        min_dn=min_dn,
        max_dn=max_dn,
        dynamic_range=max_dn - min_dn,
        inferred_bits=inferred_bits,
    )
    return raw_f32, info


def write_16bit_tiff(path: str | Path, array: np.ndarray) -> Path:
    """Persist a single-channel array as lossless uint16 TIFF."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr_u16 = np.clip(np.rint(array), 0, 65535).astype(np.uint16)
    tifffile.imwrite(str(p), arr_u16)
    return p


def to_8bit_minmax(raw: np.ndarray) -> np.ndarray:
    """Linear 16-bit -> 8-bit min-max quantization replicated to 3-channel float [0, 1]."""
    r_min = float(raw.min())
    r_max = float(raw.max())
    denom = max(r_max - r_min, 1e-6)
    norm = (raw.astype(np.float32) - r_min) / denom
    q8 = np.clip(np.rint(norm * 255.0), 0, 255).astype(np.uint8)
    rgb = np.repeat(q8[None, :, :], 3, axis=0).astype(np.float32) / 255.0
    return rgb


def to_8bit_clahe(
    raw: np.ndarray,
    *,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Linear 8-bit quantization followed by non-differentiable CLAHE (3-ch [0, 1])."""
    r_min = float(raw.min())
    r_max = float(raw.max())
    denom = max(r_max - r_min, 1e-6)
    q8 = np.clip(np.rint(((raw.astype(np.float32) - r_min) / denom) * 255.0), 0, 255).astype(
        np.uint8
    )
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    eq = clahe.apply(q8)
    rgb = np.repeat(eq[None, :, :], 3, axis=0).astype(np.float32) / 255.0
    return rgb
