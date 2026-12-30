"""Tone-curve compatibility facade and sensitometry math."""

import numpy as np
from PIL import Image

from .._processing import (
    _clamp01,
    _ensure_rgb,
    _film_density_curve,
    _linear_to_srgb,
    _local_laplacian_tone,
    _print_response_curve,
    _retinex_luminance,
    _shoulder_toe_curve,
    _srgb_to_linear,
)


def _velvet_matte_curve(x, lift: float, knee: float) -> np.ndarray:
    """C2-continuous velvet matte spline (mathematicalimprove.md 5.2.2).

    ``M(x) = x + R0 (1 - x/xk)^3`` below the knee, identity above it. The
    lift is clamped to ``R0 <= xk/3`` so ``dM/dx >= 0`` holds exactly.
    """
    x = np.asarray(x, dtype=np.float64)
    knee = float(max(knee, 1e-3))
    r0 = float(np.clip(lift, 0.0, knee / 3.0))
    t = 1.0 - np.clip(x, 0.0, knee) / knee
    low = x + r0 * t**3
    return np.where(x < knee, low, x)


def apply_velvet_matte(img: Image.Image, strength: float, knee: float = 0.4) -> Image.Image:
    """Lift print blacks along the monotone C2 spline in linear light."""
    strength = _clamp01(strength)
    if strength <= 0.0:
        return img
    img = _ensure_rgb(img)
    knee = float(np.clip(knee, 0.01, 0.99))
    lift = (knee / 3.0) * strength * strength
    arr_lin = _srgb_to_linear(np.asarray(img, dtype=np.float64) / 255.0)
    mapped = _velvet_matte_curve(arr_lin, lift, knee)
    out = _linear_to_srgb(np.clip(mapped, 0.0, 1.0))
    return Image.fromarray(np.clip(out * 255.0, 0.0, 255.0).round().astype(np.uint8))


__all__ = [
    "_film_density_curve",
    "_local_laplacian_tone",
    "_print_response_curve",
    "_retinex_luminance",
    "_shoulder_toe_curve",
    "_velvet_matte_curve",
    "apply_velvet_matte",
]
