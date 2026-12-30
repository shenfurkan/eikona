"""Highlight chroma contraction in OKLCH (mathematicalimprove.md section 5.3)."""

import numpy as np
from PIL import Image

from .._processing import (
    _clamp01,
    _ensure_rgb,
    _oklab_to_oklch,
    _oklch_to_rgb_gamut_mapped,
    _rgb_to_oklab,
)


def _contract_highlight_chroma(oklch: np.ndarray, roll_off: float) -> np.ndarray:
    """Float-domain geodesic chroma contraction; hue is untouched by design."""
    oklch = np.asarray(oklch, dtype=np.float64).copy()
    l_knee = 0.90 - 0.25 * roll_off
    t = np.clip((oklch[..., 0] - l_knee) / (1.0 - l_knee), 0.0, 1.0)
    oklch[..., 1] = np.maximum(oklch[..., 1], 0.0) * (1.0 - t * t)
    return oklch


def apply_highlight_color_volume(img: Image.Image, roll_off: float) -> Image.Image:
    """Contract chroma above the knee so blown highlights desaturate smoothly.

    ``C' = C (1 - ((L - L_knee)/(1 - L_knee))_+^2)`` leaves hue untouched and
    keeps the output inside the sRGB gamut through the mapped OKLCH path.
    """
    roll_off = _clamp01(roll_off)
    if roll_off <= 0.0:
        return img
    img = _ensure_rgb(img)
    srgb = np.asarray(img, dtype=np.float64) / 255.0
    oklch = _oklab_to_oklch(_rgb_to_oklab(srgb))
    contracted = _contract_highlight_chroma(oklch, roll_off)
    return Image.fromarray(_oklch_to_rgb_gamut_mapped(contracted))
