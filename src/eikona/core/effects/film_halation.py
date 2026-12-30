"""Multi-layer turbid-media halation (mathematicalimprove.md sections 3 and Phase 5).

The film stack is treated as a stratified turbid medium: light that passes the
red-sensitive layer, crosses the acetate base and reflects off the pressure
plate returns as a broad red/amber halo. The transport reduces to a gated red
source convolved with the exponential scattering kernel
``K(x) = exp(-|x| / r_h)``, implemented as a separable IIR filter in O(N).
"""

import numpy as np
from PIL import Image

from .._processing import (
    _clamp01,
    _ensure_rgb,
    _linear_highlight_rolloff,
    _linear_to_srgb,
    _srgb_to_linear,
)

_REMJET_SPECTRUM = np.array([1.0, 0.22, 0.0])
"""Halation color coupling in linear RGB. ``c_remjet = [1.0, 0.22, 0.03]``
from the source model drops its 0.03 blue term so the blue channel stays
strictly invariant (Phase 5 invariant contract)."""

_DISPLAY_KNEE = 0.88


def _iir_pass(values: np.ndarray, pole: float, axis: int, reverse: bool) -> np.ndarray:
    # SciPy's C filter runs the same recurrence without a Python loop per row or column.
    from scipy.signal import lfilter

    original_dtype = values.dtype
    data = np.moveaxis(values, axis, -1)
    if data.shape[-1] == 0:
        return values.copy()
    if reverse:
        data = data[..., ::-1]
    out = lfilter([1.0], [1.0, -pole], np.asarray(data, dtype=np.float64), axis=-1)
    if reverse:
        out = out[..., ::-1]
    return np.moveaxis(out.astype(original_dtype, copy=False), -1, axis)


def _exponential_scatter(source: np.ndarray, radius: float) -> np.ndarray:
    """Separable IIR realization of the exponential kernel, O(N) per axis."""
    pole = float(np.exp(-1.0 / max(float(radius), 1e-3)))
    scattered = source
    for axis in (0, 1):
        scattered = _iir_pass(scattered, pole, axis, reverse=False)
        scattered = _iir_pass(scattered, pole, axis, reverse=True)
    return scattered * (1.0 - pole * pole) ** 2


def _halation_scatter_linear(arr: np.ndarray, strength: float, radius: float) -> np.ndarray:
    """Radiometric operator: red mass is conserved, blue is untouched."""
    threshold = 0.85 - 0.35 * strength
    gated = np.maximum(arr[..., 0] - threshold, 0.0)
    halo = _exponential_scatter(gated, radius)
    total = float(gated.sum())
    spread = float(halo.sum())
    halo = halo * (total / spread) if spread > 0.0 else np.zeros_like(halo)
    return arr + (strength * halo)[..., None] * _REMJET_SPECTRUM


def apply_halation(img: Image.Image, strength: float, blur_radius: float | None = None) -> Image.Image:
    """CineStill-style red bleed with a physical threshold and exponential PSF.

    ``strength`` s maps to the halation threshold ``tau = 0.85 - 0.35 s`` and,
    when ``blur_radius`` is omitted, to the scatter radius ``r_h = 4 + 20 s``
    pixels. The highlight rolloff replaces per-channel clipping at display.
    """
    if strength <= 0.0:
        return img
    strength = _clamp01(strength)
    img = _ensure_rgb(img)
    srgb = np.asarray(img, dtype=np.float64) / 255.0
    linear = _srgb_to_linear(srgb)
    radius = 4.0 + 20.0 * strength if blur_radius is None else float(blur_radius)
    scattered = _halation_scatter_linear(linear, strength, radius)
    out = _linear_highlight_rolloff(scattered, knee=_DISPLAY_KNEE)
    return Image.fromarray((_linear_to_srgb(out) * 255.0).round().astype(np.uint8))
