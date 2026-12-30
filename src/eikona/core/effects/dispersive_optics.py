"""Closed-form radial dispersion warp (mathematicalimprove.md section 7)."""

import cv2
import numpy as np
from PIL import Image

from .._processing import _clamp01, _ensure_rgb, _linear_to_srgb, _srgb_to_linear

_RED_K1 = 0.015
_BLUE_K1 = -0.012
_DET_FLOOR = 0.1


def _radial_warp_maps(width: int, height: int, k1: float, center):
    """Return sampling maps and the exact Jacobian determinant of the warp.

    For ``Phi(x) = x0 + (x - x0)(1 + k1 r^2)`` the analytic determinant is
    ``det J = (1 + k1 r^2)(1 + 3 k1 r^2)`` (section 7.3), so dividing the
    resampled channel by it conserves photon flux.
    """
    cx, cy = center
    ys, xs = np.mgrid[0:height, 0:width]
    norm = 0.5 * np.hypot(float(width), float(height))
    dx = (xs - cx) / norm
    dy = (ys - cy) / norm
    r2 = dx * dx + dy * dy
    f = 1.0 + k1 * r2
    det = np.clip(f * (1.0 + 3.0 * k1 * r2), _DET_FLOOR, None)
    map_x = (cx + (xs - cx) * f).astype(np.float32)
    map_y = (cy + (ys - cy) * f).astype(np.float32)
    return map_x, map_y, det


def apply_dispersive_aberration(img: Image.Image, dispersion: float, center=None) -> Image.Image:
    """Warp red/blue relative to a fixed green datum with flux conservation."""
    dispersion = _clamp01(dispersion)
    if dispersion <= 0.0:
        return img
    img = _ensure_rgb(img)
    width, height = img.size
    if center is None:
        center = ((width - 1) / 2.0, (height - 1) / 2.0)

    arr_lin = _srgb_to_linear(np.asarray(img, dtype=np.float64) / 255.0)
    out = arr_lin.copy()
    for channel, k1 in ((0, _RED_K1 * dispersion), (2, _BLUE_K1 * dispersion)):
        map_x, map_y, det = _radial_warp_maps(width, height, k1, center)
        warped = cv2.remap(
            arr_lin[..., channel].astype(np.float32),
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float64)
        out[..., channel] = warped / det

    srgb = _linear_to_srgb(np.clip(out, 0.0, 1.0))
    return Image.fromarray(np.clip(srgb * 255.0, 0.0, 255.0).round().astype(np.uint8))
