"""Anisotropic swirly Petzval bokeh (mathematicalimprove.md sections 8 and Phase 7).

The defocus PSF carries primary astigmatism and Petzval field curvature, so its
covariance is built from the local radial and tangential unit vectors with
``sigma_theta(r) = sigma_0 (1 + beta_swirl r^2)`` and
``sigma_r(r) = sigma_0 (1 - beta_compress r^2)``. The blur is applied as two
oriented sampling passes in O(K N); the center stays isotropic and the weights
are normalized so luminance mass is preserved.
"""

import cv2
import numpy as np
from PIL import Image

from .._processing import _clamp01, _ensure_rgb, _linear_to_srgb, _srgb_to_linear

_MIN_SIGMA = 0.35
_DEFAULT_SAMPLES = 7
_SAMPLING_RANGE = 2.4


def _petzval_fields(
    height: int,
    width: int,
    center: tuple[float, float],
    sigma0: float,
    beta_swirl: float,
    beta_compress: float,
) -> tuple[np.ndarray, ...]:
    """Return ``(sigma_r, sigma_t, r_norm, e_r, e_t)`` fields for the PSF tensor."""
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    dy, dx = ys - center[0], xs - center[1]
    norm = np.hypot(dx, dy)
    half_diagonal = 0.5 * np.hypot(height, width)
    r_norm = np.clip(norm / max(half_diagonal, 1e-6), 0.0, 1.0)
    safe = np.maximum(norm, 1e-6)
    er_y, er_x = dy / safe, dx / safe
    et_y, et_x = -er_x, er_y
    on_axis = norm < 1e-6
    er_y, er_x = np.where(on_axis, 1.0, er_y), np.where(on_axis, 0.0, er_x)
    et_y, et_x = np.where(on_axis, 0.0, et_y), np.where(on_axis, 1.0, et_x)
    sigma_r = np.maximum(sigma0 * (1.0 - beta_compress * r_norm * r_norm), _MIN_SIGMA)
    sigma_t = np.maximum(sigma0 * (1.0 + beta_swirl * r_norm * r_norm), _MIN_SIGMA)
    return sigma_r, sigma_t, r_norm, np.stack([er_y, er_x]), np.stack([et_y, et_x])


def _oriented_pass(image: np.ndarray, sigma: np.ndarray, direction: np.ndarray, samples: int) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    height, width = image.shape[:2]
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    offsets = np.linspace(-_SAMPLING_RANGE, _SAMPLING_RANGE, samples)
    weights = np.exp(-0.5 * offsets * offsets)
    weights /= weights.sum()
    accumulator = np.zeros_like(image)
    for offset, weight in zip(offsets, weights, strict=True):
        map_x = (grid_x + offset * sigma * direction[1]).astype(np.float32)
        map_y = (grid_y + offset * sigma * direction[0]).astype(np.float32)
        accumulator += weight * cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return accumulator


_WORKING_MAX_DIM = 1200


def _petzval_blur_small(
    arr: np.ndarray,
    sigma0: float,
    beta_swirl: float,
    beta_compress: float,
    center: tuple[float, float],
    vignette: float,
    samples: int,
) -> np.ndarray:
    height, width = arr.shape[:2]
    sigma_r, sigma_t, r_norm, e_r, e_t = _petzval_fields(height, width, center, sigma0, beta_swirl, beta_compress)
    blurred = _oriented_pass(arr, sigma_t, e_t, samples)
    blurred = _oriented_pass(blurred, sigma_r, e_r, samples)
    if vignette > 0.0:
        blurred = blurred * (1.0 - vignette * r_norm * r_norm)[..., None]
    return blurred


def _petzval_blur_linear(
    arr: np.ndarray,
    sigma0: float,
    beta_swirl: float,
    beta_compress: float,
    center: tuple[float, float],
    vignette: float = 0.0,
    samples: int = _DEFAULT_SAMPLES,
) -> np.ndarray:
    """Blur at a bounded working resolution, then restore full-res detail.

    The bokeh difference ``blurred - source`` is low-frequency, so rendering it
    small and upsampling keeps the crisp in-focus center of the full-resolution
    image while bounding the oriented-sampling cost.
    """
    height, width = arr.shape[:2]
    scale = min(1.0, _WORKING_MAX_DIM / max(height, width))
    if scale >= 1.0:
        return _petzval_blur_small(arr, sigma0, beta_swirl, beta_compress, center, vignette, samples)
    small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    source_small = cv2.resize(arr, small_size, interpolation=cv2.INTER_AREA)
    small_center = (center[0] * scale, center[1] * scale)
    blurred_small = _petzval_blur_small(
        source_small, sigma0 * scale, beta_swirl, beta_compress, small_center, vignette, samples
    )
    delta = cv2.resize(blurred_small - source_small, (width, height), interpolation=cv2.INTER_LINEAR)
    return arr + delta


def apply_petzval_bokeh(
    img: Image.Image,
    strength: float,
    defocus: float | None = None,
    center: tuple[float, float] | None = None,
    vignette: float = 0.0,
) -> Image.Image:
    """Tangentially stretching bokeh around an isotropic, sharp center.

    ``defocus`` (``sigma_0``) defaults to ``1 + 15 s`` pixels and the swirl
    coefficient to ``beta_swirl = 2.5 s``; ``vignette`` optionally reproduces
    the mechanical falloff of the lens barrel (off by default so luminance
    mass stays conserved).
    """
    if strength <= 0.0:
        return img
    strength = _clamp01(strength)
    img = _ensure_rgb(img)
    height, width = img.height, img.width
    sigma0 = 1.0 + 15.0 * strength if defocus is None else float(defocus)
    center = ((height - 1) * 0.5, (width - 1) * 0.5) if center is None else center
    linear = _srgb_to_linear(np.asarray(img, dtype=np.float64) / 255.0)
    out = _petzval_blur_linear(linear, sigma0, 2.5 * strength, 0.6 * strength, center, vignette=vignette)
    srgb = _linear_to_srgb(np.clip(out, 0.0, 1.0))
    return Image.fromarray(np.clip(srgb * 255.0, 0.0, 255.0).round().astype(np.uint8))
