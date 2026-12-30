"""Fraunhofer aperture diffraction starbursts (mathematicalimprove.md sections 2 and Phase 6).

An etched star filter with ``M/2`` groove directors diffracts specular glints
into thin spikes perpendicular to the grooves. Specular points are isolated by
the negative-definite Hessian test, then their gated luminance is redistributed
along the spike directions with per-channel radial dispersion; the total flux
of the streak field is locked to the gated source mass.
"""

import cv2
import numpy as np
from PIL import Image

from .._processing import _clamp01, _ensure_rgb, _linear_to_srgb, _srgb_to_linear

_LUMINANCE_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])
_DISPERSION = (1.10, 1.0, 0.90)
_MAX_PEAKS = 96
_HESSIAN_SIGMA = 1.2


def _spike_directions(points: int) -> list[float]:
    """Groove directors ``theta_m = m pi / M`` give ``M/2`` spike lines."""
    lines = max(1, int(points) // 2)
    return [np.pi * index / lines for index in range(lines)]


def _specular_gate(luma: np.ndarray, threshold: float) -> np.ndarray:
    """Gated luminance over strictly convex local maxima (det H > 0, Tr H < 0)."""
    smoothed = cv2.GaussianBlur(luma.astype(np.float32), (0, 0), sigmaX=_HESSIAN_SIGMA).astype(np.float64)
    grad_y, grad_x = np.gradient(smoothed)
    hxx = np.gradient(grad_x, axis=1)
    hyy = np.gradient(grad_y, axis=0)
    hxy = np.gradient(grad_x, axis=0)
    det = hxx * hyy - hxy * hxy
    trace = hxx + hyy
    convex = (det > 0.0) & (trace < 0.0)
    return np.where(convex, np.maximum(smoothed - threshold, 0.0), 0.0)


def _peak_list(gate: np.ndarray, limit: int = _MAX_PEAKS) -> tuple[np.ndarray, np.ndarray]:
    maxima = gate >= cv2.dilate(gate.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.float64) - 1e-12
    ys, xs = np.nonzero((gate > 0.0) & maxima)
    values = gate[ys, xs]
    order = np.argsort(values)[::-1][:limit]
    return np.stack([ys[order], xs[order]], axis=-1), values[order]


def _accumulate_spikes(coords: np.ndarray, values: np.ndarray, shape: tuple[int, int], points: int, radius: int):
    height, width = shape
    field = np.zeros((height, width, 3), dtype=np.float64)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    peak_y = coords[:, 0][:, None]
    peak_x = coords[:, 1][:, None]
    for angle in _spike_directions(points):
        xs = np.clip(np.round(peak_x + offsets[None, :] * np.cos(angle)).astype(np.int64), 0, width - 1)
        ys = np.clip(np.round(peak_y + offsets[None, :] * np.sin(angle)).astype(np.int64), 0, height - 1)
        indices = (ys * width + xs).ravel()
        for channel, scale in enumerate(_DISPERSION):
            decay = max(0.35 * radius * scale, 1e-3)
            weights = (values[:, None] * np.exp(-np.abs(offsets) / decay)[None, :]).ravel()
            field[..., channel] += np.bincount(indices, weights=weights, minlength=height * width).reshape(
                height, width
            )
    return field


def _starburst_linear(
    arr: np.ndarray,
    strength: float,
    points: int,
    threshold: float,
    radius: int,
    gate: np.ndarray | None = None,
) -> np.ndarray:
    """Radiometric operator: specular energy is redistributed, total flux is locked."""
    if gate is None:
        gate = _specular_gate(arr @ _LUMINANCE_WEIGHTS, threshold)
    if float(gate.max()) <= 0.0:
        return arr
    coords, values = _peak_list(gate)
    field = _accumulate_spikes(coords, values, arr.shape[:2], points, radius)
    spread = float(field.sum())
    if spread <= 0.0:
        return arr
    field *= float((gate[..., None] * arr).sum()) / spread
    return arr * (1.0 - strength * gate[..., None]) + strength * field


def apply_diffraction_starburst(
    img: Image.Image,
    strength: float,
    points: int = 6,
    threshold: float | None = None,
    radius: float | None = None,
) -> Image.Image:
    """Multi-axis spectral starbursts around strict specular peaks.

    ``points`` sets the aperture directors (4, 6 or 8 tips); by default the
    threshold is ``tau = 0.70 + 0.28 s`` and the spike reach is
    ``r_max = 10 + 150 s^2`` pixels. Scenes with no above-threshold convex
    peak are returned bit-exact.
    """
    if strength <= 0.0:
        return img
    strength = _clamp01(strength)
    img = _ensure_rgb(img)
    threshold = 0.70 + 0.28 * strength if threshold is None else float(threshold)
    reach = 10.0 + 150.0 * strength * strength if radius is None else float(radius)
    arr = _srgb_to_linear(np.asarray(img, dtype=np.float64) / 255.0)
    gate = _specular_gate(arr @ _LUMINANCE_WEIGHTS, threshold)
    if float(gate.max()) <= 0.0:
        return img
    out = _starburst_linear(arr, strength, points, threshold, max(2, round(reach)), gate=gate)
    srgb = _linear_to_srgb(np.clip(out, 0.0, 1.0))
    return Image.fromarray(np.clip(srgb * 255.0, 0.0, 255.0).round().astype(np.uint8))
