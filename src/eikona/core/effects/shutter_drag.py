"""Cinematic shutter drag via one-sided line integral convolution
(mathematicalimprove.md sections 11 and Phase 10).

The camera exposure integral is approximated along the streamlines of an affine
slide field ``v = k r (cos theta, sin theta)`` that vanishes at the optical
center, so the centered subject stays frozen while highlights trail behind.
Positions are advanced with RK4 and the trailing light is weighted by an
exponential decay over the shutter window.
"""

import cv2
import numpy as np
from PIL import Image

from .._processing import _clamp01, _ensure_rgb, _linear_to_srgb, _srgb_to_linear

_AMBIENT_THRESHOLD = 0.45
_FREEZE_INNER = 0.15
_FREEZE_OUTER = 0.45
_DECAY_FACTOR = 3.0
_MIN_STEPS = 8
_MAX_STEPS = 16


def _velocity_field(
    height: int, width: int, center: tuple[float, float], angle_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Affine slide field ``(v_x, v_y)`` and normalized radius, zero at center."""
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    dy = ys - center[0]
    dx = xs - center[1]
    radius = np.clip(np.hypot(dy, dx) / max(0.5 * np.hypot(height, width), 1e-6), 0.0, 1.0)
    theta = np.deg2rad(angle_deg)
    return radius * np.cos(theta), radius * np.sin(theta), radius


def _radius_map(pos_y: np.ndarray, pos_x: np.ndarray, center: tuple[float, float], half_diagonal: float) -> np.ndarray:
    dy = pos_y - center[0]
    dx = pos_x - center[1]
    radius = np.sqrt(dx * dx + dy * dy) / half_diagonal
    return np.clip(radius, 0.0, 1.0, out=radius).astype(np.float32)


def _shutter_streak_linear(
    arr: np.ndarray,
    drag_length: float,
    angle_deg: float,
    strength: float,
    ambient: float = _AMBIENT_THRESHOLD,
    steps: int = 16,
) -> np.ndarray:
    """Causal streak operator; centers with ``r <= _FREEZE_INNER`` are untouched."""
    if drag_length <= 0.0 or strength <= 0.0:
        return arr
    height, width = arr.shape[:2]
    center = ((height - 1) * 0.5, (width - 1) * 0.5)
    half_diagonal = float(0.5 * np.hypot(height, width))
    theta = np.deg2rad(angle_deg)
    dir_x, dir_y = float(np.cos(theta)), float(np.sin(theta))
    step = drag_length / steps

    highlight = np.maximum(arr - ambient, 0.0).astype(np.float32)
    pos_y, pos_x = np.mgrid[0:height, 0:width].astype(np.float32)
    radius_map = _radius_map(pos_y, pos_x, center, half_diagonal)

    def velocity(sample_y: np.ndarray, sample_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        radius = cv2.remap(radius_map, sample_x, sample_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return radius * dir_x, radius * dir_y

    streak = np.zeros_like(arr, dtype=np.float32)
    weight_sum = 0.0
    for index in range(steps):
        weight = float(np.exp(-_DECAY_FACTOR * index / steps))
        streak += weight * cv2.remap(
            highlight,
            pos_x,
            pos_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        weight_sum += weight
        k1_x, k1_y = velocity(pos_y, pos_x)
        k2_x, k2_y = velocity(pos_y + 0.5 * step * k1_y, pos_x + 0.5 * step * k1_x)
        k3_x, k3_y = velocity(pos_y + 0.5 * step * k2_y, pos_x + 0.5 * step * k2_x)
        k4_x, k4_y = velocity(pos_y + step * k3_y, pos_x + step * k3_x)
        pos_y = pos_y + step * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y) / 6.0
        pos_x = pos_x + step * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x) / 6.0

    streak /= weight_sum
    freeze = np.clip((radius_map - _FREEZE_INNER) / (_FREEZE_OUTER - _FREEZE_INNER), 0.0, 1.0)
    freeze = (freeze * freeze * (3.0 - 2.0 * freeze))[..., None]
    return arr + strength * streak * freeze


def apply_shutter_drag(
    img: Image.Image,
    strength: float,
    angle: float = 0.0,
    ambient: float | None = None,
    steps: int | None = None,
) -> Image.Image:
    """Slow-sync style drag: frozen subject, luminous trailing ribbons.

    ``strength`` s maps to the exposure sweep ``5 + 95 s`` pixels at the frame
    edge; ``angle`` (degrees) is the slide direction. Zero strength or zero
    sweep is an exact no-op and the optical center is bit-identical.
    """
    if strength <= 0.0:
        return img
    strength = _clamp01(strength)
    img = _ensure_rgb(img)
    drag_length = 5.0 + 95.0 * strength
    if steps is None:
        steps = int(np.clip(round(4.0 + drag_length / 4.0), _MIN_STEPS, _MAX_STEPS))
    threshold = _AMBIENT_THRESHOLD if ambient is None else float(ambient)
    linear = _srgb_to_linear(np.asarray(img, dtype=np.float64) / 255.0)
    out = _shutter_streak_linear(linear, drag_length, angle, strength, threshold, steps)
    srgb = _linear_to_srgb(np.clip(out, 0.0, 1.0))
    return Image.fromarray(np.clip(srgb * 255.0, 0.0, 255.0).round().astype(np.uint8))
