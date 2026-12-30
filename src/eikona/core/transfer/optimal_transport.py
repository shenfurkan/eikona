"""Entropic optimal transport color grading (mathematicalimprove.md sections 9 and Phase 9).

Image colors are compressed to ``K`` k-means centroids in OKLab. A Kantorovich
coupling to the reference palette is obtained with Sinkhorn iterations computed
in the log domain, and the barycentric projection of each centroid defines a
smooth displacement field that carries the image toward the palette while
keeping the transport mass exactly normalized.
"""

import cv2
import numpy as np
from PIL import Image

from .._processing import (
    _clamp01,
    _ensure_rgb,
    _oklab_to_oklch,
    _oklch_to_rgb_gamut_mapped,
    _rgb_to_oklab,
    _rng_for_image,
)

PALETTES: dict[str, tuple[tuple[int, int, int], ...]] = {
    "Nordic": (
        (245, 247, 248),
        (214, 222, 226),
        (167, 183, 190),
        (109, 130, 140),
        (62, 78, 88),
        (34, 44, 52),
    ),
    "Old Money": (
        (240, 235, 221),
        (206, 190, 160),
        (156, 140, 110),
        (96, 84, 66),
        (58, 52, 44),
        (28, 30, 26),
    ),
    "Film Noir": (
        (245, 245, 245),
        (200, 200, 200),
        (150, 150, 150),
        (100, 100, 100),
        (55, 55, 55),
        (15, 15, 15),
    ),
    "Golden Hour": (
        (255, 240, 214),
        (247, 205, 143),
        (230, 160, 96),
        (196, 110, 66),
        (140, 70, 52),
        (70, 38, 34),
    ),
}
_DEFAULT_PALETTE = "Old Money"
_SAMPLE_COUNT = 4096
_ASSIGN_CHUNK = 1 << 16
_FIELD_MAX_DIM = 900


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    peak = np.max(values, axis=axis, keepdims=True)
    return np.squeeze(peak, axis=axis) + np.log(np.sum(np.exp(values - peak), axis=axis))


def _sinkhorn(
    cost: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    epsilon: float = 0.05,
    iterations: int = 20,
) -> np.ndarray:
    """Kantorovich coupling ``P* = diag(u) K diag(v)`` in the log domain."""
    log_kernel = -cost / max(epsilon, 1e-6)
    log_u = np.zeros_like(source_weights)
    log_v = np.zeros_like(target_weights)
    for _ in range(iterations):
        log_u = np.log(source_weights) - _logsumexp(log_kernel + log_v[None, :], axis=1)
        log_v = np.log(target_weights) - _logsumexp(log_kernel + log_u[:, None], axis=0)
    return np.exp(log_u[:, None] + log_kernel + log_v[None, :])


def _kmeans_centroids(colors: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    step = max(1, len(colors) // _SAMPLE_COUNT)
    samples = colors[::step]
    count = max(1, min(int(count), len(samples)))
    centroids = samples[rng.choice(len(samples), count, replace=False)].copy()
    for _ in range(8):
        labels = _assign_labels(samples, centroids)
        for index in range(count):
            members = samples[labels == index]
            if len(members) > 0:
                centroids[index] = members.mean(axis=0)
    return centroids


def _assign_labels(colors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    centroids = np.asarray(centroids, dtype=np.float32)
    centroid_norms = (centroids * centroids).sum(axis=1)[None, :]
    labels = np.empty(len(colors), dtype=np.int64)
    for start in range(0, len(colors), _ASSIGN_CHUNK):
        chunk = np.asarray(colors[start : start + _ASSIGN_CHUNK], dtype=np.float32)
        distances = centroid_norms - 2.0 * (chunk @ centroids.T) + (chunk * chunk).sum(axis=1)[:, None]
        labels[start : start + _ASSIGN_CHUNK] = np.argmin(distances, axis=1)
    return labels


def color_transfer_optimal_transport(
    img: Image.Image,
    palette: str = _DEFAULT_PALETTE,
    strength: float = 1.0,
    clusters: int = 64,
    epsilon: float = 0.05,
    iterations: int = 20,
) -> Image.Image:
    """Grade ``img`` toward a reference palette by entropic Wasserstein-2 flow.

    Unknown palette names fall back to ``Old Money``. ``strength`` blends the
    barycentric displacement, so ``0.0`` is an exact no-op.
    """
    if strength <= 0.0:
        return img
    strength = _clamp01(strength)
    img = _ensure_rgb(img)
    palette_colors = PALETTES.get(palette, PALETTES[_DEFAULT_PALETTE])
    arr = np.asarray(img, dtype=np.float64) / 255.0
    lab = _rgb_to_oklab(arr)
    flat = lab.reshape(-1, 3)

    centroids = _kmeans_centroids(flat, clusters, _rng_for_image(img, salt=4211))
    palette_lab = np.stack([_rgb_to_oklab(np.asarray(color, dtype=np.float64) / 255.0) for color in palette_colors])
    source_weights = np.full(len(centroids), 1.0 / len(centroids))
    target_weights = np.full(len(palette_lab), 1.0 / len(palette_lab))

    cost = ((centroids[:, None, :] - palette_lab[None, :, :]) ** 2).sum(axis=2)
    coupling = _sinkhorn(cost, source_weights, target_weights, epsilon=epsilon, iterations=iterations)
    row_mass = np.maximum(coupling.sum(axis=1, keepdims=True), 1e-12)
    displacement = (coupling @ palette_lab) / row_mass - centroids

    height, width = lab.shape[:2]
    field_scale = min(1.0, _FIELD_MAX_DIM / max(height, width))
    if field_scale < 1.0:
        small_w, small_h = max(1, round(width * field_scale)), max(1, round(height * field_scale))
        lab_small = cv2.resize(lab.astype(np.float32), (small_w, small_h), interpolation=cv2.INTER_AREA)
        labels = _assign_labels(lab_small.reshape(-1, 3), centroids)
        field_small = cv2.GaussianBlur(
            displacement[labels].reshape(small_h, small_w, 3).astype(np.float32), (0, 0), sigmaX=6.0 * field_scale
        )
        field = cv2.resize(field_small, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float64)
    else:
        field = displacement[_assign_labels(flat, centroids)].reshape(height, width, 3)
        field = cv2.GaussianBlur(field.astype(np.float32), (0, 0), sigmaX=6.0).astype(np.float64)
    graded = _oklch_to_rgb_gamut_mapped(_oklab_to_oklch(lab + strength * field))
    return Image.fromarray(graded)
