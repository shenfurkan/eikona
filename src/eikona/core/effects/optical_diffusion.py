"""Heavy-tailed Moffat optical diffusion (mathematicalimprove.md sections 1 and 4)."""

from functools import lru_cache

import numpy as np
from PIL import Image

from .._processing import _clamp01, _ensure_rgb, _linear_to_srgb, _srgb_to_linear

_LUMINANCE_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])
_DEFAULT_BETA = 1.8


@lru_cache(maxsize=32)
def _moffat_kernel(alpha: float, beta: float = _DEFAULT_BETA) -> np.ndarray:
    """Normalized Moffat-Lorentzian PSF truncated at six scale lengths."""
    radius = max(1, int(np.ceil(alpha * 6.0)))
    ys, xs = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float64)
    r2 = xs * xs + ys * ys
    kernel = (beta - 1.0) / (np.pi * alpha * alpha) * (1.0 + r2 / (alpha * alpha)) ** (-beta)
    return kernel / kernel.sum()


def _fft_convolve(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    height, width = channel.shape
    kh, kw = kernel.shape
    padded = np.zeros((height + kh - 1, width + kw - 1), dtype=np.float64)
    padded[:height, :width] = channel
    full = np.fft.irfft2(
        np.fft.rfft2(padded) * np.fft.rfft2(kernel, s=padded.shape),
        s=padded.shape,
    )
    row, col = kh // 2, kw // 2
    return full[row : row + height, col : col + width]


def _fermi_gate(luma: np.ndarray, cutoff: float, softness: float) -> np.ndarray:
    softness = float(max(softness, 1e-4))
    x = np.clip((luma - cutoff) / softness, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def _moffat_scatter_linear(
    arr: np.ndarray,
    strength: float,
    radius: float = 8.0,
    cutoff: float = 0.65,
    softness: float = 0.05,
) -> np.ndarray:
    """Float-domain operator ``I (1 - eta w_F) + eta (w_F I * P_Moffat)``."""
    luma = arr @ _LUMINANCE_WEIGHTS
    gate = _fermi_gate(luma, cutoff, softness)
    source = arr * gate[..., None]
    kernel = _moffat_kernel(max(float(radius), 0.5))

    halo = np.empty_like(arr)
    for channel in range(3):
        convolved = _fft_convolve(source[..., channel], kernel)
        total = float(source[..., channel].sum())
        spread = float(convolved.sum())
        halo[..., channel] = convolved * (total / spread) if spread > 0.0 else 0.0
    return arr * (1.0 - strength * gate[..., None]) + strength * halo


def apply_moffat_diffusion(
    img: Image.Image,
    strength: float,
    radius: float = 8.0,
    cutoff: float = 0.65,
    softness: float = 0.05,
) -> Image.Image:
    """Scatter specular energy through the Moffat PSF while conserving flux.

    The halo is rescaled by its discrete Fubini identity so
    ``sum(I_out) == sum(I)`` in linear light to float precision.
    """
    strength = _clamp01(strength)
    if strength <= 0.0:
        return img
    img = _ensure_rgb(img)
    arr = _srgb_to_linear(np.asarray(img, dtype=np.float64) / 255.0)
    out = _moffat_scatter_linear(arr, strength, radius=radius, cutoff=cutoff, softness=softness)
    srgb = _linear_to_srgb(np.clip(out, 0.0, 1.0))
    return Image.fromarray(np.clip(srgb * 255.0, 0.0, 255.0).round().astype(np.uint8))
