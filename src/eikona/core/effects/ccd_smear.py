"""Interline-transfer CCD saturation, blooming and vertical smear
(mathematicalimprove.md sections 4 and Phase 8).

Charge above the full-well capacity overflows the column: a locally diffusing
bloom plus a readout smear proportional to the column excess. The overflow is
redistributed without loss, so total collected charge is conserved before the
ADC clip; noise follows the Poisson-Gaussian sensor model with deterministic
seeding.
"""

import numpy as np
from PIL import Image

from .._processing import _clamp01, _ensure_rgb, _linear_to_srgb, _rng_for_image, _srgb_to_linear
from .film_halation import _iir_pass

_FULL_SCALE = 4095.0
_READ_NOISE = 0.04
_PRNU_RATIO = 0.5
_BLOOM_SIGMA = 5.0
_SMEAR_FACTOR = 0.05


def _sensor_charge(arr: np.ndarray, rng: np.random.Generator, read_sigma: float, prnu_sigma: float) -> np.ndarray:
    """Poisson shot noise, photo-response non-uniformity and read noise."""
    shot = rng.poisson(np.clip(arr, 0.0, 1.0) * _FULL_SCALE).astype(np.float64) / _FULL_SCALE
    prnu = 1.0 + rng.normal(0.0, prnu_sigma, shot.shape)
    return np.clip(shot * prnu + rng.normal(0.0, read_sigma, shot.shape), 0.0, None)


def _ccd_bleed_linear(charge: np.ndarray, strength: float) -> np.ndarray:
    """Full-well capture plus per-column flux-locked bloom/smear redistribution."""
    full_well = 1.0 - 0.35 * strength
    captured = np.minimum(charge, full_well)
    excess = np.maximum(charge - full_well, 0.0)
    if float(excess.sum()) <= 0.0:
        return captured

    pole = float(np.exp(-1.0 / max(1.0 + _BLOOM_SIGMA * strength, 1e-3)))
    bloom = _iir_pass(excess, pole, 0, reverse=False)
    bloom = _iir_pass(bloom, pole, 0, reverse=True) * (1.0 - pole * pole)
    smear = (_SMEAR_FACTOR * strength) * excess.mean(axis=0)[None, :]
    residue = bloom + smear
    column_target = excess.sum(axis=0, keepdims=True)
    column_spread = residue.sum(axis=0, keepdims=True)
    scaling = np.divide(column_target, column_spread, out=np.zeros_like(column_spread), where=column_spread > 0.0)
    return captured + residue * scaling


def apply_ccd_smear(img: Image.Image, strength: float) -> Image.Image:
    """Vintage CCD overflow: hard full-well clipping, bloom and column smear.

    ``strength`` s maps to ``Q_FWC = 1 - 0.35 s``, ``kappa_smear = 0.05 s`` and
    ``sigma_read = 0.04 s``; the ADC stage clips the redistributed charge to
    ``[0, 1]``.
    """
    if strength <= 0.0:
        return img
    strength = _clamp01(strength)
    img = _ensure_rgb(img)
    arr = _srgb_to_linear(np.asarray(img, dtype=np.float64) / 255.0)
    read_sigma = _READ_NOISE * strength
    rng = _rng_for_image(img, salt=1288)
    charge = _sensor_charge(arr, rng, read_sigma, _PRNU_RATIO * read_sigma)
    out = _ccd_bleed_linear(charge, strength)
    srgb = _linear_to_srgb(np.clip(out, 0.0, 1.0))
    return Image.fromarray(np.clip(srgb * 255.0, 0.0, 255.0).round().astype(np.uint8))
