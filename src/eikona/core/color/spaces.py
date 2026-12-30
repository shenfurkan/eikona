"""Color-space compatibility facade."""

from .._processing import (
    BILINEAR_FILTER,
    BOX_FILTER,
    RESAMPLE_FILTER,
    _clamp01,
    _ensure_rgb,
    _lab_to_rgb_float,
    _linear_to_srgb,
    _oklab_to_linear_rgb,
    _oklab_to_oklch,
    _oklab_to_rgb,
    _oklch_to_oklab,
    _rgb_to_oklab,
    _srgb_to_linear,
    lab_to_rgb,
    rgb_to_lab,
)

__all__ = [
    "BILINEAR_FILTER",
    "BOX_FILTER",
    "RESAMPLE_FILTER",
    "_clamp01",
    "_ensure_rgb",
    "_lab_to_rgb_float",
    "_linear_to_srgb",
    "_oklab_to_linear_rgb",
    "_oklab_to_oklch",
    "_oklab_to_rgb",
    "_oklch_to_oklab",
    "_rgb_to_oklab",
    "_srgb_to_linear",
    "lab_to_rgb",
    "rgb_to_lab",
]
