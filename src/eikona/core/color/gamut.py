"""Gamut-management compatibility facade."""

from .._processing import (
    _compose_linear_glow,
    _lab_to_rgb_gamut_mapped,
    _linear_highlight_rolloff,
    _oklch_to_rgb_gamut_mapped,
    _soft_highlight_clip_array,
    soft_clip,
)

__all__ = [
    "_compose_linear_glow",
    "_lab_to_rgb_gamut_mapped",
    "_linear_highlight_rolloff",
    "_oklch_to_rgb_gamut_mapped",
    "_soft_highlight_clip_array",
    "soft_clip",
]
