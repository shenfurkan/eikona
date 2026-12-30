"""Detail-adjustment compatibility facade."""

from .._processing import (
    _box_filter_array,
    _dark_channel,
    _edge_aware_detail,
    _guided_filter_gray,
    _multi_scale_detail,
    adjust_sharpness,
    apply_clarity,
    apply_dehaze,
    apply_denoise,
)

__all__ = [
    "_box_filter_array",
    "_dark_channel",
    "_edge_aware_detail",
    "_guided_filter_gray",
    "_multi_scale_detail",
    "adjust_sharpness",
    "apply_clarity",
    "apply_dehaze",
    "apply_denoise",
]
