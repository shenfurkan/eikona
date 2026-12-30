"""Image-blending compatibility facade."""

from .._processing import _blend_rgb, _linear_blend_rgb

__all__ = ["_blend_rgb", "_linear_blend_rgb"]
