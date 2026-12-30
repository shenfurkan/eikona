"""Film-optics compatibility facade."""

from .._processing import (
    _GRAIN_CHANNEL_CHOLESKY,
    _add_film_grain,
    _content_seed,
    _grain_noise,
    _image_seed,
    _rng_for_image,
    apply_date_stamp,
    apply_dust_scratches,
    apply_film_grain,
    apply_light_leaks,
    apply_orton_effect,
    apply_vignette,
)
from .film_halation import apply_halation

__all__ = [
    "_GRAIN_CHANNEL_CHOLESKY",
    "_add_film_grain",
    "_content_seed",
    "_grain_noise",
    "_image_seed",
    "_rng_for_image",
    "apply_date_stamp",
    "apply_dust_scratches",
    "apply_film_grain",
    "apply_halation",
    "apply_light_leaks",
    "apply_orton_effect",
    "apply_vignette",
]
