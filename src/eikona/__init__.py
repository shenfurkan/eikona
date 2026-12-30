"""Eikona image processing and desktop application package."""

from importlib import import_module

from .core import _processing

# Public effect exports load lazily so importing eikona never pulls GUI or effect packages eagerly.
_LAZY_EXPORTS = {
    "_velvet_matte_curve": "eikona.core.adjustments.tone_curves",
    "apply_velvet_matte": "eikona.core.adjustments.tone_curves",
    "_contract_highlight_chroma": "eikona.core.color.color_volume",
    "apply_highlight_color_volume": "eikona.core.color.color_volume",
    "apply_dispersive_aberration": "eikona.core.effects.dispersive_optics",
    "_exponential_scatter": "eikona.core.effects.film_halation",
    "_halation_scatter_linear": "eikona.core.effects.film_halation",
    "apply_halation": "eikona.core.effects.film_halation",
    "_spike_directions": "eikona.core.effects.diffraction_starburst",
    "_starburst_linear": "eikona.core.effects.diffraction_starburst",
    "apply_diffraction_starburst": "eikona.core.effects.diffraction_starburst",
    "_petzval_fields": "eikona.core.effects.petzval_bokeh",
    "_petzval_blur_linear": "eikona.core.effects.petzval_bokeh",
    "apply_petzval_bokeh": "eikona.core.effects.petzval_bokeh",
    "_ccd_bleed_linear": "eikona.core.effects.ccd_smear",
    "apply_ccd_smear": "eikona.core.effects.ccd_smear",
    "_velocity_field": "eikona.core.effects.shutter_drag",
    "_shutter_streak_linear": "eikona.core.effects.shutter_drag",
    "apply_shutter_drag": "eikona.core.effects.shutter_drag",
    "_sinkhorn": "eikona.core.transfer.optimal_transport",
    "color_transfer_optimal_transport": "eikona.core.transfer.optimal_transport",
    "_moffat_scatter_linear": "eikona.core.effects.optical_diffusion",
    "apply_moffat_diffusion": "eikona.core.effects.optical_diffusion",
}

_processing_names = [name for name in dir(_processing) if not name.startswith("__")]
globals().update({name: getattr(_processing, name) for name in _processing_names})
__all__ = _processing_names + list(_LAZY_EXPORTS)


def __getattr__(name):
    """Import a public effect lazily and cache it on the package."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
