"""Immutable render snapshots collected from Tk-owned application state."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RenderParams(Mapping[str, Any]):
    """A worker-safe snapshot of the values needed for one render."""

    job_id: int
    is_full_res: bool
    export_path: str | None
    preview_size: tuple[int, int]
    scale_factor: float
    method: str
    k_clusters: int
    strength: float
    shadows: float
    midtones: float
    exposure: float
    saturation: float
    contrast: float
    temp: float
    tint: float
    neutral_protect: float
    preset: str
    preset_strength: float
    grain: float
    halation: float
    aesthetic: str
    aesthetic_param: float
    aesthetic_palette: str
    vignette: float
    sharpness: float
    split_highlight: str
    split_shadow: str
    split_strength: float
    denoise: float
    dehaze: float
    hsl_color: str
    hsl_hue: float
    hsl_sat: float
    hsl_lum: float
    lut_name: str
    lut_strength: float
    lut_data_tuple: Any
    mask_feather: float
    mask_apply_mode: str
    source: Any
    target: Any
    mask: Any

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def __iter__(self) -> Iterator[str]:
        return iter(self.__dataclass_fields__)

    def __len__(self) -> int:
        return len(self.__dataclass_fields__)


def collect_render_params(app, is_full_res: bool, export_path: str | None = None, job_id: int = 0):
    """Copy Tk-owned images and values before a worker thread starts."""
    target_base = app.target_img_full if is_full_res else app.target_img
    if target_base is None:
        logger.debug("Render parameters requested without a target image")
        return None

    source_base = app.source_img_full if is_full_res else app.source_img
    source_copy = source_base.copy() if source_base is not None else None
    target_copy = target_base.copy()
    mask_copy = app.mask_img.copy() if app.mask_enabled_var.get() and app.mask_img is not None else None
    lut_name = app.lut_var.get()

    preview_size = app.target_img.size if app.target_img is not None else target_copy.size
    scale_factor = target_copy.size[0] / preview_size[0] if is_full_res and preview_size[0] > 0 else 1.0

    return RenderParams(
        job_id=job_id,
        is_full_res=is_full_res,
        export_path=export_path,
        preview_size=preview_size,
        scale_factor=scale_factor,
        method=app.method_var.get(),
        k_clusters=app.k_clusters_var.get(),
        strength=app.strength_var.get(),
        shadows=app.shadows_var.get(),
        midtones=app.midtones_var.get(),
        exposure=app.exposure_var.get(),
        saturation=app.saturation_var.get(),
        contrast=app.contrast_var.get(),
        temp=app.temp_var.get(),
        tint=app.tint_var.get(),
        neutral_protect=app.neutral_protect_var.get(),
        preset=app.preset_var.get(),
        preset_strength=app.preset_strength_var.get(),
        grain=app.grain_var.get(),
        halation=app.halation_var.get(),
        aesthetic=app.aesthetic_var.get(),
        aesthetic_param=app.aesthetic_param_var.get(),
        aesthetic_palette=app.aesthetic_palette_var.get(),
        vignette=app.vignette_var.get(),
        sharpness=app.sharpness_var.get(),
        split_highlight=app.split_highlight_var.get(),
        split_shadow=app.split_shadow_var.get(),
        split_strength=app.split_strength_var.get(),
        denoise=app.denoise_var.get(),
        dehaze=app.dehaze_var.get(),
        hsl_color=app.hsl_color_var.get(),
        hsl_hue=app.hsl_hue_var.get(),
        hsl_sat=app.hsl_sat_var.get(),
        hsl_lum=app.hsl_lum_var.get(),
        lut_name=lut_name,
        lut_strength=app.lut_strength_var.get(),
        lut_data_tuple=app.loaded_luts.get(lut_name),
        mask_feather=app.mask_feather_var.get(),
        mask_apply_mode=app.mask_apply_mode_var.get(),
        source=source_copy,
        target=target_copy,
        mask=mask_copy,
    )
