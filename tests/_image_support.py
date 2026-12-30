import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from eikona.image_processing import (
    _film_density_curve,
    _lab_to_rgb_gamut_mapped,
    _linear_to_srgb,
    _local_laplacian_tone,
    _multi_scale_detail,
    _oklab_to_oklch,
    _oklab_to_rgb,
    _oklch_to_oklab,
    _oklch_to_rgb_gamut_mapped,
    _print_response_curve,
    _retinex_luminance,
    _rgb_to_oklab,
    _srgb_to_linear,
    adjust_contrast,
    adjust_exposure,
    adjust_hsl,
    adjust_levels,
    adjust_saturation,
    adjust_sharpness,
    adjust_white_balance,
    apply_90s_analog_print,
    apply_acid_graphics,
    apply_bayer_dither,
    apply_bleach_bypass,
    apply_blue_hour_towers,
    apply_clarity,
    apply_cobalt_cream_print,
    apply_cobalt_nocturne,
    apply_crt_shadow_mask,
    apply_date_stamp,
    apply_deep_fried,
    apply_dehaze,
    apply_denoise,
    apply_duotone,
    apply_dust_scratches,
    apply_film_grain,
    apply_filmic_haze,
    apply_floyd_steinberg_dither,
    apply_fujifilm_sim,
    apply_glitch_art,
    apply_halation,
    apply_halftone,
    apply_kodak_gold_200,
    apply_kodak_portra_400,
    apply_light_leaks,
    apply_lut,
    apply_newspaper_print,
    apply_noir_push,
    apply_orton_effect,
    apply_pixel_sorting,
    apply_posterize,
    apply_red_city_ny,
    apply_red_neon_night,
    apply_risograph,
    apply_scanlines,
    apply_solarize,
    apply_split_toning,
    apply_teal_orange,
    apply_threshold,
    apply_vibrance,
    apply_vignette,
    apply_vintage_matte,
    apply_xerox,
    apply_y2k_aesthetic,
    color_transfer,
    color_transfer_covariance,
    color_transfer_histogram,
    color_transfer_kmeans,
    detect_sky_mask,
    generate_bw_lut,
    generate_color_range_mask,
    generate_cool_lut,
    generate_identity_lut,
    generate_warm_lut,
    lab_to_rgb,
    parse_cube_file,
    rgb_to_lab,
    soft_clip,
)
from eikona.quality_benchmark import banding_index, delta_e00, image_metrics, make_contact_sheet, run_benchmark

__all__ = [
    "Image",
    "ImageTestCase",
    "_film_density_curve",
    "_lab_to_rgb_gamut_mapped",
    "_linear_to_srgb",
    "_local_laplacian_tone",
    "_multi_scale_detail",
    "_oklab_to_oklch",
    "_oklab_to_rgb",
    "_oklch_to_oklab",
    "_oklch_to_rgb_gamut_mapped",
    "_print_response_curve",
    "_retinex_luminance",
    "_rgb_to_oklab",
    "_srgb_to_linear",
    "adjust_contrast",
    "adjust_exposure",
    "adjust_hsl",
    "adjust_levels",
    "adjust_saturation",
    "adjust_sharpness",
    "adjust_white_balance",
    "apply_90s_analog_print",
    "apply_acid_graphics",
    "apply_bayer_dither",
    "apply_bleach_bypass",
    "apply_blue_hour_towers",
    "apply_clarity",
    "apply_cobalt_cream_print",
    "apply_cobalt_nocturne",
    "apply_crt_shadow_mask",
    "apply_date_stamp",
    "apply_deep_fried",
    "apply_dehaze",
    "apply_denoise",
    "apply_duotone",
    "apply_dust_scratches",
    "apply_film_grain",
    "apply_filmic_haze",
    "apply_floyd_steinberg_dither",
    "apply_fujifilm_sim",
    "apply_glitch_art",
    "apply_halation",
    "apply_halftone",
    "apply_kodak_gold_200",
    "apply_kodak_portra_400",
    "apply_light_leaks",
    "apply_lut",
    "apply_newspaper_print",
    "apply_noir_push",
    "apply_orton_effect",
    "apply_pixel_sorting",
    "apply_posterize",
    "apply_red_city_ny",
    "apply_red_neon_night",
    "apply_risograph",
    "apply_scanlines",
    "apply_solarize",
    "apply_split_toning",
    "apply_teal_orange",
    "apply_threshold",
    "apply_vibrance",
    "apply_vignette",
    "apply_vintage_matte",
    "apply_xerox",
    "apply_y2k_aesthetic",
    "banding_index",
    "color_transfer",
    "color_transfer_covariance",
    "color_transfer_histogram",
    "color_transfer_kmeans",
    "delta_e00",
    "detect_sky_mask",
    "generate_bw_lut",
    "generate_color_range_mask",
    "generate_cool_lut",
    "generate_identity_lut",
    "generate_warm_lut",
    "image_metrics",
    "lab_array",
    "lab_covariance",
    "lab_mean_std",
    "lab_to_rgb",
    "make_contact_sheet",
    "make_quality_pair",
    "np",
    "os",
    "parse_cube_file",
    "rgb_to_lab",
    "run_benchmark",
    "soft_clip",
    "tempfile",
    "unittest",
]


def make_quality_pair(size=(64, 64)):
    w, h = size
    x = np.linspace(0.0, 1.0, w)
    y = np.linspace(0.0, 1.0, h)
    xx, yy = np.meshgrid(x, y)

    source = np.stack(
        [
            40.0 + 190.0 * xx,
            170.0 + 55.0 * yy,
            60.0 + 90.0 * (1.0 - xx * yy),
        ],
        axis=-1,
    )
    target = np.stack(
        [
            185.0 - 75.0 * yy,
            55.0 + 95.0 * xx,
            200.0 - 120.0 * xx,
        ],
        axis=-1,
    )

    source[16:36, 8:28] = (245.0, 190.0, 80.0)
    target[24:48, 32:56] = (60.0, 85.0, 210.0)
    return Image.fromarray(np.clip(source, 0, 255).astype(np.uint8)), Image.fromarray(
        np.clip(target, 0, 255).astype(np.uint8)
    )


def lab_array(img):
    rgb = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
    return rgb_to_lab(rgb)


def lab_mean_std(img):
    lab = lab_array(img).reshape(-1, 3)
    return lab.mean(axis=0), lab.std(axis=0)


def lab_covariance(img):
    lab = lab_array(img).reshape(-1, 3)
    if lab.shape[0] < 2:
        return np.zeros((3, 3), dtype=np.float64)
    cov = np.cov(lab, rowvar=False)
    return np.asarray(cov, dtype=np.float64)


class ImageTestCase(unittest.TestCase):
    def setUp(self):
        # Create a dummy RGB image with gradients and textures
        self.img = Image.new("RGB", (100, 100), color=(100, 150, 200))
        arr = np.array(self.img)
        arr[20:50, 20:80] = (255, 255, 255)  # White block
        arr[60:90, 10:90] = (50, 50, 50)  # Dark block
        # Add a smooth gradient to simulate sky
        for y in range(20):
            arr[y, :] = (135, 206, 250 - y * 4)
        self.img = Image.fromarray(arr)

        # Create another dummy image for color transfer target
        self.target_img = Image.new("RGB", (100, 100), color=(200, 100, 50))
