from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

from eikona.image_processing import (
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
    rgb_to_lab,
    soft_clip,
)
from eikona.log_setup import setup_logging

logger = logging.getLogger(__name__)


def _rgb_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float64)


def _lab_array(img: Image.Image) -> np.ndarray:
    return rgb_to_lab(_rgb_array(img) / 255.0)


def delta_e00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 color difference (Sharma et al. 2005 formulation)."""
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    g = 0.5 * (1.0 - np.sqrt(c_bar**7 / (c_bar**7 + 25.0**7)))
    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    d_lp = l2 - l1
    d_cp = c2p - c1p
    d_hp = h2p - h1p
    d_hp = np.where(d_hp > 180.0, d_hp - 360.0, d_hp)
    d_hp = np.where(d_hp < -180.0, d_hp + 360.0, d_hp)
    d_hp = np.where(c1p * c2p == 0.0, 0.0, d_hp)
    d_hcap = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(d_hp) / 2.0)

    l_bar = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1p + c2p)
    h_sum = h1p + h2p
    h_abs = np.abs(h1p - h2p)
    h_bar = np.where(
        c1p * c2p == 0.0,
        h_sum,
        np.where(h_abs <= 180.0, 0.5 * h_sum, np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0))),
    )

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar))
        + 0.32 * np.cos(np.radians(3.0 * h_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar - 275.0) / 25.0) ** 2))
    rc = 2.0 * np.sqrt(c_bar_p**7 / (c_bar_p**7 + 25.0**7))
    sl = 1.0 + (0.015 * (l_bar - 50.0) ** 2) / np.sqrt(20.0 + (l_bar - 50.0) ** 2)
    sc = 1.0 + 0.045 * c_bar_p
    sh = 1.0 + 0.015 * c_bar_p * t
    rt = -np.sin(np.radians(2.0 * d_theta)) * rc

    return np.sqrt((d_lp / sl) ** 2 + (d_cp / sc) ** 2 + (d_hcap / sh) ** 2 + rt * (d_cp / sc) * (d_hcap / sh))


def _banding_metrics(lum: np.ndarray) -> dict[str, float]:
    if lum.size < 9:
        return {"banding_plateau": 0.0, "banding_max_step": 0.0}
    dx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    dy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    step = dx + dy
    lo = minimum_filter(lum, size=5, mode="nearest")
    hi = maximum_filter(lum, size=5, mode="nearest")
    active = (hi - lo) > 6.0
    plateau = float(np.mean((step < 1e-6) & active)) if bool(np.any(active)) else 0.0
    return {"banding_plateau": plateau, "banding_max_step": float(step.max())}


def banding_index(img: Image.Image) -> float:
    arr = _rgb_array(img)
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return _banding_metrics(lum)["banding_plateau"]


def _noise_sigma(lum: np.ndarray) -> float:
    if min(lum.shape) < 3:
        return 0.0
    smooth = uniform_filter(lum, size=3, mode="nearest")
    residual = lum - smooth
    mid = (lum > 20.0) & (lum < 235.0)
    if not bool(np.any(mid)):
        return 0.0
    return float(np.std(residual[mid]))


def _skin_box(size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    x0 = round(0.40 * w)
    x1 = max(x0 + 1, round(0.64 * w))
    y0 = round(0.30 * h)
    y1 = max(y0 + 1, round(0.60 * h))
    return x0, y0, x1, y1


def make_benchmark_scene(kind: str, size: tuple[int, int] = (96, 72)) -> Image.Image:
    w, h = size
    x = np.linspace(0.0, 1.0, w)
    y = np.linspace(0.0, 1.0, h)
    xx, yy = np.meshgrid(x, y)

    if kind == "portrait":
        bg = np.stack(
            [
                62.0 + 35.0 * yy,
                82.0 + 45.0 * xx,
                118.0 + 42.0 * (1.0 - yy),
            ],
            axis=-1,
        )
        face = ((xx - 0.52) / 0.18) ** 2 + ((yy - 0.45) / 0.27) ** 2 < 1.0
        bg[face] = np.array([205.0, 148.0, 112.0])
        hair = ((xx - 0.52) / 0.22) ** 2 + ((yy - 0.32) / 0.18) ** 2 < 1.0
        bg[hair & ~face] = np.array([55.0, 38.0, 31.0])
        shirt = yy > 0.72
        bg[shirt] = np.array([38.0, 88.0, 132.0])
        return Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))

    if kind == "landscape":
        sky = np.stack(
            [
                70.0 + 72.0 * (1.0 - yy),
                130.0 + 60.0 * (1.0 - yy),
                185.0 + 55.0 * (1.0 - yy),
            ],
            axis=-1,
        )
        ground = yy > 0.56
        sky[ground] = np.stack(
            [
                45.0 + 50.0 * xx[ground],
                98.0 + 72.0 * (1.0 - yy[ground]),
                54.0 + 28.0 * xx[ground],
            ],
            axis=-1,
        )
        sun = (xx - 0.78) ** 2 + (yy - 0.22) ** 2 < 0.035
        sky[sun] = np.array([250.0, 215.0, 115.0])
        return Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))

    if kind == "lowlight":
        base = np.stack(
            [
                18.0 + 34.0 * xx,
                22.0 + 26.0 * yy,
                42.0 + 45.0 * (1.0 - xx),
            ],
            axis=-1,
        )
        lamp = np.exp(-(((xx - 0.28) / 0.16) ** 2 + ((yy - 0.34) / 0.16) ** 2))
        base[..., 0] += lamp * 170.0
        base[..., 1] += lamp * 95.0
        base[..., 2] += lamp * 24.0
        return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))

    if kind == "gradient":
        ramp = 24.0 + 208.0 * xx
        smooth = np.stack([ramp, ramp * 0.92 + 6.0 * yy, ramp * 0.86 + 10.0 * (1.0 - yy)], axis=-1)
        return Image.fromarray(np.clip(smooth, 0, 255).astype(np.uint8))

    raise ValueError(f"Unknown benchmark scene: {kind}")


def image_metrics(img: Image.Image) -> dict[str, float]:
    arr = _rgb_array(img)
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    lab = _lab_array(img)
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    edge_y = np.abs(np.diff(lum, axis=0)).mean() if lum.shape[0] > 1 else 0.0
    edge_x = np.abs(np.diff(lum, axis=1)).mean() if lum.shape[1] > 1 else 0.0
    low = arr <= 1.0
    high = arr >= 254.0
    clipped = np.mean(np.any(low | high, axis=-1))
    hist, _ = np.histogram(lum, bins=32, range=(0, 255), density=False)
    probs = hist.astype(np.float64) / max(1, hist.sum())
    entropy = -np.sum(probs[probs > 0] * np.log2(probs[probs > 0]))
    return {
        "mean_luma": float(np.mean(lum)),
        "contrast": float(np.std(lum)),
        "mean_chroma": float(np.mean(chroma)),
        "edge_energy": float(edge_x + edge_y),
        "clipped_ratio": float(clipped),
        "clip_low_ratio": float(np.mean(np.any(low, axis=-1))),
        "clip_high_ratio": float(np.mean(np.any(high, axis=-1))),
        "luma_entropy": float(entropy),
        "grain_sigma": _noise_sigma(lum),
        **_banding_metrics(lum),
    }


def _lab_mean_std(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    lab = _lab_array(img).reshape(-1, 3)
    return lab.mean(axis=0), lab.std(axis=0)


def _lab_cov(img: Image.Image) -> np.ndarray:
    lab = _lab_array(img).reshape(-1, 3)
    if lab.shape[0] < 2:
        return np.zeros((3, 3), dtype=np.float64)
    return np.asarray(np.cov(lab, rowvar=False), dtype=np.float64)


def _filter_cases() -> list[tuple[str, Callable[[Image.Image], Image.Image], bool]]:
    return [
        ("White Balance", lambda img: adjust_white_balance(img, temp=25.0, tint=-12.0), False),
        ("Soft Clip", lambda img: soft_clip(img, knee=15.0), False),
        ("Teal & Orange", lambda img: apply_teal_orange(img, strength=0.65), False),
        ("Vintage Matte", lambda img: apply_vintage_matte(img, strength=0.65), False),
        ("Bleach Bypass", lambda img: apply_bleach_bypass(img, strength=0.65), False),
        ("Halation", lambda img: apply_halation(img, strength=0.65), False),
        ("Film Grain", lambda img: apply_film_grain(img, intensity=0.55), False),
        ("Filmic Haze", lambda img: apply_filmic_haze(img, strength=0.65), False),
        ("Cobalt Cream Print", lambda img: apply_cobalt_cream_print(img, strength=0.65), False),
        ("Noir Push", lambda img: apply_noir_push(img, strength=0.75), True),
        ("Bayer Dither", lambda img: apply_bayer_dither(img), True),
        ("Halftone", lambda img: apply_halftone(img, cell_size=0.6), True),
        ("Scanlines", lambda img: apply_scanlines(img, intensity=0.5), False),
        ("Pixel Sorting", lambda img: apply_pixel_sorting(img, strength=0.55), False),
        ("Threshold", lambda img: apply_threshold(img, threshold_val=0.5), True),
        ("Vignette", lambda img: apply_vignette(img, amount=-0.55), False),
        ("Sharpness", lambda img: adjust_sharpness(img, factor=1.8), False),
        ("Split Toning", lambda img: apply_split_toning(img, "Golden", "Teal", 0.65), False),
        ("HSL", lambda img: adjust_hsl(img, "Aqua/Blue", h_shift=-18.0, s_scale=0.28, l_scale=0.08), False),
        ("Denoise", lambda img: apply_denoise(img, strength=0.55), False),
        ("Dehaze", lambda img: apply_dehaze(img, strength=0.45), False),
        ("Levels", lambda img: adjust_levels(img, shadows=8.0, midtones=1.12, highlights=248.0), False),
        ("Exposure", lambda img: adjust_exposure(img, ev=0.75), False),
        ("Saturation", lambda img: adjust_saturation(img, factor=1.35), False),
        ("Contrast", lambda img: adjust_contrast(img, factor=1.28), False),
        ("Floyd-Steinberg", lambda img: apply_floyd_steinberg_dither(img), True),
        ("Risograph", lambda img: apply_risograph(img, shift_x=3, shift_y=2, grain_amount=0.55), False),
        ("Xerox", lambda img: apply_xerox(img, contrast=3.0, streak_amount=0.45, toner_noise=0.45), True),
        ("Deep Fried", lambda img: apply_deep_fried(img, saturation=1.6, sharpening=2.4, jpeg_quality=14), True),
        (
            "CRT",
            lambda img: apply_crt_shadow_mask(img, chromatic_aberration=0.35, bulge=0.12, mask_intensity=0.45),
            False,
        ),
        ("Glitch", lambda img: apply_glitch_art(img, strength=0.55, palette="RGB Split"), False),
        ("Acid Graphics", lambda img: apply_acid_graphics(img, strength=0.65, palette="Acid Pop"), False),
        ("Y2K", lambda img: apply_y2k_aesthetic(img, strength=0.6), False),
        ("Orton Effect", lambda img: apply_orton_effect(img, strength=0.55), False),
        ("Light Leaks", lambda img: apply_light_leaks(img, strength=0.5), False),
        ("Dust & Scratches", lambda img: apply_dust_scratches(img, strength=0.5), False),
        ("Date Stamp", lambda img: apply_date_stamp(img, amount=0.6), False),
        ("Newspaper Print", lambda img: apply_newspaper_print(img, strength=0.55), False),
        ("Red City NY", lambda img: apply_red_city_ny(img, strength=0.6), False),
        ("Red Neon Night", lambda img: apply_red_neon_night(img, strength=0.6), False),
        ("Blue Hour Towers", lambda img: apply_blue_hour_towers(img, strength=0.65), False),
        ("Fujifilm Sim", lambda img: apply_fujifilm_sim(img, strength=0.55), False),
        ("90s Analog Print", lambda img: apply_90s_analog_print(img, strength=0.55), False),
        ("Cobalt Nocturne", lambda img: apply_cobalt_nocturne(img, strength=0.65), False),
        ("Clarity", lambda img: apply_clarity(img, strength=0.55), False),
        ("Vibrance", lambda img: apply_vibrance(img, strength=0.55), False),
        ("Solarize", lambda img: apply_solarize(img, threshold=0.45, amount=0.7), False),
        ("Posterize", lambda img: apply_posterize(img, levels=5, amount=0.7), False),
        ("Duotone", lambda img: apply_duotone(img, balance=0.55, amount=0.7), False),
        ("Kodak Portra 400", lambda img: apply_kodak_portra_400(img, strength=0.65), False),
        ("Kodak Gold 200", lambda img: apply_kodak_gold_200(img, strength=0.65), False),
    ]


def _clip_budget(filter_name: str, high_clip_expected: bool) -> float | None:
    if high_clip_expected:
        return None
    strict_budgets = {
        "White Balance": 0.02,
        "Soft Clip": 0.02,
        "Teal & Orange": 0.02,
        "Halation": 0.02,
        "Sharpness": 0.03,
        "Split Toning": 0.02,
        "Denoise": 0.02,
        "Dehaze": 0.03,
        "Levels": 0.02,
        "Exposure": 0.02,
        "Saturation": 0.02,
        "Contrast": 0.02,
        "Filmic Haze": 0.10,
        "Cobalt Cream Print": 0.10,
        "Cobalt Nocturne": 0.10,
        "Fujifilm Sim": 0.10,
    }
    return strict_budgets.get(filter_name, 0.35)


def _resize_to_tile(img: Image.Image, tile_size: tuple[int, int]) -> Image.Image:
    tile_w, tile_h = tile_size
    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    thumb = img.convert("RGB").copy()
    thumb.thumbnail(tile_size, resample)
    tile = Image.new("RGB", tile_size, (18, 18, 18))
    x = (tile_w - thumb.width) // 2
    y = (tile_h - thumb.height) // 2
    tile.paste(thumb, (x, y))
    return tile


def _draw_label(
    draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont, width: int
) -> None:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= width - 8:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    for idx, line in enumerate(lines[:2]):
        draw.text((xy[0], xy[1] + idx * 11), line, fill=(222, 222, 222), font=font)


def _make_labeled_tile(
    img: Image.Image, label: str, tile_size: tuple[int, int], font: ImageFont.ImageFont
) -> Image.Image:
    tile_w, tile_h = tile_size
    label_h = 28
    out = Image.new("RGB", (tile_w, tile_h + label_h), (24, 24, 24))
    out.paste(_resize_to_tile(img, tile_size), (0, 0))
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, tile_h, tile_w - 1, tile_h + label_h - 1], fill=(14, 14, 14))
    _draw_label(draw, (4, tile_h + 4), label, font, tile_w)
    return out


def make_contact_sheet(output_path: str | Path, tile_size: tuple[int, int] = (128, 96)) -> Path:
    output_path = Path(output_path)
    scenes = {name: make_benchmark_scene(name) for name in ("portrait", "landscape", "lowlight")}
    filters = [("Original", lambda img: img)] + [(name, fn) for name, fn, _ in _filter_cases()]
    font = ImageFont.load_default()
    tile_w, tile_h = tile_size
    label_h = 28
    gap = 8
    left_w = 96
    header_h = 44
    section_gap = 34
    filter_cols = len(filters)
    sheet_w = left_w + filter_cols * (tile_w + gap) + gap
    scene_row_h = tile_h + label_h + gap
    transfer_row_h = tile_h + label_h + gap
    sheet_h = header_h + len(scenes) * scene_row_h + section_gap + transfer_row_h + gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (10, 10, 10))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), "Eikona Filter Quality Contact Sheet", fill=(245, 245, 245), font=font)

    y = header_h
    for scene_name, scene in scenes.items():
        draw.text((12, y + 34), scene_name.upper(), fill=(0, 180, 216), font=font)
        x = left_w
        for filter_name, filter_fn in filters:
            tile = _make_labeled_tile(filter_fn(scene), filter_name, tile_size, font)
            sheet.paste(tile, (x, y))
            x += tile_w + gap
        y += scene_row_h

    y += section_gap // 2
    draw.text((12, y + 34), "TRANSFER", fill=(0, 180, 216), font=font)
    source = make_benchmark_scene("landscape")
    target = make_benchmark_scene("lowlight")
    transfer_tiles = [
        ("Source", source),
        ("Target", target),
        ("Reinhard", color_transfer(source, target, strength=1.0)),
        ("Covariance", color_transfer_covariance(source, target, strength=1.0)),
        ("Histogram", color_transfer_histogram(source, target, strength=1.0)),
        ("KMeans", color_transfer_kmeans(source, target, K=4, strength=1.0)),
    ]
    x = left_w
    for label, img in transfer_tiles:
        tile = _make_labeled_tile(img, label, tile_size, font)
        sheet.paste(tile, (x, y))
        x += tile_w + gap

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def _benchmark_scenes(size: tuple[int, int] = (96, 72)) -> dict[str, Image.Image]:
    scenes = {name: make_benchmark_scene(name, size) for name in ("portrait", "landscape", "lowlight")}
    gradient_size = (max(192, size[0]), max(144, size[1]))
    scenes["gradient"] = make_benchmark_scene("gradient", gradient_size)
    return scenes


def run_benchmark(scene_size: tuple[int, int] = (96, 72)) -> dict[str, object]:
    logger.info("Running quality benchmark at %sx%s", scene_size[0], scene_size[1])
    scenes = _benchmark_scenes(scene_size)
    failures: list[str] = []
    warnings: list[str] = []
    filter_rows: list[dict[str, object]] = []

    for scene_name, scene in scenes.items():
        base_metrics = image_metrics(scene)
        scene_lab = _lab_array(scene)
        skin_box = _skin_box(scene.size) if scene_name == "portrait" else None
        for filter_name, filter_fn, high_clip_expected in _filter_cases():
            started = time.perf_counter()
            result = filter_fn(scene)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            arr = _rgb_array(result)
            metrics = image_metrics(result)
            size_ok = result.size == scene.size
            delta_e = None
            skin_delta_e = None
            if size_ok:
                result_lab = _lab_array(result)
                delta_e = delta_e00(scene_lab, result_lab)
                if skin_box is not None:
                    x0, y0, x1, y1 = skin_box
                    skin_delta_e = float(np.mean(delta_e00(scene_lab[y0:y1, x0:x1], result_lab[y0:y1, x0:x1])))
            row = {
                "scene": scene_name,
                "filter": filter_name,
                **metrics,
                "contrast_ratio": metrics["contrast"] / max(base_metrics["contrast"], 1e-6),
                "edge_ratio": metrics["edge_energy"] / max(base_metrics["edge_energy"], 1e-6),
                "delta_e00_mean": float(np.mean(delta_e)) if delta_e is not None else None,
                "delta_e00_p95": float(np.percentile(delta_e, 95)) if delta_e is not None else None,
                "skin_delta_e": skin_delta_e,
                "elapsed_ms": elapsed_ms,
            }
            filter_rows.append(row)

            if result.mode != "RGB" or not size_ok or not np.isfinite(arr).all():
                failures.append(f"{filter_name} failed output contract on {scene_name}")
            clip_budget = _clip_budget(filter_name, high_clip_expected)
            if clip_budget is not None and metrics["clipped_ratio"] > clip_budget:
                warnings.append(
                    f"{filter_name} clips {metrics['clipped_ratio']:.2%} on {scene_name} (budget {clip_budget:.2%})"
                )
            if not high_clip_expected and metrics["contrast"] < 0.5:
                warnings.append(f"{filter_name} collapses contrast on {scene_name}")

    source = make_benchmark_scene("landscape", scene_size)
    target = make_benchmark_scene("lowlight", scene_size)
    source_mean, source_std = _lab_mean_std(source)
    target_mean, target_std = _lab_mean_std(target)
    source_cov = _lab_cov(source)
    target_cov = _lab_cov(target)

    transfer_cases: list[tuple[str, Callable[[], Image.Image]]] = [
        ("Reinhard", lambda: color_transfer(source, target, strength=1.0)),
        ("Covariance", lambda: color_transfer_covariance(source, target, strength=1.0)),
        ("Histogram", lambda: color_transfer_histogram(source, target, strength=1.0)),
        ("KMeans", lambda: color_transfer_kmeans(source, target, K=4, strength=1.0)),
    ]
    target_mean_dist = float(np.linalg.norm(target_mean - source_mean))
    target_std_dist = float(np.linalg.norm(target_std - source_std))
    target_cov_dist = float(np.linalg.norm(target_cov - source_cov))
    transfer_rows: list[dict[str, object]] = []

    for name, make_transfer in transfer_cases:
        started = time.perf_counter()
        result = make_transfer()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        result_mean, result_std = _lab_mean_std(result)
        result_cov = _lab_cov(result)
        row = {
            "method": name,
            "mean_distance": float(np.linalg.norm(result_mean - source_mean)),
            "std_distance": float(np.linalg.norm(result_std - source_std)),
            "cov_distance": float(np.linalg.norm(result_cov - source_cov)),
            "target_mean_distance": target_mean_dist,
            "target_std_distance": target_std_dist,
            "target_cov_distance": target_cov_dist,
            "elapsed_ms": elapsed_ms,
        }
        transfer_rows.append(row)
        if row["mean_distance"] >= target_mean_dist:
            failures.append(f"{name} does not move LAB mean toward source")

    if failures:
        logger.error("Benchmark finished with %s failures", len(failures))
    elif warnings:
        logger.warning("Benchmark finished with %s warnings", len(warnings))
    else:
        logger.info("Benchmark finished without failures or warnings")

    return {
        "scene_size": list(scene_size),
        "filters": filter_rows,
        "color_transfers": transfer_rows,
        "warnings": warnings,
        "failures": failures,
    }


def print_report(report: dict[str, object]) -> None:
    print("Eikona Filter Quality Benchmark")
    print("=" * 33)
    print("\nColor transfer distances lower is better:")
    for row in report["color_transfers"]:
        print(
            f"- {row['method']}: mean={row['mean_distance']:.3f}, "
            f"std={row['std_distance']:.3f}, cov={row['cov_distance']:.3f}, "
            f"ms={row['elapsed_ms']:.1f}"
        )

    print("\nFilter metric ranges:")
    for row in report["filters"]:
        delta_e = row.get("delta_e00_mean")
        delta_txt = f"{delta_e:.1f}" if delta_e is not None else "n/a"
        skin = row.get("skin_delta_e")
        skin_txt = f", skin={skin:.1f}" if skin is not None else ""
        print(
            f"- {row['scene']} / {row['filter']}: "
            f"luma={row['mean_luma']:.1f}, contrast={row['contrast']:.1f}, "
            f"chroma={row['mean_chroma']:.1f}, clip={row['clipped_ratio']:.2%}, "
            f"dE00={delta_txt}{skin_txt}, band={row['banding_plateau']:.3f}, "
            f"ms={row['elapsed_ms']:.1f}"
        )

    if report["warnings"]:
        print("\nWarnings:")
        for warning in report["warnings"]:
            print(f"- {warning}")

    if report["failures"]:
        print("\nFailures:")
        for failure in report["failures"]:
            print(f"- {failure}")
    else:
        print("\nNo benchmark failures.")


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run the Eikona filter quality benchmark.")
    parser.add_argument("--json", action="store_true", help="Print raw JSON report.")
    parser.add_argument("--contact-sheet", metavar="PATH", help="Write a PNG contact sheet for visual review.")
    parser.add_argument("--baseline", metavar="PATH", help="Write the JSON report to PATH for regression baselines.")
    parser.add_argument("--size", metavar="WxH", help="Scene size for the matrix (default 96x72).")
    args = parser.parse_args()
    scene_size = (96, 72)
    if args.size:
        width, height = args.size.lower().split("x")
        scene_size = (int(width), int(height))
    report = run_benchmark(scene_size=scene_size)
    if args.baseline:
        baseline_path = Path(args.baseline)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Baseline written to %s", baseline_path)
        print(f"Baseline written to {baseline_path}")
    if args.contact_sheet:
        path = make_contact_sheet(args.contact_sheet)
        logger.info("Contact sheet written to %s", path)
        print(f"Contact sheet written to {path}")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
