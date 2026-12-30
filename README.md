<p align="center">
  <img src="src/eikona/assets/logo.png" width="160" alt="Eikona logo">
</p>

<h1 align="center">Eikona</h1>

<p align="center">
  <strong>Pinterest aesthetic, physics-based color science.</strong><br>
  Old-school film physics, modern color math, and those impossibly specific internet moods, all in one desktop editor.
</p>

<p align="center">
  <strong>EIKONA MEANS "IMAGE" IN GREEK.</strong><br>
  From <em>eikon</em> (εἰκών), the root of "icon".
</p>

<p align="center">
  <img alt="Python 3.14" src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white">
  <img alt="Tkinter" src="https://img.shields.io/badge/UI-Tkinter-2F855A">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-2.6-013243?logo=numpy&logoColor=white">
  <img alt="SciPy" src="https://img.shields.io/badge/SciPy-1.18-8CAAE6?logo=scipy&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white">
  <img alt="Pillow" src="https://img.shields.io/badge/Pillow-13-3776AB">
  <img alt="Platforms" src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-4B5563">
</p>

---

Eikona is a desktop photo editor for **color transfer, selective masking, film emulation and aesthetic filters**. Instead of stacking flat overlays, it works with optimal transport, Lab/OKLCH color math, linear-light film halation, guided-filter masks and physically motivated lens effects, all wrapped in a fast live-preview Tkinter workspace.

## Why Eikona?

- **Color transfer that actually transfers color:** match the mood of a reference palette with Reinhard statistics, 3D covariance / optimal transport, histogram matching or local K-Means clustering.
- **Physics, not just presets:** halation, diffusion, diffraction starbursts, lens dispersion, print density curves, film grain and linear-light bloom live alongside internet-native looks like Y2K, Acid Graphics and Deep Fried.
- **Pinterest-level variety with Lightroom-style control:** 40+ aesthetic filters, six-color HSL, split toning, 3D LUTs, hand-painted masks, sky detection and color-range masking.
- **Safe high-resolution workflow:** responsive 1600px previews for editing, atomic full-resolution export to JPEG, PNG, TIFF, WebP or BMP.

## Color Transfer & Cinema

| Area | What you get |
|------|--------------|
| Transfer methods | Global (Reinhard), 3D Covariance (Optimal Transport), Histogram Match, Local (K-Means ML) |
| Transfer controls | Strength, Cluster count (K), Neutral Protect, Live Preview |
| Cinema looks | Teal & Orange, Vintage Matte, Bleach Bypass |
| 3D LUTs | Warm Amber, Cool Teal, Contrast B&W built-ins + custom `.cube` loader with strength control |
| Film tools | Film Grain, Halation (linear-light spread) |

## Aesthetic Filters (42)

| Category | Filters |
|----------|---------|
| **Print & Dither** | Bayer Dithering, Floyd-Steinberg Dither, Halftone Dots, Risograph Baskı (Riso), Xerox Fotokopi, Newspaper Print (Gazette), Threshold |
| **Analog Film & Lenses** | Kodak Portra 400, Kodak Gold 200, Fujifilm Film Sim (Chrome), 90s Analog Print (Kodak), Cobalt Cream Print, Velvet Matte (Sensitometry), Filmic Haze (Golden Smog), Analog Light Leaks, Dust & Scratches, Retro Date Stamp, Black Pro-Mist (Moffat), FD Dispersion (Vintage), Petzval Swirl (1840), Fraunhofer Starburst, Shutter Drag, CCD Smear (Y2K) |
| **Digital, Lo-fi & Y2K** | Scanlines, Pixel Sorting, Deep Fried Meme, CRT Tüplü Ekran, Y2K Estetiği, Glitch Art (Data Bending), Acid Graphics (Neon Map), Orton Effect (Dreamy), Noir Push (Gritty B&W), Red Neon Night (Infrared), Blue Hour Towers (NYC), Red City NY (Selective Red) |
| **Color & Tone** | Clarity, Vibrance, Solarize, Posterize, Duotone, Highlight Roll-Off, Entropic OT Grade |

Entropic OT Grade, Acid Graphics, Glitch Art and Risograph share curated color palettes such as Old Money, Film Noir, Golden Hour, Acid Pop, Cyber Cyan/Magenta, Toxic Green and Riso palettes, with a live gradient swatch in the panel.

## Develop, Masks & Export

- **Basic adjustments:** Temperature, Tint, Exposure (EV), Contrast, Shadows, Midtones, Saturation
- **Selective color:** HSL Hue / Saturation / Luminance for Red, Orange, Yellow, Green, Aqua/Blue and Purple/Magenta
- **Split toning:** independent highlight and shadow tints with adjustable strength
- **Detail:** Sharpness, Denoise, Dehaze, Vignette
- **Masking:** brush painting, erase mode, feather radius, opacity, undo/redo, invert, clear
- **Smart selections:** automatic Select Sky and color-range picker with regenerated fuzziness
- **Mask modes:** Apply to Selected or Apply to Outside Selected
- **View modes:** Single view and Before / After split view, with zoom, pan and Reset Zoom

## Running

Development runs in WSL (`/mnt/d/Eikona`) with [uv](https://docs.astral.sh/uv/), Python 3.14 and WSLg. From the repo root:

```bash
uv sync
.venv/bin/python -m eikona
```

If the window does not appear (stale WSLg session), run `wsl --shutdown` on Windows and start again with `.venv/bin/python -m eikona`.

## Packages (GitHub Actions)

`.github/workflows/release.yml` runs when a `v*` version tag is pushed. It checks
that the tag matches the `version` in `pyproject.toml`, then builds:

- `Eikona-<version>-windows-x64.exe`: portable Windows executable with embedded logo icon
- `eikona_<version>_amd64.deb`: Ubuntu package with `/usr/bin/eikona`, desktop entry and logo icon

Both packages are attached to the GitHub Release for that tag.
Packaging lives in `packaging/eikona.spec` and `packaging/linux/build_deb.sh`.

## Quality, Logging & Layout

The filter math is covered by a self-contained quality benchmark:

```bash
.venv/bin/python -m eikona.quality_benchmark --contact-sheet benchmark_outputs/contact_sheet.png
.venv/bin/ruff check .
.venv/bin/ruff format .
```

- Application code owns no `print()` calls; logs go through stdlib `logging` (rotating `eikona.log` in source runs, platform user log directory when packaged).
- Source layout: `src/eikona/core/` (pure image math, no Tkinter), `src/eikona/ui/` (Tkinter app, panels, canvas, theme), `src/eikona/assets/` (branding), `tests/` (dormant domain tests).
- Entry point: `python -m eikona`.
