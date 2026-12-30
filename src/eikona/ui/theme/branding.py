"""Paths to bundled Eikona brand assets."""

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
LOGO_PNG = ASSETS_DIR / "logo.png"
LOGO_ICO = ASSETS_DIR / "logo.ico"
LOGO_WEBP = ASSETS_DIR / "logo.webp"
