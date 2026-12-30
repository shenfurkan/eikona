"""Typography tokens that choose an installed UI font at runtime."""

import ctypes
import logging
import sys
from pathlib import Path
from tkinter import font as tkfont

logger = logging.getLogger(__name__)

FONT_FAMILIES = (
    "Roboto",
    "Inter",
    "Segoe UI Variable",
    "Segoe UI",
    "Noto Sans",
    "Ubuntu",
    "DejaVu Sans",
)

_FONTS_REGISTERED = False


def _register_bundled_fonts() -> None:
    """Register bundled font files (.ttf) privately into the running process."""
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return
    _FONTS_REGISTERED = True

    fonts_dir = Path(__file__).resolve().parent / "fonts"
    if not fonts_dir.is_dir():
        return

    ttf_files = list(fonts_dir.glob("*.ttf"))
    if not ttf_files:
        return

    if sys.platform == "win32":
        # FR_PRIVATE (0x10): Font is accessible only to this process and unloaded on exit.
        fr_private = 0x10
        for ttf in ttf_files:
            try:
                ctypes.windll.gdi32.AddFontResourceExW(str(ttf), fr_private, 0)
            except Exception:
                logger.debug("Could not register bundled font %s", ttf, exc_info=True)
    elif sys.platform.startswith("linux"):
        try:
            fontconfig = ctypes.cdll.LoadLibrary("libfontconfig.so.1")
            fontconfig.FcConfigAppFontAddFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            fontconfig.FcConfigAppFontAddFile.restype = ctypes.c_bool
            for ttf in ttf_files:
                fontconfig.FcConfigAppFontAddFile(None, str(ttf).encode("utf-8"))
            if hasattr(fontconfig, "FcConfigBuildFonts"):
                fontconfig.FcConfigBuildFonts(None)
        except Exception:
            logger.debug("fontconfig unavailable; using system fonts", exc_info=True)


def font_tokens(root=None):
    """Return polished UI fonts without asking Tk to substitute an unknown family."""
    _register_bundled_fonts()
    available = {family.casefold(): family for family in tkfont.families(root)}
    family = next(
        (available[name.casefold()] for name in FONT_FAMILIES if name.casefold() in available),
        tkfont.nametofont("TkDefaultFont", root).actual("family"),
    )
    return {
        "headline": (family, 22, "bold"),
        "brand": (family, 15, "bold"),
        "title": (family, 13, "bold"),
        "card_title": (family, 12, "bold"),
        "body": (family, 11),
        "label": (family, 10),
        "small": (family, 9),
        "badge": (family, 9, "bold"),
    }
