"""Worker-safe pipeline operations with no Tkinter dependency."""

import logging
import os
import tempfile
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)


def save_rendered_image(result_image: Image.Image, export_path: str) -> str:
    """Save a completed render atomically without changing the active preview image."""
    if not export_path:
        logger.warning("Export requested without a destination path")
        raise ValueError("Export path is missing.")
    if not os.path.splitext(export_path)[1]:
        export_path += ".jpg"
    destination = Path(export_path)
    img_to_save = result_image
    if destination.suffix.lower() in (".jpg", ".jpeg") and img_to_save.mode != "RGB":
        img_to_save = img_to_save.convert("RGB")

    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.stem}.", suffix=destination.suffix, dir=destination.parent)
    os.close(fd)
    try:
        img_to_save.save(temp_name, quality=95)
        os.replace(temp_name, destination)
    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise
    logger.info("Image saved: %s (%s)", export_path, img_to_save.mode)
    return export_path
