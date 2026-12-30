"""Central logging configuration for Eikona."""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


def _default_log_path() -> Path:
    if not getattr(sys, "frozen", False):
        # Source layout is <repo>/src/eikona/log_setup.py; keep the log beside the README.
        return Path(__file__).resolve().parents[2] / "eikona.log"
    # Installed packages live in read-only locations; write logs to the user's state directory.
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "Eikona" / "logs" / "eikona.log"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / "Eikona" / "eikona.log"
    state = os.environ.get("XDG_STATE_HOME")
    base = Path(state) if state else Path.home() / ".local" / "state"
    return base / "eikona" / "eikona.log"


LOG_FILE = _default_log_path()
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

_configured = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the root logger once with console and rotating-file handlers."""
    global _configured
    root = logging.getLogger()
    if _configured:
        return root
    _configured = True
    root.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    # PyInstaller windowed apps on Windows have no stderr stream.
    if sys.stderr is not None:
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        root.addHandler(console)
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    except OSError:
        root.warning("Cannot open log file %s; continuing with console logging", LOG_FILE)
    else:
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    return root
