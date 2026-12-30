"""Launch Eikona with ``python -m eikona``."""

import logging

from eikona.log_setup import setup_logging
from eikona.ui.app import ColorTransferApp

logger = logging.getLogger(__name__)


def main():
    """Launch the desktop application."""
    setup_logging()
    logger.info("Launching Eikona")
    ColorTransferApp().mainloop()


if __name__ == "__main__":
    main()
