"""Configure stdlib logging once for CLI entrypoints."""

from __future__ import annotations

import logging
import os


def configure_logging() -> None:
    """Idempotent basicConfig from LOG_LEVEL (default INFO)."""
    level_name = (os.getenv("LOG_LEVEL") or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
    )
