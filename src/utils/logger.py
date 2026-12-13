"""Logging terpusat — dipakai semua modul di `src/`."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-30s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, log_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Logger ke stdout (dan file bila log_dir diberikan); aman dipanggil berulang."""
    # Ambil logger bernama sama bila sudah ada; jangan teruskan ke logger induk.
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    # Pasang keluaran ke terminal, hanya sekali.
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
        logger.addHandler(stream)

    # Bila log_dir diberikan, tulis juga ke file pipeline.log.
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        target = (log_dir / "pipeline.log").resolve()
        # Cek dulu supaya file yang sama tidak dipasang dua kali.
        already = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == target
            for h in logger.handlers
        )
        if not already:
            handler = logging.FileHandler(target, encoding="utf-8")
            handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
            logger.addHandler(handler)

    return logger
