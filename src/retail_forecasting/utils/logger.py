import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..constants import PROJECT_ROOT


def get_logger(module: str) -> logging.Logger:
    """Use the CLI's shared handlers while keeping the calling module in each record."""
    return logging.getLogger(module)


def configure_logging(directory: Path = PROJECT_ROOT / "logs") -> Path:
    """Configure the application logger only when the CLI starts."""
    logger = logging.getLogger(__package__.rsplit(".", 1)[0])
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            return Path(handler.baseFilename)

    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"pipeline-{stamp}-{uuid4().hex}.log"
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return path
