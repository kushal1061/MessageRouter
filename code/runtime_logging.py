import logging
from pathlib import Path

import config

_RUN_LOG_PATH = config.LOGS_DIR / "router_run_latest.log"
_IS_CONFIGURED = False


def setup_logging() -> Path:
    global _IS_CONFIGURED
    if _IS_CONFIGURED:
        return _RUN_LOG_PATH

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    file_handler = logging.FileHandler(_RUN_LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    _IS_CONFIGURED = True
    return _RUN_LOG_PATH


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
