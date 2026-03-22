from __future__ import annotations

import logging
import warnings


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    _reduce_third_party_log_noise()
    _suppress_known_runtime_warnings()


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def _reduce_third_party_log_noise() -> None:
    noisy_loggers = (
        "httpx",
        "httpcore",
        "openai",
        "urllib3",
        "pinecone_plugin_interface.logging",
        "pinecone_plugins",
        "pikepdf",
        "unstructured_inference",
    )
    for logger_name in noisy_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def _suppress_known_runtime_warnings() -> None:
    try:
        from requests.exceptions import RequestsDependencyWarning
    except Exception:  # pragma: no cover - optional import path
        return
    warnings.filterwarnings("ignore", category=RequestsDependencyWarning)
