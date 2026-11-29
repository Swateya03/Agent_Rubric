"""
logger.py — Centralised logging configuration for AgentRubric.

Every module that needs logging imports get_logger() from here.
Log level is controlled once at the application entry point (run_pipeline.py).

Usage in any module:
    from agentrubric.logger import get_logger
    logger = get_logger(__name__)
    logger.info("rubric_designer: retrieved %s", doc.name)
    logger.debug("Full state: %s", state)
    logger.warning("Hack detected: divergence=%.4f", divergence)
    logger.error("LLM call failed: %s", e)

Log levels:
    DEBUG   → verbose output, full state dumps, every node entry/exit
    INFO    → normal run output, one line per node completion
    WARNING → hack detections, quality flags, parse errors
    ERROR   → LLM failures, file not found, unrecoverable errors
"""

import logging
import sys
from pathlib import Path

# File handlers added via add_file_handler(); attached to every logger made by
# get_logger() (loggers here do not propagate, so each needs its own handler).
_file_handlers: list[logging.Handler] = []
_FORMAT = "%(levelname)-8s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Get a named logger for a module.

    Uses the module __name__ as the logger name so log output shows
    which module produced each message.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        Configured Logger instance. Adds a stdout StreamHandler if none exists.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(fmt=_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False
        for fh in _file_handlers:
            logger.addHandler(fh)

    return logger


def configure_log_level(verbose: bool = False, quiet: bool = False) -> None:
    """Set the root log level for the entire application.

    Called once in run_pipeline.py main() based on CLI flags.

    Args:
        verbose: If True, set DEBUG level (all output including state dumps).
        quiet: If True, set WARNING level (only warnings and errors).
               If both are False, set INFO level (normal run output).
    """
    if verbose:
        level = logging.DEBUG
    elif quiet:
        level = logging.WARNING
    else:
        level = logging.INFO

    # Set level on the root agentrubric logger so all child loggers inherit it
    logging.getLogger("agentrubric").setLevel(level)

    # Also set on root for any loggers not under the agentrubric namespace
    logging.getLogger().setLevel(level)


def add_file_handler(path: str | Path) -> logging.Handler:
    """Also write all AgentRubric log output to ``path`` as UTF-8.

    (The legacy logs were captured with PowerShell redirection, which produced
    UTF-16 files; writing through Python with an explicit encoding avoids that.)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(path, mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter(fmt="%(asctime)s " + _FORMAT))
    _file_handlers.append(fh)
    for name, obj in logging.Logger.manager.loggerDict.items():
        if isinstance(obj, logging.Logger) and (name == "__main__" or name.startswith("agentrubric")):
            if obj.handlers and fh not in obj.handlers:
                obj.addHandler(fh)
    return fh
