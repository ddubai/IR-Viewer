"""loguru configuration: dated log files under logs/, capturing matching timings,
errors, and metric-calculation results logged via `from loguru import logger`
throughout the app (main_window.py, matching/worker.py, etc.)."""

from __future__ import annotations

from pathlib import Path

from loguru import logger

_configured = False


def init_logging(log_dir: Path = Path("logs"), level: str = "INFO") -> None:
    """Idempotent: safe to call once at startup; repeated calls are no-ops."""
    global _configured
    if _configured:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        log_dir / "{time:YYYY-MM-DD}.log",
        rotation="00:00",  # start a new dated file at midnight
        retention="30 days",
        level=level,
        encoding="utf-8",
        enqueue=True,
        backtrace=False,
        diagnose=False,
    )
    _configured = True
