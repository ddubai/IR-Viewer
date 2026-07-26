"""Phase 5 acceptance checks: dated log files under logs/ capturing matching timing,
errors, and metric-calculation results (see PLAN.md 평가 기준)."""

import re
from datetime import datetime
from pathlib import Path

from loguru import logger

from src.core.logging_setup import init_logging
from src.matching.algorithms import TemplateMatching
from src.matching.worker import MatchingWorker

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
DATE_LOG_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\.log$")


def _fresh_logging(tmp_path, monkeypatch):
    # init_logging() is process-global and idempotent; force a fresh sink pointed at
    # this test's tmp_path so tests don't depend on call order / share state.
    monkeypatch.setattr("src.core.logging_setup._configured", False)
    log_dir = tmp_path / "logs"
    init_logging(log_dir)
    return log_dir


def _read_today_log(log_dir: Path) -> str:
    logger.complete()  # flush the enqueue=True async sink before reading
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = log_dir / f"{today}.log"
    assert log_file.exists(), f"expected {log_file} to exist; found {list(log_dir.glob('*'))}"
    return log_file.read_text(encoding="utf-8")


def test_init_logging_creates_dated_log_file(tmp_path, monkeypatch):
    log_dir = _fresh_logging(tmp_path, monkeypatch)
    logger.info("hello from test")
    content = _read_today_log(log_dir)
    assert "hello from test" in content

    dated_files = [p.name for p in log_dir.glob("*.log")]
    assert len(dated_files) == 1
    assert DATE_LOG_RE.match(dated_files[0])


def test_init_logging_is_idempotent(tmp_path, monkeypatch):
    log_dir = _fresh_logging(tmp_path, monkeypatch)
    init_logging(log_dir)  # second call, _configured already True -> no-op, no crash
    init_logging(tmp_path / "other_logs")  # even with a different dir, still a no-op
    logger.info("only one sink should be active")
    content = _read_today_log(log_dir)
    assert content.count("only one sink should be active") == 1
    assert not (tmp_path / "other_logs").exists()


def test_matching_run_logs_timing_and_offsets(tmp_path, monkeypatch):
    log_dir = _fresh_logging(tmp_path, monkeypatch)
    worker = MatchingWorker(SAMPLES / "HQ", SAMPLES / "LQ", TemplateMatching.name)
    worker.run()

    content = _read_today_log(log_dir)
    assert "Matching run complete" in content
    assert "elapsed=" in content
    assert "pairs=30" in content


def test_matching_errors_are_logged(tmp_path, monkeypatch):
    log_dir = _fresh_logging(tmp_path, monkeypatch)
    # point at a directory with no matching LQ files so the pair loop still runs
    # but a forced failure path is exercised via a bogus algorithm-free HQ file
    bogus_hq = tmp_path / "HQ_bad"
    bogus_lq = tmp_path / "LQ_bad"
    bogus_hq.mkdir()
    bogus_lq.mkdir()
    (bogus_hq / "broken.tif").write_bytes(b"not a real tiff")
    (bogus_lq / "broken.tif").write_bytes(b"not a real tiff")

    worker = MatchingWorker(bogus_hq, bogus_lq, TemplateMatching.name)
    worker.run()

    content = _read_today_log(log_dir)
    assert "Matching failed for broken.tif" in content
