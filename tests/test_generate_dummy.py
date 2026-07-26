"""Phase 1 acceptance checks (see PLAN.md '프로젝트 초기화' 평가 기준)."""

from pathlib import Path

import numpy as np
import tifffile
from skimage.metrics import peak_signal_noise_ratio as psnr

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
N_PAIRS = 30
SIZE = 3000


def test_dependencies_import() -> None:
    import cv2  # noqa: F401
    import loguru  # noqa: F401
    import torch  # noqa: F401
    from PyQt6.QtWidgets import QApplication  # noqa: F401


def test_sample_pair_counts() -> None:
    hq_files = sorted((SAMPLES / "HQ").glob("*.tif"))
    lq_files = sorted((SAMPLES / "LQ").glob("*.tif"))
    assert len(hq_files) == N_PAIRS
    assert len(lq_files) == N_PAIRS
    assert [p.name for p in hq_files] == [p.name for p in lq_files]


def test_tif_spec_matches_hq_hardware() -> None:
    for path in sorted((SAMPLES / "HQ").glob("*.tif")):
        arr = tifffile.imread(path)
        assert arr.shape == (SIZE, SIZE), path
        assert arr.dtype == np.uint16, path


def test_tif_spec_matches_lq() -> None:
    for path in sorted((SAMPLES / "LQ").glob("*.tif")):
        arr = tifffile.imread(path)
        assert arr.shape == (SIZE, SIZE), path
        assert arr.dtype == np.uint16, path


def test_lq_is_visibly_degraded_vs_hq() -> None:
    """LQ must be a genuinely lower-quality version of the same frame, not a copy."""
    for name in ["sem_0001.tif", "sem_0015.tif", "sem_0030.tif"]:
        hq = tifffile.imread(SAMPLES / "HQ" / name).astype(np.float64)
        lq = tifffile.imread(SAMPLES / "LQ" / name).astype(np.float64)

        assert not np.array_equal(hq, lq), name

        pair_psnr = psnr(hq, lq, data_range=65535)
        assert pair_psnr < 40, f"{name}: LQ too close to HQ (PSNR={pair_psnr:.1f}dB)"

        # blur should reduce local (high-frequency) variance relative to HQ
        hq_grad = np.abs(np.diff(hq, axis=1)).std()
        lq_grad = np.abs(np.diff(lq, axis=1)).std()
        assert lq_grad < hq_grad, f"{name}: LQ high-frequency content not reduced vs HQ"
