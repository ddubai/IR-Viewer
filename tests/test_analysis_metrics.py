"""Phase 5 acceptance checks: PSNR/SSIM must agree with scikit-image reference
implementations within ±0.01 (see PLAN.md 평가 기준)."""

from pathlib import Path

import numpy as np
import tifffile
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.analysis.metrics import compute_dists, compute_lpips, compute_psnr, compute_snr, compute_ssim

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_psnr_matches_skimage_reference_within_tolerance():
    hq = tifffile.imread(SAMPLES / "HQ" / "sem_0001.tif")
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    ours = compute_psnr(hq, lq)
    reference = peak_signal_noise_ratio(hq, lq, data_range=65535)
    assert abs(ours - reference) < 0.01


def test_ssim_matches_skimage_reference_within_tolerance():
    hq = tifffile.imread(SAMPLES / "HQ" / "sem_0001.tif")
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    ours = compute_ssim(hq, lq)
    reference = structural_similarity(hq, lq, data_range=65535, win_size=7)
    assert abs(ours - reference) < 0.01


def test_psnr_ssim_identical_images_are_perfect():
    hq = tifffile.imread(SAMPLES / "HQ" / "sem_0001.tif")
    assert compute_psnr(hq, hq) == float("inf")
    assert compute_ssim(hq, hq) > 0.999


def test_ssim_handles_small_roi_without_crashing():
    small = np.random.default_rng(0).integers(0, 65535, size=(4, 4), dtype=np.uint16)
    other = small.astype(np.int64) + 100
    other = np.clip(other, 0, 65535).astype(np.uint16)
    value = compute_ssim(small, other)
    assert -1.0 <= value <= 1.0


def test_snr_is_infinite_for_identical_images_and_finite_otherwise():
    hq = tifffile.imread(SAMPLES / "HQ" / "sem_0001.tif")
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    assert compute_snr(hq, hq) == float("inf")
    snr = compute_snr(hq, lq)
    assert np.isfinite(snr)


def test_lpips_returns_float_or_none_without_raising():
    hq = tifffile.imread(SAMPLES / "HQ" / "sem_0001.tif")
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    # LPIPS needs pretrained weights fetched on first use; in an offline test
    # environment this legitimately may be unavailable. Either a real float score or
    # a graceful None is acceptable — a raised exception is not.
    result = compute_lpips(hq, lq)
    assert result is None or isinstance(result, float)


def test_dists_returns_float_or_none_without_raising():
    hq = tifffile.imread(SAMPLES / "HQ" / "sem_0001.tif")
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    # DISTS needs pretrained VGG16 weights fetched on first use; same offline-tolerant
    # contract as compute_lpips above.
    result = compute_dists(hq, lq)
    assert result is None or isinstance(result, float)
