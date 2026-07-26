"""Phase 4 acceptance checks: registration offset accuracy (see PLAN.md 평가 기준:
'검출된 offset이 실제 shift 값과 오차 1px 이내로 일치한다')."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from src.matching.algorithms import (
    ALGORITHMS,
    MatchAnythingStub,
    RomaStub,
    TemplateMatching,
    apply_shift,
    template_match_offset,
)

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.mark.parametrize("dx,dy", [(5.0, -3.0), (-8.0, 12.0), (5.3, -2.7), (0.0, 0.0), (14.6, 7.2)])
def test_template_match_offset_within_one_pixel_of_known_shift(dx, dy):
    hq = tifffile.imread(SAMPLES / "HQ" / "sem_0001.tif")
    shifted = apply_shift(hq, dx, dy)

    found_dx, found_dy = template_match_offset(hq, shifted)

    assert abs(found_dx - dx) < 1.0, f"dx off by {abs(found_dx - dx):.3f}px"
    assert abs(found_dy - dy) < 1.0, f"dy off by {abs(found_dy - dy):.3f}px"


def test_apply_shift_then_unshift_recovers_original_interior():
    hq = tifffile.imread(SAMPLES / "HQ" / "sem_0001.tif")
    shifted = apply_shift(hq, 6.0, -4.0)
    recovered = apply_shift(shifted, -6.0, 4.0)
    # interior (away from border-replicated edges) should match closely
    interior = np.s_[50:-50, 50:-50]
    diff = np.abs(recovered[interior].astype(np.float64) - hq[interior].astype(np.float64))
    assert diff.mean() < 50  # near-lossless for integer-pixel round trip on 16-bit data


def test_registration_matches_known_offset_between_real_hq_lq_pair():
    """LQ is a blurred/noisy version of HQ at the same (unshifted) position by
    construction (tests/generate_dummy.py) — matching HQ against itself-as-template
    inside LQ should report ~0 offset, exercising the algorithm against real sample
    degradation (blur+noise) rather than a synthetic clean shift."""
    hq = tifffile.imread(SAMPLES / "HQ" / "sem_0001.tif")
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    dx, dy = template_match_offset(hq, lq)
    assert abs(dx) < 1.0
    assert abs(dy) < 1.0


def test_stub_algorithms_are_registered_and_return_zero_offset():
    hq = tifffile.imread(SAMPLES / "HQ" / "sem_0001.tif")
    assert ALGORITHMS[RomaStub.name].match(hq, hq) == (0.0, 0.0)
    assert ALGORITHMS[MatchAnythingStub.name].match(hq, hq) == (0.0, 0.0)
    assert ALGORITHMS[TemplateMatching.name] is not None
