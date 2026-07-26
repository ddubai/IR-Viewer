import numpy as np

from src.analysis.line_profile import find_edge_crossings, line_edge_roughness, sample_line


def test_sample_line_matches_known_gradient_horizontal():
    arr = np.tile(np.arange(100, dtype=np.float64), (100, 1))  # value == x-coordinate
    profile = sample_line(arr, x0=10, y0=50, x1=90, y1=50, n_samples=9)
    expected = np.linspace(10, 90, 9)
    np.testing.assert_allclose(profile, expected, atol=1e-6)


def test_sample_line_bilinear_interpolates_between_pixels():
    arr = np.array([[0.0, 100.0], [0.0, 100.0]])
    # sampling the midpoint between column 0 and column 1 should average to 50
    profile = sample_line(arr, x0=0, y0=0, x1=1, y1=0, n_samples=3)
    assert profile[0] == 0.0
    assert profile[-1] == 100.0
    assert abs(profile[1] - 50.0) < 1e-6


def test_find_edge_crossings_locates_subpixel_step():
    profile = np.array([0, 0, 0, 100, 100, 100], dtype=np.float64)
    crossings = find_edge_crossings(profile, threshold_frac=0.5)
    assert len(crossings) == 1
    assert abs(crossings[0] - 2.5) < 1e-6  # step is exactly between index 2 (0) and 3 (100)


def test_find_edge_crossings_empty_for_flat_profile():
    assert find_edge_crossings(np.full(10, 5.0)) == []


def test_line_edge_roughness_zero_for_perfectly_aligned_edges():
    profiles = [np.array([0, 0, 100, 100], dtype=np.float64) for _ in range(5)]
    result = line_edge_roughness(profiles)
    assert result["std"] == 0.0
    assert result["ler_3sigma"] == 0.0
    assert abs(result["mean"] - 1.5) < 1e-6


def test_line_edge_roughness_nonzero_when_edge_position_varies():
    rng = np.random.default_rng(0)
    profiles = []
    for _ in range(50):
        jitter = rng.integers(0, 3)
        profile = np.array([0, 0, 0, 0] , dtype=np.float64)
        profile = np.concatenate([np.zeros(2 + jitter), np.full(6 - jitter, 100.0)])
        profiles.append(profile)
    result = line_edge_roughness(profiles)
    assert result["std"] > 0.0
    assert result["ler_3sigma"] == result["std"] * 3
