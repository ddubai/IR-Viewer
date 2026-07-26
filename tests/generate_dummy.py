"""Generate synthetic SEM-like HQ/LQ TIF pairs for local development and tests.

Usage:
    uv run python tests/generate_dummy.py [--n-pairs 30] [--size 3000] [--out samples]
    uv run python tests/generate_dummy.py --variant shift_large --out samples_variants/shift_large
    uv run python tests/generate_dummy.py --all-variants   # every named variant below, 10 pairs each

Each variant simulates a different matching challenge (translation offset, heavy
noise, or a genuinely lower-resolution LQ requiring upscale-on-load) so matching
algorithms can be compared against each other and against the known ground truth
written to `ground_truth_shifts.csv` in each output folder.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
from loguru import logger

# Standalone-script bootstrap: when run directly (not via pytest, which already sets
# pythonpath=["."]  in pyproject.toml), sys.path[0] is this file's own directory
# (tests/), not the repo root, so `src` wouldn't otherwise be importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.matching.algorithms import apply_shift  # noqa: E402

SIZE_DEFAULT = 3000
N_PAIRS_DEFAULT = 30
N_VARIANT_PAIRS_DEFAULT = 10
N_LINES = 6
BG_LEVEL = 14000.0
LINE_LEVEL = 48000.0
HQ_GRAIN_STD = 900.0

# Each variant tweaks: how far LQ is shifted from HQ (registration challenge), how
# heavily it's degraded (blur/noise), and whether it's saved at a smaller native
# resolution (exercises the app's upscale-on-load path instead of same-size compare).
VARIANTS: dict[str, dict] = {
    "baseline": dict(
        shift_range=0.0, blur_sigma=2.2, noise_std=2200.0, lowres_ratio=None,
        description="정렬됨, 중간 노이즈/블러 — 기본 세트 (samples/)",
    ),
    "shift_small": dict(
        shift_range=5.0, blur_sigma=2.2, noise_std=2200.0, lowres_ratio=None,
        description="±5px sub-pixel 오정렬 — 정합 정확도 비교용",
    ),
    "shift_large": dict(
        shift_range=40.0, blur_sigma=2.2, noise_std=2200.0, lowres_ratio=None,
        description="±40px 대형 오정렬 — 알고리즘의 탐색 범위 한계 비교용",
    ),
    "heavy_noise": dict(
        shift_range=3.0, blur_sigma=4.0, noise_std=5500.0, lowres_ratio=None,
        description="저SNR/강한 블러 — 노이즈에 대한 강인성 비교용",
    ),
    "lowres": dict(
        shift_range=5.0, blur_sigma=1.0, noise_std=1200.0, lowres_ratio=0.25,
        description="LQ가 1/4 해상도로 저장 — 로드시 실시간 업스케일 경로 검증용",
    ),
}


def generate_hq(size: int, seed: int) -> np.ndarray:
    """Synthesize a 16-bit line/trench pattern with edge roughness (LER), like a CD-SEM crop."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), BG_LEVEL, dtype=np.float32)

    y = np.arange(size)
    x = np.arange(size)
    spacing = size / N_LINES
    line_width = spacing * 0.46

    for i in range(N_LINES):
        cx = spacing * (i + 0.5)
        phase = rng.uniform(0, 2 * np.pi)
        roughness = size * 0.001
        jitter_l = np.sin(y * 0.01 + phase) * roughness + rng.normal(0, roughness * 0.4, size)
        jitter_r = np.sin(y * 0.0095 + phase + 1.7) * roughness + rng.normal(0, roughness * 0.4, size)
        x_left = cx - line_width / 2 + jitter_l
        x_right = cx + line_width / 2 + jitter_r
        mask = (x[None, :] >= x_left[:, None]) & (x[None, :] <= x_right[:, None])
        img[mask] = LINE_LEVEL

    grain = rng.normal(0, HQ_GRAIN_STD, (size, size)).astype(np.float32)
    img = np.clip(img + grain, 0, 65535).astype(np.uint16)
    return img


def degrade(arr: np.ndarray, seed: int, blur_sigma: float, noise_std: float) -> np.ndarray:
    """Blur + add sensor-like noise to simulate a low-quality acquisition."""
    rng = np.random.default_rng(seed)
    blurred = cv2.GaussianBlur(arr.astype(np.float32), ksize=(0, 0), sigmaX=blur_sigma)
    noise = rng.normal(0, noise_std, arr.shape).astype(np.float32)
    return np.clip(blurred + noise, 0, 65535).astype(np.uint16)


def generate_pair(size: int, seed: int, variant: dict) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Returns (hq, lq, applied_dx, applied_dy) for one pair under the given variant params."""
    hq = generate_hq(size, seed)

    shift_range = variant["shift_range"]
    rng = np.random.default_rng(seed + 50_000)
    dx = float(rng.uniform(-shift_range, shift_range)) if shift_range else 0.0
    dy = float(rng.uniform(-shift_range, shift_range)) if shift_range else 0.0
    shifted = apply_shift(hq, dx, dy) if shift_range else hq

    lq = degrade(shifted, seed + 100_000, variant["blur_sigma"], variant["noise_std"])

    lowres_ratio = variant["lowres_ratio"]
    if lowres_ratio:
        native = max(64, int(size * lowres_ratio))
        lq = cv2.resize(lq, (native, native), interpolation=cv2.INTER_AREA)

    return hq, lq, dx, dy


def generate_set(variant_name: str, out_dir: Path, n_pairs: int, size: int, seed: int) -> None:
    variant = VARIANTS[variant_name]
    hq_dir, lq_dir = out_dir / "HQ", out_dir / "LQ"
    hq_dir.mkdir(parents=True, exist_ok=True)
    lq_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Generating variant '{}' ({}): {} pairs at {}x{} into {}",
        variant_name, variant["description"], n_pairs, size, size, out_dir,
    )
    t0 = time.perf_counter()
    manifest_rows = []
    for i in range(1, n_pairs + 1):
        name = f"sem_{i:04d}.tif"
        seed_i = seed + i
        hq, lq, dx, dy = generate_pair(size, seed_i, variant)

        tifffile.imwrite(hq_dir / name, hq, photometric="minisblack")
        tifffile.imwrite(lq_dir / name, lq, photometric="minisblack")
        manifest_rows.append((name, dx, dy, lq.shape[1], lq.shape[0]))
        logger.info("[{}/{}] wrote {} (dx={:.2f}, dy={:.2f})", i, n_pairs, name, dx, dy)

    manifest_path = out_dir / "ground_truth_shifts.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "applied_dx", "applied_dy", "lq_width", "lq_height"])
        writer.writerows(manifest_rows)

    elapsed = time.perf_counter() - t0
    logger.info("Done: variant '{}', {} pairs in {:.1f}s -> {}", variant_name, n_pairs, elapsed, manifest_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=list(VARIANTS), default="baseline")
    parser.add_argument("--all-variants", action="store_true", help="generate every non-baseline variant")
    parser.add_argument("--variants-root", type=Path, default=Path("samples_variants"))
    parser.add_argument("--n-pairs", type=int, default=None, help=f"default {N_PAIRS_DEFAULT} for baseline, {N_VARIANT_PAIRS_DEFAULT} otherwise")
    parser.add_argument("--size", type=int, default=SIZE_DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("samples"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.all_variants:
        for name in VARIANTS:
            if name == "baseline":
                continue  # samples/ (baseline) is generated separately; see module docstring
            n_pairs = args.n_pairs or N_VARIANT_PAIRS_DEFAULT
            generate_set(name, args.variants_root / name, n_pairs, args.size, args.seed)
        return

    n_pairs = args.n_pairs or (N_PAIRS_DEFAULT if args.variant == "baseline" else N_VARIANT_PAIRS_DEFAULT)
    generate_set(args.variant, args.out, n_pairs, args.size, args.seed)


if __name__ == "__main__":
    main()
