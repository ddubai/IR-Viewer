"""Pure (UI-independent) image-quality metrics: PSNR, SSIM, SNR, LPIPS, DISTS.

No PyQt imports here by design (see CLAUDE.md "Architecture direction").
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

DATA_RANGE = 65535  # 16-bit grayscale


def compute_psnr(reference: np.ndarray, other: np.ndarray, data_range: int = DATA_RANGE) -> float:
    return float(peak_signal_noise_ratio(reference, other, data_range=data_range))


def compute_ssim(reference: np.ndarray, other: np.ndarray, data_range: int = DATA_RANGE) -> float:
    win_size = min(7, reference.shape[0], reference.shape[1])
    if win_size % 2 == 0:
        win_size -= 1
    return float(structural_similarity(reference, other, data_range=data_range, win_size=max(win_size, 3)))


def compute_snr(reference: np.ndarray, other: np.ndarray) -> float:
    """10*log10(signal power / noise power), treating `reference` as signal and
    (reference - other) as noise. A simplified but standard image SNR definition."""
    ref = reference.astype(np.float64)
    noise = ref - other.astype(np.float64)
    noise_power = float(np.mean(noise**2))
    if noise_power <= 0:
        return float("inf")
    signal_power = float(np.mean(ref**2))
    return float(10 * np.log10(signal_power / noise_power))


_lpips_model = None
_lpips_unavailable = False
LPIPS_MAX_SIDE = 512  # AlexNet/LPIPS is designed for patch-scale inputs; running it on
# a full multi-thousand-pixel SEM frame is both ~30x slower (measured: ~0.8s vs ~0.03s
# for a 3000x3000 pair) and not the regime it was trained/calibrated for, so downscale
# first rather than feeding it the raw image.


def _to_lpips_tensor(arr: np.ndarray):
    import cv2
    import torch

    h, w = arr.shape[:2]
    scale = LPIPS_MAX_SIDE / max(h, w)
    if scale < 1.0:
        arr = cv2.resize(arr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)

    lo, hi = float(arr.min()), float(arr.max())
    normalized = np.zeros(arr.shape, dtype=np.float32) if hi <= lo else ((arr - lo) / (hi - lo)).astype(np.float32)
    scaled = normalized * 2.0 - 1.0  # LPIPS expects inputs in [-1, 1]
    tensor = torch.from_numpy(scaled)[None, None, :, :].repeat(1, 3, 1, 1)  # grayscale -> 3-channel
    return tensor


def compute_lpips(reference: np.ndarray, other: np.ndarray) -> float | None:
    """Returns None (rather than raising) if the LPIPS model can't be loaded, e.g. no
    network access to fetch pretrained weights on first use — the caller should treat
    that as "unavailable" (show N/A) rather than a hard failure."""
    global _lpips_model, _lpips_unavailable
    if _lpips_unavailable:
        return None
    try:
        import lpips as lpips_pkg
        import torch

        if _lpips_model is None:
            _lpips_model = lpips_pkg.LPIPS(net="alex")
        with torch.no_grad():
            result = _lpips_model(_to_lpips_tensor(reference), _to_lpips_tensor(other))
        return float(result.item())
    except Exception as exc:  # pragma: no cover - depends on network/weights availability
        logger.warning("LPIPS unavailable ({}); will report None going forward", exc)
        _lpips_unavailable = True
        return None


_dists_model = None
_dists_unavailable = False
DISTS_MAX_SIDE = 512  # same rationale as LPIPS: a VGG16-backed perceptual metric is
# calibrated for patch-scale inputs, not multi-thousand-pixel SEM frames — downscale first.


def _to_dists_tensor(arr: np.ndarray):
    import cv2
    import torch

    h, w = arr.shape[:2]
    scale = DISTS_MAX_SIDE / max(h, w)
    if scale < 1.0:
        arr = cv2.resize(arr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)

    lo, hi = float(arr.min()), float(arr.max())
    # DISTS expects inputs in [0, 1] (its own forward() applies ImageNet mean/std
    # internally), unlike LPIPS's [-1, 1] convention above.
    normalized = np.zeros(arr.shape, dtype=np.float32) if hi <= lo else ((arr - lo) / (hi - lo)).astype(np.float32)
    tensor = torch.from_numpy(normalized)[None, None, :, :].repeat(1, 3, 1, 1)  # grayscale -> 3-channel
    return tensor


def compute_dists(reference: np.ndarray, other: np.ndarray) -> float | None:
    """Returns None (rather than raising) if the DISTS model can't be loaded, e.g. no
    network access to fetch pretrained VGG16 weights on first use — mirrors compute_lpips."""
    global _dists_model, _dists_unavailable
    if _dists_unavailable:
        return None
    try:
        import torch
        from DISTS_pytorch import DISTS

        if _dists_model is None:
            _dists_model = DISTS()
        with torch.no_grad():
            result = _dists_model(_to_dists_tensor(reference), _to_dists_tensor(other))
        return float(result.item())
    except Exception as exc:  # pragma: no cover - depends on network/weights availability
        logger.warning("DISTS unavailable ({}); will report None going forward", exc)
        _dists_unavailable = True
        return None
