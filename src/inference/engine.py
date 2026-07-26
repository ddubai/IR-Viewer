"""Pure (UI-independent) model loading and inference for the Restoration workflow.

No PyQt imports here by design (see CLAUDE.md "Architecture direction"): this module
must stay callable from a plain script or a future remote inference service, not
just from the QThread worker in worker.py.

Model I/O contract (best-effort default): there is no real trained model yet to
validate the exact convention against, so this is a documented placeholder the user
will adjust once they have one. Input: a single-channel grayscale array, normalized
to a float32 tensor in [0, 1] of shape (1, 1, H, W). Output: expected in the same
shape/range, denormalized back to the input's dtype with clipping (never a bare
astype, which wraps instead of saturating).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
from loguru import logger

DATA_RANGE = 65535.0


class InferenceModel(Protocol):
    def infer(self, arr: np.ndarray) -> np.ndarray: ...


def _to_tensor(arr: np.ndarray):
    import torch

    normalized = (arr.astype(np.float32) / DATA_RANGE).clip(0.0, 1.0)
    return torch.from_numpy(normalized)[None, None, :, :]


def _from_tensor(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    values = np.squeeze(values)
    scaled = np.clip(values * DATA_RANGE, 0, DATA_RANGE)
    return scaled.astype(dtype)


class TorchScriptModel:
    def __init__(self, path: Path) -> None:
        import torch

        self._module = torch.jit.load(str(path), map_location="cpu")
        self._module.eval()

    def infer(self, arr: np.ndarray) -> np.ndarray:
        import torch

        tensor = _to_tensor(arr)
        with torch.no_grad():
            output = self._module(tensor)
        return _from_tensor(output.numpy(), arr.dtype)


class OnnxModel:
    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def infer(self, arr: np.ndarray) -> np.ndarray:
        tensor = _to_tensor(arr).numpy()
        output = self._session.run(None, {self._input_name: tensor})[0]
        return _from_tensor(output, arr.dtype)


# Mirrors ALGORITHMS in src/matching/algorithms.py: a future remote/HTTP backend
# registers a new entry here without touching call sites.
MODEL_LOADERS = {
    ".pt": TorchScriptModel,
    ".onnx": OnnxModel,
}


def load_model(path: Path) -> InferenceModel:
    path = Path(path)
    loader = MODEL_LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported model format {path.suffix!r} (supported: {sorted(MODEL_LOADERS)})")
    logger.info("Loading inference model: {}", path)
    return loader(path)
