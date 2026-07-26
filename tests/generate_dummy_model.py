"""Generate a small deterministic (not trained) TorchScript + ONNX model pair for
exercising the Image Restoration inference pipeline end to end, since no real
trained SR/DN model exists yet (see src/inference/engine.py's documented I/O
contract). The model is a fixed unsharp-mask/sharpen convolution — deterministic
weights so behavior is reproducible, and it visibly changes a test image so
pipeline tests can assert "something happened", not just "didn't crash".

Usage:
    uv run python tests/generate_dummy_model.py [--out models]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from loguru import logger
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # see generate_dummy.py

# Classic 3x3 sharpen kernel (fixed, not learned): center-weighted minus neighbors.
SHARPEN_KERNEL = [
    [0.0, -1.0, 0.0],
    [-1.0, 5.0, -1.0],
    [0.0, -1.0, 0.0],
]


class DummySharpenModel(nn.Module):
    """Single-channel in/out, same-size (padding=1) conv — works for any H, W."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.tensor([[SHARPEN_KERNEL]], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.conv(x), 0.0, 1.0)


def generate(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = DummySharpenModel()
    model.eval()

    pt_path = out_dir / "dummy_model.pt"
    scripted = torch.jit.script(model)
    scripted.save(str(pt_path))
    logger.info("Wrote {}", pt_path)

    onnx_path = out_dir / "dummy_model.onnx"
    dummy_input = torch.zeros(1, 1, 16, 16, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
        opset_version=17,
        dynamo=False,  # legacy TorchScript-based exporter; avoids an onnxscript dependency
    )
    logger.info("Wrote {}", onnx_path)
    return pt_path, onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()
    generate(args.out)


if __name__ == "__main__":
    main()
