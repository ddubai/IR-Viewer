"""Phase 3 acceptance checks: model loading/inference for the Restoration workflow,
against the dummy deterministic model (see tests/generate_dummy_model.py) since no
real trained model exists yet."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from src.inference.engine import OnnxModel, TorchScriptModel, load_model

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_load_model_dispatches_by_suffix(dummy_models_dir):
    pt_model = load_model(dummy_models_dir / "dummy_model.pt")
    onnx_model = load_model(dummy_models_dir / "dummy_model.onnx")
    assert isinstance(pt_model, TorchScriptModel)
    assert isinstance(onnx_model, OnnxModel)


def test_load_model_rejects_unsupported_suffix(tmp_path):
    bogus = tmp_path / "model.bin"
    bogus.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="Unsupported model format"):
        load_model(bogus)


def test_torchscript_and_onnx_infer_matching_shape_and_dtype(dummy_models_dir):
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    pt_model = load_model(dummy_models_dir / "dummy_model.pt")
    onnx_model = load_model(dummy_models_dir / "dummy_model.onnx")

    out_pt = pt_model.infer(lq)
    out_onnx = onnx_model.infer(lq)

    assert out_pt.shape == lq.shape
    assert out_pt.dtype == lq.dtype
    assert out_onnx.shape == lq.shape
    assert out_onnx.dtype == lq.dtype


def test_torchscript_and_onnx_are_numerically_close(dummy_models_dir):
    rng = np.random.default_rng(1)
    arr = (rng.random((96, 80)) * 65535).astype(np.uint16)
    pt_model = load_model(dummy_models_dir / "dummy_model.pt")
    onnx_model = load_model(dummy_models_dir / "dummy_model.onnx")

    out_pt = pt_model.infer(arr).astype(np.int32)
    out_onnx = onnx_model.infer(arr).astype(np.int32)
    # both paths run the identical fixed conv kernel through the same [0,1]
    # normalization; residual diffs are just float32 rounding, not model drift
    assert np.abs(out_pt - out_onnx).max() <= 2


def test_dummy_model_visibly_changes_the_image(dummy_models_dir):
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    model = load_model(dummy_models_dir / "dummy_model.pt")
    out = model.infer(lq)
    assert not np.array_equal(out, lq)


def test_infer_handles_non_square_roi_sized_input(dummy_models_dir):
    model = load_model(dummy_models_dir / "dummy_model.pt")
    arr = np.full((37, 61), 30000, dtype=np.uint16)
    out = model.infer(arr)
    assert out.shape == arr.shape
    assert out.dtype == arr.dtype
