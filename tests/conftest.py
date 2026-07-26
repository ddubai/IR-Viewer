from pathlib import Path

import pytest

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture
def samples_dir() -> Path:
    return SAMPLES_DIR


@pytest.fixture(scope="session")
def dummy_models_dir(tmp_path_factory) -> Path:
    """Generates the dummy TorchScript/ONNX model pair once per test session
    (see tests/generate_dummy_model.py) rather than once per test."""
    from tests.generate_dummy_model import generate

    out_dir = tmp_path_factory.mktemp("dummy_models")
    generate(out_dir)
    return out_dir
