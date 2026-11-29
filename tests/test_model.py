import pytest
import torch

from src.model import BaselineCNN
from src.improved_model import ImprovedCNN
from src.predict import load_prediction_model

from src.config import (
    BEST_MODEL_PATH,
    MODEL_DIR,
    CLASS_NAMES
)


@pytest.mark.parametrize(
    "model_class",
    [BaselineCNN, ImprovedCNN]
)
def test_model_output_shape(model_class):

    model = model_class()
    model.eval()

    inputs = torch.randn(4, 1, 28, 28)

    with torch.inference_mode():
        outputs = model(inputs)

    assert outputs.shape == (4, 10)


@pytest.mark.parametrize(
    "model_class",
    [BaselineCNN, ImprovedCNN]
)
def test_model_output_is_finite(model_class):

    model = model_class()
    model.eval()

    inputs = torch.randn(1, 1, 28, 28)

    with torch.inference_mode():
        outputs = model(inputs)

    assert torch.isfinite(outputs).all()


def test_baseline_parameter_count():

    model = BaselineCNN()

    count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert count == 421642


def test_improved_parameter_count():

    model = ImprovedCNN()

    count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert count == 897130


def test_model_weights_exist():

    assert BEST_MODEL_PATH.exists()

    assert BEST_MODEL_PATH.stat().st_size > 0


def test_model_metadata_exists():

    path = MODEL_DIR / "best_model_metadata.json"

    assert path.exists()


def test_trained_model_loading():

    model, metadata = load_prediction_model(
        device="cpu"
    )

    assert model is not None

    assert metadata["model_name"] in [
        "BaselineCNN",
        "ImprovedCNN"
    ]

    assert model.training is False


def test_model_metadata_classes():

    _, metadata = load_prediction_model(
        device="cpu"
    )

    assert metadata["class_names"] == CLASS_NAMES

    assert metadata["num_classes"] == 10

    assert metadata["image_size"] == 28

    assert metadata["input_channels"] == 1