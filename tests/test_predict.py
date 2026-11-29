import math

import pytest
import torch

from PIL import Image

from src.config import (
    BASE_DIR,
    CLASS_NAMES
)

from src.predict import (
    load_prediction_model,
    predict_tensor,
    predict_image
)


@pytest.fixture(scope="module")
def trained_model():

    return load_prediction_model(
        device="cpu"
    )


@pytest.fixture(scope="module")
def prediction_result(trained_model):

    model, metadata = trained_model

    image = Image.new(
        "L",
        (28, 28),
        color=0
    )

    result, processed, stages = predict_image(

        image_source=image,

        model=model,

        metadata=metadata,

        fashion_mnist_input=True,

        top_k=3
    )

    return result


def test_valid_predicted_class(prediction_result):

    assert (
        prediction_result["predicted_class"]
        in CLASS_NAMES
    )

    class_id = prediction_result[
        "predicted_class_id"
    ]

    assert 0 <= class_id < 10

    assert (
        CLASS_NAMES[class_id]
        == prediction_result["predicted_class"]
    )


def test_confidence_range(prediction_result):

    confidence = prediction_result["confidence"]

    assert 0 <= confidence <= 1

    assert math.isfinite(confidence)


def test_confidence_percentage(prediction_result):

    confidence = prediction_result["confidence"]

    percentage = prediction_result[
        "confidence_percentage"
    ]

    assert percentage == pytest.approx(
        confidence * 100
    )


def test_top_three_predictions(prediction_result):

    predictions = prediction_result[
        "top_predictions"
    ]

    assert len(predictions) == 3

    assert predictions[0]["class_name"] == (
        prediction_result["predicted_class"]
    )

    scores = [
        item["confidence"]
        for item in predictions
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_all_class_probabilities(prediction_result):

    probabilities = prediction_result[
        "all_probabilities"
    ]

    assert len(probabilities) == 10

    assert {
        item["class_name"]
        for item in probabilities
    } == set(CLASS_NAMES)

    assert all(
        0 <= item["probability"] <= 1
        for item in probabilities
    )


def test_probability_sum(prediction_result):

    total = sum(
        item["probability"]
        for item in prediction_result[
            "all_probabilities"
        ]
    )

    assert total == pytest.approx(
        1.0,
        abs=1e-5
    )


def test_inference_time(prediction_result):

    elapsed = prediction_result[
        "inference_time_ms"
    ]

    assert math.isfinite(elapsed)

    assert elapsed >= 0


def test_invalid_tensor_shape(trained_model):

    model, _ = trained_model

    invalid_tensor = torch.randn(
        1, 3, 224, 224
    )

    with pytest.raises(ValueError):

        predict_tensor(
            model,
            invalid_tensor
        )


def test_invalid_top_k(trained_model):

    model, _ = trained_model

    tensor = torch.randn(1, 1, 28, 28)

    with pytest.raises(ValueError):

        predict_tensor(
            model,
            tensor,
            top_k=11
        )


def test_prediction_consistency(trained_model):

    model, _ = trained_model

    tensor = torch.randn(1, 1, 28, 28)

    first = predict_tensor(model, tensor)

    second = predict_tensor(model, tensor)

    assert first["predicted_class"] == (
        second["predicted_class"]
    )

    assert first["confidence"] == pytest.approx(
        second["confidence"],
        abs=1e-6
    )


@pytest.mark.parametrize(
    "filename",
    ["tshirt.png", "ankle_boot.png"]
)
def test_sample_image_prediction(
    trained_model,
    filename
):

    model, metadata = trained_model

    image_path = (
        BASE_DIR
        / "assets"
        / "sample_images"
        / filename
    )

    assert image_path.exists()

    result, processed, stages = predict_image(

        image_source=image_path,

        model=model,

        metadata=metadata,

        fashion_mnist_input=True
    )

    assert result["predicted_class"] in CLASS_NAMES

    assert processed.size == (28, 28)

    assert len(result["all_probabilities"]) == 10