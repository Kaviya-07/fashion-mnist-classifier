import io

import pytest
import torch

from PIL import Image, ImageDraw

from src.preprocess import (
    load_image,
    preprocess_image
)

from src.config import MEAN, STD


@pytest.fixture
def sample_image():

    image = Image.new(
        "RGB",
        (200, 150),
        color="white"
    )

    draw = ImageDraw.Draw(image)

    draw.rectangle(
        (60, 30, 140, 120),
        fill="black"
    )

    return image


def test_valid_image_loading(sample_image):

    buffer = io.BytesIO()

    sample_image.save(
        buffer,
        format="PNG"
    )

    image = load_image(
        buffer.getvalue()
    )

    assert image.size == (200, 150)


def test_preprocessing_tensor_shape(sample_image):

    tensor, processed, stages = preprocess_image(
        sample_image,
        device="cpu"
    )

    assert tensor.shape == (1, 1, 28, 28)

    assert processed.size == (28, 28)

    assert processed.mode == "L"


def test_preprocessing_dtype(sample_image):

    tensor, _, _ = preprocess_image(
        sample_image,
        device="cpu"
    )

    assert tensor.dtype == torch.float32


def test_preprocessing_normalization(sample_image):

    tensor, _, _ = preprocess_image(
        sample_image,
        device="cpu"
    )

    minimum = -MEAN[0] / STD[0]

    maximum = (1 - MEAN[0]) / STD[0]

    assert tensor.min().item() >= minimum - 1e-5

    assert tensor.max().item() <= maximum + 1e-5

    assert torch.isfinite(tensor).all()


def test_preprocessing_stages(sample_image):

    _, _, stages = preprocess_image(
        sample_image,
        device="cpu"
    )

    expected = [
        "Original",
        "Grayscale",
        "Background Adjusted",
        "Cropped",
        "Resized 28 x 28"
    ]

    assert list(stages.keys()) == expected


def test_corrupted_image():

    with pytest.raises(ValueError):

        load_image(
            b"This is not a valid image"
        )


def test_oversized_file():

    oversized = b"0" * (
        10 * 1024 * 1024 + 1
    )

    with pytest.raises(ValueError):

        load_image(oversized)


def test_unsupported_image_format(sample_image):

    buffer = io.BytesIO()

    sample_image.save(
        buffer,
        format="BMP"
    )

    with pytest.raises(ValueError):

        load_image(buffer.getvalue())


def test_invalid_background_mode(sample_image):

    with pytest.raises(ValueError):

        preprocess_image(
            sample_image,
            background_mode="invalid",
            device="cpu"
        )


def test_invalid_fashion_mnist_dimensions(
    sample_image
):

    with pytest.raises(ValueError):

        preprocess_image(
            sample_image,
            fashion_mnist_input=True,
            device="cpu"
        )


def test_original_fashion_mnist_image():

    image = Image.new(
        "L",
        (28, 28),
        color=100
    )

    tensor, processed, _ = preprocess_image(
        image,
        fashion_mnist_input=True,
        device="cpu"
    )

    assert tensor.shape == (1, 1, 28, 28)

    assert processed.size == (28, 28)

    assert processed.tobytes() == image.tobytes()