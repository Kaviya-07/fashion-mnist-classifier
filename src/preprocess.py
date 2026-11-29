import argparse
import io
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from src.config import (
    IMAGE_SIZE,
    INPUT_CHANNELS,
    MEAN,
    STD,
    DEVICE,
    PLOTS_DIR
)


# ==============================
# Image Configuration
# ==============================

SUPPORTED_FORMATS = {"JPEG", "PNG"}

MAX_FILE_SIZE = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 20_000_000

CONTENT_SIZE = 26


# ==============================
# Load and Validate Image
# ==============================

def load_image(image_source):

    if isinstance(image_source, Image.Image):

        if (
            image_source.width * image_source.height
            > MAX_IMAGE_PIXELS
        ):
            raise ValueError("Image dimensions are too large.")

        image = image_source.copy()

    else:

        if isinstance(image_source, (str, Path)):

            path = Path(image_source)

            if not path.exists():
                raise FileNotFoundError(path)

            if path.stat().st_size > MAX_FILE_SIZE:
                raise ValueError(
                    "Image size must not exceed 10 MB."
                )

            image_bytes = path.read_bytes()

        elif isinstance(image_source, bytes):

            image_bytes = image_source

        elif hasattr(image_source, "read"):

            if hasattr(image_source, "seek"):
                image_source.seek(0)

            image_bytes = image_source.read(
                MAX_FILE_SIZE + 1
            )

        else:

            raise TypeError("Unsupported image input.")

        if not image_bytes:
            raise ValueError("Image file is empty.")

        if len(image_bytes) > MAX_FILE_SIZE:
            raise ValueError(
                "Image size must not exceed 10 MB."
            )

        try:

            with Image.open(
                io.BytesIO(image_bytes)
            ) as uploaded_image:

                if uploaded_image.format not in SUPPORTED_FORMATS:

                    raise ValueError(
                        "Only JPG, JPEG and PNG images are supported."
                    )

                if (
                    uploaded_image.width
                    * uploaded_image.height
                    > MAX_IMAGE_PIXELS
                ):
                    raise ValueError(
                        "Image dimensions are too large."
                    )

                uploaded_image.load()

                image = ImageOps.exif_transpose(
                    uploaded_image
                ).copy()

        except (
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError
        ) as error:

            raise ValueError(
                "Invalid or corrupted image file."
            ) from error

    return image


# ==============================
# Handle Transparent Background
# ==============================

def handle_transparency(image):

    if (
        image.mode in ("RGBA", "LA")
        or "transparency" in image.info
    ):

        rgba_image = image.convert("RGBA")

        background = Image.new(
            "RGBA",
            rgba_image.size,
            (255, 255, 255, 255)
        )

        image = Image.alpha_composite(
            background,
            rgba_image
        )

    return image.convert("RGB")


# ==============================
# Convert to Grayscale
# ==============================

def convert_to_grayscale(image):

    return ImageOps.grayscale(image)


# ==============================
# Detect Background Brightness
# ==============================

def detect_background_brightness(image):

    pixels = np.asarray(
        image,
        dtype=np.float32
    )

    border_pixels = np.concatenate([
        pixels[0, :],
        pixels[-1, :],
        pixels[:, 0],
        pixels[:, -1]
    ])

    return float(np.median(border_pixels))


# ==============================
# Handle Image Background
# ==============================

def handle_background(image, mode="auto"):

    if mode not in (
        "auto",
        "light",
        "dark"
    ):
        raise ValueError(
            "Background mode must be auto, light or dark."
        )

    if mode == "light":

        return ImageOps.invert(image)

    if mode == "dark":

        return image.copy()

    brightness = detect_background_brightness(
        image
    )

    if brightness > 127:

        image = ImageOps.invert(image)

    return image


# ==============================
# Crop Foreground
# ==============================

def crop_foreground(image, threshold=30):

    pixels = np.asarray(image)

    foreground = pixels > threshold

    rows, columns = np.where(foreground)

    if len(rows) == 0:

        raise ValueError(
            "No visible clothing object detected."
        )

    bounding_box = (
        int(columns.min()),
        int(rows.min()),
        int(columns.max()) + 1,
        int(rows.max()) + 1
    )

    return image.crop(bounding_box)


# ==============================
# Resize and Center Image
# ==============================

def resize_and_center(image):

    resized_image = ImageOps.contain(
        image,
        (CONTENT_SIZE, CONTENT_SIZE),
        method=Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "L",
        (IMAGE_SIZE, IMAGE_SIZE),
        color=0
    )

    x = (
        IMAGE_SIZE - resized_image.width
    ) // 2

    y = (
        IMAGE_SIZE - resized_image.height
    ) // 2

    canvas.paste(
        resized_image,
        (x, y)
    )

    return canvas


# ==============================
# Convert Image to Tensor
# ==============================

def image_to_tensor(image, device=DEVICE):

    transform = transforms.Compose([

        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        )
    ])

    tensor = transform(image)

    # Add batch dimension
    tensor = tensor.unsqueeze(0)

    return tensor.to(device)


# ==============================
# Verify Final Tensor
# ==============================

def verify_input_tensor(tensor):

    expected_shape = (
        1,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    assert tuple(tensor.shape) == expected_shape

    assert tensor.dtype == torch.float32

    assert torch.isfinite(tensor).all()

    minimum = (0 - MEAN[0]) / STD[0]

    maximum = (1 - MEAN[0]) / STD[0]

    assert tensor.min().item() >= minimum - 1e-5

    assert tensor.max().item() <= maximum + 1e-5

    return True


# ==============================
# Complete Preprocessing Pipeline
# ==============================

def preprocess_image(
    image_source,
    background_mode="auto",
    device=DEVICE,
    fashion_mnist_input=False
):

    original = load_image(image_source)

    rgb_image = handle_transparency(original)

    grayscale = convert_to_grayscale(
        rgb_image
    )

    if fashion_mnist_input:

        # Preserve existing Fashion-MNIST images
        # without additional cropping or inversion.

        if grayscale.size != (
            IMAGE_SIZE,
            IMAGE_SIZE
        ):

            raise ValueError(
                "Fashion-MNIST input must be 28 x 28."
            )

        background_adjusted = grayscale.copy()

        cropped = grayscale.copy()

        processed = grayscale.copy()

    else:

        background_adjusted = handle_background(
            grayscale,
            mode=background_mode
        )

        cropped = crop_foreground(
            background_adjusted
        )

        processed = resize_and_center(
            cropped
        )

    tensor = image_to_tensor(
        processed,
        device=device
    )

    verify_input_tensor(tensor)

    stages = {

        "Original": rgb_image,

        "Grayscale": grayscale,

        "Background Adjusted":
            background_adjusted,

        "Cropped": cropped,

        "Resized 28 x 28": processed
    }

    return tensor, processed, stages


# ==============================
# Visualize Preprocessing
# ==============================

def visualize_preprocessing(stages):

    fig, axes = plt.subplots(
        1,
        len(stages),
        figsize=(16, 4)
    )

    for ax, (title, image) in zip(
        axes,
        stages.items()
    ):

        ax.imshow(
            image,
            cmap="gray" if image.mode == "L" else None,
            vmin=0,
            vmax=255
        )

        ax.set_title(
            title,
            fontsize=11
        )

        ax.axis("off")

    fig.suptitle(
        "Inference Image Preprocessing",
        fontsize=17,
        fontweight="bold"
    )

    fig.tight_layout()

    save_path = (
        PLOTS_DIR /
        "inference_preprocessing.png"
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Preprocessing plot saved: {save_path}")


# ==============================
# Display Tensor Information
# ==============================

def display_tensor_info(tensor):

    print("\nPREPROCESSED TENSOR INFORMATION")
    print("=" * 55)

    print(f"Shape: {tuple(tensor.shape)}")

    print(f"Data Type: {tensor.dtype}")

    print(f"Device: {tensor.device}")

    print(f"Minimum Value: {tensor.min().item():.4f}")

    print(f"Maximum Value: {tensor.max().item():.4f}")

    print(f"Mean Value: {tensor.mean().item():.4f}")

    print(f"Standard Deviation: {tensor.std().item():.4f}")

    print("Tensor Verification: Passed")


# ==============================
# Command Line Execution
# ==============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Fashion-MNIST Image Preprocessing"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to JPG or PNG image"
    )

    parser.add_argument(
        "--background",
        choices=["auto", "light", "dark"],
        default="auto"
    )

    parser.add_argument(
        "--fashion-mnist",
        action="store_true"
    )

    args = parser.parse_args()

    tensor, processed, stages = preprocess_image(

        args.image,

        background_mode=args.background,

        fashion_mnist_input=args.fashion_mnist
    )

    display_tensor_info(tensor)

    visualize_preprocessing(stages)

    processed.save(
        PLOTS_DIR /
        "preprocessed_input.png"
    )

    print("\n" + "=" * 55)

    print("INFERENCE PREPROCESSING COMPLETED")

    print("=" * 55)