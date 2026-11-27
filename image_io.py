"""Read bounded image files at the command-line boundary."""

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


MIN_SIDE = 32
MAX_SIDE = 4096
MAX_PIXELS = 4 * 1024 * 1024
MAX_IMAGE_BYTES = 16 * 1024 * 1024
IMAGE_FORMATS = ("JPEG", "PNG", "BMP")


def read_image(path):
    path = Path(path)
    try:
        if not path.is_file():
            raise ValueError(f"expected an image file at {path}")
        with path.open("rb") as stream:
            encoded = stream.read(MAX_IMAGE_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"cannot read image at {path}") from exc
    if len(encoded) > MAX_IMAGE_BYTES:
        raise ValueError(f"image at {path} exceeds 16 MiB")

    try:
        with Image.open(BytesIO(encoded), formats=IMAGE_FORMATS) as header:
            width, height = header.size
    except Image.DecompressionBombError as exc:
        raise ValueError(f"image dimensions out of range at {path}") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"expected a readable JPEG, PNG or BMP at {path}") from exc
    if (min(width, height) < MIN_SIDE or max(width, height) > MAX_SIDE
            or width * height > MAX_PIXELS):
        raise ValueError(f"image dimensions out of range at {path}")

    try:
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except cv2.error as exc:
        raise ValueError(f"cannot decode image at {path}") from exc
    if image is None or image.shape not in {(height, width), (width, height)}:
        raise ValueError(f"cannot decode image at {path}")
    return image


def read_image_pair(reference_path, image_path):
    reference = read_image(reference_path)
    image = read_image(image_path)
    if reference.shape != image.shape:
        raise ValueError("reference and inspected image must have the same dimensions")
    return reference, image
