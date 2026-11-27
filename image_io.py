"""Read bounded image files at the command-line boundary."""

from io import BytesIO
import warnings

import cv2
import numpy as np
from PIL import Image

from bounded_io import read_regular_file


MIN_SIDE = 32
MAX_SIDE = 4096
MAX_PIXELS = 4 * 1024 * 1024
MAX_IMAGE_BYTES = 16 * 1024 * 1024
IMAGE_FORMATS = ("JPEG", "PNG", "BMP")


def read_image(path):
    encoded = read_regular_file(path, max_bytes=MAX_IMAGE_BYTES, label="image")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(encoded), formats=IMAGE_FORMATS) as header:
                width, height = header.size
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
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
