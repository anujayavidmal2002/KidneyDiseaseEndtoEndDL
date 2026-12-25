from typing import Sequence

import numpy as np
from PIL import Image


def preprocess_image(image: Image.Image, size: Sequence[int] = (224, 224)) -> np.ndarray:
    """Convert a PIL image into a float32 H x W x 3 array with values in [0, 1].

    This mirrors the training pipeline (ImageDataGenerator with rescale=1/255 and
    bilinear resizing), so inference inputs match what the model was trained on.

    Args:
        image: any PIL image; it is converted to RGB.
        size: target (height, width).
    """
    height, width = int(size[0]), int(size[1])
    rgb = image.convert("RGB").resize((width, height), Image.BILINEAR)
    return np.asarray(rgb, dtype=np.float32) / 255.0
