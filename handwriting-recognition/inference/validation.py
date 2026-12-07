"""Input validation for handwriting line inference."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
from PIL import Image

from inference.errors import ImageValidationError

FORMAT_TO_MIME = {"PNG": "image/png", "JPEG": "image/jpeg"}


def _from_pil(image: Image.Image, config: Mapping[str, Any]) -> np.ndarray:
    mime = FORMAT_TO_MIME.get(image.format)
    allowed = set(config["upload"]["allowed_mime_types"])
    if mime is None or mime not in allowed:
        raise ImageValidationError(f"unsupported image format: {image.format!r}")
    gray = np.array(image.convert("L"), dtype=np.uint8)
    return _check_geometry(gray, config)


def _check_geometry(gray: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
    if gray.ndim != 2 or gray.size == 0:
        raise ImageValidationError("image must be a non-empty 2-D grayscale array")
    height, width = gray.shape
    image_cfg = config["image"]
    if width < int(image_cfg["min_width_px"]) or height < int(image_cfg["min_height_px"]):
        raise ImageValidationError(
            f"image too small: {width}x{height}, minimum "
            f"{image_cfg['min_width_px']}x{image_cfg['min_height_px']}"
        )
    if width > int(image_cfg["max_width_px"]) or height > int(image_cfg["max_height_px"]):
        raise ImageValidationError(
            f"image too large: {width}x{height}, maximum "
            f"{image_cfg['max_width_px']}x{image_cfg['max_height_px']}"
        )
    minimum_variance = float(config["inference"]["min_intensity_variance"])
    if float(gray.var()) < minimum_variance:
        raise ImageValidationError("image appears blank or has no usable contrast")
    return gray


def validate_image(image: Any, config: Mapping[str, Any]) -> np.ndarray:
    """Validate and convert an input to a single-channel uint8 numpy array."""
    if isinstance(image, bytes):
        if not image:
            raise ImageValidationError("empty image bytes")
        try:
            with Image.open(io.BytesIO(image)) as pil:
                pil.load()
                return _from_pil(pil, config)
        except ImageValidationError:
            raise
        except Exception as exc:
            raise ImageValidationError(f"could not decode image bytes: {exc}") from exc

    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise ImageValidationError(f"image file not found: {path}")
        try:
            with Image.open(path) as pil:
                pil.load()
                return _from_pil(pil, config)
        except ImageValidationError:
            raise
        except Exception as exc:
            raise ImageValidationError(f"could not decode image file: {exc}") from exc

    if isinstance(image, Image.Image):
        return _from_pil(image.copy(), config)

    if isinstance(image, np.ndarray):
        if image.ndim == 3:
            if image.shape[2] == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            elif image.shape[2] == 4:
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            else:
                raise ImageValidationError("unsupported number of image channels")
        else:
            gray = image
        return _check_geometry(np.asarray(gray, dtype=np.uint8), config)

    raise ImageValidationError(f"unsupported image input type: {type(image).__name__}")
