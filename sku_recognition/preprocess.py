from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps


IMAGE_SIZE = 224
RESIZE_SHORT_EDGE = 256
IMAGE_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
PreprocessMode = Literal["square-pad", "official-center-crop"]
SUPPORTED_MODES: tuple[PreprocessMode, ...] = ("square-pad", "official-center-crop")
try:
    BICUBIC = Image.Resampling.BICUBIC
except AttributeError:  # Pillow < 9.1
    BICUBIC = Image.BICUBIC


def preprocess_version(mode: str) -> str:
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"未知预处理模式 {mode!r}，可选: {', '.join(SUPPORTED_MODES)}")
    return f"dinov2-{mode}-224-bicubic-imagenet-v1"


def load_rgb(path: str | Path, crop: tuple[int, int, int, int] | None = None) -> Image.Image:
    image_path = Path(path)
    try:
        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:
        raise ValueError(f"无法读取图片 {image_path}: {exc}") from exc
    if crop is not None:
        x1, y1, x2, y2 = crop
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1 or x2 > image.width or y2 > image.height:
            raise ValueError(f"裁剪框 {crop} 超出图片范围 0,0,{image.width},{image.height}")
        image = image.crop(crop)
    return image


def preprocess_path(
    path: str | Path,
    mode: PreprocessMode = "square-pad",
    crop: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    return preprocess_image(load_rgb(path, crop=crop), mode=mode)


def preprocess_image(image: Image.Image, mode: PreprocessMode = "square-pad") -> np.ndarray:
    image = image.convert("RGB")
    if mode == "square-pad":
        side = max(image.width, image.height)
        left = (side - image.width) // 2
        top = (side - image.height) // 2
        canvas = Image.new("RGB", (side, side), color=(127, 127, 127))
        canvas.paste(image, (left, top))
        image = canvas.resize((IMAGE_SIZE, IMAGE_SIZE), BICUBIC)
    elif mode == "official-center-crop":
        scale = RESIZE_SHORT_EDGE / min(image.width, image.height)
        width = max(IMAGE_SIZE, round(image.width * scale))
        height = max(IMAGE_SIZE, round(image.height * scale))
        image = image.resize((width, height), BICUBIC)
        left = (width - IMAGE_SIZE) // 2
        top = (height - IMAGE_SIZE) // 2
        image = image.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
    else:
        raise ValueError(f"未知预处理模式 {mode!r}，可选: {', '.join(SUPPORTED_MODES)}")

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - IMAGE_MEAN) / IMAGE_STD
    return np.ascontiguousarray(array.transpose(2, 0, 1), dtype=np.float32)
