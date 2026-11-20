"""
Image resizing utilities supporting 128x128, 96x96, and 64x64 comparisons.
"""

from typing import Tuple, Union
import numpy as np
from PIL import Image


def resize_image(
    image: np.ndarray,
    target_size: Union[int, Tuple[int, int]] = (128, 128),
    resample: str = "bilinear",
) -> np.ndarray:
    """
    Resizes image to target spatial dimensions (height, width).
    
    Args:
        image: uint8 or float32 image array, shape (H, W) or (H, W, C).
        target_size: (target_height, target_width) or integer for square.
        resample: Interpolation method: 'bilinear', 'nearest', 'bicubic'.
        
    Returns:
        Resized image array of shape (target_height, target_width) or (target_height, target_width, C).
    """
    if isinstance(target_size, int):
        target_size = (target_size, target_size)
    target_h, target_w = target_size

    is_uint8 = image.dtype == np.uint8
    img_uint8 = image if is_uint8 else np.clip(np.round(image), 0, 255).astype(np.uint8)

    resample_modes = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
    }
    mode = resample_modes.get(resample.lower(), Image.Resampling.BILINEAR)

    # PIL expects size as (width, height)
    pil_size = (target_w, target_h)

    pil_img = Image.fromarray(img_uint8)
    resized_pil = pil_img.resize(pil_size, resample=mode)
    out = np.array(resized_pil, dtype=np.uint8)

    if not is_uint8:
        out = out.astype(image.dtype)
    return out
