"""
Scratch Normalization and Color Space Conversions:
RGB to Grayscale, RGB to HSV, HSV to RGB, Min-Max Intensity Normalization, and Z-Score Normalization.
Pure Python and NumPy.
"""

from typing import Tuple
import numpy as np


def rgb_to_gray(image: np.ndarray) -> np.ndarray:
    """
    Converts RGB image to grayscale using ITU-R BT.601 luminance weights:
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    
    Args:
        image: RGB uint8 or float image, shape (H, W, 3).
        
    Returns:
        Grayscale image of shape (H, W) in the same dtype.
    """
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] != 3:
        raise ValueError(f"Expected 3 channels for RGB image, got shape {image.shape}")

    is_uint8 = image.dtype == np.uint8
    r = image[:, :, 0].astype(np.float32)
    g = image[:, :, 1].astype(np.float32)
    b = image[:, :, 2].astype(np.float32)

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    if is_uint8:
        return np.clip(np.round(gray), 0, 255).astype(np.uint8)
    return gray


def rgb_to_hsv(image: np.ndarray) -> np.ndarray:
    """
    Scratch RGB to HSV color conversion.
    
    Args:
        image: RGB uint8 or float image (values 0..255), shape (H, W, 3).
        
    Returns:
        HSV float32 image of shape (H, W, 3):
            H: Hue in degrees [0, 360)
            S: Saturation in [0, 1]
            V: Value in [0, 255]
    """
    img = image.astype(np.float32)
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]

    v = np.maximum(np.maximum(r, g), b)
    m = np.minimum(np.minimum(r, g), b)
    c = v - m  # Chroma

    # Saturation: S = C / V if V > 0 else 0
    s = np.zeros_like(v)
    non_zero_v = v > 1e-6
    s[non_zero_v] = c[non_zero_v] / v[non_zero_v]

    # Hue calculation
    h = np.zeros_like(v)
    non_zero_c = c > 1e-6

    # Mask for each maximum channel
    mask_r = non_zero_c & (v == r)
    mask_g = non_zero_c & (v == g) & (~mask_r)
    mask_b = non_zero_c & (v == b) & (~mask_r) & (~mask_g)

    # When R is max: H = 60 * ((G - B) / C mod 6)
    h[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / c[mask_r]) % 6.0)
    # When G is max: H = 60 * ((B - R) / C + 2)
    h[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / c[mask_g]) + 2.0)
    # When B is max: H = 60 * ((R - G) / C + 4)
    h[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / c[mask_b]) + 4.0)

    # Ensure Hue is strictly in [0, 360)
    h = h % 360.0

    return np.stack([h, s, v], axis=2).astype(np.float32)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """
    Scratch HSV to RGB color conversion.
    
    Args:
        hsv: HSV float array of shape (H, W, 3) where H in [0, 360), S in [0, 1], V in [0, 255].
        
    Returns:
        RGB uint8 array of shape (H, W, 3).
    """
    h = hsv[:, :, 0] % 360.0
    s = np.clip(hsv[:, :, 1], 0.0, 1.0)
    v = np.clip(hsv[:, :, 2], 0.0, 255.0)

    c = v * s
    x = c * (1.0 - np.abs((h / 60.0) % 2.0 - 1.0))
    m = v - c

    h_sector = (h / 60.0).astype(np.int32)

    r = np.zeros_like(v)
    g = np.zeros_like(v)
    b = np.zeros_like(v)

    # Sector 0: 0 <= H < 60
    m0 = (h_sector == 0)
    r[m0], g[m0], b[m0] = c[m0], x[m0], 0
    # Sector 1: 60 <= H < 120
    m1 = (h_sector == 1)
    r[m1], g[m1], b[m1] = x[m1], c[m1], 0
    # Sector 2: 120 <= H < 180
    m2 = (h_sector == 2)
    r[m2], g[m2], b[m2] = 0, c[m2], x[m2]
    # Sector 3: 180 <= H < 240
    m3 = (h_sector == 3)
    r[m3], g[m3], b[m3] = 0, x[m3], c[m3]
    # Sector 4: 240 <= H < 300
    m4 = (h_sector == 4)
    r[m4], g[m4], b[m4] = x[m4], 0, c[m4]
    # Sector 5: 300 <= H < 360
    m5 = (h_sector >= 5)
    r[m5], g[m5], b[m5] = c[m5], 0, x[m5]

    rgb = np.stack([r + m, g + m, b + m], axis=2)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def min_max_normalize(
    image: np.ndarray,
    out_range: Tuple[float, float] = (0.0, 1.0),
    per_channel: bool = True,
) -> np.ndarray:
    """
    Scratch per-image Min-Max Intensity Normalization.
    Maps pixel values linearly to out_range (e.g. [0, 1] or [0, 255]).
    
    Args:
        image: uint8 or float array.
        out_range: Desired (min, max) tuple.
        per_channel: If True, computes min/max independently per channel.
        
    Returns:
        Normalized float32 array.
    """
    img = image.astype(np.float32)
    low_target, high_target = out_range

    if per_channel and img.ndim == 3:
        out = np.zeros_like(img)
        for c in range(img.shape[2]):
            ch = img[:, :, c]
            c_min = ch.min()
            c_max = ch.max()
            if c_max > c_min:
                out[:, :, c] = (ch - c_min) / (c_max - c_min) * (high_target - low_target) + low_target
            else:
                out[:, :, c] = np.full_like(ch, (low_target + high_target) / 2.0)
        return out
    else:
        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            return (img - img_min) / (img_max - img_min) * (high_target - low_target) + low_target
        else:
            return np.full_like(img, (low_target + high_target) / 2.0)


def z_score_normalize(
    image: np.ndarray,
    per_channel: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Scratch per-image Z-score standardisation:
    I_norm = (I - mean) / (std + eps).
    
    Args:
        image: uint8 or float array.
        per_channel: If True, normalizes each channel independently.
        eps: Small constant to prevent division by zero.
        
    Returns:
        Standardized float32 array with zero mean and unit variance.
    """
    img = image.astype(np.float32)
    if per_channel and img.ndim == 3:
        out = np.zeros_like(img)
        for c in range(img.shape[2]):
            ch = img[:, :, c]
            mean = np.mean(ch)
            std = np.std(ch)
            out[:, :, c] = (ch - mean) / (std + eps)
        return out
    else:
        mean = np.mean(img)
        std = np.std(img)
        return (img - mean) / (std + eps)
