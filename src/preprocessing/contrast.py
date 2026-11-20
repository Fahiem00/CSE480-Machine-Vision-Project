"""
Scratch contrast enhancement algorithms: Histogram Equalization and Contrast Stretching.
Contains our own histogram counting implementation from scratch (no np.histogram / skimage).
"""

from typing import Tuple, Union
import numpy as np


def compute_histogram_1d(
    channel: np.ndarray,
    bins: int = 256,
    min_val: float = 0.0,
    max_val: float = 255.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scratch 1D histogram computation using pure NumPy bin-indexing.
    Does not use np.histogram or ready-made library histogram functions.
    
    Args:
        channel: 1D or 2D array of intensity values.
        bins: Number of equal-width bins.
        min_val: Lower range bound.
        max_val: Upper range bound.
        
    Returns:
        counts: 1D int64 array of shape (bins,) with frequency counts.
        bin_edges: 1D float32 array of shape (bins + 1,) with boundary values.
    """
    flat = channel.ravel().astype(np.float64)
    bin_width = (max_val - min_val) / bins

    if bin_width <= 0:
        counts = np.zeros(bins, dtype=np.int64)
        counts[0] = len(flat)
        bin_edges = np.linspace(min_val, max_val + 1.0, bins + 1, dtype=np.float32)
        return counts, bin_edges

    # Map each value to bin index [0, bins - 1]
    scaled = (flat - min_val) / bin_width
    indices = np.floor(scaled).astype(np.int64)
    # Clip to valid bin range [0, bins - 1] to handle max_val boundary
    indices = np.clip(indices, 0, bins - 1)

    counts = np.bincount(indices, minlength=bins)
    bin_edges = np.linspace(min_val, max_val, bins + 1, dtype=np.float32)
    return counts, bin_edges


def contrast_stretching(
    image: np.ndarray,
    p_low: float = 2.0,
    p_high: float = 98.0,
) -> np.ndarray:
    """
    Scratch Contrast (Percentile) Stretching.
    Linearly maps the dynamic range [p_low percentile, p_high percentile] to [0, 255].
    Preserves relative color relationships while improving global dynamic range.
    
    Args:
        image: uint8 or float image, shape (H, W) or (H, W, 3).
        p_low: Lower percentile cutoff (default: 2.0).
        p_high: Upper percentile cutoff (default: 98.0).
        
    Returns:
        Contrast-stretched uint8 image.
    """
    img_f = image.astype(np.float32)
    is_color = (img_f.ndim == 3 and img_f.shape[2] == 3)

    if is_color:
        # Stretch each channel independently or compute bounds across channels
        out = np.zeros_like(img_f)
        for c in range(3):
            ch = img_f[:, :, c]
            low_val = np.percentile(ch, p_low)
            high_val = np.percentile(ch, p_high)
            if high_val > low_val:
                stretched = (ch - low_val) / (high_val - low_val) * 255.0
            else:
                stretched = ch
            out[:, :, c] = np.clip(stretched, 0, 255)
    else:
        low_val = np.percentile(img_f, p_low)
        high_val = np.percentile(img_f, p_high)
        if high_val > low_val:
            stretched = (img_f - low_val) / (high_val - low_val) * 255.0
        else:
            stretched = img_f
        out = np.clip(stretched, 0, 255)

    return out.astype(np.uint8)


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """
    Scratch Histogram Equalization using our own scratch histogram and CDF calculation.
    
    For grayscale images:
        Applies direct CDF transform: T(v) = round((CDF(v) - CDF_min) / (N - CDF_min) * 255).
    For RGB color images:
        Converts RGB to HSV, equalizes the Value (V / luminance) channel to preserve hue/saturation,
        and converts back to RGB.
        
    Args:
        image: uint8 image, shape (H, W) or (H, W, 3).
        
    Returns:
        Equalized uint8 image.
    """
    if image.ndim == 2:
        return _equalize_channel(image)

    elif image.ndim == 3 and image.shape[2] == 3:
        # Import scratch color conversions
        from .normalization import rgb_to_hsv, hsv_to_rgb

        hsv = rgb_to_hsv(image)
        # Value channel is index 2, in range [0, 255]
        v_ch = np.clip(np.round(hsv[:, :, 2]), 0, 255).astype(np.uint8)
        v_eq = _equalize_channel(v_ch)

        hsv[:, :, 2] = v_eq.astype(np.float32)
        rgb_eq = hsv_to_rgb(hsv)
        return rgb_eq
    else:
        raise ValueError(f"Unsupported image shape {image.shape}")


def _equalize_channel(channel: np.ndarray) -> np.ndarray:
    """Helper to equalize a single 2D uint8 channel from scratch."""
    ch_uint8 = np.clip(channel, 0, 255).astype(np.uint8)
    counts, _ = compute_histogram_1d(ch_uint8, bins=256, min_val=0, max_val=255)

    # Compute Cumulative Distribution Function (CDF)
    cdf = np.cumsum(counts).astype(np.float64)
    total_pixels = channel.size

    # Find minimum non-zero CDF value
    non_zero_cdf = cdf[cdf > 0]
    if len(non_zero_cdf) == 0:
        return channel.copy()
    cdf_min = non_zero_cdf[0]

    # Equalization transfer function
    denom = total_pixels - cdf_min
    if denom <= 0:
        return channel.copy()

    # Vectorized lookup table: 256 intensities -> equalized intensities
    lut = np.round((cdf - cdf_min) / denom * 255.0).astype(np.uint8)
    return lut[ch_uint8]
