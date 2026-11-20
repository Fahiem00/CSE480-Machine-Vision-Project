"""
Scratch image filtering implementations: Mean, Gaussian, and Median filters.
Pure Python and NumPy. No ready-made skimage.filters or cv2.filter2D used.
"""

from typing import Union
import numpy as np


def _pad_image(image: np.ndarray, pad_h: int, pad_w: int, mode: str = "reflect") -> np.ndarray:
    """Helper to pad 2D or 3D image arrays with reflection/edge padding."""
    if image.ndim == 2:
        return np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode=mode)
    elif image.ndim == 3:
        return np.pad(image, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode=mode)
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {image.shape}")


def mean_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Scratch Mean (Box) Filter.
    Averages pixel values within a (k x k) spatial window.
    Implemented with separable 1D convolution for speed and precision: O(k) per pixel.
    
    Args:
        image: uint8 or float32 image array, shape (H, W) or (H, W, C).
        kernel_size: Odd integer kernel size (default: 3).
        
    Returns:
        Filtered image with the same shape and dtype as input.
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    if kernel_size == 1:
        return image.copy()

    is_uint8 = image.dtype == np.uint8
    img = image.astype(np.float32)
    radius = kernel_size // 2

    # 1D box kernel
    k1d = np.ones(kernel_size, dtype=np.float32) / kernel_size

    # Separable filtering: horizontal then vertical
    # Horizontal pass
    pad_h = _pad_image(img, 0, radius, mode="reflect")
    H, W = img.shape[:2]

    if img.ndim == 2:
        temp = np.zeros((H, W), dtype=np.float32)
        for i in range(kernel_size):
            temp += pad_h[:, i : i + W] * k1d[i]

        # Vertical pass
        pad_v = _pad_image(temp, radius, 0, mode="reflect")
        out = np.zeros((H, W), dtype=np.float32)
        for i in range(kernel_size):
            out += pad_v[i : i + H, :] * k1d[i]
    else:
        C = img.shape[2]
        temp = np.zeros((H, W, C), dtype=np.float32)
        for i in range(kernel_size):
            temp += pad_h[:, i : i + W, :] * k1d[i]

        # Vertical pass
        pad_v = _pad_image(temp, radius, 0, mode="reflect")
        out = np.zeros((H, W, C), dtype=np.float32)
        for i in range(kernel_size):
            out += pad_v[i : i + H, :, :] * k1d[i]

    if is_uint8:
        out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return out


def gaussian_kernel_1d(kernel_size: int, sigma: float) -> np.ndarray:
    """Generates a 1D Gaussian kernel centered at 0, normalized to sum to 1."""
    radius = kernel_size // 2
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k_sum = k.sum()
    if k_sum > 0:
        k /= k_sum
    return k


def gaussian_filter(image: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """
    Scratch Gaussian Filter.
    Smoothes image with a 2D isotropic Gaussian kernel of standard deviation sigma.
    Implemented as two sequential 1D convolutions (separable): O(k) per pixel.
    
    Args:
        image: uint8 or float32 image array, shape (H, W) or (H, W, C).
        kernel_size: Odd integer kernel size (default: 5).
        sigma: Standard deviation of Gaussian kernel (default: 1.0).
        
    Returns:
        Filtered image with the same shape and dtype as input.
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    if kernel_size == 1 or sigma <= 0:
        return image.copy()

    is_uint8 = image.dtype == np.uint8
    img = image.astype(np.float32)
    radius = kernel_size // 2

    k1d = gaussian_kernel_1d(kernel_size, sigma)

    H, W = img.shape[:2]
    # Horizontal pass
    pad_h = _pad_image(img, 0, radius, mode="reflect")

    if img.ndim == 2:
        temp = np.zeros((H, W), dtype=np.float32)
        for i in range(kernel_size):
            temp += pad_h[:, i : i + W] * k1d[i]

        # Vertical pass
        pad_v = _pad_image(temp, radius, 0, mode="reflect")
        out = np.zeros((H, W), dtype=np.float32)
        for i in range(kernel_size):
            out += pad_v[i : i + H, :] * k1d[i]
    else:
        C = img.shape[2]
        temp = np.zeros((H, W, C), dtype=np.float32)
        for i in range(kernel_size):
            temp += pad_h[:, i : i + W, :] * k1d[i]

        # Vertical pass
        pad_v = _pad_image(temp, radius, 0, mode="reflect")
        out = np.zeros((H, W, C), dtype=np.float32)
        for i in range(kernel_size):
            out += pad_v[i : i + H, :, :] * k1d[i]

    if is_uint8:
        out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return out


def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Scratch Median Filter.
    Replaces each pixel with the median value of its (k x k) spatial neighborhood.
    Preserves edges while removing impulse / salt-and-pepper noise.
    
    Args:
        image: uint8 or float32 image array, shape (H, W) or (H, W, C).
        kernel_size: Odd integer kernel size (default: 3).
        
    Returns:
        Filtered image with the same shape and dtype as input.
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    if kernel_size == 1:
        return image.copy()

    radius = kernel_size // 2
    H, W = image.shape[:2]
    padded = _pad_image(image, radius, radius, mode="reflect")

    # Vectorized neighborhood collection using window stacking
    # Number of window pixels = kernel_size * kernel_size
    k2 = kernel_size * kernel_size

    if image.ndim == 2:
        windows = np.empty((H, W, k2), dtype=image.dtype)
        idx = 0
        for dy in range(kernel_size):
            for dx in range(kernel_size):
                windows[:, :, idx] = padded[dy : dy + H, dx : dx + W]
                idx += 1
        out = np.median(windows, axis=2).astype(image.dtype)
    else:
        C = image.shape[2]
        windows = np.empty((H, W, C, k2), dtype=image.dtype)
        idx = 0
        for dy in range(kernel_size):
            for dx in range(kernel_size):
                windows[:, :, :, idx] = padded[dy : dy + H, dx : dx + W, :]
                idx += 1
        out = np.median(windows, axis=3).astype(image.dtype)

    return out
