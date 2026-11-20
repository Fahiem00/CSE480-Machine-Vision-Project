"""
Method 1 Handcrafted Features - Family A: Colour Statistics.
Pure Python and NumPy. No ready-made descriptor functions.

Features extracted:
1. Mean, standard deviation, skewness, and kurtosis per channel for RGB and HSV (24 features).
2. Per-channel RGB histograms (16 bins x 3 = 48 features).
3. Hue channel histogram (16 bins = 16 features).
Total: 88 features.
"""

from typing import Dict, List, Tuple
import numpy as np

from ..preprocessing.normalization import rgb_to_hsv
from ..preprocessing.contrast import compute_histogram_1d


def compute_channel_moments(channel: np.ndarray, eps: float = 1e-6) -> Tuple[float, float, float, float]:
    """
    Computes statistical moments for a single 2D channel:
    mean, standard deviation, skewness (3rd moment), and excess kurtosis (4th moment).
    """
    flat = channel.ravel().astype(np.float64)
    n = len(flat)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0

    mean = float(np.mean(flat))
    diff = flat - mean
    var = float(np.mean(diff ** 2))
    std = float(np.sqrt(var))

    if std < eps:
        skewness = 0.0
        kurtosis = 0.0
    else:
        skewness = float(np.mean((diff / std) ** 3))
        kurtosis = float(np.mean((diff / std) ** 4) - 3.0)  # Excess kurtosis

    return mean, std, skewness, kurtosis


def extract_color_features(
    image: np.ndarray,
    n_rgb_bins: int = 16,
    n_hue_bins: int = 16,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts Family A Colour Statistics features from an RGB image.
    
    Args:
        image: RGB uint8 or float image of shape (H, W, 3).
        n_rgb_bins: Number of histogram bins per RGB channel (default: 16).
        n_hue_bins: Number of histogram bins for Hue channel (default: 16).
        
    Returns:
        feature_vector: 1D float32 array of concatenated features.
        feature_names: List of strings describing each feature column.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {image.shape}")

    features: List[float] = []
    names: List[str] = []

    # 1. Moments per RGB channel
    rgb_channels = [("R", image[:, :, 0]), ("G", image[:, :, 1]), ("B", image[:, :, 2])]
    for cname, ch in rgb_channels:
        m, s, sk, kt = compute_channel_moments(ch)
        features.extend([m, s, sk, kt])
        names.extend([
            f"color_rgb_{cname}_mean",
            f"color_rgb_{cname}_std",
            f"color_rgb_{cname}_skewness",
            f"color_rgb_{cname}_kurtosis",
        ])

    # 2. Moments per HSV channel
    hsv = rgb_to_hsv(image)
    hsv_channels = [("H", hsv[:, :, 0]), ("S", hsv[:, :, 1]), ("V", hsv[:, :, 2])]
    for cname, ch in hsv_channels:
        m, s, sk, kt = compute_channel_moments(ch)
        features.extend([m, s, sk, kt])
        names.extend([
            f"color_hsv_{cname}_mean",
            f"color_hsv_{cname}_std",
            f"color_hsv_{cname}_skewness",
            f"color_hsv_{cname}_kurtosis",
        ])

    # 3. Histograms per RGB channel (normalized to sum to 1)
    total_pixels = float(image.shape[0] * image.shape[1])
    for cname, ch in rgb_channels:
        counts, _ = compute_histogram_1d(ch, bins=n_rgb_bins, min_val=0.0, max_val=255.0)
        norm_counts = counts.astype(np.float32) / (total_pixels + 1e-6)
        features.extend(norm_counts.tolist())
        names.extend([f"color_hist_{cname}_bin{b}" for b in range(n_rgb_bins)])

    # 4. Hue histogram (Hue range in [0, 360))
    h_channel = hsv[:, :, 0]
    h_counts, _ = compute_histogram_1d(h_channel, bins=n_hue_bins, min_val=0.0, max_val=360.0)
    norm_h_counts = h_counts.astype(np.float32) / (total_pixels + 1e-6)
    features.extend(norm_h_counts.tolist())
    names.extend([f"color_hue_hist_bin{b}" for b in range(n_hue_bins)])

    vec = np.array(features, dtype=np.float32)
    return vec, names
