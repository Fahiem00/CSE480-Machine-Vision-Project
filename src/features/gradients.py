"""
Method 1 Handcrafted Features - Family C: Gradients.
Scratch HOG (Histogram of Oriented Gradients) with Block Normalization and Pooled HOG.
Pure Python and NumPy. No ready-made descriptor functions (no skimage.feature.hog).

Features extracted:
1. Standard HOG with 2x2 cell block normalization and L2-Hys.
2. Pooled, lower-dimensional HOG (quadrant and global pooling).
"""

from typing import Dict, List, Tuple
import numpy as np

from ..preprocessing.normalization import rgb_to_gray


def compute_gradients(
    gray: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes 1D centered gradients, gradient magnitude, and unsigned orientation in [0, 180).
    Ix = I(y, x+1) - I(y, x-1)
    Iy = I(y+1, x) - I(y-1, x)
    """
    img = gray.astype(np.float32)
    H, W = img.shape

    # Reflection padding of 1 pixel
    padded = np.pad(img, ((1, 1), (1, 1)), mode="reflect")

    # Centered differences
    ix = padded[1 : H + 1, 2 : W + 2] - padded[1 : H + 1, 0 : W]
    iy = padded[2 : H + 2, 1 : W + 1] - padded[0 : H, 1 : W + 1]

    magnitude = np.sqrt(ix ** 2 + iy ** 2)

    # Orientation in degrees [0, 180)
    # arctan2 returns angle in [-pi, pi] radians -> convert to degrees and modulo 180
    orientation = (np.arctan2(iy, ix) * (180.0 / np.pi)) % 180.0

    return magnitude, orientation


def compute_cell_histograms(
    magnitude: np.ndarray,
    orientation: np.ndarray,
    cell_size: int = 16,
    n_bins: int = 9,
) -> np.ndarray:
    """
    Accumulates gradient magnitudes into spatial cells with orientation binning.
    
    Args:
        magnitude: (H, W) array.
        orientation: (H, W) array with angles in [0, 180).
        cell_size: Size of each square cell in pixels (default: 16).
        n_bins: Number of orientation bins (default: 9, each bin is 20 deg).
        
    Returns:
        cell_hist: (n_cells_y, n_cells_x, n_bins) float32 array.
    """
    H, W = magnitude.shape
    n_cells_y = H // cell_size
    n_cells_x = W // cell_size

    bin_width = 180.0 / n_bins
    # Continuous bin index
    bin_coords = orientation / bin_width
    bin_idx0 = np.floor(bin_coords).astype(np.int64) % n_bins
    bin_idx1 = (bin_idx0 + 1) % n_bins
    weight1 = bin_coords - np.floor(bin_coords)
    weight0 = 1.0 - weight1

    cell_hist = np.zeros((n_cells_y, n_cells_x, n_bins), dtype=np.float32)

    for cy in range(n_cells_y):
        y0 = cy * cell_size
        y1 = y0 + cell_size
        for cx in range(n_cells_x):
            x0 = cx * cell_size
            x1 = x0 + cell_size

            m_cell = magnitude[y0:y1, x0:x1].ravel()
            b0_cell = bin_idx0[y0:y1, x0:x1].ravel()
            b1_cell = bin_idx1[y0:y1, x0:x1].ravel()
            w0_cell = weight0[y0:y1, x0:x1].ravel()
            w1_cell = weight1[y0:y1, x0:x1].ravel()

            hist = np.zeros(n_bins, dtype=np.float32)
            np.add.at(hist, b0_cell, m_cell * w0_cell)
            np.add.at(hist, b1_cell, m_cell * w1_cell)

            cell_hist[cy, cx, :] = hist

    return cell_hist


def normalize_blocks(
    cell_hist: np.ndarray,
    block_size: int = 2,
    block_stride: int = 1,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Performs block grouping and L2-Hys normalization.
    L2-Hys: L2 normalize -> clip to 0.2 -> re-normalize with L2.
    """
    n_cells_y, n_cells_x, n_bins = cell_hist.shape
    n_blocks_y = (n_cells_y - block_size) // block_stride + 1
    n_blocks_x = (n_cells_x - block_size) // block_stride + 1

    if n_blocks_y <= 0 or n_blocks_x <= 0:
        # Fallback if image smaller than block size
        flat = cell_hist.ravel()
        norm = np.sqrt(np.sum(flat ** 2) + eps ** 2)
        return flat / norm

    blocks = []
    for by in range(n_blocks_y):
        y0 = by * block_stride
        for bx in range(n_blocks_x):
            x0 = bx * block_stride
            block = cell_hist[y0 : y0 + block_size, x0 : x0 + block_size, :].ravel()
            # L2-Hys normalization
            l2 = np.sqrt(np.sum(block ** 2) + eps ** 2)
            block_norm = np.clip(block / l2, 0.0, 0.2)
            l2_renorm = np.sqrt(np.sum(block_norm ** 2) + eps ** 2)
            blocks.append(block_norm / l2_renorm)

    return np.concatenate(blocks).astype(np.float32)


def extract_hog_features(
    image: np.ndarray,
    cell_size: int = 16,
    block_size: int = 2,
    block_stride: int = 1,
    n_bins: int = 9,
) -> Tuple[np.ndarray, List[str]]:
    """
    Scratch HOG with block normalisation.
    
    Args:
        image: RGB or grayscale image.
        cell_size: Square cell dimension in pixels (default: 16).
        block_size: Square block dimension in cells (default: 2).
        block_stride: Block stride in cells (default: 1).
        n_bins: Orientation bins in [0, 180) (default: 9).
        
    Returns:
        feature_vector: 1D float32 array.
        feature_names: List of column names.
    """
    gray = rgb_to_gray(image) if image.ndim == 3 else image
    mag, ori = compute_gradients(gray)
    cell_hist = compute_cell_histograms(mag, ori, cell_size=cell_size, n_bins=n_bins)
    hog_vec = normalize_blocks(cell_hist, block_size=block_size, block_stride=block_stride)

    names = [f"hog_feat_{i}" for i in range(len(hog_vec))]
    return hog_vec, names


def extract_pooled_hog_features(
    image: np.ndarray,
    cell_size: int = 16,
    n_bins: int = 9,
    eps: float = 1e-5,
) -> Tuple[np.ndarray, List[str]]:
    """
    Pooled Lower-Dimensional HOG.
    Pools cell gradient histograms across:
    1. Global orientation histogram (n_bins)
    2. 2x2 spatial quadrant histograms (4 x n_bins = 36)
    3. Max cell orientation response (n_bins)
    Total: 54 features.
    """
    gray = rgb_to_gray(image) if image.ndim == 3 else image
    mag, ori = compute_gradients(gray)
    cell_hist = compute_cell_histograms(mag, ori, cell_size=cell_size, n_bins=n_bins)

    n_cy, n_cx, _ = cell_hist.shape
    features: List[float] = []
    names: List[str] = []

    # Helper L2 normalize
    def l2_norm(v: np.ndarray) -> np.ndarray:
        norm = np.sqrt(np.sum(v ** 2) + eps ** 2)
        return (v / norm).astype(np.float32)

    # 1. Global pooled histogram
    global_hist = np.sum(cell_hist, axis=(0, 1))
    norm_global = l2_norm(global_hist)
    features.extend(norm_global.tolist())
    names.extend([f"pooled_hog_global_bin{b}" for b in range(n_bins)])

    # 2. 2x2 Spatial Quadrant pooled histograms
    mid_y = max(1, n_cy // 2)
    mid_x = max(1, n_cx // 2)

    quadrants = [
        ("top_left", cell_hist[:mid_y, :mid_x, :]),
        ("top_right", cell_hist[:mid_y, mid_x:, :]),
        ("bottom_left", cell_hist[mid_y:, :mid_x, :]),
        ("bottom_right", cell_hist[mid_y:, mid_x:, :]),
    ]

    for qname, qcells in quadrants:
        if qcells.size > 0:
            q_hist = np.sum(qcells, axis=(0, 1))
        else:
            q_hist = np.zeros(n_bins, dtype=np.float32)
        norm_q = l2_norm(q_hist)
        features.extend(norm_q.tolist())
        names.extend([f"pooled_hog_{qname}_bin{b}" for b in range(n_bins)])

    # 3. Max orientation response across cells
    max_hist = np.max(cell_hist, axis=(0, 1))
    norm_max = l2_norm(max_hist)
    features.extend(norm_max.tolist())
    names.extend([f"pooled_hog_max_cell_bin{b}" for b in range(n_bins)])

    return np.array(features, dtype=np.float32), names
