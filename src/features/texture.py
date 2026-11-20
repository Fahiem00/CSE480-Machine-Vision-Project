"""
Method 1 Handcrafted Features - Family B: Texture.
Uniform LBP (Local Binary Patterns) and GLCM (Gray-Level Co-occurrence Matrix) statistics.
Pure Python and NumPy. No ready-made descriptor functions (no skimage.feature).

Features extracted:
1. Uniform LBP histogram on the full image (59 bins).
2. Uniform LBP histogram on a 2x2 grid of spatial cells (4 x 59 = 236 bins).
3. GLCM Haralick statistics (contrast, homogeneity, energy, correlation, entropy)
   across 2 distances (d=1, 2) and 4 angles (0, 45, 90, 135 deg) = 40 features.
Total: 335 features.
"""

from typing import Dict, List, Tuple
import numpy as np

from ..preprocessing.normalization import rgb_to_gray


def _build_uniform_lbp_lut() -> np.ndarray:
    """
    Builds a lookup table mapping all 256 8-bit patterns to 59 uniform LBP bin indices.
    A pattern is uniform if circular bit transitions <= 2.
    - 58 uniform patterns mapped to indices 0..57.
    - All non-uniform patterns mapped to index 58.
    """
    lut = np.full(256, 58, dtype=np.int64)
    uniform_idx = 0
    for byte in range(256):
        # Extract 8 bits
        bits = [(byte >> i) & 1 for i in range(8)]
        # Circular bit transitions
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            lut[byte] = uniform_idx
            uniform_idx += 1
    return lut


# Precomputed static lookup table
LBP_UNIFORM_LUT: np.ndarray = _build_uniform_lbp_lut()


def compute_lbp_image(gray: np.ndarray) -> np.ndarray:
    """
    Scratch LBP computation with radius R=1, neighbors P=8.
    Vectorized using slice operations.
    Returns uint8 array of shape (H-2, W-2) with uniform bin indices (0..58).
    """
    img = gray.astype(np.float32)
    H, W = img.shape
    if H < 3 or W < 3:
        raise ValueError(f"Image too small for 3x3 LBP: {img.shape}")

    center = img[1 : H - 1, 1 : W - 1]

    # 8 neighbors arranged clockwise starting from right (0 deg):
    # (y, x+1), (y+1, x+1), (y+1, x), (y+1, x-1), (y, x-1), (y-1, x-1), (y-1, x), (y-1, x+1)
    neighbors = [
        img[1 : H - 1, 2 : W],      # 0 deg (right)
        img[2 : H, 2 : W],          # 45 deg (bottom-right)
        img[2 : H, 1 : W - 1],      # 90 deg (bottom)
        img[2 : H, 0 : W - 2],      # 135 deg (bottom-left)
        img[1 : H - 1, 0 : W - 2],  # 180 deg (left)
        img[0 : H - 2, 0 : W - 2],  # 225 deg (top-left)
        img[0 : H - 2, 1 : W - 1],  # 270 deg (top)
        img[0 : H - 2, 2 : W],      # 315 deg (top-right)
    ]

    lbp_byte = np.zeros(center.shape, dtype=np.int64)
    for p, n in enumerate(neighbors):
        lbp_byte |= ((n >= center).astype(np.int64) << p)

    # Map to uniform bins using precomputed LUT
    return LBP_UNIFORM_LUT[lbp_byte]


def extract_lbp_features(
    image: np.ndarray,
    grid: Tuple[int, int] = (2, 2),
) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts Uniform LBP features:
    - 59 bins from full image
    - (grid_h * grid_w * 59) bins from spatial cells
    Each cell histogram is L1-normalized.
    """
    gray = rgb_to_gray(image) if image.ndim == 3 else image
    lbp_map = compute_lbp_image(gray)

    features: List[float] = []
    names: List[str] = []

    # 1. Full image LBP histogram (59 bins)
    full_counts = np.bincount(lbp_map.ravel(), minlength=59).astype(np.float32)
    norm_full = full_counts / (full_counts.sum() + 1e-6)
    features.extend(norm_full.tolist())
    names.extend([f"lbp_global_bin{b}" for b in range(59)])

    # 2. Grid of cells LBP histograms
    gh, gw = grid
    H, W = lbp_map.shape
    cell_h = H // gh
    cell_w = W // gw

    for r in range(gh):
        for c in range(gw):
            y_start = r * cell_h
            y_end = (r + 1) * cell_h if r < gh - 1 else H
            x_start = c * cell_w
            x_end = (c + 1) * cell_w if c < gw - 1 else W

            cell_lbp = lbp_map[y_start:y_end, x_start:x_end]
            cell_counts = np.bincount(cell_lbp.ravel(), minlength=59).astype(np.float32)
            norm_cell = cell_counts / (cell_counts.sum() + 1e-6)
            features.extend(norm_cell.tolist())
            names.extend([f"lbp_cell_{r}_{c}_bin{b}" for b in range(59)])

    return np.array(features, dtype=np.float32), names


def compute_glcm(
    quantized: np.ndarray,
    dy: int,
    dx: int,
    n_levels: int = 16,
) -> np.ndarray:
    """
    Scratch Gray-Level Co-occurrence Matrix (GLCM).
    Computes symmetric normalized joint probability matrix P(i, j) for offset (dy, dx).
    """
    H, W = quantized.shape
    y_src = max(0, -dy)
    y_dst = min(H, H - dy)
    x_src = max(0, -dx)
    x_dst = min(W, W - dx)

    src_pixels = quantized[y_src:y_dst, x_src:x_dst].ravel()
    dst_pixels = quantized[y_src + dy : y_dst + dy, x_src + dx : x_dst + dx].ravel()

    # Fast 2D indexing via linear combination: i * n_levels + j
    flat_indices = src_pixels * n_levels + dst_pixels
    co_occur = np.bincount(flat_indices, minlength=n_levels * n_levels).reshape((n_levels, n_levels))

    # Symmetrical matrix: C_sym = C + C^T
    co_occur_sym = co_occur + co_occur.T
    total = co_occur_sym.sum()
    if total > 0:
        p = co_occur_sym.astype(np.float64) / total
    else:
        p = np.full((n_levels, n_levels), 1.0 / (n_levels * n_levels), dtype=np.float64)

    return p


def compute_glcm_statistics(p: np.ndarray, eps: float = 1e-12) -> Tuple[float, float, float, float, float]:
    """
    Computes 5 Haralick statistics from a normalized GLCM matrix:
    1. Contrast: sum |i - j|^2 * P(i, j)
    2. Homogeneity: sum P(i, j) / (1 + |i - j|)
    3. Energy (ASM): sum P(i, j)^2
    4. Correlation: sum (i - mu_i)(j - mu_j) * P(i, j) / (sigma_i * sigma_j)
    5. Entropy: -sum P(i, j) * log2(P(i, j) + eps)
    """
    n_levels = p.shape[0]
    i_indices, j_indices = np.indices((n_levels, n_levels), dtype=np.float64)
    diff = i_indices - j_indices
    abs_diff = np.abs(diff)

    # 1. Contrast
    contrast = float(np.sum((diff ** 2) * p))

    # 2. Homogeneity
    homogeneity = float(np.sum(p / (1.0 + abs_diff)))

    # 3. Energy
    energy = float(np.sum(p ** 2))

    # 4. Correlation
    mu_i = float(np.sum(i_indices * p))
    mu_j = float(np.sum(j_indices * p))
    var_i = float(np.sum(((i_indices - mu_i) ** 2) * p))
    var_j = float(np.sum(((j_indices - mu_j) ** 2) * p))
    std_prod = np.sqrt(var_i * var_j)

    if std_prod > eps:
        correlation = float(np.sum((i_indices - mu_i) * (j_indices - mu_j) * p) / std_prod)
    else:
        correlation = 0.0

    # 5. Entropy
    p_safe = np.maximum(p, eps)
    entropy = -float(np.sum(p * np.log2(p_safe)))

    return contrast, homogeneity, energy, correlation, entropy


def extract_glcm_features(
    image: np.ndarray,
    n_levels: int = 16,
    distances: Tuple[int, ...] = (1, 2),
    angles: Tuple[int, ...] = (0, 45, 90, 135),
) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts GLCM Haralick features across distances and angles.
    """
    gray = rgb_to_gray(image) if image.ndim == 3 else image
    # Quantize to n_levels
    quantized = np.clip((gray.astype(np.float32) / 256.0 * n_levels).astype(np.int64), 0, n_levels - 1)

    features: List[float] = []
    names: List[str] = []

    angle_offsets = {
        0: (0, 1),
        45: (-1, 1),
        90: (-1, 0),
        135: (-1, -1),
    }

    stat_names = ["contrast", "homogeneity", "energy", "correlation", "entropy"]

    for d in distances:
        for angle in angles:
            base_dy, base_dx = angle_offsets[angle]
            dy, dx = base_dy * d, base_dx * d
            p = compute_glcm(quantized, dy, dx, n_levels=n_levels)
            stats = compute_glcm_statistics(p)

            for sname, sval in zip(stat_names, stats):
                features.append(sval)
                names.append(f"glcm_d{d}_a{angle}_{sname}")

    return np.array(features, dtype=np.float32), names


def extract_texture_features(
    image: np.ndarray,
    grid: Tuple[int, int] = (2, 2),
    n_levels: int = 16,
) -> Tuple[np.ndarray, List[str]]:
    """
    Combines Family B Texture features: Uniform LBP + GLCM statistics.
    Returns concatenated 1D feature vector and feature names.
    """
    lbp_vec, lbp_names = extract_lbp_features(image, grid=grid)
    glcm_vec, glcm_names = extract_glcm_features(image, n_levels=n_levels)

    combined_vec = np.concatenate([lbp_vec, glcm_vec])
    combined_names = lbp_names + glcm_names
    return combined_vec, combined_names
