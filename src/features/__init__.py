"""
Feature extraction module for Milestone 1.
"""

from typing import Dict, List, Tuple
import numpy as np

from .color import extract_color_features
from .texture import extract_lbp_features, extract_glcm_features, extract_texture_features
from .gradients import extract_hog_features, extract_pooled_hog_features


def extract_all_handcrafted(
    image: np.ndarray,
    cell_size: int = 16,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts all Handcrafted Features:
    - Family A: Color statistics (RGB & HSV moments, RGB hist, Hue hist)
    - Family B: Texture (Uniform LBP global & grid, GLCM statistics)
    - Family C: Gradients (Standard HOG with block norm, Pooled HOG)
    
    Returns:
        concatenated feature vector and feature names.
    """
    col_vec, col_names = extract_color_features(image)
    tex_vec, tex_names = extract_texture_features(image)
    hog_vec, hog_names = extract_hog_features(image, cell_size=cell_size)
    phog_vec, phog_names = extract_pooled_hog_features(image, cell_size=cell_size)

    all_vec = np.concatenate([col_vec, tex_vec, hog_vec, phog_vec])
    all_names = col_names + tex_names + hog_names + phog_names
    return all_vec, all_names


__all__ = [
    "extract_color_features",
    "extract_lbp_features",
    "extract_glcm_features",
    "extract_texture_features",
    "extract_hog_features",
    "extract_pooled_hog_features",
    "extract_all_handcrafted",
]
