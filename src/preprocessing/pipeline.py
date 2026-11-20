"""
Configurable Preprocessing Pipeline.
Chains resizing, filtering, contrast enhancement, and intensity normalization.
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from .filters import mean_filter, gaussian_filter, median_filter
from .contrast import contrast_stretching, histogram_equalization
from .normalization import min_max_normalize, z_score_normalize
from .resize import resize_image


class PreprocessingPipeline:
    """
    Modular preprocessing pipeline.
    Allows systematic ablation of each step:
      1. Resizing (128x128, 96x96, 64x64)
      2. Filtering (none, mean, gaussian, median)
      3. Contrast enhancement (none, stretching, equalization)
      4. Intensity normalization (none, min_max, z_score)
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (128, 128),
        filter_type: Optional[str] = None,
        filter_kernel_size: int = 3,
        filter_sigma: float = 1.0,
        contrast_type: Optional[str] = None,
        normalize_type: Optional[str] = None,
    ):
        self.target_size = target_size
        self.filter_type = filter_type.lower() if filter_type else None
        self.filter_kernel_size = filter_kernel_size
        self.filter_sigma = filter_sigma
        self.contrast_type = contrast_type.lower() if contrast_type else None
        self.normalize_type = normalize_type.lower() if normalize_type else None

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.process(image)

    def process(self, image: np.ndarray) -> np.ndarray:
        """Applies configured preprocessing transformations in standard order."""
        # Step 1: Resizing
        out = resize_image(image, target_size=self.target_size)

        # Step 2: Filtering
        if self.filter_type == "mean":
            out = mean_filter(out, kernel_size=self.filter_kernel_size)
        elif self.filter_type == "gaussian":
            out = gaussian_filter(out, kernel_size=self.filter_kernel_size, sigma=self.filter_sigma)
        elif self.filter_type == "median":
            out = median_filter(out, kernel_size=self.filter_kernel_size)

        # Step 3: Contrast Enhancement
        if self.contrast_type == "equalization":
            out = histogram_equalization(out)
        elif self.contrast_type == "stretching":
            out = contrast_stretching(out)

        # Step 4: Intensity Normalization
        if self.normalize_type == "min_max":
            out = min_max_normalize(out)
        elif self.normalize_type == "z_score":
            out = z_score_normalize(out)

        return out

    def get_config(self) -> Dict[str, Any]:
        return {
            "target_size": self.target_size,
            "filter_type": self.filter_type,
            "filter_kernel_size": self.filter_kernel_size,
            "filter_sigma": self.filter_sigma,
            "contrast_type": self.contrast_type,
            "normalize_type": self.normalize_type,
        }
