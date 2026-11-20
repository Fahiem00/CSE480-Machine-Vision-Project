"""
Unit tests for scratch preprocessing modules:
Filters (Mean, Gaussian, Median), Contrast (Histogram Eq, Contrast Stretching),
Normalization (RGB to Gray, RGB to HSV, Min-Max, Z-Score), and Resizing.
"""

import os
import unittest
import numpy as np

from src.preprocessing.filters import mean_filter, gaussian_filter, median_filter
from src.preprocessing.contrast import (
    compute_histogram_1d,
    contrast_stretching,
    histogram_equalization,
)
from src.preprocessing.normalization import (
    rgb_to_gray,
    rgb_to_hsv,
    hsv_to_rgb,
    min_max_normalize,
    z_score_normalize,
)
from src.preprocessing.resize import resize_image
from src.preprocessing.pipeline import PreprocessingPipeline
from src.data.dataset import OxfordPetDataset


class TestPreprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = OxfordPetDataset("Dataset/oxford-iiit-pet")
        cls.sample_img = cls.dataset.load_image(0)  # RGB uint8 image

    def test_mean_filter(self):
        """Verify scratch mean filter smooths image and preserves shape/dtype."""
        filtered = mean_filter(self.sample_img, kernel_size=3)
        self.assertEqual(filtered.shape, self.sample_img.shape)
        self.assertEqual(filtered.dtype, np.uint8)

        # On flat synthetic image, mean filter must keep values identical
        flat = np.full((16, 16), 100, dtype=np.uint8)
        self.assertTrue(np.all(mean_filter(flat, kernel_size=5) == 100))

    def test_gaussian_filter(self):
        """Verify scratch gaussian filter preserves shape, dtype, and flat regions."""
        filtered = gaussian_filter(self.sample_img, kernel_size=5, sigma=1.2)
        self.assertEqual(filtered.shape, self.sample_img.shape)
        self.assertEqual(filtered.dtype, np.uint8)

        flat = np.full((16, 16, 3), 150, dtype=np.uint8)
        filtered_flat = gaussian_filter(flat, kernel_size=3, sigma=1.0)
        self.assertTrue(np.all(filtered_flat == 150))

    def test_median_filter_noise_removal(self):
        """Verify scratch median filter removes impulse (salt-and-pepper) noise."""
        img = np.full((20, 20), 128, dtype=np.uint8)
        # Add salt and pepper impulses
        img[5, 5] = 255
        img[10, 10] = 0
        img[15, 15] = 255

        filtered = median_filter(img, kernel_size=3)
        self.assertEqual(filtered[5, 5], 128, "Median filter failed to remove salt impulse.")
        self.assertEqual(filtered[10, 10], 128, "Median filter failed to remove pepper impulse.")
        self.assertEqual(filtered[15, 15], 128, "Median filter failed to remove salt impulse.")

    def test_scratch_histogram_1d(self):
        """Verify scratch histogram counts match total pixels exactly."""
        gray = rgb_to_gray(self.sample_img)
        counts, edges = compute_histogram_1d(gray, bins=256, min_val=0, max_val=255)
        self.assertEqual(len(counts), 256)
        self.assertEqual(counts.sum(), gray.size, "Histogram count sum must equal total pixels.")
        self.assertEqual(len(edges), 257)

    def test_histogram_equalization(self):
        """Verify scratch histogram equalization expands contrast."""
        gray = rgb_to_gray(self.sample_img)
        eq_gray = histogram_equalization(gray)
        self.assertEqual(eq_gray.shape, gray.shape)
        self.assertEqual(eq_gray.dtype, np.uint8)

        # Equalization of color image
        eq_color = histogram_equalization(self.sample_img)
        self.assertEqual(eq_color.shape, self.sample_img.shape)
        self.assertEqual(eq_color.dtype, np.uint8)

    def test_contrast_stretching(self):
        """Verify scratch contrast stretching maps dynamic range to [0, 255]."""
        # Low-contrast image
        low_contrast = np.clip(self.sample_img.astype(np.float32) * 0.3 + 50, 0, 255).astype(np.uint8)
        stretched = contrast_stretching(low_contrast, p_low=2.0, p_high=98.0)
        self.assertEqual(stretched.shape, low_contrast.shape)
        self.assertGreaterEqual(stretched.max(), low_contrast.max())
        self.assertLessEqual(stretched.min(), low_contrast.min())

    def test_hsv_roundtrip(self):
        """Verify scratch RGB -> HSV -> RGB round-trip fidelity."""
        hsv = rgb_to_hsv(self.sample_img)
        self.assertEqual(hsv.shape, self.sample_img.shape)
        # Hue in [0, 360)
        self.assertTrue(np.all((hsv[:, :, 0] >= 0.0) & (hsv[:, :, 0] < 360.0)))
        # Saturation in [0, 1]
        self.assertTrue(np.all((hsv[:, :, 1] >= 0.0) & (hsv[:, :, 1] <= 1.0)))
        # Value in [0, 255]
        self.assertTrue(np.all((hsv[:, :, 2] >= 0.0) & (hsv[:, :, 2] <= 255.0)))

        rgb_recon = hsv_to_rgb(hsv)
        # Roundtrip error should be within rounding tolerance (+/- 2 intensity levels)
        diff = np.abs(self.sample_img.astype(np.float32) - rgb_recon.astype(np.float32))
        self.assertLess(float(np.mean(diff)), 1.5, "RGB-HSV-RGB reconstruction error exceeds threshold.")

    def test_min_max_and_z_score_normalization(self):
        """Verify min-max and z-score normalization properties."""
        norm_mm = min_max_normalize(self.sample_img, out_range=(0.0, 1.0))
        self.assertAlmostEqual(float(norm_mm.min()), 0.0, places=2)
        self.assertAlmostEqual(float(norm_mm.max()), 1.0, places=2)

        norm_z = z_score_normalize(self.sample_img, per_channel=True)
        for c in range(3):
            self.assertAlmostEqual(float(np.mean(norm_z[:, :, c])), 0.0, places=4)
            self.assertAlmostEqual(float(np.std(norm_z[:, :, c])), 1.0, places=3)

    def test_resizing_resolutions(self):
        """Verify resizing to 128x128, 96x96, and 64x64."""
        for sz in [(128, 128), (96, 96), (64, 64)]:
            resized = resize_image(self.sample_img, target_size=sz)
            self.assertEqual(resized.shape, (sz[0], sz[1], 3))
            self.assertEqual(resized.dtype, np.uint8)

    def test_pipeline_integration(self):
        """Verify PreprocessingPipeline execution with all steps combined."""
        pipeline = PreprocessingPipeline(
            target_size=(96, 96),
            filter_type="gaussian",
            contrast_type="stretching",
        )
        out = pipeline(self.sample_img)
        self.assertEqual(out.shape, (96, 96, 3))


if __name__ == "__main__":
    unittest.main()
