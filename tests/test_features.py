"""
Unit tests for scratch handcrafted feature descriptors:
Family A (Color statistics), Family B (Texture: LBP and GLCM), Family C (Gradients: HOG and Pooled HOG).
"""

import unittest
import numpy as np

from src.features.color import extract_color_features, compute_channel_moments
from src.features.texture import (
    extract_lbp_features,
    extract_glcm_features,
    extract_texture_features,
    compute_glcm,
    compute_glcm_statistics,
    LBP_UNIFORM_LUT,
)
from src.features.gradients import (
    compute_gradients,
    compute_cell_histograms,
    normalize_blocks,
    extract_hog_features,
    extract_pooled_hog_features,
)
from src.features import extract_all_handcrafted
from src.data.dataset import OxfordPetDataset


class TestHandcraftedFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = OxfordPetDataset("Dataset/oxford-iiit-pet")
        # Load sample image and resize to 96x96 for fast deterministic test execution
        from src.preprocessing.resize import resize_image
        raw_img = cls.dataset.load_image(0)
        cls.sample_img = resize_image(raw_img, (96, 96))

    def test_family_a_color_statistics(self):
        """Verify Family A feature vector dimension, finite values, and moments."""
        feat_vec, feat_names = extract_color_features(self.sample_img, n_rgb_bins=16, n_hue_bins=16)

        # Expected dimensions:
        # Moments: 6 channels (RGB + HSV) x 4 moments = 24
        # RGB Histograms: 3 channels x 16 bins = 48
        # Hue Histogram: 16 bins = 16
        # Total = 24 + 48 + 16 = 88
        self.assertEqual(len(feat_vec), 88)
        self.assertEqual(len(feat_names), 88)
        self.assertTrue(np.all(np.isfinite(feat_vec)), "Family A contains non-finite values.")

        # Moments check on synthetic channel
        ch = np.array([[10, 20], [30, 40]], dtype=np.float32)
        m, s, sk, kt = compute_channel_moments(ch)
        self.assertAlmostEqual(m, 25.0)
        self.assertAlmostEqual(s, float(np.std(ch)), places=4)

    def test_family_b_uniform_lbp_lut(self):
        """Verify Uniform LBP lookup table has exactly 58 uniform values and 1 non-uniform."""
        unique_bins = np.unique(LBP_UNIFORM_LUT)
        self.assertEqual(len(unique_bins), 59)
        self.assertEqual(int(unique_bins.min()), 0)
        self.assertEqual(int(unique_bins.max()), 58)

    def test_family_b_texture(self):
        """Verify Family B Uniform LBP and GLCM features."""
        # LBP features: 59 global + (2x2 cells x 59) = 59 + 236 = 295
        lbp_vec, lbp_names = extract_lbp_features(self.sample_img, grid=(2, 2))
        self.assertEqual(len(lbp_vec), 295)
        self.assertEqual(len(lbp_names), 295)
        self.assertTrue(np.all(np.isfinite(lbp_vec)))

        # GLCM features: 2 distances x 4 angles x 5 stats = 40
        glcm_vec, glcm_names = extract_glcm_features(self.sample_img, n_levels=16, distances=(1, 2), angles=(0, 45, 90, 135))
        self.assertEqual(len(glcm_vec), 40)
        self.assertEqual(len(glcm_names), 40)
        self.assertTrue(np.all(np.isfinite(glcm_vec)))

        # Total Family B
        tex_vec, tex_names = extract_texture_features(self.sample_img, grid=(2, 2), n_levels=16)
        self.assertEqual(len(tex_vec), 335)
        self.assertEqual(len(tex_names), 335)

    def test_glcm_matrix_properties(self):
        """Verify GLCM co-occurrence matrix is symmetric and sums to 1.0."""
        quant = np.random.randint(0, 16, (32, 32))
        p = compute_glcm(quant, dy=0, dx=1, n_levels=16)
        self.assertEqual(p.shape, (16, 16))
        self.assertAlmostEqual(float(p.sum()), 1.0, places=5)
        # Symmetry check: P(i, j) == P(j, i)
        self.assertTrue(np.allclose(p, p.T))

        contrast, homogeneity, energy, correlation, entropy = compute_glcm_statistics(p)
        self.assertGreaterEqual(contrast, 0.0)
        self.assertGreaterEqual(homogeneity, 0.0)
        self.assertLessEqual(homogeneity, 1.0 + 1e-6)
        self.assertGreaterEqual(energy, 0.0)
        self.assertLessEqual(energy, 1.0 + 1e-6)
        self.assertGreaterEqual(correlation, -1.0 - 1e-6)
        self.assertLessEqual(correlation, 1.0 + 1e-6)
        self.assertGreaterEqual(entropy, 0.0)

    def test_family_c_hog_and_pooled_hog(self):
        """Verify Family C HOG with block normalisation and pooled HOG."""
        # Gradients
        from src.preprocessing.normalization import rgb_to_gray
        gray = rgb_to_gray(self.sample_img)
        mag, ori = compute_gradients(gray)
        self.assertEqual(mag.shape, gray.shape)
        self.assertEqual(ori.shape, gray.shape)
        self.assertTrue(np.all((ori >= 0.0) & (ori < 180.0)))

        # Standard HOG at 96x96 with cell_size=16:
        # 6x6 cells -> 5x5 blocks = 25 blocks x (2x2 cells x 9 bins) = 900 features
        hog_vec, hog_names = extract_hog_features(self.sample_img, cell_size=16, block_size=2, n_bins=9)
        self.assertEqual(len(hog_vec), 900)
        self.assertEqual(len(hog_names), 900)
        self.assertTrue(np.all(np.isfinite(hog_vec)))
        # Block values should be clipped <= 0.2 prior to second L2 re-norm
        self.assertLessEqual(float(hog_vec.max()), 1.0)

        # Pooled HOG: 9 global + (4 quadrants x 9) + 9 max-cell = 54 features
        phog_vec, phog_names = extract_pooled_hog_features(self.sample_img, cell_size=16, n_bins=9)
        self.assertEqual(len(phog_vec), 54)
        self.assertEqual(len(phog_names), 54)
        self.assertTrue(np.all(np.isfinite(phog_vec)))

    def test_extract_all_handcrafted(self):
        """Verify combined extraction of all handcrafted feature families."""
        all_vec, all_names = extract_all_handcrafted(self.sample_img, cell_size=16)
        expected_len = 88 + 335 + 900 + 54  # 1377
        self.assertEqual(len(all_vec), expected_len)
        self.assertEqual(len(all_names), expected_len)
        self.assertTrue(np.all(np.isfinite(all_vec)))


if __name__ == "__main__":
    unittest.main()
