"""
Unit tests for Milestone 1 Methods 2 & 3:
Transformer Backbone, Bag of Visual Words (BoVW), Feature Dictionary, and mRMR selection.
"""

import os
import tempfile
import unittest
import numpy as np

from src.features.transformer import TransformerBackboneExtractor
from src.features.bovw import BoVWExtractor
from src.features.dictionary import FeatureDictionaryBuilder, save_cached_matrix, load_cached_matrix
from src.selection.mrmr import run_mrmr_selection


class TestMilestone1Methods(unittest.TestCase):
    def test_transformer_backbone(self):
        """Verify Swin-T extracts 768-d feature representation without classification head."""
        extractor = TransformerBackboneExtractor()
        # Synthetic RGB image
        img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        feat = extractor.extract_single(img)

        self.assertEqual(feat.shape, (768,))
        self.assertTrue(np.all(np.isfinite(feat)))
        self.assertEqual(len(extractor.get_feature_names()), 768)

    def test_bovw_extractor(self):
        """Verify SIFT detection, K-means visual vocabulary, and L1-normalized histograms."""
        extractor = BoVWExtractor(vocab_size=20, max_keypoints_per_img=50)

        # Generate textured images with corner patterns (checkerboard)
        y, x = np.ogrid[:100, :100]
        cb1 = (((x // 10) + (y // 10)) % 2 == 0).astype(np.uint8) * 255
        img1 = np.stack([cb1, cb1, cb1], axis=2)

        cb2 = (((x // 15) + (y // 15)) % 2 == 0).astype(np.uint8) * 255
        img2 = np.stack([cb2, cb2, cb2], axis=2)

        d1 = extractor.extract_sift_descriptors(img1)
        d2 = extractor.extract_sift_descriptors(img2)

        self.assertGreater(len(d1), 0, "SIFT should detect keypoints on striped pattern.")
        self.assertGreater(len(d2), 0, "SIFT should detect keypoints on striped pattern.")
        self.assertEqual(d1.shape[1], 128)

        # Fit visual vocabulary
        extractor.fit_vocabulary([d1, d2], verbose=False)
        self.assertEqual(extractor.cluster_centers_.shape, (20, 128))

        # Quantize to word histogram
        h1 = extractor.descriptors_to_histogram(d1)
        self.assertEqual(h1.shape, (20,))
        self.assertAlmostEqual(float(h1.sum()), 1.0, places=4, msg="BoVW histogram must be L1-normalized.")

    def test_feature_dictionary_builder(self):
        """Verify schema compliance of FeatureDictionaryBuilder and matrix serialization."""
        builder = FeatureDictionaryBuilder()
        builder.add_column(
            name="feat_test_0",
            method="Handcrafted (Family A: Color)",
            how_computed="Mean across R channel",
            preprocessing_used="Resizing 128x128",
            resolution="128x128",
        )
        d = builder.to_dict()
        self.assertEqual(d["total_features"], 1)
        self.assertEqual(d["columns"][0]["name"], "feat_test_0")

        # Test matrix save and load
        with tempfile.TemporaryDirectory() as tmp_dir:
            X = np.random.randn(10, 5).astype(np.float32)
            y = np.arange(10)
            names = [f"img_{i}" for i in range(10)]
            save_cached_matrix("test_mod", "train", X, y, names, output_dir=tmp_dir)

            X_l, y_l, names_l = load_cached_matrix("test_mod", "train", output_dir=tmp_dir)
            self.assertTrue(np.allclose(X, X_l))
            self.assertTrue(np.all(y == y_l))
            self.assertEqual(names, names_l)

    def test_mrmr_selection(self):
        """Verify mRMR selects informative features from a synthetic classification dataset."""
        np.random.seed(42)
        N = 50
        # Informative features
        y = np.random.choice([0, 1], size=N)
        f_info = y * 2.5 + np.random.randn(N) * 0.2
        f_rand = np.random.randn(N)

        X = np.column_stack([f_info, f_rand])
        names = ["informative_feature", "random_noise_feature"]

        sel_names, sel_indices, elapsed = run_mrmr_selection(X, y, names, max_k=1)
        self.assertEqual(sel_names[0], "informative_feature", "mRMR should select the informative feature first.")
        self.assertEqual(sel_indices[0], 0)
        self.assertGreater(elapsed, 0.0)


if __name__ == "__main__":
    unittest.main()
