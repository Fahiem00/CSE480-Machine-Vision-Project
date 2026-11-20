"""
Tests for Phase 1: Stratified split generation, leakage prevention, and dataset verification.
"""

import os
import unittest
import numpy as np

from src.data.dataset import OxfordPetDataset, ID_TO_BREED, ID_TO_SPECIES
from src.data.splits import (
    create_stratified_splits,
    load_split,
    verify_splits,
    parse_annotation_file,
)


class TestPhase1Splits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset_dir = "Dataset/oxford-iiit-pet"
        cls.splits_dir = "splits"
        # Generate splits deterministically
        cls.summary = create_stratified_splits(
            dataset_dir=cls.dataset_dir,
            output_dir=cls.splits_dir,
            val_ratio=0.2,
            seed=42,
        )

    def test_directory_structure(self):
        """Verify all required project directories exist."""
        required_dirs = [
            "src",
            "tests",
            "features",
            "results",
            "notebooks",
            "report",
            "splits",
        ]
        for d in required_dirs:
            self.assertTrue(os.path.isdir(d), f"Required directory {d} missing.")

    def test_split_sizes(self):
        """Verify TRAIN=2944, VAL=736, TEST=3669, and TOTAL=7349."""
        train_items = load_split("train", self.dataset_dir, self.splits_dir)
        val_items = load_split("val", self.dataset_dir, self.splits_dir)
        test_items = load_split("test", self.dataset_dir, self.splits_dir)

        self.assertEqual(len(train_items), 2944, "TRAIN count must be 2944 (80% of trainval).")
        self.assertEqual(len(val_items), 736, "VAL count must be 736 (20% of trainval).")
        self.assertEqual(len(test_items), 3669, "TEST count must be 3669 (official test).")
        self.assertEqual(
            len(train_items) + len(val_items) + len(test_items),
            7349,
            "Total images across all splits must equal 7349.",
        )

    def test_zero_leakage_and_mutual_exclusion(self):
        """Verify that TRAIN, VAL, and TEST are strictly pairwise disjoint."""
        train_names = set(it["image_name"] for it in load_split("train", self.dataset_dir, self.splits_dir))
        val_names = set(it["image_name"] for it in load_split("val", self.dataset_dir, self.splits_dir))
        test_names = set(it["image_name"] for it in load_split("test", self.dataset_dir, self.splits_dir))

        self.assertEqual(len(train_names.intersection(val_names)), 0, "TRAIN and VAL must have zero overlap!")
        self.assertEqual(len(train_names.intersection(test_names)), 0, "TRAIN and TEST must have zero overlap!")
        self.assertEqual(len(val_names.intersection(test_names)), 0, "VAL and TEST must have zero overlap!")

    def test_matches_official_annotations(self):
        """Verify TRAIN + VAL exactly equals trainval.txt and TEST equals test.txt."""
        official_trainval = parse_annotation_file(os.path.join(self.dataset_dir, "annotations", "trainval.txt"))
        official_test = parse_annotation_file(os.path.join(self.dataset_dir, "annotations", "test.txt"))

        official_trainval_names = set(it["image_name"] for it in official_trainval)
        official_test_names = set(it["image_name"] for it in official_test)

        train_names = set(it["image_name"] for it in load_split("train", self.dataset_dir, self.splits_dir))
        val_names = set(it["image_name"] for it in load_split("val", self.dataset_dir, self.splits_dir))
        test_names = set(it["image_name"] for it in load_split("test", self.dataset_dir, self.splits_dir))

        self.assertEqual(train_names.union(val_names), official_trainval_names)
        self.assertEqual(test_names, official_test_names)

    def test_stratification_balance(self):
        """Verify all 37 classes are represented in both TRAIN and VAL with ~80/20 ratio."""
        train_items = load_split("train", self.dataset_dir, self.splits_dir)
        val_items = load_split("val", self.dataset_dir, self.splits_dir)

        train_counts = {cid: 0 for cid in range(1, 38)}
        val_counts = {cid: 0 for cid in range(1, 38)}

        for it in train_items:
            train_counts[it["class_id"]] += 1
        for it in val_items:
            val_counts[it["class_id"]] += 1

        for cid in range(1, 38):
            t_cnt = train_counts[cid]
            v_cnt = val_counts[cid]
            total_cls = t_cnt + v_cnt
            self.assertGreater(t_cnt, 0, f"Class {cid} has 0 training samples.")
            self.assertGreater(v_cnt, 0, f"Class {cid} has 0 validation samples.")
            expected_val = int(round(total_cls * 0.2))
            self.assertEqual(
                v_cnt,
                expected_val,
                f"Class {cid} validation count mismatch: got {v_cnt}, expected {expected_val}",
            )

    def test_split_determinism(self):
        """Verify that recreating splits with seed=42 yields identical results."""
        import tempfile
        import shutil

        temp_dir = tempfile.mkdtemp()
        try:
            create_stratified_splits(
                dataset_dir=self.dataset_dir,
                output_dir=temp_dir,
                val_ratio=0.2,
                seed=42,
            )
            orig_train = load_split("train", self.dataset_dir, self.splits_dir)
            temp_train = load_split("train", self.dataset_dir, temp_dir)
            self.assertEqual(
                [x["image_name"] for x in orig_train],
                [x["image_name"] for x in temp_train],
                "Split reproduction must be identical for the same seed.",
            )
        finally:
            shutil.rmtree(temp_dir)

    def test_file_integrity_and_loading(self):
        """Verify dataset loader successfully loads samples, images, and trimaps."""
        dataset = OxfordPetDataset(self.dataset_dir)
        self.assertEqual(len(dataset), 7349)

        # Test loading first sample
        item0 = dataset[0]
        img = dataset.load_image(0)
        trimap = dataset.load_trimap(0)

        self.assertIsInstance(img, np.ndarray)
        self.assertEqual(img.dtype, np.uint8)
        self.assertEqual(len(img.shape), 3)
        self.assertEqual(img.shape[2], 3, "Image must have 3 color channels (RGB).")

        self.assertIsInstance(trimap, np.ndarray)
        self.assertEqual(trimap.dtype, np.uint8)
        self.assertEqual(len(trimap.shape), 2)
        self.assertEqual(img.shape[:2], trimap.shape[:2], "Image and trimap spatial dimensions must match.")

        unique_trimap_vals = set(np.unique(trimap))
        self.assertTrue(
            unique_trimap_vals.issubset({1, 2, 3}),
            f"Trimap contains unexpected values: {unique_trimap_vals}",
        )


if __name__ == "__main__":
    unittest.main()
