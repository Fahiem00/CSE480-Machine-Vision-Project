"""
Unit tests for scratch 1-NN and K-NN classifiers, StandardScaler, and distance metrics.
"""

import unittest
import numpy as np

from src.models.knn import (
    StandardScaler,
    ScratchKNNClassifier,
    compute_pairwise_distances,
)
from src.evaluation.metrics import (
    compute_accuracy,
    compute_confusion_matrix,
    compute_macro_f1,
)


class TestScratchKNN(unittest.TestCase):
    def setUp(self):
        # Deterministic toy dataset with 3 classes
        np.random.seed(42)
        # Class 1: centered at [0, 0]
        c1 = np.random.randn(20, 4) * 0.5 + np.array([0, 0, 0, 0])
        # Class 2: centered at [5, 5]
        c2 = np.random.randn(20, 4) * 0.5 + np.array([5, 5, 5, 5])
        # Class 3: centered at [-5, 5]
        c3 = np.random.randn(20, 4) * 0.5 + np.array([-5, 5, -5, 5])

        self.X_train = np.vstack([c1[:15], c2[:15], c3[:15]])
        self.y_train = np.array([1] * 15 + [2] * 15 + [3] * 15)

        self.X_val = np.vstack([c1[15:], c2[15:], c3[15:]])
        self.y_val = np.array([1] * 5 + [2] * 5 + [3] * 5)

    def test_standard_scaler(self):
        """Verify StandardScaler zero mean and unit variance transformation."""
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(self.X_train)

        self.assertTrue(np.allclose(np.mean(X_scaled, axis=0), 0.0, atol=1e-5))
        self.assertTrue(np.allclose(np.std(X_scaled, axis=0), 1.0, atol=1e-5))

        # Transform unseen validation data using TRAIN mean and std
        X_val_scaled = scaler.transform(self.X_val)
        self.assertEqual(X_val_scaled.shape, self.X_val.shape)

    def test_distance_metrics(self):
        """Verify Euclidean and Cosine distances."""
        # Self-distance must be zero
        d_euc_self = compute_pairwise_distances(self.X_val, self.X_val, metric="euclidean")
        self.assertTrue(np.allclose(np.diag(d_euc_self), 0.0, atol=1e-5))

        d_cos_self = compute_pairwise_distances(self.X_val, self.X_val, metric="cosine")
        self.assertTrue(np.allclose(np.diag(d_cos_self), 0.0, atol=1e-5))

        # Check shapes
        d_euc = compute_pairwise_distances(self.X_val, self.X_train, metric="euclidean")
        self.assertEqual(d_euc.shape, (len(self.X_val), len(self.X_train)))
        self.assertTrue(np.all(d_euc >= 0.0))

        d_cos = compute_pairwise_distances(self.X_val, self.X_train, metric="cosine")
        self.assertEqual(d_cos.shape, (len(self.X_val), len(self.X_train)))
        self.assertTrue(np.all(d_cos >= 0.0))

    def test_1nn_classifier(self):
        """Verify 1-NN classifies well-separated clusters with 100% accuracy."""
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(self.X_train)
        X_v = scaler.transform(self.X_val)

        knn = ScratchKNNClassifier(n_neighbors=1, metric="euclidean")
        knn.fit(X_tr, self.y_train)
        acc = knn.score(X_v, self.y_val)
        self.assertEqual(acc, 1.0, "1-NN should achieve 100% on linearly separable toy clusters.")

    def test_knn_majority_and_tie_breaking(self):
        """
        Verify K-NN majority vote and test tie-breaking by nearest neighbour.
        Constructed case:
        Query at x=0.
        Neighbors sorted by distance:
          neighbor 1: dist=1.0, class=2
          neighbor 2: dist=2.0, class=1
          neighbor 3: dist=3.0, class=1
          neighbor 4: dist=4.0, class=2
        With K=4:
          Votes: class 1 has 2 votes, class 2 has 2 votes.
          Tie between class 1 and class 2.
          Tie-breaking rule: nearest neighbor among tied classes wins -> neighbor 1 (class 2) is closest!
          Predicted class MUST be 2.
        """
        X_train_tie = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
        y_train_tie = np.array([2, 1, 1, 2], dtype=np.int64)

        knn = ScratchKNNClassifier(n_neighbors=4, metric="euclidean")
        knn.fit(X_train_tie, y_train_tie)

        query = np.array([[0.0]], dtype=np.float32)
        pred = knn.predict(query, k=4)
        self.assertEqual(pred[0], 2, "Tie-break failed: nearest neighbor (class 2) should have won.")

    def test_evaluation_metrics(self):
        """Verify accuracy, confusion matrix, and macro-F1 calculations."""
        y_true = np.array([1, 1, 2, 2, 3])
        y_pred = np.array([1, 2, 2, 2, 3])

        acc = compute_accuracy(y_true, y_pred)
        self.assertAlmostEqual(acc, 4.0 / 5.0)

        cm = compute_confusion_matrix(y_true, y_pred, num_classes=3, one_indexed=True)
        # Class 1: 1 TP, 1 FN (predicted as 2)
        # Class 2: 2 TP, 1 FP (from class 1)
        # Class 3: 1 TP, 0 FP, 0 FN
        self.assertEqual(cm[0, 0], 1)
        self.assertEqual(cm[0, 1], 1)
        self.assertEqual(cm[1, 1], 2)
        self.assertEqual(cm[2, 2], 1)

        f1 = compute_macro_f1(y_true, y_pred, num_classes=3, one_indexed=True)
        # F1_1 = 2 * (1/1 * 1/2) / (1/1 + 1/2) = 2/3
        # F1_2 = 2 * (2/3 * 2/2) / (2/3 + 2/2) = 4/5
        # F1_3 = 1.0
        # Macro-F1 = (2/3 + 4/5 + 1.0) / 3 = 37/45 ~= 0.8222
        expected_f1 = (2.0 / 3.0 + 4.0 / 5.0 + 1.0) / 3.0
        self.assertAlmostEqual(f1, expected_f1, places=4)


if __name__ == "__main__":
    unittest.main()
