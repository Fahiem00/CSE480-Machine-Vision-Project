"""
Nearest-Neighbour Classifiers implemented from scratch using pure NumPy.
No scikit-learn neighbours used.

Includes:
1. Scratch StandardScaler (fitted strictly on TRAIN).
2. Vectorized distance computations: Euclidean and Cosine distances.
3. 1-NN: Closest training image under Euclidean distance.
4. K-NN: Majority vote over K nearest training images, with ties broken by the nearest neighbour.
5. Grid search over K in {3, 5, 9, 15} and distance in {Euclidean, cosine}.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np


class StandardScaler:
    """
    Standardizes features by removing the mean and scaling to unit variance.
    Must be fitted strictly on TRAIN data to prevent data leakage.
    """

    def __init__(self, eps: float = 1e-7):
        self.eps = eps
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        # Avoid division by zero for constant features
        std[std < self.eps] = 1.0
        self.scale_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform.")
        X = np.asarray(X, dtype=np.float64)
        return ((X - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def compute_pairwise_distances(
    X_query: np.ndarray,
    X_train: np.ndarray,
    metric: str = "euclidean",
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Computes pairwise distance matrix between query samples and training samples.
    Computation is vectorized over training samples (and query samples where feasible).
    Uses float64 intermediate accumulation for numerical precision.
    
    Args:
        X_query: Query matrix of shape (N_query, D).
        X_train: Training matrix of shape (N_train, D).
        metric: 'euclidean' or 'cosine'.
        
    Returns:
        dist_matrix: (N_query, N_train) float32 distance matrix.
    """
    Q = np.asarray(X_query, dtype=np.float64)
    T = np.asarray(X_train, dtype=np.float64)

    metric = metric.lower()
    if metric == "euclidean":
        # Vectorized expansion: ||q - t||^2 = ||q||^2 + ||t||^2 - 2 * q @ t.T
        q_norm2 = np.sum(Q ** 2, axis=1, keepdims=True)  # (N_query, 1)
        t_norm2 = np.sum(T ** 2, axis=1, keepdims=True).T  # (1, N_train)
        d2 = q_norm2 + t_norm2 - 2.0 * np.dot(Q, T.T)
        # Numerical stability: distances must be non-negative
        d2 = np.maximum(d2, 0.0)
        return np.sqrt(d2).astype(np.float32)

    elif metric == "cosine":
        # Cosine distance: 1 - (Q @ T.T) / (||Q|| * ||T||)
        q_norm = np.linalg.norm(Q, axis=1, keepdims=True)
        t_norm = np.linalg.norm(T, axis=1, keepdims=True).T
        q_norm = np.maximum(q_norm, eps)
        t_norm = np.maximum(t_norm, eps)

        cos_sim = np.dot(Q, T.T) / (q_norm * t_norm)
        cos_dist = 1.0 - cos_sim
        return np.clip(cos_dist, 0.0, 2.0).astype(np.float32)

    else:
        raise ValueError(f"Unsupported distance metric '{metric}'. Expected 'euclidean' or 'cosine'.")


class ScratchKNNClassifier:
    """
    K-Nearest Neighbours Classifier implemented from scratch in pure NumPy.
    
    - 1-NN: Closest training image under Euclidean distance.
    - K-NN: Majority vote over K nearest training images.
    - Tie-breaking: Broken by the nearest neighbour among the tied candidate classes.
    """

    def __init__(
        self,
        n_neighbors: int = 1,
        metric: str = "euclidean",
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric.lower()
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "ScratchKNNClassifier":
        """Stores standardized training data and labels."""
        self.X_train_ = np.asarray(X_train, dtype=np.float32)
        self.y_train_ = np.asarray(y_train, dtype=np.int64)
        return self

    def predict(
        self,
        X_test: np.ndarray,
        k: Optional[int] = None,
        metric: Optional[str] = None,
        batch_size: int = 500,
    ) -> np.ndarray:
        """
        Predicts labels for X_test samples.
        """
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Model must be fitted before predict.")

        k = self.n_neighbors if k is None else k
        metric = self.metric if metric is None else metric.lower()

        N_test = len(X_test)
        predictions = np.empty(N_test, dtype=np.int64)

        # Process in batches for efficient cache and memory usage
        for i_start in range(0, N_test, batch_size):
            i_end = min(i_start + batch_size, N_test)
            X_batch = X_test[i_start:i_end]

            # Pairwise distance matrix: (batch_size, N_train)
            dists = compute_pairwise_distances(X_batch, self.X_train_, metric=metric)

            # Find K smallest distances per query sample
            if k == 1:
                nearest_indices = np.argmin(dists, axis=1)
                predictions[i_start:i_end] = self.y_train_[nearest_indices]
            else:
                # Top-K neighbor indices sorted by distance
                topk_indices = np.argsort(dists, axis=1)[:, :k]

                for row_idx, neighbor_idxs in enumerate(topk_indices):
                    neighbor_labels = self.y_train_[neighbor_idxs]

                    # Count votes for each label
                    unique_labels, counts = np.unique(neighbor_labels, return_counts=True)
                    max_count = np.max(counts)
                    candidate_labels = unique_labels[counts == max_count]

                    if len(candidate_labels) == 1:
                        # Clear majority winner
                        predictions[i_start + row_idx] = candidate_labels[0]
                    else:
                        # Tie-breaking rule: pick the candidate label whose representative
                        # is closest to the query (first appearance in neighbor_labels)
                        for n_lbl in neighbor_labels:
                            if n_lbl in candidate_labels:
                                predictions[i_start + row_idx] = n_lbl
                                break

        return predictions

    def score(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        k: Optional[int] = None,
        metric: Optional[str] = None,
    ) -> float:
        """Computes classification accuracy."""
        preds = self.predict(X_test, k=k, metric=metric)
        return float(np.mean(preds == np.asarray(y_test, dtype=np.int64)))
