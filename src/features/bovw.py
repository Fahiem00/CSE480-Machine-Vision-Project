"""
Method 3: Bag of Visual Words (BoVW).
Local SIFT keypoint detection, K-Means visual vocabulary on TRAIN,
nearest-word vector quantization, and L1-normalized word histograms.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import cv2
from sklearn.cluster import MiniBatchKMeans

from ..preprocessing.normalization import rgb_to_gray
from ..preprocessing.resize import resize_image
from ..models.knn import ScratchKNNClassifier, StandardScaler


class BoVWExtractor:
    """
    Bag of Visual Words (BoVW) feature extractor.
    - SIFT keypoint descriptors (128-d).
    - Subsamples at most 200 keypoints per image.
    - Fits visual vocabulary with k-means strictly on TRAIN descriptors.
    - Quantizes image descriptors to vocabulary words.
    - L1-normalizes word frequency histograms.
    """

    def __init__(
        self,
        vocab_size: int = 200,
        max_keypoints_per_img: int = 200,
        target_size: Tuple[int, int] = (224, 224),
        seed: int = 42,
    ):
        self.vocab_size = vocab_size
        self.max_keypoints_per_img = max_keypoints_per_img
        self.target_size = target_size
        self.seed = seed
        self.sift = cv2.SIFT_create(nfeatures=max_keypoints_per_img)
        self.kmeans: Optional[MiniBatchKMeans] = None
        self.cluster_centers_: Optional[np.ndarray] = None

    def extract_sift_descriptors(self, image: np.ndarray) -> np.ndarray:
        """
        Extracts up to max_keypoints_per_img SIFT descriptors from image.
        Returns: (N_kps, 128) float32 array, or empty array (0, 128).
        """
        img_resized = resize_image(image, self.target_size)
        gray = rgb_to_gray(img_resized) if img_resized.ndim == 3 else img_resized
        gray_uint8 = np.clip(gray, 0, 255).astype(np.uint8)

        kps, descs = self.sift.detectAndCompute(gray_uint8, None)
        if descs is None or len(descs) == 0:
            return np.empty((0, 128), dtype=np.float32)

        # Cap at max_keypoints_per_img
        if len(descs) > self.max_keypoints_per_img:
            # Deterministic selection: top keypoints by response
            indices = np.argsort([-kp.response for kp in kps])[:self.max_keypoints_per_img]
            descs = descs[indices]

        return descs.astype(np.float32)

    def fit_vocabulary(
        self,
        train_descriptors: List[np.ndarray],
        verbose: bool = True,
    ) -> "BoVWExtractor":
        """
        Fits K-Means visual vocabulary strictly on pooled TRAIN descriptors.
        """
        valid_descs = [d for d in train_descriptors if len(d) > 0]
        if not valid_descs:
            raise ValueError("No descriptors provided to build visual vocabulary.")

        all_train_descs = np.vstack(valid_descs)
        if verbose:
            print(f"Building BoVW vocabulary (size={self.vocab_size}) from {len(all_train_descs)} TRAIN descriptors...")

        self.kmeans = MiniBatchKMeans(
            n_clusters=self.vocab_size,
            random_state=self.seed,
            batch_size=2048,
            max_iter=100,
            n_init=3,
        )
        self.kmeans.fit(all_train_descs)
        self.cluster_centers_ = self.kmeans.cluster_centers_.astype(np.float32)
        if verbose:
            print(f"BoVW vocabulary fitted successfully. Center shape: {self.cluster_centers_.shape}")
        return self

    def descriptors_to_histogram(self, descs: np.ndarray) -> np.ndarray:
        """
        Quantizes image descriptors to nearest visual words and returns L1-normalized histogram.
        """
        if self.cluster_centers_ is None:
            raise RuntimeError("Vocabulary must be fitted before computing histograms.")

        if len(descs) == 0:
            # Uniform fallback distribution if no keypoints were detected
            return np.full(self.vocab_size, 1.0 / self.vocab_size, dtype=np.float32)

        # Vectorized Euclidean distance to cluster centers: (N_descs, V)
        centers = self.cluster_centers_  # (V, 128)
        # ||d - c||^2 = ||d||^2 + ||c||^2 - 2 * d @ c.T
        d_norm2 = np.sum(descs ** 2, axis=1, keepdims=True)  # (N_descs, 1)
        c_norm2 = np.sum(centers ** 2, axis=1, keepdims=True).T  # (1, V)
        dists = d_norm2 + c_norm2 - 2.0 * np.dot(descs, centers.T)

        nearest_words = np.argmin(dists, axis=1)
        counts = np.bincount(nearest_words, minlength=self.vocab_size).astype(np.float32)

        # L1 normalisation: sum of word frequencies = 1.0
        hist_l1 = counts / (counts.sum() + 1e-7)
        return hist_l1

    def transform(self, descriptors_list: List[np.ndarray]) -> np.ndarray:
        """Transforms a list of image descriptor arrays into a (N, V) feature matrix."""
        hists = [self.descriptors_to_histogram(d) for d in descriptors_list]
        return np.vstack(hists).astype(np.float32)

    def get_feature_names(self) -> List[str]:
        return [f"bovw_word_{i}" for i in range(self.vocab_size)]


def tune_bovw_vocabulary_size(
    train_descriptors: List[np.ndarray],
    y_train: np.ndarray,
    val_descriptors: List[np.ndarray],
    y_val: np.ndarray,
    vocab_candidates: Tuple[int, ...] = (100, 200, 500),
    seed: int = 42,
) -> Tuple[int, Dict[int, float], BoVWExtractor]:
    """
    Evaluates visual vocabulary sizes from {100, 200, 500} on VAL using 1-NN accuracy.
    Returns: (best_vocab_size, accuracy_dict, best_fitted_extractor).
    """
    results: Dict[int, float] = {}
    best_size = vocab_candidates[0]
    best_acc = -1.0
    best_extractor: Optional[BoVWExtractor] = None

    for V in vocab_candidates:
        extractor = BoVWExtractor(vocab_size=V, seed=seed)
        extractor.fit_vocabulary(train_descriptors, verbose=False)

        X_train_bovw = extractor.transform(train_descriptors)
        X_val_bovw = extractor.transform(val_descriptors)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_bovw)
        X_val_scaled = scaler.transform(X_val_bovw)

        knn = ScratchKNNClassifier(n_neighbors=1, metric="euclidean")
        knn.fit(X_train_scaled, y_train)
        acc = knn.score(X_val_scaled, y_val) * 100.0

        results[V] = acc
        print(f"BoVW Vocab Size {V}: 1-NN VAL Accuracy = {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            best_size = V
            best_extractor = extractor

    print(f"--> Best BoVW Vocabulary Size selected on VAL: {best_size} ({best_acc:.2f}%)")
    return best_size, results, best_extractor
