"""
Extended Visualization utilities for Milestone 1:
- VAL accuracy vs K curves (Figure 1.4)
- VAL accuracy vs mRMR k (Figure 1.5)
- Confusion matrices heatmap (Figure 1.6)
- Example images with HOG, LBP, and keypoint visualisations (Figure 1.7)
"""

import os
from typing import Any, Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import cv2

from ..preprocessing.normalization import rgb_to_gray
from ..preprocessing.resize import resize_image
from ..features.texture import compute_lbp_image
from ..features.gradients import compute_gradients


def plot_val_accuracy_vs_k(
    knn_grid_results: Dict[str, Dict[str, List[Tuple[int, float]]]],
    save_path: str = "results/figures/fig_1_4_val_accuracy_vs_k.png",
) -> None:
    """
    Plots VAL accuracy versus K for Euclidean vs Cosine distances across feature sets.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    n_sets = len(knn_grid_results)
    ncols = 3
    nrows = (n_sets + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows), sharey=False)
    axes = np.array(axes).reshape(nrows, ncols)
    fig.suptitle("Validation Accuracy vs. K (Euclidean vs. Cosine Distance)", fontsize=16, y=0.99)

    for idx, (fset_name, metrics_dict) in enumerate(knn_grid_results.items()):
        r = idx // ncols
        c = idx % ncols
        ax = axes[r, c]

        euc_pts = metrics_dict.get("euclidean", [])
        cos_pts = metrics_dict.get("cosine", [])

        if euc_pts:
            k_vals_e, acc_vals_e = zip(*euc_pts)
            ax.plot(k_vals_e, [a * 100.0 for a in acc_vals_e], marker="o", color="#1f77b4", label="Euclidean", linewidth=2)
        if cos_pts:
            k_vals_c, acc_vals_c = zip(*cos_pts)
            ax.plot(k_vals_c, [a * 100.0 for a in acc_vals_c], marker="s", color="#ff7f0e", linestyle="--", label="Cosine", linewidth=2)

        ax.set_title(fset_name, fontsize=12, fontweight="bold")
        ax.set_xlabel("K Nearest Neighbors")
        ax.set_ylabel("VAL Accuracy (%)")
        ax.set_xticks([3, 5, 9, 15])
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=9)

    # Hide unused subplots
    for idx in range(n_sets, nrows * ncols):
        r = idx // ncols
        c = idx % ncols
        axes[r, c].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_mrmr_accuracy_vs_k(
    k_vals: List[int],
    val_accuracies: List[float],
    test_accuracies: Optional[List[float]] = None,
    save_path: str = "results/figures/fig_1_5_val_accuracy_vs_mrmr_k.png",
) -> None:
    """
    Plots VAL (and TEST) accuracy versus selected feature count k for mRMR.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(9, 5))

    plt.plot(k_vals, [a * 100.0 for a in val_accuracies], marker="o", color="#2ca02c", linewidth=2.5, label="VAL Accuracy")
    if test_accuracies:
        plt.plot(k_vals, [a * 100.0 for a in test_accuracies], marker="^", color="#d62728", linestyle="--", linewidth=2.5, label="TEST Accuracy")

    plt.title("Effect of mRMR Feature Selection Count (k) on Classification Accuracy", fontsize=13)
    plt.xlabel("Number of Selected Features (k)", fontsize=11)
    plt.ylabel("Classification Accuracy (%)", fontsize=11)
    plt.xticks(k_vals)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right", fontsize=10)

    for x, y in zip(k_vals, val_accuracies):
        plt.annotate(f"{y*100:.2f}%", (x, y*100.0), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(
    matrices: Dict[str, np.ndarray],
    save_path: str = "results/figures/fig_1_6_confusion_matrices.png",
) -> None:
    """
    Plots confusion matrix heatmaps for key models (Handcrafted, Backbone, BoVW, ALL).
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    n_models = len(matrices)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5.5))
    if n_models == 1:
        axes = [axes]
    fig.suptitle("37-Breed Classification Confusion Matrices", fontsize=15, y=0.98)

    for ax, (title, cm) in zip(axes, matrices.items()):
        # Normalize per class row
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm.astype(np.float32), row_sums, out=np.zeros_like(cm, dtype=np.float32), where=row_sums != 0)

        im = ax.imshow(cm_norm, cmap="Blues", interpolation="nearest", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Class (1..37)")
        ax.set_ylabel("True Class (1..37)")

    plt.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.15, label="Normalized Prediction Rate")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_feature_visualizations(
    sample_images: List[Tuple[str, np.ndarray]],
    save_path: str = "results/figures/fig_1_7_feature_visualizations.png",
) -> None:
    """
    Displays Original Image, LBP map, Gradient Magnitude, and SIFT Keypoint visualisations.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    n_samples = len(sample_images)

    fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4 * n_samples))
    if n_samples == 1:
        axes = np.expand_dims(axes, 0)
    fig.suptitle("Spatial Visualisations: Original, Uniform LBP, Gradient Field, and SIFT Keypoints", fontsize=15, y=0.99)

    sift = cv2.SIFT_create(nfeatures=200)

    for i, (name, img_rgb) in enumerate(sample_images):
        img_224 = resize_image(img_rgb, (224, 224))
        gray = rgb_to_gray(img_224)

        # 1. Original
        axes[i, 0].imshow(img_224)
        axes[i, 0].set_title(f"{name}: Original RGB", fontsize=11)
        axes[i, 0].axis("off")

        # 2. LBP Texture Map
        lbp_map = compute_lbp_image(gray)
        axes[i, 1].imshow(lbp_map, cmap="inferno")
        axes[i, 1].set_title(f"{name}: Uniform LBP (R=1, P=8)", fontsize=11)
        axes[i, 1].axis("off")

        # 3. Gradient Magnitude
        mag, _ = compute_gradients(gray)
        axes[i, 2].imshow(mag, cmap="viridis")
        axes[i, 2].set_title(f"{name}: Gradient Magnitude", fontsize=11)
        axes[i, 2].axis("off")

        # 4. SIFT Keypoints
        kps, _ = sift.detectAndCompute(gray.astype(np.uint8), None)
        kps_img = cv2.drawKeypoints(img_224, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        axes[i, 3].imshow(kps_img)
        axes[i, 3].set_title(f"{name}: SIFT Keypoints (N={len(kps)})", fontsize=11)
        axes[i, 3].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
