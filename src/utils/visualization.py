"""
Visualization utilities for Milestone 1.
Generates publication-quality figures:
- Before/after preprocessing images and histograms
- VAL accuracy comparisons across preprocessing steps
- Breed-specific feature visualizations (Color, LBP, GLCM)
- Confusion matrices
"""

import os
from typing import Any, Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

from ..preprocessing.contrast import compute_histogram_1d
from ..preprocessing.normalization import rgb_to_gray


def plot_preprocessing_before_after(
    original_img: np.ndarray,
    processed_images: Dict[str, np.ndarray],
    save_path: str = "results/figures/fig_1_1_preprocessing_before_after.png",
) -> None:
    """
    Plots original image and each preprocessed variation alongside their intensity histograms.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    n_variants = len(processed_images)
    total_rows = n_variants + 1

    fig, axes = plt.subplots(total_rows, 2, figsize=(10, 3 * total_rows))
    fig.suptitle("Preprocessing Ablations: Spatial Images and Intensity Histograms", fontsize=14, y=0.99)

    # Row 0: Original
    orig_gray = rgb_to_gray(original_img)
    counts, edges = compute_histogram_1d(orig_gray, bins=64, min_val=0, max_val=255)
    axes[0, 0].imshow(original_img)
    axes[0, 0].set_title("Original Image (Raw)")
    axes[0, 0].axis("off")

    axes[0, 1].bar(edges[:-1], counts, width=(edges[1] - edges[0]), color="steelblue", edgecolor="none")
    axes[0, 1].set_title("Original Intensity Histogram")
    axes[0, 1].set_xlim(0, 255)
    axes[0, 1].grid(True, alpha=0.3)

    # Subsequent rows: Processed variants
    for idx, (title, proc_img) in enumerate(processed_images.items(), start=1):
        # Normalize for display if needed
        disp_img = proc_img
        if proc_img.dtype != np.uint8:
            if proc_img.min() < 0 or proc_img.max() <= 1.0:
                disp_img = np.clip((proc_img - proc_img.min()) / (proc_img.max() - proc_img.min() + 1e-6) * 255, 0, 255).astype(np.uint8)
            else:
                disp_img = np.clip(proc_img, 0, 255).astype(np.uint8)

        axes[idx, 0].imshow(disp_img if disp_img.ndim == 3 else disp_img, cmap=None if disp_img.ndim == 3 else "gray")
        axes[idx, 0].set_title(f"Processed: {title}")
        axes[idx, 0].axis("off")

        proc_gray = rgb_to_gray(disp_img) if disp_img.ndim == 3 else disp_img
        counts_p, edges_p = compute_histogram_1d(proc_gray, bins=64, min_val=0, max_val=255)
        axes[idx, 1].bar(edges_p[:-1], counts_p, width=(edges_p[1] - edges_p[0]), color="forestgreen", edgecolor="none")
        axes[idx, 1].set_title(f"{title} Histogram")
        axes[idx, 1].set_xlim(0, 255)
        axes[idx, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_preprocessing_accuracy_barchart(
    labels: List[str],
    accuracies: List[float],
    save_path: str = "results/figures/fig_1_2_val_accuracy_vs_preprocessing.png",
) -> None:
    """
    Plots bar chart of 1-NN VAL accuracy for each preprocessing change.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(12, 6))

    colors = ["#4C72B0" if i == 0 else "#55A868" for i in range(len(labels))]
    bars = plt.barh(labels, [a * 100.0 for a in accuracies], color=colors, edgecolor="black", height=0.6)

    plt.xlabel("1-NN Validation Accuracy (%)", fontsize=12)
    plt.title("Effect of Individual Preprocessing Steps on 1-NN Validation Accuracy (Handcrafted Features)", fontsize=13)
    plt.xlim(0, max(accuracies) * 100.0 + 5.0)
    plt.grid(axis="x", linestyle="--", alpha=0.5)

    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.3, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", ha="left", fontsize=10, fontweight="bold")

    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_breed_feature_comparisons(
    breed_data: List[Dict[str, Any]],
    save_path: str = "results/figures/fig_1_3_breed_feature_visualizations.png",
) -> None:
    """
    Plots Color histograms, LBP histograms, and GLCM Haralick statistics for sample breeds.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    n_breeds = len(breed_data)

    fig, axes = plt.subplots(n_breeds, 4, figsize=(20, 3.5 * n_breeds))
    fig.suptitle("Handcrafted Feature Profiles Across Different Pet Breeds: Color, LBP & GLCM", fontsize=16, y=0.99)

    for i, b in enumerate(breed_data):
        bname = b["breed_name"]
        spec = b["species"]

        # Col 0: Image
        axes[i, 0].imshow(b["image"])
        axes[i, 0].set_title(f"{bname} ({spec})", fontsize=11, fontweight="bold")
        axes[i, 0].axis("off")

        # Col 1: Color Histograms (R, G, B)
        r_hist = b["color_hist_r"]
        g_hist = b["color_hist_g"]
        b_hist = b["color_hist_b"]
        x_bins = np.arange(len(r_hist))
        axes[i, 1].plot(x_bins, r_hist, color="red", label="R", alpha=0.8)
        axes[i, 1].plot(x_bins, g_hist, color="green", label="G", alpha=0.8)
        axes[i, 1].plot(x_bins, b_hist, color="blue", label="B", alpha=0.8)
        axes[i, 1].set_title(f"{bname}: RGB Channel Histograms", fontsize=10)
        axes[i, 1].legend(loc="upper right", fontsize=8)
        axes[i, 1].grid(True, alpha=0.3)

        # Col 2: Uniform LBP Histogram (59 bins)
        lbp_hist = b["lbp_global_hist"]
        axes[i, 2].bar(range(len(lbp_hist)), lbp_hist, color="purple", width=0.8, alpha=0.7)
        axes[i, 2].set_title(f"{bname}: Global Uniform LBP (59 bins)", fontsize=10)
        axes[i, 2].grid(True, alpha=0.3)

        # Col 3: GLCM Haralick Statistics
        glcm_stats = b.get("glcm_stats", {})
        stat_names = list(glcm_stats.keys())
        stat_vals = list(glcm_stats.values())
        y_pos = np.arange(len(stat_names))
        axes[i, 3].barh(y_pos, stat_vals, color="#2b5c8f", alpha=0.85, edgecolor="black")
        axes[i, 3].set_yticks(y_pos)
        axes[i, 3].set_yticklabels(stat_names, fontsize=9)
        axes[i, 3].invert_yaxis()
        axes[i, 3].set_title(f"{bname}: GLCM Haralick Metrics", fontsize=10)
        axes[i, 3].grid(True, axis="x", linestyle=":", alpha=0.6)
        for idx, val in enumerate(stat_vals):
            axes[i, 3].text(val * 1.02, idx, f"{val:.2f}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
