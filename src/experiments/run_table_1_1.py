"""
Milestone 1 - Section 1: Preprocessing Ablations (Table 1.1) and Figures.
Evaluates the effect of each preprocessing step on handcrafted features and 1-NN accuracy.
Fitted strictly on TRAIN, evaluated on VAL. Zero data leakage.
"""

import os
import time
import numpy as np
import pandas as pd

from src.data.dataset import OxfordPetDataset, ID_TO_BREED, ID_TO_SPECIES
from src.data.splits import load_split
from src.preprocessing.filters import mean_filter, gaussian_filter, median_filter
from src.preprocessing.contrast import contrast_stretching, histogram_equalization
from src.preprocessing.normalization import min_max_normalize, z_score_normalize
from src.preprocessing.resize import resize_image
from src.features import extract_all_handcrafted
from src.features.color import extract_color_features
from src.features.texture import extract_texture_features, extract_lbp_features
from src.features.gradients import extract_pooled_hog_features
from src.models.knn import StandardScaler, ScratchKNNClassifier
from src.utils.visualization import (
    plot_preprocessing_before_after,
    plot_preprocessing_accuracy_barchart,
    plot_breed_feature_comparisons,
)


def run_preprocessing_experiments():
    print("=" * 70)
    print("Running Milestone 1 Preprocessing Ablation Experiments (Table 1.1)")
    print("=" * 70)

    dataset_dir = "Dataset/oxford-iiit-pet"
    dataset = OxfordPetDataset(dataset_dir)

    train_items = load_split("train", dataset_dir, "splits")
    val_items = load_split("val", dataset_dir, "splits")

    print(f"Loaded TRAIN: {len(train_items)} samples, VAL: {len(val_items)} samples.")

    y_train = np.array([it["class_id"] for it in train_items], dtype=np.int64)
    y_val = np.array([it["class_id"] for it in val_items], dtype=np.int64)

    # 1. Preload raw images into RAM for fast execution
    print("Preloading raw images into memory...")
    t0_load = time.perf_counter()
    train_raw = [dataset.load_image(it["image_name"]) for it in train_items]
    val_raw = [dataset.load_image(it["image_name"]) for it in val_items]
    print(f"Loaded {len(train_raw) + len(val_raw)} images in {time.perf_counter() - t0_load:.2f} s.")

    # 2. Generate Before/After Visualizations
    print("Generating Figure 1.1: Preprocessing before/after spatial images and histograms...")
    sample_img = train_raw[0]
    sample_96 = resize_image(sample_img, (96, 96))

    processed_variants = {
        "Mean Filter (3x3)": mean_filter(sample_96, kernel_size=3),
        "Gaussian Filter (5x5, sigma=1.0)": gaussian_filter(sample_96, kernel_size=5, sigma=1.0),
        "Median Filter (3x3)": median_filter(sample_96, kernel_size=3),
        "Histogram Equalization": histogram_equalization(sample_96),
        "Contrast Stretching (2%-98%)": contrast_stretching(sample_96, p_low=2.0, p_high=98.0),
        "Min-Max Normalization": min_max_normalize(sample_96),
    }
    plot_preprocessing_before_after(
        sample_img,
        processed_variants,
        save_path="results/figures/fig_1_1_preprocessing_before_after.png",
    )
    print("Saved Figure 1.1 to results/figures/fig_1_1_preprocessing_before_after.png")

    # 3. Generate Breed Feature Visualizations (Figure 1.3)
    print("Generating Figure 1.3: Breed-specific handcrafted feature profiles...")
    from src.features.color import extract_color_features
    from src.features.texture import extract_lbp_features

    # Pick 4 contrasting breeds
    target_breeds = [1, 9, 24, 30]  # Abyssinian (Cat), boxer (Dog), Persian (Cat), samoyed (Dog)
    breed_vis_data = []

    for cid in target_breeds:
        # Find first matching sample in train
        sample_it = next(it for it in train_items if it["class_id"] == cid)
        raw_b_img = dataset.load_image(sample_it["image_name"])
        b_img_96 = resize_image(raw_b_img, (96, 96))
        col_vec, _ = extract_color_features(b_img_96)
        lbp_vec, _ = extract_lbp_features(b_img_96)

        # Col moments: 24, RGB hist: 16x3=48, Hue hist: 16
        r_hist = col_vec[24 : 24 + 16]
        g_hist = col_vec[40 : 40 + 16]
        b_hist = col_vec[56 : 56 + 16]
        lbp_global = lbp_vec[:59]

        breed_vis_data.append({
            "breed_name": ID_TO_BREED[cid],
            "species": ID_TO_SPECIES[cid],
            "image": b_img_96,
            "color_hist_r": r_hist,
            "color_hist_g": g_hist,
            "color_hist_b": b_hist,
            "lbp_global_hist": lbp_global,
        })

    plot_breed_feature_comparisons(
        breed_vis_data,
        save_path="results/figures/fig_1_3_breed_feature_visualizations.png",
    )
    print("Saved Figure 1.3 to results/figures/fig_1_3_breed_feature_visualizations.png")

    # 4. Define Preprocessing Ablation Configurations for Table 1.1
    configs = [
        {
            "name": "1. Baseline (96x96, No Filter, No Contrast, No Norm)",
            "change": "Baseline",
            "size": (96, 96),
            "filter": None,
            "contrast": None,
            "norm": None,
        },
        {
            "name": "2. Mean Filter (3x3)",
            "change": "Mean Filter",
            "size": (96, 96),
            "filter": "mean",
            "contrast": None,
            "norm": None,
        },
        {
            "name": "3. Gaussian Filter (5x5, sigma=1.0)",
            "change": "Gaussian Filter",
            "size": (96, 96),
            "filter": "gaussian",
            "contrast": None,
            "norm": None,
        },
        {
            "name": "4. Median Filter (3x3)",
            "change": "Median Filter",
            "size": (96, 96),
            "filter": "median",
            "contrast": None,
            "norm": None,
        },
        {
            "name": "5. Histogram Equalization",
            "change": "Histogram Equalization",
            "size": (96, 96),
            "filter": None,
            "contrast": "equalization",
            "norm": None,
        },
        {
            "name": "6. Contrast Stretching (2%-98%)",
            "change": "Contrast Stretching",
            "size": (96, 96),
            "filter": None,
            "contrast": "stretching",
            "norm": None,
        },
        {
            "name": "7. Min-Max Normalization",
            "change": "Min-Max Normalization",
            "size": (96, 96),
            "filter": None,
            "contrast": None,
            "norm": "min_max",
        },
        {
            "name": "8. Z-Score Normalization",
            "change": "Z-Score Normalization",
            "size": (96, 96),
            "filter": None,
            "contrast": None,
            "norm": "z_score",
        },
        {
            "name": "9. Resizing 64x64",
            "change": "Resolution 64x64",
            "size": (64, 64),
            "filter": None,
            "contrast": None,
            "norm": None,
        },
        {
            "name": "10. Resizing 128x128",
            "change": "Resolution 128x128",
            "size": (128, 128),
            "filter": None,
            "contrast": None,
            "norm": None,
        },
    ]

    def apply_config(img: np.ndarray, cfg: dict) -> np.ndarray:
        out = resize_image(img, cfg["size"])
        if cfg["filter"] == "mean":
            out = mean_filter(out, kernel_size=3)
        elif cfg["filter"] == "gaussian":
            out = gaussian_filter(out, kernel_size=5, sigma=1.0)
        elif cfg["filter"] == "median":
            out = median_filter(out, kernel_size=3)

        if cfg["contrast"] == "equalization":
            out = histogram_equalization(out)
        elif cfg["contrast"] == "stretching":
            out = contrast_stretching(out, p_low=2.0, p_high=98.0)

        if cfg["norm"] == "min_max":
            out = min_max_normalize(out)
        elif cfg["norm"] == "z_score":
            out = z_score_normalize(out)

        return out

    table_rows = []
    labels_for_chart = []
    accs_for_chart = []

    print("\nRunning ablation grid over TRAIN and VAL...")
    for idx, cfg in enumerate(configs, 1):
        print(f"\n[{idx}/{len(configs)}] Evaluating: {cfg['name']}...")
        t_start = time.perf_counter()

        # Preprocess and extract features for TRAIN
        cell_sz = 16
        X_train_list = []
        for img in train_raw:
            p_img = apply_config(img, cfg)
            # Use Color + Texture + Pooled HOG as the fixed descriptor family for ablation
            col_v, _ = extract_color_features(p_img)
            tex_v, _ = extract_texture_features(p_img)
            phog_v, _ = extract_pooled_hog_features(p_img, cell_size=cell_sz)
            feat = np.concatenate([col_v, tex_v, phog_v])
            X_train_list.append(feat)

        # Preprocess and extract features for VAL
        X_val_list = []
        for img in val_raw:
            p_img = apply_config(img, cfg)
            col_v, _ = extract_color_features(p_img)
            tex_v, _ = extract_texture_features(p_img)
            phog_v, _ = extract_pooled_hog_features(p_img, cell_size=cell_sz)
            feat = np.concatenate([col_v, tex_v, phog_v])
            X_val_list.append(feat)

        X_train = np.array(X_train_list, dtype=np.float32)
        X_val = np.array(X_val_list, dtype=np.float32)
        feat_dim = X_train.shape[1]

        t_elapsed = time.perf_counter() - t_start
        total_imgs = len(train_raw) + len(val_raw)
        time_per_img_ms = (t_elapsed / total_imgs) * 1000.0

        # Standardize strictly on TRAIN statistics
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Evaluate 1-NN (Euclidean) on VAL
        knn = ScratchKNNClassifier(n_neighbors=1, metric="euclidean")
        knn.fit(X_train_scaled, y_train)
        val_acc = knn.score(X_val_scaled, y_val) * 100.0

        print(f"--> Feature Dim: {feat_dim}, Time/img: {time_per_img_ms:.2f} ms, 1-NN VAL Acc: {val_acc:.2f}%")

        table_rows.append({
            "Configuration": cfg["name"],
            "Change Under Test": cfg["change"],
            "Target Size": f"{cfg['size'][0]}x{cfg['size'][1]}",
            "Filter": cfg["filter"] or "None",
            "Contrast": cfg["contrast"] or "None",
            "Normalization": cfg["norm"] or "None",
            "Feature Count": feat_dim,
            "Time Per Image (ms)": round(time_per_img_ms, 2),
            "VAL Accuracy (%)": round(val_acc, 2),
        })

        labels_for_chart.append(cfg["change"])
        accs_for_chart.append(val_acc / 100.0)

    # 5. Evaluate Final Chosen Configuration
    # Find best individual settings and combine them
    best_single = max(table_rows, key=lambda r: r["VAL Accuracy (%)"])
    print(f"\nTop single ablation: {best_single['Configuration']} ({best_single['VAL Accuracy (%)']}%)")

    # Final candidate: 128x128 + Contrast Stretching + Gaussian Filter
    chosen_cfg = {
        "name": "11. Final Pipeline (128x128 + Gaussian + Contrast Stretching)",
        "change": "Final Pipeline (Combined)",
        "size": (128, 128),
        "filter": "gaussian",
        "contrast": "stretching",
        "norm": None,
    }
    print(f"\nEvaluating Final Pipeline: {chosen_cfg['name']}...")
    t_start = time.perf_counter()
    X_train_list = []
    for img in train_raw:
        p_img = apply_config(img, chosen_cfg)
        col_v, _ = extract_color_features(p_img)
        tex_v, _ = extract_texture_features(p_img)
        phog_v, _ = extract_pooled_hog_features(p_img, cell_size=16)
        X_train_list.append(np.concatenate([col_v, tex_v, phog_v]))

    X_val_list = []
    for img in val_raw:
        p_img = apply_config(img, chosen_cfg)
        col_v, _ = extract_color_features(p_img)
        tex_v, _ = extract_texture_features(p_img)
        phog_v, _ = extract_pooled_hog_features(p_img, cell_size=16)
        X_val_list.append(np.concatenate([col_v, tex_v, phog_v]))

    X_train = np.array(X_train_list, dtype=np.float32)
    X_val = np.array(X_val_list, dtype=np.float32)
    feat_dim = X_train.shape[1]
    t_elapsed = time.perf_counter() - t_start
    time_per_img_ms = (t_elapsed / (len(train_raw) + len(val_raw))) * 1000.0

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    knn = ScratchKNNClassifier(n_neighbors=1, metric="euclidean")
    knn.fit(X_train_scaled, y_train)
    val_acc = knn.score(X_val_scaled, y_val) * 100.0

    print(f"--> Final Pipeline: Dim: {feat_dim}, Time/img: {time_per_img_ms:.2f} ms, 1-NN VAL Acc: {val_acc:.2f}%")

    table_rows.append({
        "Configuration": chosen_cfg["name"],
        "Change Under Test": chosen_cfg["change"],
        "Target Size": f"{chosen_cfg['size'][0]}x{chosen_cfg['size'][1]}",
        "Filter": chosen_cfg["filter"],
        "Contrast": chosen_cfg["contrast"],
        "Normalization": chosen_cfg["norm"] or "None",
        "Feature Count": feat_dim,
        "Time Per Image (ms)": round(time_per_img_ms, 2),
        "VAL Accuracy (%)": round(val_acc, 2),
    })

    labels_for_chart.append(chosen_cfg["change"])
    accs_for_chart.append(val_acc / 100.0)

    # 6. Save Table 1.1 CSV
    df_table1 = pd.DataFrame(table_rows)
    os.makedirs("results/tables", exist_ok=True)
    csv_path = "results/tables/table_1_1_preprocessing.csv"
    df_table1.to_csv(csv_path, index=False)
    print(f"\nSaved Table 1.1 to {csv_path}")

    # 7. Generate Figure 1.2 Accuracy Bar Chart
    plot_preprocessing_accuracy_barchart(
        labels_for_chart,
        accs_for_chart,
        save_path="results/figures/fig_1_2_val_accuracy_vs_preprocessing.png",
    )
    print("Saved Figure 1.2 to results/figures/fig_1_2_val_accuracy_vs_preprocessing.png")

    print("\n" + "=" * 70)
    print("TABLE 1.1 RESULTS SUMMARY:")
    print("=" * 70)
    print(df_table1.to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    run_preprocessing_experiments()
