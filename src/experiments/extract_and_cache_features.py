"""
Milestone 1 - Feature Extraction, Vocabulary Tuning, and Cache Generation.
Extracts:
1. Method 1: Handcrafted (Color, LBP, GLCM, HOG, Pooled HOG, and All Handcrafted)
2. Method 2: Pretrained Transformer Backbone (Swin-Tiny, 768-d)
3. Method 3: Bag of Visual Words (SIFT + K-Means vocabulary tuned on VAL from {100, 200, 500})
4. ALL: Concatenation of Handcrafted, Backbone, and BoVW
Saves feature matrices to features/ and column schema to features/feature_dictionary.json.
Fitted strictly on TRAIN. Zero data leakage.
"""

import json
import os
import time
from typing import Dict, List, Tuple
import numpy as np

from src.data.dataset import OxfordPetDataset
from src.data.splits import load_split
from src.preprocessing.resize import resize_image
from src.preprocessing.contrast import contrast_stretching
from src.features.color import extract_color_features
from src.features.texture import extract_lbp_features, extract_glcm_features
from src.features.gradients import extract_hog_features, extract_pooled_hog_features
from src.features.transformer import TransformerBackboneExtractor
from src.features.bovw import BoVWExtractor, tune_bovw_vocabulary_size
from src.features.dictionary import FeatureDictionaryBuilder, save_cached_matrix


def extract_handcrafted_components(img_128: np.ndarray, cell_sz: int = 16) -> Dict[str, Tuple[np.ndarray, List[str]]]:
    """Extracts all individual and combined handcrafted feature families from preprocessed 128x128 image."""
    # Contrast stretched
    img_stretched = contrast_stretching(img_128, p_low=2.0, p_high=98.0)

    # Family A: Color
    col_v, col_n = extract_color_features(img_stretched)

    # Family B: Texture
    lbp_v, lbp_n = extract_lbp_features(img_stretched, grid=(2, 2))
    glcm_v, glcm_n = extract_glcm_features(img_stretched, n_levels=16, distances=(1, 2), angles=(0, 45, 90, 135))

    # Family C: Gradients
    hog_v, hog_n = extract_hog_features(img_stretched, cell_size=cell_sz, block_size=2, n_bins=9)
    phog_v, phog_n = extract_pooled_hog_features(img_stretched, cell_size=cell_sz, n_bins=9)

    # Combined Handcrafted
    all_v = np.concatenate([col_v, lbp_v, glcm_v, hog_v, phog_v])
    all_n = col_n + lbp_n + glcm_n + hog_n + phog_n

    return {
        "color": (col_v, col_n),
        "lbp": (lbp_v, lbp_n),
        "glcm": (glcm_v, glcm_n),
        "hog": (hog_v, hog_n),
        "pooled_hog": (phog_v, phog_n),
        "handcrafted": (all_v, all_n),
    }


def main():
    print("=" * 75)
    print("Milestone 1: Complete Feature Extraction and Matrix Caching")
    print("=" * 75)

    dataset_dir = "Dataset/oxford-iiit-pet"
    dataset = OxfordPetDataset(dataset_dir)

    train_items = load_split("train", dataset_dir, "splits")
    val_items = load_split("val", dataset_dir, "splits")
    test_items = load_split("test", dataset_dir, "splits")

    print(f"Splits loaded: TRAIN={len(train_items)}, VAL={len(val_items)}, TEST={len(test_items)}")

    y_train = np.array([it["class_id"] for it in train_items], dtype=np.int64)
    y_val = np.array([it["class_id"] for it in val_items], dtype=np.int64)
    y_test = np.array([it["class_id"] for it in test_items], dtype=np.int64)

    train_names = [it["image_name"] for it in train_items]
    val_names = [it["image_name"] for it in val_items]
    test_names = [it["image_name"] for it in test_items]

    os.makedirs("features", exist_ok=True)
    timing_records: Dict[str, float] = {}

    # -------------------------------------------------------------
    # 1. METHOD 1: HANDCRAFTED FEATURES EXTRACTION
    # -------------------------------------------------------------
    print("\n--- [Method 1] Extracting Handcrafted Features ---")
    t0_hc = time.perf_counter()

    def process_split_handcrafted(items, split_name):
        print(f"Extracting Handcrafted for {split_name} ({len(items)} images)...")
        results = {
            "color": [], "lbp": [], "glcm": [], "hog": [], "pooled_hog": [], "handcrafted": []
        }
        names_dict = {}

        for idx, it in enumerate(items):
            img_raw = dataset.load_image(it["image_name"])
            img_128 = resize_image(img_raw, (128, 128))
            comps = extract_handcrafted_components(img_128, cell_sz=16)

            for key, (v, n) in comps.items():
                results[key].append(v)
                if idx == 0:
                    names_dict[key] = n

            if (idx + 1) % 500 == 0 or (idx + 1) == len(items):
                print(f"  Handcrafted {split_name}: {idx + 1}/{len(items)} done")

        res_arrays = {k: np.array(v, dtype=np.float32) for k, v in results.items()}
        return res_arrays, names_dict

    train_hc, hc_names = process_split_handcrafted(train_items, "TRAIN")
    val_hc, _ = process_split_handcrafted(val_items, "VAL")
    test_hc, _ = process_split_handcrafted(test_items, "TEST")

    total_hc_time = time.perf_counter() - t0_hc
    total_hc_imgs = len(train_items) + len(val_items) + len(test_items)
    timing_records["handcrafted"] = (total_hc_time / total_hc_imgs) * 1000.0
    print(f"Handcrafted features complete! Time per image: {timing_records['handcrafted']:.2f} ms")

    # Save individual and combined handcrafted matrices
    for key in ["color", "lbp", "glcm", "hog", "pooled_hog", "handcrafted"]:
        save_cached_matrix(key, "train", train_hc[key], y_train, train_names)
        save_cached_matrix(key, "val", val_hc[key], y_val, val_names)
        save_cached_matrix(key, "test", test_hc[key], y_test, test_names)
        print(f"Saved {key} feature matrices: TRAIN={train_hc[key].shape}, VAL={val_hc[key].shape}, TEST={test_hc[key].shape}")

    # -------------------------------------------------------------
    # 2. METHOD 2: PRETRAINED TRANSFORMER BACKBONE
    # -------------------------------------------------------------
    print("\n--- [Method 2] Extracting Pretrained Vision Transformer Backbone (Swin-Tiny) ---")
    backbone = TransformerBackboneExtractor()
    t0_bb = time.perf_counter()

    def process_split_backbone(items, split_name):
        print(f"Extracting Backbone for {split_name} ({len(items)} images)...")
        raw_imgs = [dataset.load_image(it["image_name"]) for it in items]
        feats = backbone.extract_batch(raw_imgs, batch_size=32, verbose=True)
        return feats

    X_train_bb = process_split_backbone(train_items, "TRAIN")
    X_val_bb = process_split_backbone(val_items, "VAL")
    X_test_bb = process_split_backbone(test_items, "TEST")

    total_bb_time = time.perf_counter() - t0_bb
    timing_records["backbone"] = (total_bb_time / total_hc_imgs) * 1000.0
    print(f"Backbone complete! Time per image: {timing_records['backbone']:.2f} ms")

    save_cached_matrix("backbone", "train", X_train_bb, y_train, train_names)
    save_cached_matrix("backbone", "val", X_val_bb, y_val, val_names)
    save_cached_matrix("backbone", "test", X_test_bb, y_test, test_names)

    # -------------------------------------------------------------
    # 3. METHOD 3: BAG OF VISUAL WORDS (BoVW)
    # -------------------------------------------------------------
    print("\n--- [Method 3] SIFT Keypoints & BoVW Visual Vocabulary ---")
    bovw_base = BoVWExtractor(max_keypoints_per_img=200, target_size=(224, 224))
    t0_bovw = time.perf_counter()

    def extract_sift_for_split(items, split_name):
        print(f"Detecting SIFT keypoints for {split_name} ({len(items)} images)...")
        descs_list = []
        for idx, it in enumerate(items):
            img = dataset.load_image(it["image_name"])
            d = bovw_base.extract_sift_descriptors(img)
            descs_list.append(d)
            if (idx + 1) % 500 == 0 or (idx + 1) == len(items):
                print(f"  SIFT {split_name}: {idx + 1}/{len(items)} done")
        return descs_list

    train_sift = extract_sift_for_split(train_items, "TRAIN")
    val_sift = extract_sift_for_split(val_items, "VAL")
    test_sift = extract_sift_for_split(test_items, "TEST")

    # Tune vocabulary size on VAL from {100, 200, 500}
    print("\nTuning BoVW Visual Vocabulary Size on VAL from {100, 200, 500}...")
    best_v, v_results, best_extractor = tune_bovw_vocabulary_size(
        train_sift, y_train, val_sift, y_val, vocab_candidates=(100, 200, 500), seed=42
    )

    # Save tuning summary
    with open("results/tables/bovw_vocab_tuning.json", "w", encoding="utf-8") as f:
        json.dump({"candidates": [100, 200, 500], "val_accuracies": v_results, "best_vocab_size": best_v}, f, indent=2)

    X_train_bovw = best_extractor.transform(train_sift)
    X_val_bovw = best_extractor.transform(val_sift)
    X_test_bovw = best_extractor.transform(test_sift)

    total_bovw_time = time.perf_counter() - t0_bovw
    timing_records["bovw"] = (total_bovw_time / total_hc_imgs) * 1000.0
    print(f"BoVW complete! Chosen vocab size: {best_v}. Time per image: {timing_records['bovw']:.2f} ms")

    save_cached_matrix("bovw", "train", X_train_bovw, y_train, train_names)
    save_cached_matrix("bovw", "val", X_val_bovw, y_val, val_names)
    save_cached_matrix("bovw", "test", X_test_bovw, y_test, test_names)

    # -------------------------------------------------------------
    # 4. METHOD: ALL (CONCATENATION OF HANDCRAFTED, BACKBONE, BoVW)
    # -------------------------------------------------------------
    print("\n--- Constructing Combined ALL Feature Matrices ---")
    X_train_all = np.hstack([train_hc["handcrafted"], X_train_bb, X_train_bovw]).astype(np.float32)
    X_val_all = np.hstack([val_hc["handcrafted"], X_val_bb, X_val_bovw]).astype(np.float32)
    X_test_all = np.hstack([test_hc["handcrafted"], X_test_bb, X_test_bovw]).astype(np.float32)

    print(f"ALL Matrix Shapes: TRAIN={X_train_all.shape}, VAL={X_val_all.shape}, TEST={X_test_all.shape}")

    save_cached_matrix("all", "train", X_train_all, y_train, train_names)
    save_cached_matrix("all", "val", X_val_all, y_val, val_names)
    save_cached_matrix("all", "test", X_test_all, y_test, test_names)

    # -------------------------------------------------------------
    # 5. BUILD FEATURE DICTIONARY JSON (SCHEMA COMPLIANT)
    # -------------------------------------------------------------
    print("\n--- Building Schema-Compliant feature_dictionary.json ---")
    dict_builder = FeatureDictionaryBuilder()

    # Handcrafted feature metadata
    for col_name in hc_names["color"]:
        dict_builder.add_column(
            name=col_name,
            method="Handcrafted (Family A: Colour Statistics)",
            how_computed="Statistical moments (mean/std/skewness/kurtosis) or normalized RGB/Hue channel intensity histogram counts",
            preprocessing_used="Resizing 128x128 + Contrast Stretching (2%-98%)",
            resolution="128x128",
        )

    for col_name in hc_names["lbp"]:
        dict_builder.add_column(
            name=col_name,
            method="Handcrafted (Family B: Texture - LBP)",
            how_computed="59-bin uniform local binary pattern histogram (radius=1, neighbors=8) on global image or 2x2 grid cell",
            preprocessing_used="Resizing 128x128 + Contrast Stretching (2%-98%)",
            resolution="128x128",
        )

    for col_name in hc_names["glcm"]:
        dict_builder.add_column(
            name=col_name,
            method="Handcrafted (Family B: Texture - GLCM)",
            how_computed="Haralick co-occurrence statistic (contrast, homogeneity, energy, correlation, entropy) across 16 quantized gray levels",
            preprocessing_used="Resizing 128x128 + Contrast Stretching (2%-98%)",
            resolution="128x128",
        )

    for col_name in hc_names["hog"]:
        dict_builder.add_column(
            name=col_name,
            method="Handcrafted (Family C: Gradients - Standard HOG)",
            how_computed="Histogram of Oriented Gradients with 9 bins, 16x16 cell size, 2x2 cell blocks, and L2-Hys block normalization",
            preprocessing_used="Resizing 128x128 + Contrast Stretching (2%-98%)",
            resolution="128x128",
        )

    for col_name in hc_names["pooled_hog"]:
        dict_builder.add_column(
            name=col_name,
            method="Handcrafted (Family C: Gradients - Pooled HOG)",
            how_computed="Spatially pooled gradient orientation histogram over global region and 2x2 quadrants with max cell response",
            preprocessing_used="Resizing 128x128 + Contrast Stretching (2%-98%)",
            resolution="128x128",
        )

    # Backbone feature metadata
    for col_name in backbone.get_feature_names():
        dict_builder.add_column(
            name=col_name,
            method="Method 2: Pretrained Transformer Backbone (Swin-Tiny)",
            how_computed="Penultimate 768-d latent representation from ImageNet-1k pretrained SwinTransformer (weights: DEFAULT/IMAGENET1K_V1)",
            preprocessing_used="Resizing 224x224 (bicubic) + ImageNet Normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])",
            resolution="224x224",
        )

    # BoVW feature metadata
    for col_name in best_extractor.get_feature_names():
        dict_builder.add_column(
            name=col_name,
            method="Method 3: Bag of Visual Words (BoVW)",
            how_computed=f"L1-normalized frequency of local SIFT descriptors (128-d) assigned to nearest visual word in K-Means vocabulary (size={best_v})",
            preprocessing_used="Resizing 224x224 + Grayscale conversion",
            resolution="224x224",
        )

    dict_builder.save_json("features/feature_dictionary.json")

    # Save extraction timing benchmarks
    with open("results/tables/extraction_times.json", "w", encoding="utf-8") as f:
        json.dump(timing_records, f, indent=2)

    print("\nFeature extraction and matrix caching successfully completed!")
    print(f"Total features in ALL: {X_train_all.shape[1]}")
    for k, v in timing_records.items():
        print(f"  Extraction time per image ({k}): {v:.2f} ms")


if __name__ == "__main__":
    main()
