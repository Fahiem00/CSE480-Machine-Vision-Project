# CSE480 Machine Vision — Milestone 1: Complete Results, Intuitive Explanations & Report Writer's Guide

**Purpose of This Document:**  
This companion document is designed to be sent alongside [`Milestone_1_Report.md`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/report/Milestone_1_Report.md) to anyone authoring or presenting the final Milestone 1 report. It pairs **all verified experimental results** directly from the codebase with **plain-English, intuitive explanations** of *what* was done, *why* each decision was made, *how* the numbers were produced, and *why* the results look the way they do.

---

## Table of Contents
1. [The Big Picture: What We Built & Why](#1-the-big-picture-what-we-built--why)
2. [Step 0: Dataset Splitting & Zero Data Leakage](#2-step-0-dataset-splitting--zero-data-leakage)
3. [Step 1: Scratch Preprocessing & Why We Tested One Change at a Time (Table 1.1)](#3-step-1-scratch-preprocessing--why-we-tested-one-change-at-a-time-table-11)
4. [Step 2: Turning Images into "Lists of Numbers" (Feature Extraction)](#4-step-2-turning-images-into-lists-of-numbers-feature-extraction)
5. [Step 3: How the Computer "Predicted" Breeds Without Training (1-NN & K-NN)](#5-step-3-how-the-computer-predicted-breeds-without-training-1-nn--k-nn)
6. [Step 4: Why Swin-T Hit ~90%, Handcrafted Hit ~11%, and "ALL" Dropped to ~79%](#6-step-4-why-swin-t-hit-90-handcrafted-hit-11-and-all-dropped-to-79)
7. [Step 5: How mRMR Feature Selection Rescued "ALL" (Table 1.4)](#7-step-5-how-mrmr-feature-selection-rescued-all-table-14)
8. [Step 6: Computational Cost, Speed & Hardware Profile (Table 1.5)](#8-step-6-computational-cost-speed--hardware-profile-table-15)
9. [Complete Inventory of Figures & What Each One Proves](#9-complete-inventory-of-figures--what-each-one-proves)
10. [Key Talking Points & Oral Assessment Q&A](#10-key-talking-points--oral-assessment-qa)
11. [File & Asset Map for the Report Author](#11-file--asset-map-for-the-report-author)

---

## 1. The Big Picture: What We Built & Why

**The Task:** Fine-grained image classification on the **Oxford-IIIT Pet Dataset** — given a photo of a cat or dog, predict which of **37 breeds** it belongs to (25 dog breeds, 12 cat breeds).

**Random Guessing Baseline:** $\frac{1}{37} \approx \mathbf{2.70\%}$.

**What Makes Milestone 1 Unique:**
Unlike Milestone 2 (where we will train/fine-tune neural networks), Milestone 1 involves **no neural network training**. Instead, we:
1. Built all image preprocessing, handcrafted feature extractors, and nearest-neighbor classifiers **from scratch** using pure Python and NumPy.
2. Extracted three different types of numerical descriptions (**Feature Vectors**) for every image:
   - **Method 1:** Scratch Handcrafted Descriptors (Color, Texture, Gradients — 2,241 numbers).
   - **Method 2:** A frozen Pretrained Vision Transformer Backbone (**Swin-Tiny** — 768 numbers).
   - **Method 3:** Bag of Visual Words (**SIFT + K-Means** — 100 numbers).
3. Tested all of them individually and combined (`ALL` = 3,109 numbers) using a scratch **1-NN / K-NN** classifier.
4. Used **mRMR** feature selection to automatically filter out noisy features and keep only the most informative ones.

---

## 2. Step 0: Dataset Splitting & Zero Data Leakage

### What We Did
The official dataset has **7,349 images** split by the dataset creators into `trainval.txt` (3,680 images) and `test.txt` (3,669 images). We partitioned `trainval.txt` using stratified sampling (`seed=42`) into:
* **TRAIN:** **2,944 images** (80% of `trainval`) — used as the reference memory bank and to fit scalers, K-Means vocabularies, and mRMR.
* **VAL:** **736 images** (20% of `trainval`) — used to tune hyperparameters ($K$, distance metric, BoVW vocabulary size $V$, mRMR $k$, and preprocessing choices).
* **TEST:** **3,669 images** (official `test.txt`) — **quarantined** until the very end and evaluated **only once** per chosen setting.

### Why It Matters
**Zero Data Leakage:** If you compute normalization statistics (mean/std), build a K-Means visual vocabulary, or select features using VAL or TEST images, the model "peeks" at the answers. By locking TEST away and fitting everything strictly on TRAIN, our reported test accuracies are completely honest.

---

## 3. Step 1: Scratch Preprocessing & Why We Tested One Change at a Time (Table 1.1)

### Why We Did This
Real pet photos come in different resolutions, lighting conditions, and camera noise levels. Before extracting handcrafted features, we wanted to know which preprocessing operations actually help breed recognition — **justified by VAL accuracy, not just visual appearance**.

### How We Tested It
We started with a simple baseline ($96 \times 96$ raw image, fixed 477-dim handcrafted vector, fixed scratch **1-NN Euclidean** classifier) and changed **only one step at a time**.

### Table 1.1 Results (from [`results/tables/table_1_1_preprocessing.csv`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/results/tables/table_1_1_preprocessing.csv))

| Configuration | Change Under Test | Target Size | Feature Count | Time / Img (ms) | VAL Accuracy (%) | Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline** | Raw resized image | $96 \times 96$ | 477 | 6.89 | 15.49% | Starting benchmark |
| **2. Mean Filter** | $3 \times 3$ box blur | $96 \times 96$ | 477 | 7.26 | 15.62% | Slight smoothing (+0.13%) |
| **3. Gaussian Filter** | $5 \times 5, \sigma=1.0$ | $96 \times 96$ | 477 | 7.59 | 15.35% | Preserves edges better than mean |
| **4. Median Filter** | $3 \times 3$ median | $96 \times 96$ | 477 | 8.50 | **16.85%** | Removes salt-and-pepper noise (+1.36%) |
| **5. Hist. Equalization** | HSV V-channel equalization | $96 \times 96$ | 477 | 8.28 | 15.35% | Over-amplifies background clutter |
| **6. Contrast Stretching** | $2\%-98\%$ percentile stretch | $96 \times 96$ | 477 | 7.86 | **16.85%** | Best contrast enhancement (+1.36%) |
| **7. Min-Max Norm.** | Per-image $[0, 1]$ scaling | $96 \times 96$ | 477 | 6.92 | 14.27% | Hurts absolute brightness cues (-1.22%) |
| **8. Z-Score Norm.** | Per-image $(\mu=0, \sigma=1)$ | $96 \times 96$ | 477 | 7.07 | **13.18%** | **Worst** (-2.31%): erases coat brightness! |
| **9. Resizing 64x64** | Lower resolution | $64 \times 64$ | 477 | 4.10 | 16.30% | Faster, loses fine detail |
| **10. Resizing 128x128** | Higher resolution | $128 \times 128$ | 477 | 10.78 | **17.66%** | **Best single change** (+2.17%) |
| **11. Final Pipeline** | $128\times128$ + Gaussian + Stretching | $128 \times 128$ | 477 | 12.26 | 16.03% | Balanced noise reduction + contrast |

### Why Z-Score Normalization Hurt (Important Detail!)
If you normalize *each image individually* to have mean 0 and standard deviation 1, a pure white *Samoyed* dog and a jet-black *Bombay* cat end up having the exact same average brightness (0)! That destroys one of the most obvious visual clues for handcrafted color features.

---

## 4. Step 2: Turning Images into "Lists of Numbers" (Feature Extraction)

### What a "Feature Vector" Means
A raw $128 \times 128 \times 3$ image has $49,152$ pixel numbers. You cannot compare raw pixels directly because shifting a dog 3 pixels to the left changes all $49,152$ numbers. Instead, a **feature extractor** converts an image into a fixed-length list of numbers (a **feature vector**) that summarizes *what the image looks like* regardless of slight shifts.

### Our Three Feature Methods

1. **Method 1: Scratch Handcrafted Descriptors (2,241 numbers total)**
   * **Family A — Colour Statistics (88 numbers):** Mean, standard deviation, skewness, and kurtosis across RGB and HSV (24 numbers) + 16-bin RGB histograms (48 numbers) + 16-bin Hue histogram (16 numbers).
   * **Family B — Texture Descriptors (335 numbers):**
     * *Uniform LBP (295 numbers):* 59-bin histogram of local $3\times3$ micro-patterns (flat, edge, corner) extracted globally (59) + over a $2\times2$ grid ($4 \times 59 = 236$).
     * *GLCM Haralick Statistics (40 numbers):* Contrast, Homogeneity, Energy, Correlation, and Entropy across 2 distances ($d \in \{1, 2\}$) and 4 angles ($0^\circ, 45^\circ, 90^\circ, 135^\circ$).
   * **Family C — Gradient / Shape Descriptors (1,818 numbers):**
     * *Standard HOG (1,764 numbers):* $16\times16$ cells, 9 orientation bins, $2\times2$ block $L_2$-Hys normalization ($7 \times 7 \times 36 = 1,764$).
     * *Pooled HOG (54 numbers):* Global (9) + $2\times2$ quadrant (36) + max cell response (9).

2. **Method 2: Pretrained Vision Transformer Backbone — Swin-Tiny (768 numbers)**
   * Loaded `torchvision.models.swin_t` with ImageNet-1k pretrained weights (`IMAGENET1K_V1`, **28.29M parameters**).
   * **100% Frozen:** Zero training or fine-tuning. We removed the 1,000-class classification head (`nn.Identity()`), resized images to $224 \times 224$ with ImageNet normalization, and extracted the **768-dimensional penultimate feature vector**.

3. **Method 3: Bag of Visual Words — BoVW (100 numbers)**
   * Extracted OpenCV **SIFT** keypoints (up to 200 per image at $224 \times 224$).
   * Ran K-Means clustering strictly on TRAIN descriptors to build a "visual dictionary" of $V$ visual words. Tuned $V \in \{100, 200, 500\}$ on VAL ($V=100$ won at $7.74\%$ VAL).
   * Every image becomes a 100-bin L1-normalized histogram counting how often each visual word appears.

4. **The Combined Vector (`ALL` — 3,109 numbers)**
   * Concatenated all three methods side-by-side: $2,241 \text{ (Handcrafted)} + 768 \text{ (Swin-T)} + 100 \text{ (BoVW)} = \mathbf{3,109}$ numbers per image.
   * Documented every single one of those 3,109 columns in [`features/feature_dictionary.json`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/features/feature_dictionary.json).

---

## 5. Step 3: How the Computer "Predicted" Breeds Without Training (1-NN & K-NN)

Since Milestone 1 uses **instance-based (non-parametric) classification**, there is no gradient descent or neural network training:
1. **Standardize:** Fit `StandardScaler` strictly on TRAIN ($\mu_{\text{train}}, \sigma_{\text{train}}$) so features with large scales don't dominate distances, and apply that same scaling to VAL and TEST.
2. **Store the Memory Bank:** Keep all 2,944 scaled TRAIN vectors and their true breed labels.
3. **Measure Distance:** For a new VAL/TEST image, compute its vectorized distance to all 2,944 TRAIN images using either **Euclidean distance** or **Cosine distance**.
4. **Vote:**
   * **1-NN:** Predict the breed of the single closest training image.
   * **K-NN:** Take the $K$ closest training images and hold a majority vote (ties broken by the single closest neighbor).

### Complete Benchmark Results (Tables 1.2 & 1.3)

| Feature Set | Dims | 1-NN VAL Acc | 1-NN VAL F1 | Best Grid Setting (Table 1.3) | Tuned VAL Acc | Tuned VAL F1 | 1-NN TEST Acc | **Tuned TEST Acc** | **Tuned TEST F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Colour** | 88 | 10.05% | 0.0982 | $K=3$, Euclidean | 10.05% | 0.0984 | 5.51% | 5.67% | 0.0584 |
| **LBP** | 295 | 12.36% | 0.1207 | $K=5$, Cosine | 14.40% | 0.1394 | 7.55% | 7.50% | 0.0736 |
| **GLCM** | 40 | 7.61% | 0.0753 | $K=5$, Cosine | 9.10% | 0.0872 | 5.61% | 6.51% | 0.0638 |
| **HOG** | 1,764 | 8.83% | 0.0862 | $K=3$, Cosine | 13.59% | 0.1293 | 6.02% | 8.75% | 0.0854 |
| **Pooled HOG** | 54 | 7.74% | 0.0749 | $K=3$, Euclidean | 7.47% | 0.0722 | 5.45% | 5.53% | 0.0550 |
| **All Handcrafted** | 2,241 | 13.59% | 0.1303 | $K=15$, Cosine | 16.03% | 0.1539 | 8.48% | 11.09% | 0.1070 |
| **Backbone (Swin-T)** | 768 | 90.90% | 0.9087 | **$K=9$, Cosine** | **91.58%** | **0.9147** | 87.54% | **89.70%** | **0.8944** |
| **BoVW (SIFT, V=100)** | 100 | 7.74% | 0.0764 | $K=9$, Euclidean | 9.38% | 0.0922 | 5.51% | 7.03% | 0.0695 |
| **ALL (Concatenated)** | 3,109 | 71.47% | 0.7089 | $K=15$, Cosine | 81.11% | 0.8086 | 67.27% | **78.90%** | **0.7834** |

### Why Cosine Distance Beat Euclidean Distance in High Dimensions
For every high-dimensional representation ($D > 100$: LBP, HOG, Handcrafted, Backbone, ALL), **Cosine distance beat Euclidean distance**. In high dimensions (the "curse of dimensionality"), Euclidean distances become distorted by overall vector magnitude (e.g., brighter vs. darker photos). Cosine distance ignores vector length and compares only the **angle** (direction) between feature vectors. For small, L1-normalized histograms (Colour, Pooled HOG, BoVW), lengths are already constrained, so Euclidean remained competitive.

---

## 6. Step 4: Why Swin-T Hit ~90%, Handcrafted Hit ~11%, and "ALL" Dropped to ~79%

This is the single most important analytical finding of Milestone 1:

### 1. Why Swin-T (~90%) Crushed Handcrafted (~11%) & BoVW (~7%)
* **Handcrafted features only see low-level pixel statistics:** HOG only knows edge angles, LBP only knows $3\times3$ pixel brightness patterns, and Color only knows average RGB/HSV values. If a dog curls up, sits down, or stands on green grass instead of a carpet, those pixel statistics change drastically. They have zero understanding of what a "snout", "ear", or "eye" is.
* **BoVW discards spatial layout:** Counting visual words treats a SIFT keypoint on a dog's nose the same as one on background grass.
* **Swin-Tiny understands anatomy:** Pretrained on 1.28M ImageNet images, Swin-Tiny's hierarchical shifted-window attention combines low-level edges into **high-level semantic concepts** (snout-to-forehead angle, ear geometry, facial proportions). Its 768 numbers form an **anatomical fingerprint** invariant to pose, lighting, and background clutter.

### 2. Why `ALL` Was High (~79%) Yet Worse Than Swin-T Alone (~90%)
* `ALL` gets **78.90%** (far above 11%) because the **768 Swin-T numbers are literally inside the `ALL` vector**, carrying most of the predictive signal.
* **Why did it drop by 10.8% (from 89.70% to 78.90%)?** Because of **Noise Dilution**. Out of 3,109 dimensions in `ALL`, **75% of them (2,341 dimensions)** are noisy handcrafted and BoVW numbers. When K-NN computes distance across all 3,109 numbers, those 2,341 noisy dimensions add static to the clean Swin-T signal. Two unrelated white pets (e.g., a *Samoyed* dog and a *Persian* cat) can have similar color/background histograms that pull them closer in distance, overriding the true anatomical match!

---

## 7. Step 5: How mRMR Feature Selection Rescued "ALL" (Table 1.4)

### What We Did
We ran **mRMR** (`mrmr-selection` v0.2.8, `mrmr_classif`) strictly on TRAIN to select the top $k \in \{20, 50, 100\}$ features out of the 3,109-dimensional `ALL` pool.
* **Relevance measure:** One-way ANOVA F-statistic (how strongly a feature separates the 37 breeds).
* **Redundancy measure:** Mean absolute Pearson correlation with already-selected features.
* **Combination:** Quotient ratio (MIQ = Relevance / Redundancy).

### Table 1.4 Results (Evaluated on ALL with Table 1.3's chosen setting: $K=15$, Cosine)

| $k$ Selected | VAL Acc (%) | VAL Macro-F1 | TEST Acc (%) | TEST Macro-F1 | Selection Time | Selected Features Breakdown |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **$k = 20$** | 81.52% | 0.8082 | 80.21% | 0.7944 | 9.92 s | **100% Swin-Tiny Backbone (20/20)** |
| **$k = 50$** | 87.50% | 0.8726 | 86.78% | 0.8638 | 24.80 s | **100% Swin-Tiny Backbone (50/50)** |
| **$k = 100$** | **89.27%** | **0.8899** | **88.66%** | **0.8837** | 49.59 s | **100% Swin-Tiny Backbone (100/100)** |

### Why This Result Is So Important
mRMR automatically discovered what we proved geometrically: it assigned **0 slots** to handcrafted and BoVW features and picked **100% Swin-Tiny features** at every $k$. By removing the 2,341 noisy dimensions, test accuracy jumped back up from **$78.90\% \to 88.66\%$** (within $1\%$ of the full 768-dim backbone) while achieving a **$96.8\%$ dimensionality reduction** ($3,109 \to 100$).

---

## 8. Computational Cost, Speed & Hardware Profile (Table 1.5)

**Hardware:** Intel Core i7 / AMD64 x86_64 CPU, Windows 11, Python 3.12, 16 GB RAM.

| Stage | Setting | Extraction / Img | Selection Time | Prediction / Img | Memory |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Handcrafted (2,241 dims)** | $128\times128$ + Stretching | 17.55 ms | — | — | ~26.4 MB |
| **Backbone (Swin-T, 768 dims)** | $224\times224$ (Frozen) | 52.96 ms | — | — | ~9.0 MB |
| **BoVW (SIFT, 100 dims)** | $224\times224, V=100$ | 17.65 ms | — | — | ~1.2 MB |
| **mRMR Selection** | $k=20 / 50 / 100$ | — | 9.92 s / 24.80 s / 49.59 s | — | ~35 MB |
| **K-NN (Euclidean, ALL)** | $K = 1, 3, 5, 9, 15$ | — | — | 0.265 – 0.335 ms | ~45 MB |
| **K-NN (Cosine, ALL)** | $K = 1, 3, 5, 9, 15$ | — | — | 0.249 – 0.331 ms | ~45 MB |

**Accuracy vs. Cost Trade-Off:** Swin-Tiny takes $3\times$ longer to extract per image than handcrafted features ($52.96$ ms vs. $17.55$ ms, still ~19 images/sec on CPU), in exchange for an **$8\times$ jump in accuracy** ($11.09\% \to 89.70\%$). Vectorized K-NN inference over all 2,944 training images takes **under 0.34 ms per image**.

---

## 9. Complete Inventory of Figures & What Each One Proves

1. [`fig_1_1_preprocessing_before_after.png`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/results/figures/fig_1_1_preprocessing_before_after.png) — Shows raw image vs. Mean, Gaussian, Median, Hist. Equalization, Contrast Stretching, and Min-Max alongside their 64-bin histograms. Proves stretching expands dynamic range cleanly while equalization can amplify background noise.
2. [`fig_1_2_val_accuracy_vs_preprocessing.png`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/results/figures/fig_1_2_val_accuracy_vs_preprocessing.png) — Horizontal bar chart of all 11 preprocessing ablations. Proves $128\times128$ ($17.66\%$) is best and Z-score ($13.18\%$) is worst.
3. [`fig_1_3_breed_feature_visualizations.png`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/results/figures/fig_1_3_breed_feature_visualizations.png) — 4-column comparison (Image, RGB histograms, 59-bin Uniform LBP, and 5 GLCM Haralick metrics) across Abyssinian, Boxer, Persian, and Samoyed. Shows how classical color/texture profiles differ across fur types.
4. [`fig_1_4_val_accuracy_vs_k.png`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/results/figures/fig_1_4_val_accuracy_vs_k.png) — VAL accuracy vs. $K \in \{3, 5, 9, 15\}$ for Euclidean vs. Cosine across all 9 feature sets. Visually proves Cosine dominates in high dimensions.
5. [`fig_1_5_val_accuracy_vs_mrmr_k.png`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/results/figures/fig_1_5_val_accuracy_vs_mrmr_k.png) — VAL and TEST accuracy curves for mRMR at $k \in \{20, 50, 100\}$. Shows smooth convergence to $88.66\%$ TEST with no overfitting.
6. [`fig_1_6_confusion_matrices.png`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/results/figures/fig_1_6_confusion_matrices.png) — $37 \times 37$ normalized confusion matrices for Handcrafted, Swin-Tiny, BoVW, and ALL. Swin-Tiny has a sharp diagonal; remaining minor errors are between near-identical breeds (*American Pit Bull Terrier* vs. *Staffordshire Bull Terrier*, *Ragdoll* vs. *Birman*).
7. [`fig_1_7_feature_visualizations.png`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/results/figures/fig_1_7_feature_visualizations.png) — Spatial maps showing Original image, 2D Uniform LBP map, Gradient Magnitude field (HOG basis), and SIFT keypoints clustering on eyes, noses, and ears.

---

## 10. Key Talking Points & Oral Assessment Q&A

* **Q: Did you train Swin-Tiny?**  
  *A:* No! It was 100% frozen with pretrained ImageNet weights (`IMAGENET1K_V1`), head replaced with `nn.Identity()`. All classification was done by our scratch NumPy K-NN classifier.
* **Q: Why did you choose $V=100$ for BoVW instead of $200$ or $500$?**  
  *A:* On VAL, $V=100$ and $V=200$ tied at $7.74\%$ (beating $V=500$ at $7.34\%$), so we chose $V=100$ for simplicity and lower dimensionality.
* **Q: Why did you not use `sklearn.neighbors` or `skimage.feature.hog`?**  
  *A:* Project rules required scratch NumPy implementations for all preprocessing, handcrafted descriptors, `StandardScaler`, 1-NN, and K-NN. We verified all of them with **32 passing unit tests** in `tests/`.
* **Q: What are the main failure modes of even the best Milestone 1 model (Swin-T at 89.70%)?**  
  *A:* Without fine-tuning on the pet dataset, frozen Swin-Tiny occasionally confuses phenotypically near-identical breeds (*American Pit Bull Terrier* vs. *Staffordshire Bull Terrier*, *Birman* vs. *Ragdoll*). Fine-tuning in Milestone 2 will directly address this.

---

## 11. File & Asset Map for the Report Author

* **Full Technical Markdown Report:** [`report/Milestone_1_Report.md`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/report/Milestone_1_Report.md)
* **Compiled PDF Report:** [`report/Milestone_1_Report.pdf`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/report/Milestone_1_Report.pdf)
* **CSV Tables:** [`results/tables/`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/results/tables/) (`table_1_1_preprocessing.csv` through `table_1_5_cost.csv`)
* **PNG Figures:** [`results/figures/`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/results/figures/) (`fig_1_1` through `fig_1_7`)
* **Feature Dictionary & Cached Matrices:** [`features/feature_dictionary.json`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/features/feature_dictionary.json) and `.npy` files in [`features/`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/features/)
* **Quick Demo Notebook:** [`notebooks/milestone1_demo.ipynb`](file:///d:/College/Semester%209/CSE480%20-%20Machine%20Vision/Project/notebooks/milestone1_demo.ipynb) (reproduces Table 1.2 & confusion matrix from cached features in under 2 minutes)
* **Git Milestone Tag:** `m1-final`
