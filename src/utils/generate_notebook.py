"""
Generates the demonstration notebook notebooks/milestone1_demo.ipynb.
"""

import json
import os


def generate_demo_notebook():
    os.makedirs("notebooks", exist_ok=True)
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# CSE480 Machine Vision - Milestone 1 Demonstration Notebook\n",
                    "**Ain Shams University - Faculty of Engineering - Fall 2026**\n",
                    "\n",
                    "This demonstration notebook reproduces Milestone 1 results, loads cached feature matrices, evaluates scratch nearest-neighbor classifiers, and visualizes model performance within a few minutes.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import sys, os\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "from src.models.knn import StandardScaler, ScratchKNNClassifier\n",
                    "from src.evaluation.metrics import compute_accuracy, compute_macro_f1, compute_confusion_matrix\n",
                    "print('Environment initialized successfully!')",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Load Precomputed Milestone 1 Feature Sets\n",
                    "We load the cached feature matrices for Handcrafted, Backbone (Swin-Tiny), BoVW, and ALL from `features/`.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "X_train_bb = np.load('features/X_train_backbone.npy')\n",
                    "y_train = np.load('features/y_train_backbone.npy')\n",
                    "X_val_bb = np.load('features/X_val_backbone.npy')\n",
                    "y_val = np.load('features/y_val_backbone.npy')\n",
                    "X_test_bb = np.load('features/X_test_backbone.npy')\n",
                    "y_test = np.load('features/y_test_backbone.npy')\n",
                    "print(f'Loaded Backbone Matrix: TRAIN={X_train_bb.shape}, VAL={X_val_bb.shape}, TEST={X_test_bb.shape}')",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Evaluate Scratch K-NN Classifier (Cosine Distance, K=9)\n",
                    "Using the setting chosen on VAL during K-NN grid search (K=9, Cosine distance).",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "scaler = StandardScaler()\n",
                    "X_tr_s = scaler.fit_transform(X_train_bb)\n",
                    "X_val_s = scaler.transform(X_val_bb)\n",
                    "X_test_s = scaler.transform(X_test_bb)\n",
                    "\n",
                    "knn = ScratchKNNClassifier(n_neighbors=9, metric='cosine')\n",
                    "knn.fit(X_tr_s, y_train)\n",
                    "\n",
                    "val_preds = knn.predict(X_val_s)\n",
                    "val_acc = compute_accuracy(y_val, val_preds) * 100.0\n",
                    "val_f1 = compute_macro_f1(y_val, val_preds, num_classes=37)\n",
                    "\n",
                    "test_preds = knn.predict(X_test_s)\n",
                    "test_acc = compute_accuracy(y_test, test_preds) * 100.0\n",
                    "test_f1 = compute_macro_f1(y_test, test_preds, num_classes=37)\n",
                    "\n",
                    "print('Backbone Tuned K-NN Results:')\n",
                    "print(f'  VAL Accuracy:  {val_acc:.2f}%, Macro-F1: {val_f1:.4f}')\n",
                    "print(f'  TEST Accuracy: {test_acc:.2f}%, Macro-F1: {test_f1:.4f}')",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Display Milestone 1 Summary Tables\n",
                    "Displaying Table 1.2 (Feature Sets) and Table 1.4 (mRMR Feature Selection).",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df_1_2 = pd.read_csv('results/tables/table_1_2_feature_sets.csv')\n",
                    "print('=== TABLE 1.2: FEATURE SETS EVALUATION ===')\n",
                    "df_1_2",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df_1_4 = pd.read_csv('results/tables/table_1_4_feature_selection.csv')\n",
                    "print('=== TABLE 1.4: mRMR FEATURE SELECTION ON ALL ===')\n",
                    "df_1_4",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Visualizations\n",
                    "Visualizing accuracy comparisons and spatial feature maps.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from PIL import Image\n",
                    "fig1 = Image.open('results/figures/fig_1_4_val_accuracy_vs_k.png')\n",
                    "plt.figure(figsize=(14, 8))\n",
                    "plt.imshow(fig1)\n",
                    "plt.axis('off')\n",
                    "plt.title('Figure 1.4: Validation Accuracy vs K across Feature Sets')\n",
                    "plt.show()",
                ],
            },
        ],
        "metadata": {
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 2,
    }

    out_path = "notebooks/milestone1_demo.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Generated {out_path} successfully!")


if __name__ == "__main__":
    generate_demo_notebook()
