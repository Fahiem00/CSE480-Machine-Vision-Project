# CSE480: Machine Vision — Milestone 2 Execution Plan (Google Colab)

> **Instructions for the Executing AI:**
> You are taking over **Milestone 2** of the CSE480 Machine Vision project (`Project Description_Fall 26.pdf`), running on **Google Colab (GPU runtime)**.
> Do **not** alter Milestone 1 data splits, Milestone 1 results, or the raw dataset. Follow every rule in this document strictly—especially **zero data leakage**, **custom PyTorch training/evaluation loops**, and **exact deliverable schemas**.

---

## 1. Milestone 1 Summary & Context (Completed Locally)

Milestone 1 implemented traditional and frozen-representation image classification pipelines on the **Oxford-IIIT Pet** dataset (7,349 images, 37 cat/dog breeds).

### 1.1 Dataset & Fixed Splits (MUST BE REUSED VERBATIM)
* **Dataset location:** `Dataset/oxford-iiit-pet/` (`images/` and `annotations/trimaps/`, `annotations/xmls/`).
* **Split files (already generated & saved in `splits/`):**
  * `splits/train.txt` — **2,944 images** (80% of official `trainval.txt`, stratified by breed, `seed = 42`)
  * `splits/val.txt` — **736 images** (20% of official `trainval.txt`, stratified by breed, `seed = 42`)
  * `splits/test.txt` — **3,669 images** (official `test.txt`)
  * `splits/splits.csv` — Master index mapping `image_name`, `image_path`, `trimap_path`, `class_id` (1–37), `breed_name`, `species`, `split`.
  * **Colab Path Note:** `splits/splits.csv` contains Windows-style backslashes (e.g., `Dataset/oxford-iiit-pet\images\Abyssinian_10.jpg`). On Colab/Linux, always normalize `\` to `/` or construct paths directly from `image_name` + `Dataset/oxford-iiit-pet/images/<image_name>.jpg` and `trimaps/<image_name>.png`.
  * **Label Indexing Note:** `class_id` in `train.txt` / `splits.csv` is 1-indexed (`1..37`). Convert to 0-indexed (`0..36`) for PyTorch `CrossEntropyLoss`. Trimap masks have pixel values `{1: Pet, 2: Background, 3: Border}` (map to `{0, 1, 2}` for semantic segmentation).

### 1.2 Milestone 1 Key Results & Baseline to Beat
* **Preprocessing winner:** `128 × 128` resolution + Contrast Stretching (2%–98%).
* **Methods evaluated with scratch NumPy 1-NN and K-NN:**
  1. **Handcrafted (2,241 dims):** Colour stats/histograms (88) + LBP (295) + GLCM (40) + HOG (1,764) + Pooled HOG (54).
     * Tuned K-NN (`K=15, cosine`): VAL Acc = **16.03%**, TEST Acc = **11.09%** (Macro-F1: 0.1070).
  2. **Pretrained Frozen Transformer Backbone (Swin-Tiny, 768 dims, 224×224):**
     * 1-NN (Euclidean): VAL Acc = **90.90%**, TEST Acc = **87.54%** (Macro-F1: 0.8736).
     * **Best Milestone 1 K-NN (`K=9, cosine`):** **VAL Acc = 91.58%** (Macro-F1: **0.9147**), **TEST Acc = 89.70%** (Macro-F1: **0.8944**).
  3. **BoVW (SIFT + K-Means, V=100 dims):**
     * Tuned K-NN (`K=9, euclidean`): VAL Acc = **9.38%**, TEST Acc = **7.03%**.
  4. **ALL Concatenated (3,109 dims) & mRMR Feature Selection (`k ∈ {20, 50, 100}`):**
     * ALL (`K=15, cosine`): VAL Acc = **81.11%**, TEST Acc = **78.90%**.
     * mRMR (`k=100`, all 100 selected from Swin-Tiny): VAL Acc = **89.27%**, TEST Acc = **88.66%**.
* **Milestone 1 Cost Baseline (`results/tables/table_1_5_cost.csv`):**
  * Swin-Tiny feature extraction: `52.96 ms/img` (CPU), K-NN inference: `~0.32 ms/img` (on cached vectors), memory footprint `~9–45 MB`.
  * **Milestone 2 must compare all fine-tuned classifiers against this Best Milestone 1 K-NN (`89.70%` TEST Acc, `0.8944` Macro-F1).**

---

## 2. Google Colab Environment & Repository Setup

### 2.1 Workspace & Storage Strategy
1. **Mount Google Drive** at the top of the Colab notebook(s) so checkpoints, logs, and outputs survive Colab session disconnects:
   * Base project directory on Drive: `/content/drive/MyDrive/CSE480_Project/` (containing `Dataset/`, `splits/`, `src/`, `results/`, `features/`, `notebooks/`, `report/`).
   * Copy `Dataset/oxford-iiit-pet/` to local Colab SSD (`/content/oxford-iiit-pet/`) at session start for fast I/O during PyTorch DataLoader training, while writing all checkpoints, CSVs, and figures directly to Drive (or syncing back to Drive after each stage).
2. **Runtime & Dependencies:**
   * Select **GPU runtime** (T4 / L4 / A100). Log exact GPU model, VRAM, CPU, and PyTorch/CUDA versions in `results/` for the Protocol section.
   * Required packages: `torch`, `torchvision`, `timm`, `segmentation-models-pytorch` (or `transformers` for SegFormer), `pycocotools` or `torchmetrics`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `Pillow`.
3. **Code Structure:**
   * Keep Milestone 2 modular under `src/` (e.g., `src/m2_data/`, `src/m2_models/`, `src/m2_engine/`, `src/m2_eval/`) and orchestrate runs from clean Colab notebooks in `notebooks/`.
   * **Strict Rule:** Write your own PyTorch training and validation loops (`model.train()`, `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`, `model.eval()`, `with torch.no_grad():`). Do **not** use high-level black-box trainers (e.g., HuggingFace `Trainer`, PyTorch Lightning).

### 2.2 Global Reproducibility & Zero-Leakage Rules
* Fix random seeds (`seed = 42` for `random`, `numpy`, `torch`, `torch.cuda`).
* **TRAIN** (`2,944` imgs) is used exclusively for weight updates and training statistics.
* **VAL** (`736` imgs) is used exclusively for early stopping, model selection, and hyper-parameter tuning.
* **TEST** (`3,669` imgs) is evaluated **once** per final chosen model/configuration—never use TEST to pick epochs, learning rates, or architectures.

---

## 3. Milestone 2 Detailed Execution Plan

### Phase 1: Colab Environment, Datasets & Custom Training Engine
1. **Create PyTorch Dataset classes (`src/m2_data/datasets.py`):**
   * `PetClassificationDataset`: Loads image + 0-indexed breed label (`0..36`) using `splits/splits.csv` (normalizing paths for Linux).
   * `PetSemanticDataset`: Loads image + trimap mask (`{1,2,3}` → `{0: pet, 1: background, 2: border}`), resizes image with bilinear interpolation and mask with **nearest-neighbour interpolation** (`InterpolationMode.NEAREST`) to `256 × 256`.
   * `PetInstanceDataset`: Loads image + trimap mask, extracts binary pet instance mask and tight `[x_min, y_min, x_max, y_max]` bounding box, assigns label `1` (`pet`). **Explicitly document** whether trimap border pixels (`3`) are merged into the pet mask or excluded (recommended: merge border into pet or treat `mask == 1` consistently, and state the choice clearly in code and report).
2. **Build Custom Training & Evaluation Engine (`src/m2_engine/`):**
   * Classification loop: per-epoch train loss/acc, val loss/acc/macro-F1, early stopping on VAL, best-checkpoint saving, wall-clock training time, and single-image/batch inference latency measurement (`ms/img`).
   * Parameter & disk-size profiler: total params, trainable params, frozen params, and saved `state_dict` `.pth` file size (MB).

---

### Phase 2: Part 1 — Three Advanced Classifiers (Fair Comparison)
Fine-tune **three** ImageNet-pretrained models on **TRAIN** at `224 × 224` to predict the **37 breeds**:
1. **Convolutional Network:** e.g., `ResNet-50` or `EfficientNet-B0` (`timm` / `torchvision`).
2. **Vision Transformer:** e.g., `Swin-Tiny` (`swin_tiny_patch4_window7_224`), `ViT-B/16`, or `DeiT-S`. *(Using Swin-Tiny creates a direct, insightful comparison against Milestone 1's frozen Swin-Tiny + K-NN!)*
3. **Third Architecture of Choice:** e.g., `ConvNeXt-Tiny` or a second transformer.

**Strict Fairness Rules (Identical Across All 3 Models):**
* **Same data augmentation** (e.g., `RandomResizedCrop(224)`, `RandomHorizontalFlip()`, `ColorJitter`, ImageNet mean/std normalization).
* **Same loss function** (e.g., `CrossEntropyLoss`).
* **Same optimiser family** (e.g., `AdamW`).
* **Same epoch budget** (e.g., max 20–25 epochs) and **same early stopping rule on VAL** (e.g., patience = 5 on VAL accuracy/loss).
* **At most 8 hyper-parameter trials per model** (e.g., exploring LR and freezing strategy: which backbone stages/blocks to freeze vs. fine-tune, and replace/document the classification head).
* Save training/validation loss & accuracy curves for every model.
* Evaluate each model's best VAL checkpoint **once** on TEST (Accuracy, Macro-F1, Confusion Matrix, inference time, params, disk size).
* **Deliverable:** Populate **`results/tables/table_2_1_classifiers.csv`** comparing all 3 fine-tuned models + Best Milestone 1 K-NN (`89.70%` TEST Acc).

---

### Phase 3: Part 1b — Hyper-Parameter Tuning (Best Classifier Only)
1. Select the **single best classifier** of the three based on **VAL accuracy** from Phase 2.
2. Run a **Random Search of at most 30 trials** on **VAL**, tuning **at least 5 hyper-parameters**, for example:
   * Learning rate (e.g., log-uniform `[1e-5, 1e-3]`)
   * Weight decay (e.g., `[1e-5, 1e-1]`)
   * Batch size (e.g., `{16, 32, 64}`)
   * Classifier head dropout (e.g., `[0.0, 0.5]`)
   * Label smoothing (e.g., `[0.0, 0.2]`)
   * Augmentation strength (e.g., Light / Medium / Strong RandAugment or ColorJitter+Rotation)
   * Number of frozen layers/blocks (e.g., `{0, 1, 2, 3}` stages frozen)
3. Log every single trial's hyper-parameters, VAL accuracy, and VAL macro-F1.
4. Pick the single best configuration on VAL, evaluate it **once on TEST** (report TEST accuracy and macro-F1), and plot VAL accuracy against each of the tuned hyper-parameters.
5. **Deliverable:** Populate **`results/tables/table_2_4_hyperparameter_tuning.csv`**.

---

### Phase 4: Part 2 — Semantic Segmentation (3 Trimap Classes)
1. **Model:** Train one encoder-decoder network to predict the 3 trimap classes (`pet`, `background`, `border`) per pixel—e.g., **U-Net with a pretrained encoder** (`segmentation_models_pytorch.Unet`, e.g., `resnet34` or `resnet50` encoder), **DeepLabV3**, or **SegFormer**.
2. **Resolution & Interpolation:** Resize images and trimap masks to **`256 × 256`**, using **nearest-neighbour interpolation** for masks.
3. **Training:** Pixel-wise `CrossEntropyLoss`; tune **learning rate** and **epochs** on **VAL** (log all settings tried on VAL).
4. **Metrics on VAL and TEST:**
   * Mean IoU (**mIoU**) across all 3 classes
   * Per-class IoU (**Pet IoU**, **Background IoU**, **Border IoU**)
   * Overall **Pixel Accuracy**
   * Training time and inference time (`ms/img`).
5. **Deliverable:** Populate **`results/tables/table_2_2_semantic_segmentation.csv`** and save training/val curves + side-by-side prediction vs. ground-truth figures.

---

### Phase 5: Part 3 — Instance Segmentation (Mask R-CNN)
1. **Model:** Fine-tune a COCO-pretrained **Mask R-CNN** (`torchvision.models.detection.maskrcnn_resnet50_fpn` or `maskrcnn_resnet50_fpn_v2`), replacing the box predictor and mask predictor heads for `num_classes = 2` (`0 = background`, `1 = pet`).
2. **Target Construction:** Build binary instance mask + bounding box from the trimap (`state clearly whether border pixels are merged into pet`).
3. **Training:** Train with Mask R-CNN's built-in multi-task loss (`loss_classifier`, `loss_box_reg`, `loss_mask`, `loss_objectness`, `loss_rpn_box_reg`). Tune **learning rate** and **epochs** on **VAL**.
4. **Metrics on VAL and TEST (using `pycocotools` or `torchmetrics`):**
   * **Box AP** at `IoU = 0.50` and `IoU = 0.50:0.95`
   * **Mask AP** at `IoU = 0.50` and `IoU = 0.50:0.95`
   * Inference time (`ms/img`).
5. **Cross-Task Comparison:**
   * Compute **pet-class IoU** of Mask R-CNN's predicted masks and compare it directly against the **Semantic Segmentation** model's pet-class IoU on the **exact same TEST images**, accompanied by side-by-side visual examples.
6. **Deliverable:** Populate **`results/tables/table_2_3_instance_segmentation.csv`**.

---

### Phase 6: Required Figures, Cost-Benefit Synthesis & Submission Packaging
1. **Generate all required Milestone 2 figures (`results/figures/`):**
   * `fig_2_1_training_curves.png`: Training & validation loss/accuracy (or mIoU/AP) curves for **every** trained model (3 classifiers, tuned best classifier, semantic seg, Mask R-CNN).
   * `fig_2_2_hparam_tuning.png`: VAL accuracy vs. each of the 5+ tuned hyper-parameters.
   * `fig_2_3_confusion_matrices.png`: Confusion matrices for the fine-tuned classifiers.
   * `fig_2_4_segmentation_predictions.png`: Input image, ground truth, Semantic Segmentation prediction, and Mask R-CNN box+mask prediction side-by-side on the same TEST images.
   * `fig_2_5_accuracy_vs_cost_all_milestones.png`: **Accuracy vs. Cost** scatter/Pareto plot covering **every configuration from both Milestone 1 and Milestone 2** (combining `table_1_2` / `table_1_5` with `table_2_1`).
2. **Demonstration Notebook (`notebooks/demo_milestone2.ipynb`):**
   * Clean, standalone Colab/Jupyter notebook that loads a saved checkpoint + cached test/val subset and reproduces **one Milestone 2 table** (e.g., Table 2.1 or Table 2.2 evaluation on VAL/TEST) in **under 5 minutes**.
3. **Report Inputs & Architecture Diagrams:**
   * Export exact layer-by-layer summaries (input/output tensor shapes, total/frozen/trainable/new parameter counts, head architecture) for every network (Milestone 1 frozen Swin-Tiny, 3 classifiers, Semantic Seg, Mask R-CNN) so block diagrams and the 8-section Milestone 2 PDF report (`report/`) can be compiled cleanly.
4. **Sync & Git Tag:**
   * Ensure all `src/`, `results/tables/*.csv`, `results/figures/*.png`, `notebooks/`, and `report/` are synced back from Google Drive to the repository, and tag the final Milestone 2 commit as **`m2-final`**.