# CSE480 Machine Vision Project: Oxford-IIIT Pet

Ain Shams University, Fall 2026.

We recognise the **37 cat and dog breeds** of the Oxford-IIIT Pet dataset (7,349 photos), and in Milestone 2 we also
segment the pet in each photo. Random guessing gets 2.7 %.

| Milestone | What we built | Best TEST result |
|---|---|---|
| 1 | Classical pipeline written from scratch: preprocessing, handcrafted features, frozen Swin-T features, BoVW, mRMR, K-NN | **89.70 %** (frozen Swin-T + K-NN) |
| 2 | Deep learning in PyTorch: 3 fine-tuned classifiers, random search, U-Net, Mask R-CNN | **94.52 %** (tuned ConvNeXt-Tiny) |

**For the TA**

| What | Where |
|---|---|
| Final report | [`report/CSE480_Milestone2_Final_Report.pdf`](report/CSE480_Milestone2_Final_Report.pdf) (Milestone 1: [`CSE480_Milestone1_Final_Report.pdf`](report/CSE480_Milestone1_Final_Report.pdf)) |
| Code | [`src/`](src), [`notebooks/`](notebooks), [`tests/`](tests) |
| Runs: per-trial logs, training curves, hardware used | [`results/`](results) |
| Result tables and figures | [`results/tables/`](results/tables), [`results/figures/`](results/figures) |
| Trained models, dataset copy and everything above | [Google Drive project folder](https://drive.google.com/drive/folders/1n7mvA2kh0RKXKH83xQT2InSnTgwukdsS?usp=sharing) |

## How to run

**Quick check (a few minutes, no training).** `notebooks/B3_demo_milestone2.ipynb` reloads the trained U-Net and
reproduces Table 2.2. The notebooks write to their folder, so use your own copy:

1. In your Google Drive, make a folder named `Milestone (2)` and put `src/`, `splits/`, `results/` and `notebooks/` from
   this repository in it.
2. From the [Drive project folder](https://drive.google.com/drive/folders/1n7mvA2kh0RKXKH83xQT2InSnTgwukdsS?usp=sharing),
   copy into it the `Dataset/` folder and, inside a `checkpoints/` folder, `semseg_best.pth` and `semseg_best.json`.
3. Open `B3_demo_milestone2.ipynb` in Google Colab, choose **Runtime > Change runtime type > GPU**, then
   **Runtime > Run all**, and allow the Drive access.

Team members with edit access only need a shortcut to the project folder in *My Drive*.

**Full training.** In the same folder, run the notebooks on a Colab GPU in this order:
`A0`, `A1`, `A2`, `B1`, `B2`, `A3`. Set `SMOKE = True` in the first cell for a quick test on a few images. If Colab
disconnects, run all again: finished work is skipped. For the same reason, leave out `results/` and
`checkpoints/` if you want to train from zero.

**Milestone 1.** `notebooks/milestone1_demo.ipynb` uses the cached features in `features/`.

**Unit tests.** `pytest tests/test_m2.py`

## Data and the rule we never break

The splits come from Milestone 1 (`splits/splits.csv`) and are never regenerated:

| Split | Images | Used for |
|---|---|---|
| TRAIN | 2,944 | the weights |
| VAL | 736 | **every** choice: epochs, learning rate, freezing, hyper-parameters, best model |
| TEST | 3,669 | **once** per final model |

The "once" is enforced in code: the first TEST result is written to a `test_once.json` file, and running a notebook
again reads that file instead of evaluating TEST again. Seed 42 is used everywhere.

## Milestone 2

Everything runs on Google Colab (Tesla T4 GPU) through seven notebooks in `notebooks/`. The code is in `src/m2/`,
and the training and evaluation loops are our own (no Hugging Face `Trainer`, no Lightning). How to run them is in
[How to run](#how-to-run).

| Notebook | What it does | Output |
|---|---|---|
| `A0_setup_dataset` | downloads the dataset to Drive once and checks the split sizes | |
| `A1_classifiers_table_2_1` | fine-tunes ResNet-50, Swin-T and ConvNeXt-T, 4 trials each | Table 2.1 |
| `A2_hparam_search_table_2_4` | 30-trial random search on the best classifier | trials for Table 2.4 |
| `A3_final_results_and_figures` | tests the tuned model once and draws the figures | Tables 2.4, 2.5, Figures 2.1, 2.2, 2.3, 2.5 |
| `B1_semantic_segmentation_table_2_2` | U-Net with 3 classes: pet, background, border | Table 2.2 |
| `B2_mask_rcnn_table_2_3` | Mask R-CNN with 1 class (pet) | Tables 2.3, 2.3b, Figure 2.4 |
| `B3_demo_milestone2` | reloads the saved U-Net and reproduces Table 2.2 | check |

### Part 1: three fine-tuned classifiers (Table 2.1)

One CNN (ResNet-50), one transformer (Swin-T) and one modern CNN (ConvNeXt-T), all ImageNet weights from
torchvision, 224 x 224 input. All three get the same augmentation, loss, optimiser (AdamW), epoch budget and
early-stopping rule on VAL. Each model had 4 trials: 2 learning rates x 2 freezing choices (nothing frozen, or the
first 2 stages frozen). The new head trains with 10 times the backbone's learning rate, because it starts from random
weights.

| Model | Params (M) | Trainable (M) | VAL acc | TEST acc | TEST macro-F1 | GPU ms/img | CPU ms/img |
|---|---|---|---|---|---|---|---|
| M1 best: frozen Swin-T + K-NN | 27.52 | 0 | 91.58 | 89.70 | 0.894 | | 53.4 |
| ResNet-50 | 23.58 | 23.58 | 95.92 | 92.42 | 0.923 | 6.9 | 152.2 |
| Swin-T | 27.55 | 26.35 | 95.79 | 92.91 | 0.928 | 19.6 | 173.6 |
| **ConvNeXt-T** | 27.85 | 26.61 | **96.74** | **93.59** | **0.935** | 7.5 | 148.7 |

Fine-tuning Swin-T instead of freezing it adds **3.2 points** on TEST (89.70 to 92.91). ConvNeXt-T was best on VAL,
so it is the one we tuned.

### Part 1b: random search on ConvNeXt-T (Table 2.4, Figure 2.2)

30 trials, 7 hyper-parameters: learning rate, weight decay, batch size, head dropout, label smoothing, augmentation
strength and number of frozen stages. The trial list is drawn once with seed 42 and saved, so both laptops worked
through the same list. No trial touched TEST.

- VAL accuracy over the 30 trials: 94.57 % to 97.42 %, median 96.20 %. Total training time 114 min.
- **Chosen: trial 20**: lr 1.65e-4, weight decay 0.0022, batch 64, dropout 0.14, label smoothing 0.02, medium
  augmentation, 3 frozen stages. VAL 97.42 %, best epoch 8.
- **TEST (once): 94.52 % accuracy, macro-F1 0.944.** That is 0.9 points above the untuned ConvNeXt-T and
  **4.8 points above Milestone 1**.
- What the search shows: freezing the first 3 stages worked best (mean VAL 97.0 % against 95.8 to 96.0 % for 0 to
  2 frozen stages), and strong augmentation hurt (95.5 % against 96.6 % for medium). With only 2,944 training images,
  keeping most pretrained features fixed is better than retraining them.

### Part 2: semantic segmentation (Table 2.2)

U-Net with a ResNet-34 ImageNet encoder (`segmentation_models_pytorch`), 256 x 256 input, 3 classes from the
trimap: pet, background and the border line around the pet. Masks are resized with nearest neighbour only.
3 learning rates were tried and the best was chosen on VAL mIoU.

| Split | mIoU | IoU pet | IoU background | IoU border | Pixel acc |
|---|---|---|---|---|---|
| VAL (lr 1e-4, epoch 17) | 0.812 | 0.894 | 0.944 | 0.598 | 0.938 |
| TEST | **0.813** | 0.886 | 0.942 | 0.610 | 0.935 |

9.2 ms per image on the T4. The border class is the hardest (IoU about 0.6), because it is a thin line only a few
pixels wide, so a one-pixel shift already costs a lot of IoU. `B3_demo_milestone2` reloads the saved model and gets the
same numbers again (largest difference 0.0001).

### Part 3: instance segmentation (Tables 2.3 and 2.3b, Figure 2.4)

Mask R-CNN ResNet-50 FPN (COCO weights), with new box and mask predictors for one class: pet. 2 learning rates,
8 epochs each, SGD with warm-up and cosine decay, chosen on VAL mask AP.

**How the targets are made from the trimap.** The mask is pet + border (trimap 1 or 3), and the box is the tight box
around that mask. About 30 % of TRAIN/VAL trimaps also have a border line traced along the edge of the photo that
touches no pet pixel. Those stray pieces are dropped, otherwise the "pet" box covers the whole photo. This fix was made
after a first run, and B2 was trained again; the last row of the table below is that first run.

| Split | Box AP50 | Box AP | Mask AP50 | Mask AP |
|---|---|---|---|---|
| VAL (lr 0.005, epoch 7) | 0.988 | 0.881 | 0.988 | 0.853 |
| **TEST** | **0.989** | **0.882** | **0.988** | **0.863** |
| TEST, first run before the fix | 0.987 | 0.839 | 0.987 | 0.857 |

The fix raised VAL box AP from 0.75 to 0.88, and VAL and TEST now agree. 38.6 ms per image on the T4.

**U-Net against Mask R-CNN on the same 3,662 TEST images** (pet IoU at the original image size, pet = pet + border
for both):

| Model | Mean pet IoU | Median | Wins on |
|---|---|---|---|
| U-Net | 0.916 | 0.930 | 47.5 % of images |
| Mask R-CNN | **0.921** | **0.933** | 52.5 % of images |

The two are very close. Mask R-CNN is slightly better on average, probably because it predicts one whole object
instead of labelling each pixel on its own. The U-Net is about 4 times faster.

### Accuracy against cost, both milestones (Table 2.5, Figure 2.5)

On the Pareto front (best accuracy for a given CPU time) are the Milestone 1 handcrafted and Swin-T K-NN pipelines
at the cheap end, and the **tuned ConvNeXt-T** at the accurate end: 94.5 % TEST, 131 ms per image on the Colab CPU,
8 ms on the GPU. Milestone 1 times include feature extraction on the team laptop's CPU; Milestone 2 times are the
forward pass on the Colab CPU, so the CPUs are different machines.

## Conclusion

1. **Fine-tuning beats frozen features.** All three fine-tuned networks beat the best Milestone 1 pipeline by 2.7 to
   3.9 points on TEST, and the tuned ConvNeXt-T reaches **94.52 %**, 4.8 points above Milestone 1.
2. **Tuning helps a little, and it tells us why.** The random search added 0.9 points. The best settings kept most of
   the pretrained network frozen and used moderate augmentation, which fits a small dataset of 80 images per breed.
3. **Segmentation works well on the pet, less on the border.** The U-Net reaches 0.81 mIoU and 0.89 pet IoU; the thin
   border class is the weak point. Mask R-CNN reaches 0.86 mask AP and is slightly better than the U-Net on pet IoU.
4. **Labels matter as much as models.** Stray frame lines in the trimaps made the boxes wrong; dropping them raised
   box AP by about 0.13 on VAL without changing the model.
5. **Honest evaluation.** Every choice was made on VAL and every final model saw TEST once. All models lose about
   3 points from VAL to TEST, which is the expected cost of choosing the best of many runs on VAL.

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | Milestone 1 code (`data`, `features`, `models`, ...) and Milestone 2 code (`src/m2`) |
| `notebooks/` | Milestone 1 demo and the 7 Milestone 2 Colab notebooks |
| `tests/` | unit tests; Milestone 2: `pytest tests/test_m2.py` (36 tests) |
| `results/tables/`, `results/figures/` | every table (CSV) and figure (PNG) of both milestones |
| `results/classifiers`, `hp_search`, `semantic`, `instance` | per-trial JSON and training curves, TEST-once files, timings |
| `results/hardware/` | GPU, CPU and library versions of every notebook run |
| `report/` | the reports |
| `splits/`, `features/` | Milestone 1 splits and cached features |

Model checkpoints (`.pth`) and the dataset stay on Google Drive and are not in this repository.

## Figures

| | |
|---|---|
| Training and VAL curves of every model | ![Figure 2.1](results/figures/fig_2_1_training_curves.png) |
| VAL accuracy against each hyper-parameter | ![Figure 2.2](results/figures/fig_2_2_hparam_tuning.png) |
| Confusion matrices on TEST | ![Figure 2.3](results/figures/fig_2_3_confusion_matrices.png) |
| Predictions next to the ground truth | ![Figure 2.4](results/figures/fig_2_4_segmentation_predictions.png) |
| Accuracy against cost, both milestones | ![Figure 2.5](results/figures/fig_2_5_accuracy_vs_cost_all_milestones.png) |
