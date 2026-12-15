# Milestone 2: how to run it

Everything runs on Google Colab. Laptop A has Colab Pro, laptop B has free Colab.
Times in the tables are estimates. The real runs (December 2026, all on a Tesla T4) are summarised in `README.md`.

## 1. One-time setup

1. The owner of the Drive folder `Milestone (2)` shares it with the other Google account as **Editor**.
2. On the other account: *Shared with me* > right-click `Milestone (2)` > **Organize > Add shortcut > My Drive**.
3. Open this folder on the PC and upload **what is inside it** (`src`, `notebooks`, `splits`, `tests`, `README_M2.md`) into
   `Milestone (2)`. Drive must show `Milestone (2)/src/m2`, with no extra folder in between.
4. Check the free Drive space: about 3 GB on account A and 10 GB on account B. Replaced checkpoints go to the Drive
   **trash and still use space**, so empty the trash if Drive gets full, especially during B2.

## 2. How to run a notebook

1. In Drive, double-click the notebook > *Open with Google Colaboratory*.
2. **Runtime > Change runtime type > GPU** (A0 does not need a GPU).
3. **Runtime > Run all**, then allow the Drive access.

**Try it first.** Set `SMOKE = True` in the first cell for a quick test on a few images with random weights. It saves
in `Milestone (2)/_smoke_test/`, and its accuracy is meaningless. Run the notebooks in the same order as below, because
each one needs the output of the previous ones. Then set `SMOKE = False`, use **Runtime > Restart session**, and
run for real. To repeat a smoke test from zero, delete `_smoke_test`.

## 3. Laptop A (Colab Pro)

| Step | Notebook | Wait for | Time | Result |
|---|---|---|---|---|
| 1 | `A0_setup_dataset` | | 5-10 min | dataset on Drive |
| 2 | `A1_classifiers_table_2_1` | A0 | 1.5-2 h | Table 2.1 and the list of 30 trials |
| 3 | `A2_hparam_search_table_2_4` | A1 | about 2.5 h, shared with B | 30 trials |
| 4 | `A3_final_results_and_figures` | A2, B1, B2 | 20 min | Tables 2.4 and 2.5, figures 2.1, 2.2, 2.3, 2.5 |

Use the same GPU type for the whole of A1, so that the training times of the three models are comparable.

## 4. Laptop B (free Colab)

| Step | Notebook | Wait for | Time | Result |
|---|---|---|---|---|
| 1 | `B1_semantic_segmentation_table_2_2` | A0 | 45 min | Table 2.2 |
| 2 | `B2_mask_rcnn_table_2_3` | B1 | 2.5 h | Tables 2.3 and 2.3b, figure 2.4 |
| 3 | `A2_hparam_search_table_2_4` | A1 | until the 30 trials are done | helps laptop A |
| 4 | `B3_demo_milestone2` | B1 | target under 5 min | repeats Table 2.2 |

For step 3, use **File > Save a copy in Drive** and change `LAPTOP = "A"` to `LAPTOP = "B"` in the copy. Otherwise both
laptops edit the same notebook file.

## 5. If something stops

- **Colab disconnects:** open the notebook and run all again. Finished trials, settings and Mask R-CNN epochs are skipped.
- **TEST is never evaluated twice.** The first result is saved in a `test_once.json` file. Do not delete these files.
- **A3 says some trials are missing:** run A2 again. If a laptop stopped in the middle of a trial, the other laptop can
  take that trial after 3 hours, or at once if you delete its `trial_XX.running` file in `results/hp_search`.
- **A file made by the other laptop is missing:** Drive can need a minute or two to sync. Wait, then run the cell again.
- **B2 prints skipped batches:** a few are normal with mixed precision. If it skips most batches of an epoch, that
  learning rate diverged, and its low VAL AP means it will not be chosen.

## 6. Push to GitHub (optional, last cell of A3)

1. On GitHub, create a fine-grained token for this repository only, with *Contents: Read and write*.
2. In Colab, click the key icon (Secrets), add the token as `GITHUB_TOKEN` and allow notebook access. Never paste it
   in a cell.
3. In the CONFIG cell of A3, fill in `GIT_NAME` and `GIT_EMAIL` and set `PUSH_TO_GITHUB = True`. Set `TAG_M2_FINAL = True`
   only for the final version, after the report PDF is in `report/`.

The push sends `src/m2`, `notebooks`, `tests` and `results`. Checkpoints (`.pth`) and the dataset stay on Drive.

## 7. Decisions to know for the oral exam

- **Border pixels:** merged into the pet for Mask R-CNN (mask = trimap 1 or 3). The U-Net predicts them as a class of
  their own, and the pet IoU comparison merges them for both models.
- **Choices use VAL only:** epoch, learning rate, freezing, best model and best trial. TEST is used once per final model.
  B3 repeats the saved U-Net's TEST numbers as a demonstration and decides nothing.
- **Head learning rate:** 10 times the backbone's, because the head starts from random weights.
- **Milestone 1 baseline size:** 27.52 M parameters. The Milestone 1 report says 28.29 M, which still counts the ImageNet
  head that was removed.
- **Times:** Milestone 1 was timed on the team laptop's CPU, including feature extraction. Milestone 2 classifier times are
  the forward pass only, on the Colab CPU and GPU. Say this next to figure 2.5.

| File in `src/m2` | What it contains |
|---|---|
| `env.py` | folders, seeds, hardware log, safe saving, TEST-once guard, GitHub push |
| `data.py` | splits, dataset files, images in RAM, masks, augmentation |
| `classify.py` | the three classifiers, training loop, random search, speed |
| `segment.py` | U-Net: training, mIoU, pet IoU per image |
| `instance.py` | Mask R-CNN: targets, training with resume, AP |
| `summary.py` | parameter counts, architecture tables, Milestone 1 costs |
| `plots.py` | all figures |

Unit tests: `pytest tests/test_m2.py`
