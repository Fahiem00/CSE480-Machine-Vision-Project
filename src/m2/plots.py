"""All Milestone 2 figures."""
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator, NullFormatter, ScalarFormatter

from . import data, env, instance, segment
from .summary import pareto

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"              # checked to be colour-blind safe together
INK, GREY = "#191919", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "axes.axisbelow": True, "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK,
                     "axes.titlesize": 10, "legend.frameon": False, "lines.linewidth": 2})


def _save(fig, cfg, name):
    fig.savefig(cfg.figures / name, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def training_curves(cfg, runs):
    """Fig 2.1. `runs` = [(title, curves table, train metric column or None, VAL metric column, metric label)]."""
    fig, axes = plt.subplots(2, len(runs), figsize=(3.4 * len(runs), 6), squeeze=False)
    for (title, curves, train_metric, val_metric, label), (top, bottom) in zip(runs, axes.T):
        top.plot(curves.epoch, curves.train_loss, color=BLUE, marker="o", ms=4, label="train")
        top.plot(curves.epoch, curves.val_loss, color=ORANGE, marker="o", ms=4, label="VAL")
        top.set(title=title, ylabel="loss")
        if train_metric:
            bottom.plot(curves.epoch, curves[train_metric], color=BLUE, marker="o", ms=4, label="train")
        bottom.plot(curves.epoch, curves[val_metric], color=ORANGE, marker="o", ms=4, label="VAL")
        best = curves[val_metric].idxmax()
        bottom.axvline(curves.epoch[best], color=GREY, lw=1, ls="--")
        bottom.set(xlabel="epoch (dashed = chosen on VAL)", ylabel=label)
        for ax in (top, bottom):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].legend()
    fig.tight_layout()
    _save(fig, cfg, "fig_2_1_training_curves.png")


def hparam_tuning(cfg, trials, chosen):
    """Fig 2.2: VAL accuracy against each of the 7 tuned hyper-parameters."""
    names = {"lr": "learning rate", "wd": "weight decay", "batch": "batch size", "dropout": "head dropout",
             "label_smoothing": "label smoothing", "aug": "augmentation", "frozen": "frozen stages"}
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharey=True)
    best = trials[trials.trial == chosen].iloc[0]
    order = {"light": 0, "medium": 1, "strong": 2}
    limits = {"lr": (8e-6, 6.5e-4), "wd": (7e-5, 1.4e-1), "batch": (10, 70), "dropout": (-0.03, 0.53),
              "label_smoothing": (-0.01, 0.21), "aug": (-0.3, 2.3), "frozen": (-0.3, 3.3)}     # the search ranges
    for ax, (key, label) in zip(axes.flat, names.items()):
        x = trials[key].map(order) if key == "aug" else trials[key]
        x_best = order[best[key]] if key == "aug" else best[key]
        ax.scatter(x, 100 * trials.val_acc, s=40, color=BLUE, edgecolor="white", label="trial")
        ax.scatter([x_best], [100 * best.val_acc], s=170, marker="*", color=ORANGE, edgecolor=INK, lw=0.7, zorder=3,
                   label=f"chosen (trial {chosen})")
        ax.set_xlabel(label)
        if key in ("lr", "wd"):
            ax.set_xscale("log")
        if key == "aug":
            ax.set_xticks(list(order.values()), list(order))
        if key in ("batch", "frozen"):
            ax.set_xticks([16, 32, 64] if key == "batch" else [0, 1, 2, 3])
        ax.set_xlim(limits[key])
    for ax in axes[:, 0]:
        ax.set_ylabel("VAL accuracy (%)")
    axes[1, 3].axis("off")
    axes[1, 3].legend(*axes[0, 0].get_legend_handles_labels(), loc="center")
    fig.tight_layout()
    _save(fig, cfg, "fig_2_2_hparam_tuning.png")


def confusion_matrices(cfg, matrices, breeds):
    """Fig 2.3: TEST confusion matrices, each row as % of the images of that breed."""
    fig, axes = plt.subplots(2, 2, figsize=(19, 18))
    for ax, (title, cm) in zip(axes.flat, matrices.items()):
        share = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
        im = ax.imshow(share, cmap="Blues", vmin=0, vmax=100)
        ax.set(title=f"{title}: TEST accuracy {100 * np.trace(cm) / cm.sum():.2f} %", xlabel="predicted", ylabel="true")
        ax.set_xticks(range(37), breeds, rotation=90, fontsize=7)
        ax.set_yticks(range(37), breeds, fontsize=7)
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.5, label="% of the true breed")
    _save(fig, cfg, "fig_2_3_confusion_matrices.png")


def _overlay(image, mask, color):
    image = image.astype(float)
    image[mask] = 0.45 * image[mask] + 0.55 * np.array(plt.matplotlib.colors.to_rgb(color)) * 255
    return image.astype(np.uint8)


def segmentation_predictions(cfg, unet, mask_rcnn, split, n=6):
    """Fig 2.4: image | ground truth | U-Net | Mask R-CNN on the same TEST images."""
    rows = split.sample(n, random_state=env.SEED).reset_index(drop=True)
    images = data.decode_images(rows.image, segment.SIZE, square=True).to(cfg.device)
    with torch.no_grad():
        unet_pred = unet(segment.normalize(images)).argmax(1).byte().cpu().numpy()
    rcnn_pred = instance.predict(mask_rcnn, rows, cfg)
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.3 * n))
    for (_, row), ax, classes, p in zip(rows.iterrows(), axes, unet_pred, rcnn_pred):
        image = np.array(data.Image.open(row.image).convert("RGB"))
        trimap = data.load_trimap(row.trimap)
        classes = segment.upsample(classes, *trimap.shape)
        gt = data.pet_mask(trimap)
        ax[0].imshow(image)
        ax[0].set_title(row.image_name)
        for a, classes_, title in ((ax[1], data.trimap_to_classes(trimap), "ground truth trimap"),
                                   (ax[2], classes, f"U-Net, pet IoU {segment.binary_iou(classes != 1, gt):.3f}")):
            a.imshow(_overlay(_overlay(image, classes_ == 0, BLUE), classes_ == 2, ORANGE))
            a.set_title(title)
        ax[3].set_title(f"Mask R-CNN, pet IoU {instance.pet_iou(trimap, p):.3f}")
        if p["scores"]:
            top = int(np.argmax(p["scores"]))
            x1, y1, x2, y2 = p["boxes"][top]
            ax[3].imshow(_overlay(image, instance.rle.decode(p["masks"][top]).astype(bool), BLUE))
            ax[3].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=AQUA, lw=2))
        else:
            ax[3].imshow(image)
        for a in ax:
            a.axis("off")
    fig.suptitle("Blue = pet, orange = border. Mask R-CNN has one class, with the border merged into the pet.", y=1.0)
    fig.tight_layout()
    _save(fig, cfg, "fig_2_4_segmentation_predictions.png")


def pet_iou_scatter(cfg, unet_iou, rcnn_iou):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(unet_iou, rcnn_iou, s=9, alpha=0.35, color=BLUE, edgecolor="none")
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
    ax.set(xlabel="U-Net pet IoU", ylabel="Mask R-CNN pet IoU", xlim=(0, 1), ylim=(0, 1),
           title="One dot = one TEST image (above the line: Mask R-CNN is better)")
    ax.set_aspect("equal")
    _save(fig, cfg, "fig_2_4b_pet_iou_scatter.png")


def _number_points(ax, points, gap=3.2):
    """Write each point's number. Points with almost the same cost get a stacked column of numbers with
    thin lines, so the numbers never overlap."""
    points, groups = sorted(points), []
    for p in points:
        if groups and p[0] < 1.12 * groups[-1][0][0]:
            groups[-1].append(p)
        else:
            groups.append([p])
    for group in groups:
        group.sort(key=lambda p: p[1])
        height = gap * (len(group) - 1)
        start = np.clip(np.mean([p[1] for p in group]) - height / 2, 2, 105 - height)
        x_text = max(p[0] for p in group) * 1.07
        for i, (x, y, number) in enumerate(group):
            ax.annotate(str(number), (x, y), xytext=(x_text, start + i * gap), fontsize=7, color=INK, va="center",
                        arrowprops={"arrowstyle": "-", "color": "#b0b0b0", "lw": 0.5, "shrinkA": 0, "shrinkB": 2})


def accuracy_vs_cost(cfg, table):
    """Fig 2.5: every configuration of both milestones. The Pareto front uses CPU times only, because
    Milestone 1 ran on a CPU; GPU times are shown separately."""
    fig, ax = plt.subplots(figsize=(11, 6.5))
    m1, m2 = table[table.milestone == "M1"], table[table.milestone == "M2"]
    ax.scatter(m1.cpu_ms, m1.test_acc, s=50, color=BLUE, edgecolor="white", label="Milestone 1, CPU", zorder=3)
    ax.scatter(m2.cpu_ms, m2.test_acc, s=70, color=ORANGE, marker="s", edgecolor="white", label="Milestone 2, CPU", zorder=3)
    ax.scatter(m2.gpu_ms, m2.test_acc, s=80, color=AQUA, marker="^", edgecolor="white", label="Milestone 2, GPU", zorder=3)
    cost, accuracy = table.cpu_ms.tolist(), table.test_acc.tolist()
    front = pareto(cost, accuracy)
    ax.step([cost[i] for i in front], [accuracy[i] for i in front], where="post", color=GREY, lw=1.2, ls="--",
            label="Pareto front (CPU)", zorder=2)
    ax.set(xscale="log", ylim=(0, 108), xlabel="time per image in ms, batch size 1 (log scale)", ylabel="TEST accuracy (%)",
           title="Accuracy versus cost, both milestones")
    ax.set_xticks([t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500) if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="center left")
    _number_points(ax, [(x, r.test_acc, i) for i, (_, r) in enumerate(table.iterrows(), start=1)
                        for x in (r.cpu_ms, r.gpu_ms) if x == x])              # x == x is False for NaN
    names = "\n".join(f"{i:2d}  {r.config}  ({r.test_acc:.1f} %)" for i, (_, r) in enumerate(table.iterrows(), start=1))
    ax.text(1.02, 1.0, names, transform=ax.transAxes, va="top", fontsize=8, linespacing=1.45)
    _save(fig, cfg, "fig_2_5_accuracy_vs_cost_all_milestones.png")


def image_trimap_examples(split, n=4):
    """A0: a quick visual check of the dataset."""
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6))
    for (_, row), (top, bottom) in zip(split.sample(n, random_state=env.SEED).iterrows(), axes.T):
        top.imshow(data.Image.open(row.image).convert("RGB"))
        top.set_title(row.image_name)
        bottom.imshow(data.load_trimap(row.trimap), vmin=1, vmax=3)
        top.axis("off"), bottom.axis("off")
    plt.show()
