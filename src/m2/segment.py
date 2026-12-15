"""Part 2: U-Net (ResNet-34 encoder) for pet / background / border at 256 x 256."""
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import v2

from . import data, env

SIZE = 256
LEARNING_RATES = [1e-3, 3e-4, 1e-4]
CLASSES = ("pet", "background", "border")


def build_unet(pretrained=True):
    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, classes=3)


def normalize(images):
    """uint8 batch -> normalised float batch."""
    mean = torch.tensor(data.MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(data.STD, device=images.device).view(1, 3, 1, 1)
    return (images.float() / 255 - mean) / std


class SegmentationData(torch.utils.data.Dataset):
    """Images and masks already in RAM. Training: joint horizontal flip + ColorJitter on the image only."""

    def __init__(self, images, masks, train=False):
        self.images, self.masks, self.train = images, masks, train
        self.jitter = v2.ColorJitter(0.2, 0.2, 0.2)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image, mask = self.images[i], self.masks[i]
        if self.train:
            if torch.rand(1) < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            image = self.jitter(image)
        return image, mask.long()


def load_segmentation(split):
    return data.decode_images(split.image, SIZE, square=True), data.decode_masks(split.trimap, SIZE)


# ---------- metrics ----------
def confusion(pred, gt):
    """3 x 3 pixel confusion matrix (rows = true class)."""
    return torch.bincount((gt.long() * 3 + pred.long()).flatten(), minlength=9).reshape(3, 3).cpu()


def iou_scores(cm):
    """IoU = TP / (TP + FP + FN) per class, from the confusion matrix accumulated over all pixels."""
    cm = cm.double()
    tp = cm.diag()
    iou = tp / (cm.sum(0) + cm.sum(1) - tp)
    return {"miou": iou.mean().item(), **{f"iou_{c}": v.item() for c, v in zip(CLASSES, iou)},
            "pixel_acc": (tp.sum() / cm.sum()).item()}


@torch.no_grad()
def evaluate(model, loader, device):
    """Return (metrics including the mean loss, predicted class maps as a uint8 tensor)."""
    model.eval()
    cm, loss, predictions = torch.zeros(3, 3, dtype=torch.long), 0.0, []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            logits = model(normalize(images))
        loss += nn.functional.cross_entropy(logits.float(), masks).item() * len(images)
        pred = logits.argmax(1)
        cm += confusion(pred, masks)
        predictions.append(pred.byte().cpu())
    predictions = torch.cat(predictions)
    return {"loss": loss / len(predictions), **iou_scores(cm)}, predictions


# ---------- training ----------
def train(cfg, lr, train_data, val_data, max_epochs=30, patience=5):
    """Pixel-wise cross-entropy, AdamW + OneCycle, early stopping on VAL mIoU."""
    env.seed_everything()
    device, use_amp = cfg.device, cfg.device.type == "cuda"
    train_loader = env.make_loader(SegmentationData(*train_data, train=True), 16, cfg, shuffle=True, drop_last=True)
    val_loader = env.make_loader(SegmentationData(*val_data), 32, cfg)
    model = build_unet(cfg.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = min(len(train_loader), cfg.max_batches or len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps * max_epochs + 1)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best, best_state, curves, start = {"miou": -1.0}, None, [], time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = seen = 0
        for step, (images, masks) in enumerate(train_loader):
            if step == steps:
                break
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, torch.float16, enabled=use_amp):
                loss = nn.functional.cross_entropy(model(normalize(images)), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item() * len(images)
            seen += len(images)
        val, _ = evaluate(model, val_loader, device)
        curves.append({"epoch": epoch, "train_loss": total_loss / seen, "val_loss": val["loss"],
                       "val_miou": val["miou"], "val_pixel_acc": val["pixel_acc"]})
        print(f"  epoch {epoch:2d}  train loss {total_loss / seen:.3f}  |  VAL loss {val['loss']:.3f}"
              f" mIoU {val['miou']:.4f}")
        if val["miou"] > best["miou"]:
            best = {**val, "best_epoch": epoch}
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        elif epoch - best["best_epoch"] >= patience:
            break
    result = {"lr": lr, **best, "epochs_run": len(curves), "train_minutes": (time.time() - start) / 60,
              "gpu": env.hardware()["gpu"]}
    return result, best_state, pd.DataFrame(curves)


def run_setting(cfg, lr, train_data, val_data, max_epochs=30, patience=5):
    """Train one learning rate, or skip it if finished. semseg_best.pth keeps the best VAL mIoU."""
    result_file = cfg.results / "semantic" / f"lr_{lr:g}.json"
    if result_file.exists():
        return env.read_json(result_file)
    print(f"U-Net lr={lr:g}")
    result, state, curves = train(cfg, lr, train_data, val_data, max_epochs, patience)
    best_json = cfg.checkpoints / "semseg_best.json"
    if not best_json.exists() or result["miou"] > env.read_json(best_json)["miou"]:
        env.save_checkpoint(cfg.checkpoints / "semseg_best.pth", {"state": state, "meta": result})
        env.write_json(best_json, result)
    env.save_csv(result_file.with_suffix(".csv"), curves)
    env.write_json(result_file, result)
    return result


def load_best(cfg):
    ckpt = env.load_checkpoint(cfg.checkpoints / "semseg_best.pth")
    model = build_unet(pretrained=False)
    model.load_state_dict(ckpt["state"])
    return model.to(cfg.device).eval(), ckpt["meta"]


# ---------- pet IoU per image, used for the comparison with Mask R-CNN ----------
def binary_iou(pred, gt):
    """IoU of two boolean masks; NaN when the image has no pet pixel at all in the ground truth."""
    return float((pred & gt).sum() / (pred | gt).sum()) if gt.any() else float("nan")


def upsample(pred, height, width):
    """Class map 256 x 256 -> original size with NEAREST."""
    return np.array(Image.fromarray(pred).resize((width, height), Image.Resampling.NEAREST))


def pet_iou_one(pred, trimap_path):
    """merged: pet + border counts as pet (same definition as Mask R-CNN). strict: pet pixels only."""
    trimap = data.load_trimap(trimap_path)
    pred = upsample(pred, *trimap.shape)
    return {"iou_merged": binary_iou(pred != 1, data.pet_mask(trimap)),
            "iou_strict": binary_iou(pred == 0, trimap == 1)}


def pet_iou_per_image(predictions, split):
    rows = [{"image_name": n, **pet_iou_one(p, t)}
            for n, t, p in zip(split.image_name, split.trimap, predictions.numpy())]
    return pd.DataFrame(rows)


def test_result(cfg, model, split):
    """Evaluate on TEST (always call this through env.test_once) and save the per-image pet IoU."""
    loader = env.make_loader(SegmentationData(*load_segmentation(split)), 32, cfg)
    metrics, predictions = evaluate(model, loader, cfg.device)
    env.save_csv(cfg.results / "semantic" / "test_pet_iou.csv", pet_iou_per_image(predictions, split))
    return metrics


test_result.__test__ = False
