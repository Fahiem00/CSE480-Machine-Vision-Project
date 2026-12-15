"""Part 3: Mask R-CNN (ResNet-50 FPN, COCO) with one class, pet.

Targets come from the trimap. DECISION: the border pixels are merged into the pet, so
mask = trimap in {1, 3}, minus stray border pieces with no pet pixel (see instance_mask). The box is
the tight box of that mask, the label is 1 and there is one instance per image.
"""
import contextlib
import io
import math
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pycocotools import mask as rle
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy import ndimage
from torchvision.models import resnet50
from torchvision.models.detection import MaskRCNN, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import FrozenBatchNorm2d
from torchvision.transforms.v2.functional import pil_to_tensor

from . import data, env
from .classify import warmup_cosine
from .segment import binary_iou

LEARNING_RATES = [0.005, 0.01]
EMPTY = {"boxes": [], "scores": [], "masks": []}


def build_maskrcnn(pretrained=True, detections_per_image=100):
    """Built by hand: maskrcnn_resnet50_fpn(weights=None) would use normal BatchNorm and unfreeze every
    layer, so a trained checkpoint would not reload. Here both cases give exactly the same network."""
    backbone = resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
    backbone = _resnet_fpn_extractor(backbone, trainable_layers=3)          # conv1 + layer1 stay frozen
    model = MaskRCNN(backbone, num_classes=91, min_size=512, max_size=640,
                     box_detections_per_img=detections_per_image)
    if pretrained:
        model.load_state_dict(MaskRCNN_ResNet50_FPN_Weights.COCO_V1.get_state_dict(progress=False))
    for module in model.modules():
        if isinstance(module, FrozenBatchNorm2d):
            module.eps = 0.0                                                # torchvision does this for COCO_V1
    heads = model.roi_heads
    heads.box_predictor = FastRCNNPredictor(heads.box_predictor.cls_score.in_features, 2)
    heads.mask_predictor = MaskRCNNPredictor(heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    return model


def build_for(cfg, pretrained):
    model = build_maskrcnn(pretrained, 5 if cfg.smoke else 100)
    if cfg.smoke:
        model.roi_heads.score_thresh = 0.0                                  # random weights: force some detections
        for module in model.modules():
            if isinstance(module, FrozenBatchNorm2d):
                module.weight.fill_(0.2)                                    # random weights: keep activations finite
    return model.to(cfg.device)


# ---------- targets ----------
def instance_mask(trimap):
    """The merged pet mask without stray border pieces. DECISION: a connected piece (8-neighbours) is kept
    only if it has at least one pet pixel (1). In about 30% of TRAIN/VAL trimaps a thin line of border
    pixels (3) is traced along the image frame, away from the pet; with it, the tight box covered the
    whole photo. Real pet pieces split by an occluder (about 2% of images) all keep their pet pixels."""
    mask = data.pet_mask(trimap)
    labels, _ = ndimage.label(mask, np.ones((3, 3)))
    keep = np.unique(labels[trimap == 1])
    keep = keep[keep > 0]
    return np.isin(labels, keep) if len(keep) else mask


def make_target(trimap):
    mask = instance_mask(trimap)
    if not mask.any():                                                      # an image without pet pixels
        return {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64),
                "masks": torch.zeros(0, *mask.shape, dtype=torch.uint8)}
    ys, xs = np.where(mask)
    box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]                  # right and bottom are exclusive
    return {"boxes": torch.tensor([box], dtype=torch.float32), "labels": torch.ones(1, dtype=torch.int64),
            "masks": torch.from_numpy(mask[None].astype(np.uint8))}


def hflip(image, target):
    width = image.shape[-1]
    boxes = target["boxes"].clone()
    boxes[:, [0, 2]] = width - target["boxes"][:, [2, 0]]
    return image.flip(-1), {**target, "boxes": boxes, "masks": target["masks"].flip(-1)}


class InstanceData(torch.utils.data.Dataset):
    """Original-size images; Mask R-CNN resizes and normalises them itself."""

    def __init__(self, split, train=False):
        self.images, self.trimaps, self.train = split.image.tolist(), split.trimap.tolist(), train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = pil_to_tensor(Image.open(self.images[i]).convert("RGB")).float() / 255
        target = make_target(data.load_trimap(self.trimaps[i]))
        return hflip(image, target) if self.train and torch.rand(1) < 0.5 else (image, target)


def collate(batch):
    return tuple(zip(*batch))                                               # images have different sizes


def to_device(images, targets, device):
    return [i.to(device) for i in images], [{k: v.to(device) for k, v in t.items()} for t in targets]


# ---------- prediction and average precision ----------
def encode(mask):
    return rle.encode(np.asfortranarray(mask.astype(np.uint8)))


@torch.no_grad()
def predict(model, split, cfg, batch_size=4):
    """Boxes, scores and RLE masks (mask probability > 0.5) at the original resolution."""
    model.eval()
    results = []
    for images, _ in env.make_loader(InstanceData(split), batch_size, cfg, collate_fn=collate):
        with torch.autocast(cfg.device.type, torch.float16, enabled=cfg.device.type == "cuda"):
            outputs = model([i.to(cfg.device) for i in images])
        for o in outputs:
            masks = (o["masks"][:, 0] > 0.5).cpu().numpy()
            results.append({"boxes": o["boxes"].tolist(), "scores": o["scores"].tolist(),
                            "masks": [encode(m) for m in masks]})
    return results


def coco_ap(trimaps, predictions):
    """Box AP and mask AP at IoU 0.5 and averaged over 0.5:0.95, with pycocotools."""
    images, annotations, box_results, mask_results = [], [], [], []
    for i, (trimap, p) in enumerate(zip(trimaps, predictions), start=1):
        images.append({"id": i, "height": trimap.shape[0], "width": trimap.shape[1]})
        target = make_target(trimap)
        for x1, y1, x2, y2 in target["boxes"].tolist():
            annotations.append({"id": len(annotations) + 1, "image_id": i, "category_id": 1, "iscrowd": 0,
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": int(target["masks"].sum()),
                                "segmentation": encode(target["masks"][0].numpy())})
        for (x1, y1, x2, y2), score, mask in zip(p["boxes"], p["scores"], p["masks"]):
            common = {"image_id": i, "category_id": 1, "score": score}
            box_results.append({**common, "bbox": [x1, y1, x2 - x1, y2 - y1]})
            mask_results.append({**common, "segmentation": mask})           # separate list: area comes from the mask
    if not box_results:
        return {"box_ap50": 0.0, "box_ap": 0.0, "mask_ap50": 0.0, "mask_ap": 0.0}
    ap = {}
    with contextlib.redirect_stdout(io.StringIO()):                         # pycocotools prints a lot
        gt = COCO()
        gt.dataset = {"info": {}, "images": images, "annotations": annotations,
                      "categories": [{"id": 1, "name": "pet"}]}
        gt.createIndex()
        for key, kind, results in (("box", "bbox", box_results), ("mask", "segm", mask_results)):
            ev = COCOeval(gt, gt.loadRes(results), kind)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            ap[f"{key}_ap50"], ap[f"{key}_ap"] = float(ev.stats[1]), float(ev.stats[0])
    return ap


@torch.no_grad()
def validation_loss(model, loader, cfg):
    """The multi-task loss on VAL. torchvision returns losses only in train mode; this changes nothing in
    the model because there are no gradients, no dropout and every BatchNorm is frozen."""
    model.train()
    total = seen = 0
    for images, targets in loader:
        images, targets = to_device(images, targets, cfg.device)
        with torch.autocast(cfg.device.type, torch.float16, enabled=cfg.device.type == "cuda"):
            total += sum(model(images, targets).values()).item() * len(images)
        seen += len(images)
    return total / seen


# ---------- training ----------
def run_setting(cfg, lr, train_split, val_split, max_epochs=8):
    """Train one learning rate. A resume state is saved on Drive after every epoch."""
    folder, name = cfg.results / "instance", f"maskrcnn_lr{lr:g}"
    result_file = folder / f"lr_{lr:g}.json"
    if result_file.exists():
        return env.read_json(result_file)
    device, use_amp = cfg.device, cfg.device.type == "cuda"
    resume_file = cfg.checkpoints / f"{name}_resume.pth"

    env.seed_everything()
    model = build_for(cfg, cfg.pretrained)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr, momentum=0.9, weight_decay=1e-4)
    steps = len(train_split) // 4
    steps = min(steps, cfg.max_batches or steps)
    warmup = min(500, steps * max_epochs // 4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(warmup, steps * max_epochs))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    curves, best, minutes = [], {"mask_ap": -1.0}, 0.0
    if resume_file.exists():
        saved = env.load_checkpoint(resume_file)
        for part, key in ((model, "model"), (optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
            part.load_state_dict(saved[key])
        curves, best, minutes = saved["curves"], saved["best"], saved["minutes"]
        print(f"{name}: resuming after epoch {len(curves)}")

    val_trimaps = [data.load_trimap(p) for p in val_split.trimap]
    val_loader = env.make_loader(InstanceData(val_split), 4, cfg, collate_fn=collate)
    for epoch in range(len(curves) + 1, max_epochs + 1):
        start = time.time()
        env.seed_everything(env.SEED + epoch)                               # same order whether resumed or not
        loader = env.make_loader(InstanceData(train_split, train=True), 4, cfg, shuffle=True,
                                 seed=env.SEED + epoch, drop_last=True, collate_fn=collate)
        model.train()
        total = used = skipped = 0
        for step, (images, targets) in enumerate(loader):
            if step == steps:
                break
            images, targets = to_device(images, targets, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, torch.float16, enabled=use_amp):
                loss = sum(model(images, targets).values())                 # class + box + mask + RPN losses
            if math.isfinite(loss.item()):
                total, used = total + loss.item(), used + 1
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                skipped += 1                                                # logged in the curves, never hidden
            scheduler.step()
        minutes += (time.time() - start) / 60                               # training only, without evaluation
        row = {"epoch": epoch, "train_loss": total / max(1, used), "skipped_batches": skipped,
               "val_loss": validation_loss(model, val_loader, cfg),
               **coco_ap(val_trimaps, predict(model, val_split, cfg))}
        curves.append(row)
        print(f"  {name} epoch {epoch}  train loss {row['train_loss']:.3f}  |  VAL loss {row['val_loss']:.3f}"
              f"  box AP {row['box_ap']:.4f}  mask AP {row['mask_ap']:.4f}  (skipped batches: {skipped})")
        if row["mask_ap"] > best["mask_ap"]:
            best = {k: row[k] for k in ("box_ap50", "box_ap", "mask_ap50", "mask_ap")} | {"best_epoch": epoch}
            env.save_checkpoint(cfg.checkpoints / f"{name}_best.pth", {"state": model.state_dict(), "meta": {"lr": lr, **best}})
        env.save_checkpoint(resume_file, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "curves": curves, "best": best, "minutes": minutes})
    env.save_csv(result_file.with_suffix(".csv"), pd.DataFrame(curves))
    env.write_json(result_file, {"lr": lr, **best, "epochs_run": len(curves), "train_minutes": minutes,
                                 "gpu": env.hardware()["gpu"]})
    resume_file.unlink()
    return env.read_json(result_file)


def load_best(cfg, lr):
    """The best-epoch model of the learning rate that was chosen on VAL."""
    model = build_for(cfg, pretrained=False)
    model.load_state_dict(env.load_checkpoint(cfg.checkpoints / f"maskrcnn_lr{lr:g}_best.pth")["state"])
    return model.eval()


# ---------- TEST, pet IoU and speed ----------
def pet_iou(trimap, prediction):
    """IoU of the top-scoring mask with the merged pet mask. No detection counts as IoU 0."""
    gt = data.pet_mask(trimap)
    if not prediction["scores"]:
        return binary_iou(np.zeros_like(gt), gt)
    top = int(np.argmax(prediction["scores"]))
    return binary_iou(rle.decode(prediction["masks"][top]).astype(bool), gt)


def test_result(cfg, model, split):
    """Evaluate on TEST (always call this through env.test_once) and save the per-image pet IoU."""
    trimaps = [data.load_trimap(p) for p in split.trimap]
    predictions = predict(model, split, cfg)
    env.save_csv(cfg.results / "instance" / "test_pet_iou.csv", pd.DataFrame({
        "image_name": split.image_name, "iou_merged": [pet_iou(t, p) for t, p in zip(trimaps, predictions)]}))
    return coco_ap(trimaps, predictions)


test_result.__test__ = False


@torch.no_grad()
def latency_ms(model, split, cfg, n=100):
    """Time per image at batch size 1, including the model's own resizing and mask pasting."""
    model.eval()
    images = [InstanceData(split)[i][0].to(cfg.device) for i in range(min(n, len(split)))]
    sync = torch.cuda.synchronize if cfg.device.type == "cuda" else (lambda: None)
    with torch.autocast(cfg.device.type, torch.float16, enabled=cfg.device.type == "cuda"):
        for image in images[:5]:
            model([image])
        sync()
        start = time.perf_counter()
        for image in images:
            model([image])
        sync()
    return (time.perf_counter() - start) * 1000 / len(images)
