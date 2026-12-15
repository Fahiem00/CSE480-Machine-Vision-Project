"""Part 1 and 1b: three fine-tuned classifiers and the random search. All loops are written by hand."""
import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models

from . import data, env

MODELS = {
    "resnet50": (models.resnet50, "IMAGENET1K_V2"),
    "swin_t": (models.swin_t, "IMAGENET1K_V1"),                   # same weights as the Milestone 1 extractor
    "convnext_tiny": (models.convnext_tiny, "IMAGENET1K_V1"),
}
# The same 4 trials for the 3 models (the PDF allows at most 8)
TRIALS = [{"lr": lr, "frozen": k, "wd": 0.05, "batch": 32, "dropout": 0.2, "label_smoothing": 0.0, "aug": "medium"}
          for lr, k in [(1e-4, 0), (3e-5, 0), (1e-4, 2), (3e-4, 2)]]
LOCK_HOURS = 3


# ---------- models ----------
def head_of(model, name):
    """The new classification head."""
    return {"resnet50": lambda: model.fc, "swin_t": lambda: model.head,
            "convnext_tiny": lambda: model.classifier[2]}[name]()


def stages_of(model, name):
    """The backbone as 4 stages, each a list of modules."""
    if name == "resnet50":
        return [[model.conv1, model.bn1, model.layer1], [model.layer2], [model.layer3], [model.layer4]]
    return [list(model.features[i:i + 2]) for i in (0, 2, 4, 6)]


def build_model(name, dropout=0.0, frozen_stages=0, pretrained=True):
    """ImageNet model with a new head Dropout + Linear(in, 37) and the first `frozen_stages` stages frozen."""
    build, weights = MODELS[name]
    model = build(weights=weights if pretrained else None)
    new_head = lambda n: nn.Sequential(nn.Dropout(dropout), nn.Linear(n, 37))
    if name == "resnet50":
        model.fc = new_head(model.fc.in_features)
    elif name == "swin_t":
        model.head = new_head(model.head.in_features)
    else:
        model.classifier[2] = new_head(model.classifier[2].in_features)
    model.frozen = [m for stage in stages_of(model, name)[:frozen_stages] for m in stage]
    for module in model.frozen:
        module.requires_grad_(False)
    return model


def set_train_mode(model):
    """Train mode, but frozen stages stay in eval so that their BatchNorm statistics do not move."""
    model.train()
    for module in model.frozen:
        module.eval()


def param_groups(model, name, lr):
    """Backbone at lr, new head at 10 x lr."""
    head = list(head_of(model, name).parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    return [{"params": backbone, "lr": lr}, {"params": head, "lr": 10 * lr}]


def warmup_cosine(warmup, total):
    """LR factor per step: linear warm-up, then cosine down to 0."""
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, total - warmup))))
    return factor


# ---------- metrics ----------
def scores(cm):
    """Accuracy and macro-F1 from a confusion matrix (same definition as Milestone 1 metrics.py)."""
    tp = np.diag(cm).astype(float)
    denominator = cm.sum(0) + cm.sum(1)                           # 2TP + FP + FN
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return float(tp.sum() / cm.sum()), float(f1.mean())


@torch.no_grad()
def evaluate(model, loader, device):
    """Return mean cross-entropy, accuracy, macro-F1 and the 37 x 37 confusion matrix (rows = true)."""
    model.eval()
    loss, cm = 0.0, np.zeros((37, 37), int)
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        loss += nn.functional.cross_entropy(logits.float(), y, reduction="sum").item()
        np.add.at(cm, (y.cpu().numpy(), logits.argmax(1).cpu().numpy()), 1)
    accuracy, f1 = scores(cm)
    return loss / cm.sum(), accuracy, f1, cm


# ---------- training ----------
def train(cfg, name, hp, train_data, val_data, max_epochs, patience):
    """Train one model on TRAIN with early stopping on VAL accuracy. Returns (result, best weights, curves)."""
    env.seed_everything()
    device, use_amp = cfg.device, cfg.device.type == "cuda"
    train_loader = env.make_loader(data.ClassificationData(*train_data, data.build_transform(hp["aug"])),
                                   hp["batch"], cfg, shuffle=True, drop_last=True)
    val_loader = env.make_loader(data.ClassificationData(*val_data, data.build_transform()), 64, cfg)

    model = build_model(name, hp["dropout"], hp["frozen"], cfg.pretrained).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, name, hp["lr"]), weight_decay=hp["wd"])
    steps = min(len(train_loader), cfg.max_batches or len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(steps, steps * max_epochs))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=hp["label_smoothing"])

    best, best_state, curves, start = {"val_acc": -1.0}, None, [], time.time()
    for epoch in range(1, max_epochs + 1):
        set_train_mode(model)
        total_loss = correct = seen = 0
        for step, (x, y) in enumerate(train_loader):
            if step == steps:
                break
            x, y = x.to(device, non_blocking=True), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, torch.float16, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        val_loss, val_acc, val_f1, _ = evaluate(model, val_loader, device)
        curves.append({"epoch": epoch, "train_loss": total_loss / seen, "train_acc": correct / seen,
                       "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1})
        print(f"  epoch {epoch:2d}  train loss {total_loss / seen:.3f} acc {correct / seen:.3f}"
              f"  |  VAL loss {val_loss:.3f} acc {val_acc:.4f} F1 {val_f1:.4f}")
        if val_acc > best["val_acc"]:
            best = {"val_acc": val_acc, "val_f1": val_f1, "best_epoch": epoch}
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        elif epoch - best["best_epoch"] >= patience:
            break
    result = {**hp, **best, "epochs_run": len(curves), "train_minutes": (time.time() - start) / 60,
              "gpu": env.hardware()["gpu"]}
    return result, best_state, pd.DataFrame(curves)


def run_trial(cfg, name, trial, hp, folder, checkpoint, train_data, val_data, max_epochs, patience):
    """Run one trial, or skip it if its JSON exists. `checkpoint` keeps only the best trial so far."""
    result_file = Path(folder) / f"trial_{trial:02d}.json"
    if result_file.exists():
        return env.read_json(result_file)
    print(f"{name} trial {trial}: {hp}")
    result, state, curves = train(cfg, name, hp, train_data, val_data, max_epochs, patience)
    result = {"model": name, "trial": trial, "laptop": cfg.laptop, **result}
    best_json = Path(checkpoint).with_suffix(".json")
    if not best_json.exists() or result["val_acc"] > env.read_json(best_json)["val_acc"]:
        env.save_checkpoint(checkpoint, {"state": state, "meta": result})
        env.write_json(best_json, result)
    env.save_csv(result_file.with_suffix(".csv"), curves)
    env.write_json(result_file, result)                           # written last: "this trial is finished"
    return result


def load_trained(checkpoint):
    """Rebuild the model of a checkpoint. Returns (model, its trial record)."""
    ckpt = env.load_checkpoint(checkpoint)
    meta = ckpt["meta"]
    model = build_model(meta["model"], meta["dropout"], meta["frozen"], pretrained=False)
    model.load_state_dict(ckpt["state"])
    return model, meta


def test_result(cfg, model, split, cm_file):
    """Evaluate on TEST (always call this through env.test_once) and save the confusion matrix."""
    loader = env.make_loader(data.ClassificationData(*data.load_classification(split), data.build_transform()), 64, cfg)
    _, accuracy, f1, cm = evaluate(model.to(cfg.device), loader, cfg.device)
    np.save(cm_file, cm)
    return {"test_acc": accuracy, "test_f1": f1}


test_result.__test__ = False


# ---------- cost ----------
@torch.no_grad()
def latency_ms(model, device, batch, repeats, size=224):
    """Forward-pass time per image. Warm-up first, and wait for the GPU before reading the clock."""
    model = model.to(device).eval()
    x = torch.rand(batch, 3, size, size, device=device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
        for _ in range(max(1, repeats // 5)):
            model(x)
        sync()
        start = time.perf_counter()
        for _ in range(repeats):
            model(x)
        sync()
    return (time.perf_counter() - start) * 1000 / (repeats * batch)


def cost(cfg, model, checkpoint):
    """Latency on GPU and CPU (Milestone 1 ran on CPU only) and the size of the .pth file."""
    n = 2 if cfg.smoke else 100
    gpu = cfg.device if cfg.device.type == "cuda" else None
    return {"size_MB": Path(checkpoint).stat().st_size / 1e6,
            "gpu_ms_bs1": latency_ms(model, gpu, 1, n) if gpu else None,
            "gpu_ms_bs32": latency_ms(model, gpu, 32, n // 2) if gpu else None,
            "cpu_ms_bs1": latency_ms(model, torch.device("cpu"), 1, max(2, n // 3)),
            "hardware": env.hardware()}


# ---------- random search ----------
def sample_plan(n=30, seed=env.SEED):
    """Sample all configurations once, before any trial runs, so both laptops share the same list."""
    rng = np.random.default_rng(seed)
    log_uniform = lambda low, high: float(np.exp(rng.uniform(np.log(low), np.log(high))))
    return [{"lr": log_uniform(1e-5, 5e-4), "wd": log_uniform(1e-4, 1e-1), "batch": int(rng.choice([16, 32, 64])),
             "dropout": float(rng.uniform(0, 0.5)), "label_smoothing": float(rng.uniform(0, 0.2)),
             "aug": str(rng.choice(["light", "medium", "strong"])), "frozen": int(rng.integers(0, 4))}
            for _ in range(n)]


def claim(folder, trial, laptop):
    """Try to reserve a trial. False if it is finished or the other laptop started it less than 3 h ago."""
    folder = Path(folder)
    if (folder / f"trial_{trial:02d}.json").exists():
        return False
    lock = folder / f"trial_{trial:02d}.running"
    if lock.exists():
        owner = env.read_json(lock)
        if owner["laptop"] != laptop and time.time() - owner["time"] < LOCK_HOURS * 3600:
            return False
    env.write_json(lock, {"laptop": laptop, "time": time.time()})
    return True


def finished_trials(folder, n):
    """Read results by exact name, so Drive copies like 'trial_01 (1).json' are ignored."""
    files = [Path(folder) / f"trial_{i:02d}.json" for i in range(1, n + 1)]
    return pd.DataFrame([env.read_json(f) for f in files if f.exists()])


def run_search(cfg, plan, folder, train_data, val_data, max_epochs=15, patience=4):
    """Laptop A walks the list forwards and B backwards, so they rarely want the same trial."""
    configs = list(enumerate(plan["trials"], start=1))
    for trial, hp in configs if cfg.laptop == "A" else reversed(configs):
        if claim(folder, trial, cfg.laptop):
            run_trial(cfg, plan["model"], trial, hp, folder, cfg.checkpoints / f"hp_best_{cfg.laptop}.pth",
                      train_data, val_data, max_epochs, patience)
            (Path(folder) / f"trial_{trial:02d}.running").unlink(missing_ok=True)
            print(f"finished {len(finished_trials(folder, len(configs)))} / {len(configs)}")
