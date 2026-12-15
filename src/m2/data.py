"""Splits, dataset files, images decoded into RAM, masks and augmentation."""
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import v2

from . import env

SPLIT_SIZES = {"train": 2944, "val": 736, "test": 3669}
SMOKE_SIZES = {"train": 64, "val": 32, "test": 32}
TARBALLS = ("images.tar.gz", "annotations.tar.gz")
FOLDER = "oxford-iiit-pet"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)          # ImageNet


# ---------- dataset files ----------
def download_to_drive(cfg):
    """A0 only: download Oxford-IIIT Pet once and keep the two tarballs on Drive."""
    if all((cfg.dataset / t).exists() for t in TARBALLS):
        print("Tarballs are already on Drive.")
        return
    OxfordIIITPet(cfg.data, download=True)                        # checks the MD5 of both files
    for t in TARBALLS:
        env.copy_file(cfg.data / FOLDER / t, cfg.dataset / t)


def prepare_dataset(cfg):
    """Every session: copy the tarballs from Drive and extract them to the fast local disk."""
    local = cfg.data / FOLDER
    done = local / "extracted.ok"                                 # written last, so half an extraction is redone
    if not done.exists():
        for t in TARBALLS:
            if not (cfg.dataset / t).exists():
                raise FileNotFoundError(f"{cfg.dataset / t} is missing. Run A0_setup_dataset first.")
            if not (local / t).exists():
                env.copy_file(cfg.dataset / t, local / t)
            with tarfile.open(local / t) as archive:
                archive.extractall(local, filter="data")
        done.touch()


def load_splits(splits_dir, data_dir):
    """Read splits.csv. Paths are rebuilt from image_name because the CSV has Windows backslashes."""
    table = pd.read_csv(Path(splits_dir) / "splits.csv")
    base = f"{Path(data_dir).as_posix()}/{FOLDER}"
    table["image"] = base + "/images/" + table.image_name + ".jpg"
    table["trimap"] = base + "/annotations/trimaps/" + table.image_name + ".png"
    table["label"] = table.class_id - 1                           # 1..37 -> 0..36
    splits = {name: table[table.split == name].reset_index(drop=True) for name in SPLIT_SIZES}
    for name, size in SPLIT_SIZES.items():
        assert len(splits[name]) == size, f"{name}: {len(splits[name])} images, expected {size}"
    assert table.image_name.is_unique and sorted(table.label.unique()) == list(range(37))
    return splits


def get_splits(cfg):
    """The three splits, or tiny random subsets of them in SMOKE mode."""
    prepare_dataset(cfg)
    splits = load_splits(cfg.root / "splits", cfg.data)
    if cfg.smoke:
        splits = {k: v.sample(SMOKE_SIZES[k], random_state=env.SEED).reset_index(drop=True) for k, v in splits.items()}
    return splits


# ---------- decoding into RAM (done once, because Colab has only 2 CPU cores) ----------
def _load_rgb(path, size, square):
    image = Image.open(path)
    image.draft("RGB", (size, size))                              # fast JPEG decoding at reduced scale, never below size
    image = image.convert("RGB")
    if square:
        new = (size, size)
    else:                                                         # shorter side -> size, keep the aspect ratio
        scale = size / min(image.size)
        new = tuple(max(size, round(s * scale)) for s in image.size)
    image = image.resize(new, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous()       # uint8, 3 x H x W


def decode_images(paths, size, square=False):
    with ThreadPoolExecutor(8) as pool:
        images = list(pool.map(lambda p: _load_rgb(p, size, square), paths))
    return torch.stack(images) if square else images


def load_trimap(path):
    return np.array(Image.open(path), dtype=np.uint8)             # 1 pet, 2 background, 3 border


def trimap_to_classes(trimap):
    """Semantic classes: 0 pet, 1 background, 2 border."""
    return trimap - 1


def pet_mask(trimap):
    """Instance mask. DECISION: the border pixels (3) are merged into the pet (1)."""
    return (trimap == 1) | (trimap == 3)


def decode_masks(paths, size):
    def load(path):
        mask = Image.open(path).resize((size, size), Image.Resampling.NEAREST)    # never blend class ids
        return torch.from_numpy(trimap_to_classes(np.array(mask, dtype=np.uint8)))
    with ThreadPoolExecutor(8) as pool:
        return torch.stack(list(pool.map(load, paths)))


# ---------- classification transforms and dataset ----------
def build_transform(strength=None):
    """None = evaluation. light: crop + flip. medium: + ColorJitter. strong: + RandAugment + rotation."""
    if strength is None:
        steps = [v2.Resize(256, antialias=True), v2.CenterCrop(224)]
    else:
        steps = [v2.RandomResizedCrop(224, scale=(0.5, 1.0), antialias=True), v2.RandomHorizontalFlip()]
        if strength in ("medium", "strong"):
            steps.append(v2.ColorJitter(0.2, 0.2, 0.2))
        if strength == "strong":
            steps += [v2.RandAugment(2, 9), v2.RandomRotation(15)]
    return v2.Compose([*steps, v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])


class ClassificationData(torch.utils.data.Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, list(labels), transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def load_classification(split):
    """(list of uint8 images with the shorter side 256, labels) for one split."""
    return decode_images(split.image, 256), split.label.tolist()
