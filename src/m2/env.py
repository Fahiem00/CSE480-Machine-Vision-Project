"""Environment helpers: folders, seeds, hardware log, safe saving, the TEST-once guard, GitHub push."""
import json
import os
import platform
import random
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

SEED = 42


def setup(root, data_dir, laptop, smoke=False, need_gpu=True):
    """Return the config object that every other function receives as `cfg`."""
    gpu = torch.cuda.is_available()
    offline = "M2_DRIVE_ROOT" in os.environ                       # only set by our offline test runner
    if need_gpu and not gpu and not offline:
        raise RuntimeError("No GPU. Use Runtime > Change runtime type > GPU, then Run all again.")
    root = Path(root)
    out = root / "_smoke_test" if smoke else root                 # a smoke run never touches real results
    cfg = SimpleNamespace(
        root=root, out=out, dataset=root / "Dataset", data=Path(data_dir),
        tables=out / "results" / "tables", figures=out / "results" / "figures",
        results=out / "results", checkpoints=out / "checkpoints",
        laptop=laptop, smoke=smoke, pretrained=not smoke,
        max_batches=2 if smoke else None,                         # training batches per epoch (None = all)
        workers=0 if os.name == "nt" else 2,                      # Colab has 2 CPU cores
        device=torch.device("cuda" if gpu else "cpu"),
    )
    for folder in (cfg.tables, cfg.figures, cfg.checkpoints):
        folder.mkdir(parents=True, exist_ok=True)
    seed_everything()
    return cfg


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_):
    """DataLoader workers: derive the numpy / random seeds from the worker's torch seed."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(dataset, batch_size, cfg, shuffle=False, seed=SEED, **kwargs):
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset, batch_size, shuffle=shuffle, generator=generator, worker_init_fn=seed_worker,
        num_workers=cfg.workers, pin_memory=cfg.device.type == "cuda", **kwargs)


def hardware():
    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        names = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
        cpu = names[0] if names else cpu
    gpu = torch.cuda.is_available()
    return {
        "gpu": torch.cuda.get_device_name(0) if gpu else "none",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if gpu else 0,
        "cpu": cpu, "cpu_cores": os.cpu_count(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
    }


# ---------- safe saving: write a temp file, then rename, so a disconnect never leaves half a file ----------
def _atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def write_json(path, obj):
    _atomic(path, lambda tmp: tmp.write_text(json.dumps(obj, indent=2)))


def read_json(path):
    return json.loads(Path(path).read_text())


def save_csv(path, table):
    _atomic(path, lambda tmp: table.to_csv(tmp, index=False))


def save_checkpoint(path, obj):
    _atomic(path, lambda tmp: torch.save(obj, tmp))


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def copy_file(src, dst):
    _atomic(dst, lambda tmp: shutil.copyfile(src, tmp))


def cached(path, compute):
    """Return the saved JSON if it exists, otherwise compute it and save it."""
    if not Path(path).exists():
        write_json(path, compute())
    return read_json(path)


def test_once(guard_file, model_name, evaluate):
    """TEST guard: `evaluate` runs only the first time; later calls return the saved result."""
    done = read_json(guard_file) if Path(guard_file).exists() else {}
    if model_name in done:
        print(f"TEST already evaluated for {model_name}: using the saved result.")
    else:
        done[model_name] = evaluate()
        write_json(guard_file, done)
    return done[model_name]


test_once.__test__ = False                                        # tell pytest this is not a test


def push_to_github(cfg, repo, token, name, email, tag=None):
    """Clone the repo, copy code + notebooks + results (no .pth), commit, push, and optionally tag."""
    if cfg.smoke:
        raise RuntimeError("SMOKE results must not be pushed.")
    with tempfile.TemporaryDirectory() as tmp:
        # git asks this small script for the password, so the token is never in a URL, file or log
        askpass = Path(tmp) / "askpass.sh"
        askpass.write_text('#!/bin/sh\necho "$GITHUB_TOKEN"\n')
        askpass.chmod(stat.S_IRWXU)
        environ = {**os.environ, "GIT_ASKPASS": str(askpass), "GITHUB_TOKEN": token, "GIT_TERMINAL_PROMPT": "0"}
        clone = Path(tmp) / "repo"

        def git(*args, cwd=clone):
            print("git", *args)
            r = subprocess.run(["git", *args], cwd=cwd, env=environ, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(r.stderr)
            return r.stdout

        git("clone", f"https://x-access-token@{repo.removeprefix('https://')}", str(clone), cwd=tmp)
        for folder in ("src/m2", "notebooks", "tests", "results"):
            shutil.copytree(cfg.root / folder, clone / folder, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("*.pth", "*.tmp", "*.running", "__pycache__"))
        git("config", "user.name", name)
        git("config", "user.email", email)
        git("add", "src/m2", "notebooks", "tests", "results")
        if git("status", "--porcelain"):
            git("commit", "-m", "Milestone 2: fine-tuned classifiers, segmentation, results")
        git("push", "origin", "HEAD")
        if tag and tag in git("tag").split():
            print(f"Tag {tag} already exists on GitHub and was not moved.")
        elif tag:
            git("tag", tag)
            git("push", "origin", tag)
