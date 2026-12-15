"""Unit checks for Milestone 2. Run from the repo root with:  pytest tests/test_m2.py"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from m2 import classify, data, env, instance, segment, summary  # noqa: E402


# ---------- env ----------
def test_write_json_leaves_no_temp_file(tmp_path):
    env.write_json(tmp_path / "a" / "x.json", {"v": 1})
    assert env.read_json(tmp_path / "a" / "x.json") == {"v": 1}
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["x.json"]


def test_test_once_never_evaluates_twice(tmp_path):
    calls = []
    evaluate = lambda: calls.append(1) or {"acc": 0.9}
    first = env.test_once(tmp_path / "test_once.json", "resnet50", evaluate)
    second = env.test_once(tmp_path / "test_once.json", "resnet50", evaluate)
    assert first == second and len(calls) == 1
    env.test_once(tmp_path / "test_once.json", "swin_t", evaluate)
    assert len(calls) == 2


def test_smoke_output_is_separate(tmp_path):
    real = env.setup(tmp_path, tmp_path / "d", "A", smoke=False, need_gpu=False)
    smoke = env.setup(tmp_path, tmp_path / "d", "A", smoke=True, need_gpu=False)
    assert smoke.out == tmp_path / "_smoke_test" and real.out == tmp_path
    assert smoke.dataset == real.dataset and not smoke.pretrained and real.pretrained


# ---------- data ----------
def test_split_counts_labels_and_paths():
    splits = data.load_splits(ROOT / "splits", "/content/data")
    assert {k: len(v) for k, v in splits.items()} == {"train": 2944, "val": 736, "test": 3669}
    row = splits["train"].iloc[0]
    assert row.label == row.class_id - 1
    assert "\\" not in row.image and row.image.endswith(f"images/{row.image_name}.jpg")
    assert sorted(splits["test"].label.unique()) == list(range(37))


def test_trimap_mappings():
    trimap = np.array([[1, 2, 3]], np.uint8)
    assert data.trimap_to_classes(trimap).tolist() == [[0, 1, 2]]
    assert data.pet_mask(trimap).tolist() == [[True, False, True]]


def test_masks_are_resized_with_nearest(tmp_path):
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(1, 4, (90, 130), np.uint8)).save(tmp_path / "m.png")
    masks = data.decode_masks([tmp_path / "m.png"], 256)
    assert masks.shape == (1, 256, 256)
    assert set(masks.unique().tolist()) == {0, 1, 2}


def test_decode_images_short_side(tmp_path):
    Image.new("RGB", (800, 400)).save(tmp_path / "a.jpg")
    Image.new("L", (100, 200)).save(tmp_path / "b.jpg")          # grey image must become RGB
    a, b = data.decode_images([tmp_path / "a.jpg", tmp_path / "b.jpg"], 256)
    assert tuple(a.shape) == (3, 256, 512) and tuple(b.shape) == (3, 512, 256)


@pytest.mark.parametrize("strength", [None, "light", "medium", "strong"])
def test_transforms_give_224(strength):
    x = data.build_transform(strength)(torch.randint(0, 256, (3, 256, 300), dtype=torch.uint8))
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32


# ---------- classifiers ----------
@pytest.mark.parametrize("name", list(classify.MODELS))
def test_freezing_stages_reduces_trainable_params(name):
    counts = []
    for k in range(4):
        model = classify.build_model(name, frozen_stages=k, pretrained=False)
        counts.append(summary.param_counts(model)["trainable"])
        for p in classify.head_of(model, name).parameters():
            assert p.requires_grad
    total = summary.param_counts(model)["total"]
    assert counts[0] == total and counts == sorted(counts, reverse=True) and len(set(counts)) == 4


def test_resnet50_frozen_count_is_exact():
    model = classify.build_model("resnet50", frozen_stages=1, pretrained=False)
    frozen = [model.conv1, model.bn1, model.layer1]
    expected = sum(p.numel() for m in frozen for p in m.parameters())
    assert summary.param_counts(model)["frozen"] == expected


def test_frozen_batchnorm_stays_in_eval():
    model = classify.build_model("resnet50", frozen_stages=2, pretrained=False)
    classify.set_train_mode(model)
    assert not model.bn1.training and not model.layer2[0].bn1.training
    assert model.layer3[0].bn1.training and model.fc.training


def test_optimizer_head_lr_is_ten_times_backbone():
    model = classify.build_model("swin_t", frozen_stages=2, pretrained=False)
    groups = classify.param_groups(model, "swin_t", 1e-4)
    assert [g["lr"] for g in groups] == [1e-4, pytest.approx(1e-3)]
    assert sum(p.numel() for g in groups for p in g["params"]) == summary.param_counts(model)["trainable"]


def test_warmup_then_cosine():
    factor = classify.warmup_cosine(warmup=10, total=100)
    assert factor(0) == pytest.approx(0.1) and factor(9) == pytest.approx(1.0)
    assert factor(10) == pytest.approx(1.0) and factor(99) < 0.01


def test_macro_f1_matches_milestone1_definition():
    cm = np.zeros((3, 3), int)
    cm[0, 0], cm[0, 1], cm[1, 1] = 1, 1, 2                        # class 2 never appears -> F1 0
    acc, f1 = classify.scores(cm)
    assert acc == pytest.approx(0.75)
    assert f1 == pytest.approx((2 / 3 + 0.8 + 0) / 3)


def test_sample_plan_is_deterministic_and_in_range():
    plan = classify.sample_plan(30, 42)
    assert plan == classify.sample_plan(30, 42) != classify.sample_plan(30, 43)
    assert len(plan) == 30 and json.loads(json.dumps(plan)) == plan
    for t in plan:
        assert 1e-5 <= t["lr"] <= 5e-4 and 1e-4 <= t["wd"] <= 1e-1
        assert t["batch"] in (16, 32, 64) and t["frozen"] in (0, 1, 2, 3)
        assert 0 <= t["dropout"] <= 0.5 and 0 <= t["label_smoothing"] <= 0.2
        assert t["aug"] in ("light", "medium", "strong")


def test_trial_claiming(tmp_path):
    assert classify.claim(tmp_path, 5, "A")                       # free
    assert classify.claim(tmp_path, 5, "A")                       # my own lock after a disconnect
    assert not classify.claim(tmp_path, 5, "B")                   # the other laptop is on it
    env.write_json(tmp_path / "trial_05.running", {"laptop": "A", "time": time.time() - 4 * 3600})
    assert classify.claim(tmp_path, 5, "B")                       # lock older than 3 h
    env.write_json(tmp_path / "trial_05.json", {})
    assert not classify.claim(tmp_path, 5, "B")                   # finished


def test_finished_trials_ignore_drive_conflict_copies(tmp_path):
    env.write_json(tmp_path / "trial_01.json", {"trial": 1, "val_acc": 0.5})
    env.write_json(tmp_path / "trial_01 (1).json", {"trial": 1, "val_acc": 0.5})
    assert len(classify.finished_trials(tmp_path, 30)) == 1


# ---------- semantic segmentation ----------
def test_miou_on_hand_made_example():
    gt = torch.tensor([[0, 0, 1, 1, 2, 2]])
    pred = torch.tensor([[0, 1, 1, 1, 2, 0]])
    s = segment.iou_scores(segment.confusion(pred, gt))
    assert s["iou_pet"] == pytest.approx(1 / 3)
    assert s["iou_background"] == pytest.approx(2 / 3)
    assert s["iou_border"] == pytest.approx(1 / 2)
    assert s["miou"] == pytest.approx(0.5) and s["pixel_acc"] == pytest.approx(4 / 6)


def test_pet_iou_at_original_resolution(tmp_path):
    trimap = np.full((50, 80), 2, np.uint8)
    trimap[10:40, 20:60] = 3
    trimap[15:35, 25:55] = 1
    Image.fromarray(trimap).save(tmp_path / "t.png")
    r = segment.pet_iou_one(data.trimap_to_classes(trimap), tmp_path / "t.png")
    assert r == {"iou_merged": 1.0, "iou_strict": 1.0}
    only_pet = np.where(trimap == 1, 0, 1).astype(np.uint8)
    r = segment.pet_iou_one(only_pet, tmp_path / "t.png")
    assert r["iou_strict"] == 1.0 and r["iou_merged"] == pytest.approx(600 / 1200)


# ---------- instance segmentation ----------
def test_target_box_is_tight_around_merged_mask():
    trimap = np.full((40, 60), 2, np.uint8)
    trimap[10:20, 15:30] = 1
    trimap[9, 15:30] = 3                                          # border row above the pet
    t = instance.make_target(trimap)
    assert t["boxes"].tolist() == [[15, 9, 30, 20]] and t["labels"].tolist() == [1]
    assert t["masks"].sum().item() == 11 * 15


def test_target_ignores_stray_border_pieces():
    trimap = np.full((40, 60), 2, np.uint8)
    trimap[10:20, 15:30] = 1
    trimap[0, :] = 3                                              # outline traced along the image frame
    trimap[25:30, 40:45] = 1                                      # a second real pet piece (e.g. split by a hand)
    t = instance.make_target(trimap)
    assert t["boxes"].tolist() == [[15, 10, 45, 30]]
    assert t["masks"].sum().item() == 10 * 15 + 5 * 5             # the frame line is not in the mask either


def test_target_without_pet_is_empty():
    t = instance.make_target(np.full((8, 9), 2, np.uint8))
    assert t["boxes"].shape == (0, 4) and t["masks"].shape == (0, 8, 9)


def test_flip_moves_box_with_mask():
    trimap = np.full((10, 20), 2, np.uint8)
    trimap[2:5, 1:4] = 1
    image, t = instance.hflip(torch.zeros(3, 10, 20), instance.make_target(trimap))
    assert t["boxes"].tolist() == [[16, 2, 19, 5]]
    ys, xs = torch.where(t["masks"][0])
    assert (xs.min().item(), xs.max().item()) == (16, 18)


def test_maskrcnn_checkpoint_reloads(tmp_path):
    a = instance.build_maskrcnn(pretrained=False)
    b = instance.build_maskrcnn(pretrained=False)
    torch.save(a.state_dict(), tmp_path / "m.pth")
    b.load_state_dict(torch.load(tmp_path / "m.pth", weights_only=True))
    a.eval(), b.eval()
    x = [torch.rand(3, 64, 80)]
    with torch.no_grad():
        assert torch.equal(a(x)[0]["boxes"], b(x)[0]["boxes"])
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in a.modules())
    assert not any(p.requires_grad for p in a.backbone.body.layer1.parameters())
    assert all(p.requires_grad for p in a.backbone.body.layer2.parameters())


def _prediction(trimap, shift=0):
    mask = np.roll(data.pet_mask(trimap), shift, axis=1)
    ys, xs = np.where(mask)
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    return {"boxes": [box], "scores": [0.9], "masks": [instance.encode(mask)]}


def test_coco_ap_perfect_empty_and_shifted():
    trimap = np.full((60, 80), 2, np.uint8)
    trimap[10:50, 10:50] = 1
    perfect = instance.coco_ap([trimap], [_prediction(trimap)])
    assert perfect == {k: pytest.approx(1.0) for k in ("box_ap50", "box_ap", "mask_ap50", "mask_ap")}
    nothing = instance.coco_ap([trimap], [{"boxes": [], "scores": [], "masks": []}])
    assert set(nothing.values()) == {0.0}
    shifted = instance.coco_ap([trimap], [_prediction(trimap, shift=8)])   # IoU = 32/48
    assert shifted["mask_ap50"] == pytest.approx(1.0) and shifted["mask_ap"] == pytest.approx(0.4)


def test_pet_iou_uses_top_score_and_zero_when_missing():
    trimap = np.full((60, 80), 2, np.uint8)
    trimap[10:50, 10:50] = 1
    good, bad = _prediction(trimap), _prediction(trimap, 25)
    both = {"boxes": bad["boxes"] + good["boxes"], "scores": [0.3, 0.9], "masks": bad["masks"] + good["masks"]}
    assert instance.pet_iou(trimap, both) == 1.0
    assert instance.pet_iou(trimap, {"boxes": [], "scores": [], "masks": []}) == 0.0


# ---------- architecture tables ----------
@pytest.mark.parametrize("name", list(classify.MODELS))
def test_architecture_table_covers_every_parameter(name):
    model = classify.build_model(name, frozen_stages=2, pretrained=False)
    table = summary.architecture_table(model, summary.classifier_blocks(model, name), torch.rand(1, 3, 224, 224))
    assert table["params"].sum() == summary.param_counts(model)["total"]
    assert table["status"].iloc[0] == "pretrained, frozen" and table["status"].iloc[-1] == "new"
    assert table["output_shape"].iloc[-1] == "37"


def test_milestone1_cost_points():
    m1 = summary.milestone1_configs()
    assert len(m1) == 9 * 2 + 3
    best = m1[m1.config == "Backbone, K-NN"].iloc[0]
    assert best.test_acc == 89.70 and best.cpu_ms == pytest.approx(52.96 + 0.458)
    assert summary.M1_BEST["params_M"] == 27.52


def test_pareto_front():
    assert summary.pareto([1, 2, 3, 4], [50, 80, 70, 90]) == [0, 1, 3]
