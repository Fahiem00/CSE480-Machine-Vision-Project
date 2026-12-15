"""Parameter counts, architecture tables, and the cost table that joins both milestones."""
import pandas as pd
import torch

from .classify import head_of, stages_of

# ---------- Milestone 1 numbers, copied from its result tables ----------
# The frozen Swin-T has 27.52 M parameters: 28.29 M minus the 0.77 M ImageNet head that M1 removed.
M1_BEST = {"model": "M1 best: frozen Swin-T + K-NN (K=9, cosine)", "val_acc": 91.58, "val_f1": 0.9147,
           "test_acc": 89.70, "test_f1": 0.8944, "params_M": 27.52, "trainable_M": 0.0, "cpu_ms_bs1": 52.96 + 0.458}
_EXTRACT = {"handcrafted": 17.55, "backbone": 52.96, "bovw": 17.65}                  # ms per image, table 1.5
_KNN_MS = {1: 0.388, 3: 0.454, 5: 0.436, 9: 0.458, 15: 0.469}                        # ms per image, table 1.5
_M1_SETS = [  # feature set, extraction, 1-NN VAL, 1-NN TEST, tuned K, tuned VAL, tuned TEST (table 1.2)
    ("colour", "handcrafted", 10.05, 5.51, 3, 10.05, 5.67),
    ("LBP", "handcrafted", 12.36, 7.55, 5, 14.40, 7.50),
    ("GLCM", "handcrafted", 7.61, 5.61, 5, 9.10, 6.51),
    ("HOG", "handcrafted", 8.83, 6.02, 3, 13.59, 8.75),
    ("pooled HOG", "handcrafted", 7.74, 5.45, 3, 7.47, 5.53),
    ("all handcrafted", "handcrafted", 13.59, 8.48, 15, 16.03, 11.09),
    ("Backbone", "backbone", 90.90, 87.54, 9, 91.58, 89.70),
    ("BoVW", "bovw", 7.74, 5.51, 9, 9.38, 7.03),
    ("ALL", "all", 71.47, 67.27, 15, 81.11, 78.90),
]
_M1_MRMR = [(20, 81.52, 80.21), (50, 87.50, 86.78), (100, 89.27, 88.66)]             # table 1.4


def milestone1_configs():
    """One row per Milestone 1 configuration: accuracy and CPU ms per image (extraction + K-NN)."""
    extract = {**_EXTRACT, "all": sum(_EXTRACT.values())}
    rows = []
    for name, source, val1, test1, k, val_k, test_k in _M1_SETS:
        # M1 timed the handcrafted features together, so each family is charged the full 17.55 ms
        note = "upper bound: M1 timed all handcrafted families together" if name in (
            "colour", "LBP", "GLCM", "HOG", "pooled HOG") else ""
        rows.append((f"{name}, 1-NN", val1, test1, extract[source] + _KNN_MS[1], note))
        rows.append((f"{name}, K-NN", val_k, test_k, extract[source] + _KNN_MS[k], note))
    for k, val, test in _M1_MRMR:
        rows.append((f"mRMR k={k}, K-NN", val, test, extract["backbone"] + _KNN_MS[15],
                     "all selected features are Swin-T features, so only Swin-T must run"))
    table = pd.DataFrame(rows, columns=["config", "val_acc", "test_acc", "cpu_ms", "note"])
    table.insert(0, "milestone", "M1")
    return table


def pareto(cost, accuracy):
    """Indices (sorted by cost) of the points that no cheaper point matches in accuracy."""
    front, best = [], float("-inf")
    for i in sorted(range(len(cost)), key=lambda i: (cost[i], -accuracy[i])):
        if accuracy[i] > best:
            front.append(i)
            best = accuracy[i]
    return front


# ---------- parameters and architecture ----------
def param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def _shape(x):
    """Shape without the batch dimension, also for the lists and dicts used by detection models."""
    if isinstance(x, torch.Tensor):
        return " x ".join(map(str, x.shape[1:]))
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple)):
        return "; ".join(s for s in map(_shape, x) if s)
    return ""


def architecture_table(model, blocks, model_input):
    """One row per block. `blocks` = [(name, [modules], is_new)]; shapes are recorded with forward hooks."""
    shapes, hooks = {name: {} for name, _, _ in blocks}, []

    def record(name, key):
        def hook(module, args, output=None):                      # returns None, so nothing is changed
            shapes[name].setdefault(key, _shape(args[0] if key == "input_shape" else output))
        return hook

    for name, modules, _ in blocks:
        hooks.append(modules[0].register_forward_pre_hook(record(name, "input_shape")))
        hooks.append(modules[-1].register_forward_hook(record(name, "output_shape")))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(model_input)
    model.train(was_training)
    for hook in hooks:
        hook.remove()
    rows = []
    for name, modules, is_new in blocks:
        parameters = [p for m in modules for p in m.parameters()]
        frozen = not any(p.requires_grad for p in parameters)
        status = "new" if is_new else "pretrained, frozen" if frozen else "pretrained, fine-tuned"
        rows.append({"block": name, **shapes[name],
                     "params": sum(p.numel() for p in parameters), "status": status})
    return pd.DataFrame(rows)


def classifier_blocks(model, name):
    blocks = [(f"stage {i}" + (" (with stem)" if i == 1 else ""), stage, False)
              for i, stage in enumerate(stages_of(model, name), start=1)]
    if name == "swin_t":
        blocks.append(("final LayerNorm", [model.norm], False))
    if name == "convnext_tiny":
        blocks.append(("final LayerNorm", [model.classifier[0]], False))
    return blocks + [("head: Dropout + Linear(37)", [head_of(model, name)], True)]


def unet_blocks(model):
    e = model.encoder
    return [("encoder stem", [e.conv1, e.bn1], False)] + [
        (f"encoder layer{i}", [getattr(e, f"layer{i}")], False) for i in range(1, 5)] + [
        (f"decoder block {i}", [b], True) for i, b in enumerate(model.decoder.blocks, start=1)] + [
        ("segmentation head", [model.segmentation_head], True)]


def maskrcnn_blocks(model):
    body, heads = model.backbone.body, model.roi_heads
    return [("ResNet-50 stem", [body.conv1], False)] + [
        (f"ResNet-50 layer{i}", [body[f"layer{i}"]], False) for i in range(1, 5)] + [
        ("FPN", [model.backbone.fpn], False), ("RPN head", [model.rpn.head], False),
        ("box head", [heads.box_head], False), ("box predictor (2 classes)", [heads.box_predictor], True),
        ("mask head", [heads.mask_head], False), ("mask predictor (2 classes)", [heads.mask_predictor], True)]
