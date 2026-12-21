"""Shared helpers: configuration, reproducibility and pixel metrics."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict:
    """Load a YAML experiment config and resolve paths against the repo root."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for section, key in [
        ("data", "raw_dir"),
        ("data", "processed_dir"),
        ("paths", "weights_dir"),
        ("paths", "outputs_dir"),
        ("paths", "predictions_dir"),
    ]:
        value = Path(cfg[section][key])
        if not value.is_absolute():
            cfg[section][key] = str(PROJECT_ROOT / value)
        else:
            cfg[section][key] = str(value)

    cfg["_config_path"] = str(path)
    return cfg


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_scores(tp: float, fp: float, fn: float, tn: float) -> dict:
    """Pixel-level binary change-detection metrics from a global confusion matrix."""
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy,
    }


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
