from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


class LEVIRPatchDataset(Dataset):
    def __init__(self, processed_dir: str | Path, split: str, augment: bool = False):
        self.root = Path(processed_dir)
        self.split = split
        self.augment = augment

        manifest = self.root / "manifest.csv"
        if not manifest.exists():
            raise FileNotFoundError(
                f"{manifest} not found. Run `python src/prepare_data.py` first."
            )

        with open(manifest, "r", encoding="utf-8", newline="") as f:
            self.items = [row for row in csv.DictReader(f) if row["split"] == split]

        if not self.items:
            raise ValueError(f"No samples for split '{split}' in {manifest}")

    def __len__(self) -> int:
        return len(self.items)

    def _read_pair(self, item: dict):
        base = self.root / self.split
        name = item["filename"]
        image_a = np.asarray(Image.open(base / "A" / name).convert("RGB"))
        image_b = np.asarray(Image.open(base / "B" / name).convert("RGB"))
        mask = np.asarray(Image.open(base / "label" / name).convert("L"))
        return image_a, image_b, mask

    def _augment(self, image_a: np.ndarray, image_b: np.ndarray, mask: np.ndarray):
        if random.random() < 0.5:
            image_a, image_b, mask = (
                image_a[:, ::-1],
                image_b[:, ::-1],
                mask[:, ::-1],
            )
        if random.random() < 0.5:
            image_a, image_b, mask = (
                image_a[::-1],
                image_b[::-1],
                mask[::-1],
            )
        k = random.randint(0, 3)
        if k:
            image_a = np.rot90(image_a, k)
            image_b = np.rot90(image_b, k)
            mask = np.rot90(mask, k)
        return image_a, image_b, mask

    def __getitem__(self, index: int):
        image_a, image_b, mask = self._read_pair(self.items[index])

        if self.augment:
            image_a, image_b, mask = self._augment(image_a, image_b, mask)

        image_a = np.array(image_a, copy=True)
        image_b = np.array(image_b, copy=True)
        mask = np.array(mask > 127, copy=True)

        image_a = torch.from_numpy(image_a).permute(2, 0, 1).float().div_(255.0)
        image_b = torch.from_numpy(image_b).permute(2, 0, 1).float().div_(255.0)
        mask = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)

        mean = torch.tensor(MEAN).view(3, 1, 1)
        std = torch.tensor(STD).view(3, 1, 1)
        image_a = (image_a - mean) / std
        image_b = (image_b - mean) / std

        return image_a, image_b, mask
