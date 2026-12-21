from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import LEVIRPatchDataset
from engine import autocast
from model import SiameseUNet
from utils import compute_scores, load_config


def changed_candidates(processed_dir: Path, split: str) -> list[dict]:
    import csv

    with open(processed_dir / "manifest.csv", "r", encoding="utf-8", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == split]

    changed = []
    for row in rows:
        mask = np.asarray(
            Image.open(processed_dir / split / "label" / row["filename"]).convert("L")
        )
        fraction = float((mask > 127).mean())
        if fraction >= 0.005:
            changed.append({**row, "change_fraction": fraction})
    return changed


def evenly_spaced(items: list, count: int) -> list:
    if len(items) <= count:
        return items
    indices = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[i] for i in indices]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/siamese_unet.yaml")
    parser.add_argument("--checkpoint", default="weights/best_model.pth")
    parser.add_argument("--split", default="test")
    parser.add_argument("--num", type=int, default=None, help="number of panels to save")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path(__file__).resolve().parents[1] / checkpoint_path

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = checkpoint.get("config", cfg)["model"]
    model = SiameseUNet(
        in_channels=int(model_cfg["in_channels"]),
        base_channels=int(model_cfg["base_channels"]),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    threshold = float(
        args.threshold
        if args.threshold is not None
        else cfg["inference"]["threshold"]
    )
    processed_dir = Path(cfg["data"]["processed_dir"])
    out_dir = Path(cfg["paths"]["predictions_dir"]) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    num = int(args.num or cfg["inference"]["num_examples"])
    candidates = changed_candidates(processed_dir, args.split)
    if not candidates:
        raise RuntimeError("No patches with changes found; check the processed data.")
    selected = evenly_spaced(candidates, num)

    dataset = LEVIRPatchDataset(processed_dir, args.split, augment=False)
    index_by_name = {
        row["filename"]: i for i, row in enumerate(dataset.items)
    }
    loader = DataLoader(
        torch.utils.data.Subset(
            dataset, [index_by_name[row["filename"]] for row in selected]
        ),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    use_amp = bool(cfg["training"]["amp"]) and device.type == "cuda"
    print(f"Saving {len(selected)} examples to {out_dir}")

    for row, (image_a, image_b, mask) in zip(selected, loader):
        image_a = image_a.to(device)
        image_b = image_b.to(device)
        with torch.no_grad(), autocast(use_amp):
            logits = model(image_a, image_b)
        pred = (torch.sigmoid(logits.float()) >= threshold)[0, 0].cpu().numpy()
        target = mask[0, 0].numpy() > 0.5

        tp = int((pred & target).sum())
        fp = int((pred & ~target).sum())
        fn = int((~pred & target).sum())
        tn = int((~pred & ~target).sum())
        scores = compute_scores(tp, fp, fn, tn)

        before = image_a[0].cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5
        after = image_b[0].cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5
        before = np.clip(before, 0, 1)
        after = np.clip(after, 0, 1)
        overlay = after.copy()
        overlay[pred] = 0.35 * overlay[pred] + 0.65 * np.array([1.0, 0.1, 0.1])

        fig, axes = plt.subplots(1, 5, figsize=(18, 4.2))
        panels = [
            (before, "Image A (before)", None),
            (after, "Image B (after)", None),
            (target, "Ground truth", "gray"),
            (pred, "Prediction", "gray"),
            (overlay, "Prediction overlay", None),
        ]
        for ax, (image, title, cmap) in zip(axes, panels):
            ax.imshow(image, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(title, fontsize=11)
            ax.axis("off")
        axes[3].set_title(
            f"Prediction (F1={scores['f1']:.3f})", fontsize=11
        )
        fig.suptitle(
            f"{row['source']} | tile {int(row['tile']):02d} | "
            f"changed pixels: {100 * row['change_fraction']:.1f}%",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        filename = f"{row['source']}_tile{int(row['tile']):02d}.png"
        fig.savefig(out_dir / filename, dpi=150)
        plt.close(fig)
        print(f"  {filename}: F1={scores['f1']:.3f}")


if __name__ == "__main__":
    main()
