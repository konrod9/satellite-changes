from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import LEVIRPatchDataset
from engine import evaluate_loader
from model import SiameseUNet
from utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/siamese_unet.yaml")
    parser.add_argument("--checkpoint", default="weights/best_model.pth")
    parser.add_argument("--split", nargs="+", default=["val", "test"])
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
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
    batch_size = int(args.batch_size or cfg["training"]["batch_size"])
    workers = int(cfg["data"]["num_workers"])
    bce = nn.BCEWithLogitsLoss()
    use_amp = bool(cfg["training"]["amp"]) and device.type == "cuda"

    print(f"Checkpoint: {checkpoint_path} (epoch {checkpoint.get('epoch', '?')})")
    print(f"Device: {device} | threshold: {threshold}")

    rows = []
    for split in args.split:
        dataset = LEVIRPatchDataset(cfg["data"]["processed_dir"], split, augment=False)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=device.type == "cuda",
        )
        metrics = evaluate_loader(
            model,
            loader,
            device,
            threshold=threshold,
            bce=bce,
            dice_weight=float(cfg["training"]["dice_weight"]),
            amp=use_amp,
        )
        metrics["split"] = split
        metrics["patches"] = len(dataset)
        rows.append(metrics)

        print(
            f"{split:>4}: P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f} IoU={metrics['iou']:.4f} "
            f"Acc={metrics['accuracy']:.4f}"
        )

    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "split",
        "patches",
        "precision",
        "recall",
        "f1",
        "iou",
        "accuracy",
        "loss",
        "threshold",
        "tp",
        "fp",
        "fn",
        "tn",
    ]
    with open(outputs_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})

    with open(outputs_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"Saved: {outputs_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
