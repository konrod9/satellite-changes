from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import LEVIRPatchDataset
from engine import autocast, evaluate_loader, segmentation_loss
from model import SiameseUNet
from utils import count_parameters, load_config, set_seed


def make_loader(dataset, cfg: dict, shuffle: bool) -> DataLoader:
    workers = int(cfg["data"]["num_workers"])
    return DataLoader(
        dataset,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=workers > 0,
    )


def plot_history(rows: list[dict], path: Path) -> None:
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, [r["train_loss"] for r in rows], label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in rows], label="validation")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [r["val_f1"] for r in rows], color="tab:green")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Validation pixel F1")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/siamese_unet.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None, help="cuda, cpu or a device index")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size

    set_seed(int(cfg["experiment"]["seed"]))

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["amp"]) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    processed_dir = cfg["data"]["processed_dir"]
    train_ds = LEVIRPatchDataset(processed_dir, "train", augment=True)
    val_ds = LEVIRPatchDataset(processed_dir, "val", augment=False)
    train_loader = make_loader(train_ds, cfg, shuffle=True)
    val_loader = make_loader(val_ds, cfg, shuffle=False)

    model = SiameseUNet(
        in_channels=int(cfg["model"]["in_channels"]),
        base_channels=int(cfg["model"]["base_channels"]),
    ).to(device)

    bce = nn.BCEWithLogitsLoss()
    dice_weight = float(cfg["training"]["dice_weight"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    epochs = int(cfg["training"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(cfg["training"]["learning_rate"]) * 0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    weights_dir = Path(cfg["paths"]["weights_dir"])
    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    weights_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} | AMP: {use_amp}")
    print(f"Train patches: {len(train_ds)} | Val patches: {len(val_ds)}")
    print(f"Trainable parameters: {count_parameters(model):,}")

    history = []
    best_f1 = -1.0
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for image_a, image_b, mask in loop:
            image_a = image_a.to(device, non_blocking=True)
            image_b = image_b.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(use_amp):
                logits = model(image_a, image_b)
                loss = segmentation_loss(logits, mask, bce, dice_weight)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / len(train_loader)
        val = evaluate_loader(
            model,
            val_loader,
            device,
            threshold=float(cfg["inference"]["threshold"]),
            bce=bce,
            dice_weight=dice_weight,
            amp=use_amp,
        )
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_precision": val["precision"],
            "val_recall": val["recall"],
            "val_f1": val["f1"],
            "val_iou": val["iou"],
            "val_accuracy": val["accuracy"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}: train={train_loss:.4f} val={val['loss']:.4f} "
            f"F1={val['f1']:.4f} IoU={val['iou']:.4f}"
        )

        if val["f1"] > best_f1:
            best_f1 = val["f1"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val_metrics": {k: v for k, v in val.items()},
                    "arch": "siamese_unet",
                },
                weights_dir / "best_model.pth",
            )
            print(f"  saved new best model (F1={best_f1:.4f})")

    with open(outputs_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, outputs_dir / "training_history.png")

    minutes = (time.time() - started) / 60
    print(f"Done in {minutes:.1f} min. Best validation F1: {best_f1:.4f}")
    print(f"Checkpoint: {weights_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()
