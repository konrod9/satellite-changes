from __future__ import annotations

from contextlib import nullcontext

import torch

from utils import compute_scores


def autocast(enabled: bool):
    return torch.amp.autocast("cuda", enabled=enabled) if enabled else nullcontext()


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum(dim=(1, 2, 3))
    denominator = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (denominator + eps)
    return 1 - dice.mean()


def segmentation_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    bce: torch.nn.Module,
    dice_weight: float,
) -> torch.Tensor:
    return bce(logits, targets) + dice_weight * dice_loss(logits, targets)


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    threshold: float = 0.5,
    bce: torch.nn.Module | None = None,
    dice_weight: float = 0.0,
    amp: bool = False,
) -> dict:
    model.eval()
    tp = fp = fn = tn = 0
    loss_sum = 0.0

    for image_a, image_b, mask in loader:
        image_a = image_a.to(device, non_blocking=True)
        image_b = image_b.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with autocast(amp):
            logits = model(image_a, image_b)
            if bce is not None:
                loss_sum += segmentation_loss(logits, mask, bce, dice_weight).item()

        pred = (torch.sigmoid(logits.float()) >= threshold).bool()
        target = mask.bool()
        tp += (pred & target).sum().item()
        fp += (pred & ~target).sum().item()
        fn += (~pred & target).sum().item()
        tn += (~pred & ~target).sum().item()

    scores = compute_scores(tp, fp, fn, tn)
    scores.update(
        {
            "loss": loss_sum / max(len(loader), 1),
            "threshold": threshold,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
    )
    return scores
