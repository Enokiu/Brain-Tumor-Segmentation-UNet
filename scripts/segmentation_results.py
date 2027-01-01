"""Aggregate scores only. Evaluation never renders or writes individual samples."""

from itertools import islice
from statistics import mean

import torch


# binary dice and IoU metrics
def dice_bin(pred, target, thr=0.5, eps=1e-6):
    pred = (pred > thr).float()
    num  = 2 * (pred * target).sum(dim=(1,2,3))
    den  = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + eps
    return (num/den).mean().item()

def iou_bin(pred, target, thr=0.5, eps=1e-6):
    pred = (pred > thr).float()
    inter = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) - inter + eps
    return (inter/union).mean().item()


@torch.no_grad()
def report(model, test_loader, tag="unet_base", device=None, max_batches=6, thr=0.5):
    """Average per-batch scores using the same sample limit as the original run."""
    device = device or next(model.parameters()).device
    model.eval()
    dices, ious = [], []
    for x, y in islice(test_loader, max_batches):
        pred = model(x.to(device))
        target = y.to(device)
        dices.append(dice_bin(pred, target, thr=thr))
        ious.append(iou_bin(pred, target, thr=thr))

    if not dices:
        raise ValueError("No test batches to score.")
    avg_dice, avg_iou = mean(dices), mean(ious)
    print(f"[{tag}] avg_dice {avg_dice:.4f} | avg_iou {avg_iou:.4f}")
    return {"avg_dice": avg_dice, "avg_iou": avg_iou}
