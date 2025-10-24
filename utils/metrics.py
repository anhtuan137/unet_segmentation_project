# utils/metrics.py
import torch

def iou_score(preds, targets, threshold=0.5, eps=1e-7):
    """
    preds, targets: torch tensors with shape (B,1,H,W)
    returns mean IoU over batch
    """
    preds_bin = (preds > threshold).float()
    inter = (preds_bin * targets).sum(dim=(1,2,3))
    union = (preds_bin + targets - preds_bin*targets).sum(dim=(1,2,3))
    iou = (inter + eps) / (union + eps)
    return iou.mean().item()

def dice_score(preds, targets, threshold=0.5, eps=1e-7):
    preds_bin = (preds > threshold).float()
    inter = (preds_bin * targets).sum(dim=(1,2,3))
    denom = preds_bin.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
    dice = (2*inter + eps) / (denom + eps)
    return dice.mean().item()
