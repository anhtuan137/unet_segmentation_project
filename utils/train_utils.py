# utils/train_utils.py
import torch
import torch.nn as nn
import torch.optim as optim
import time
import os
from utils.metrics import iou_score, dice_score

def train(model, train_loader, val_loader, device, epochs=10, lr=1e-3, save_path="./models/unet_best.pth"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    best_iou = 0.0

    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        for imgs, masks in train_loader:
            imgs = imgs.to(device); masks = masks.to(device)
            preds = model(imgs)
            loss = criterion(preds, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        # validation
        model.eval()
        val_iou_sum = 0.0; val_dice_sum = 0.0; n=0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device); masks = masks.to(device)
                preds = model(imgs)
                val_iou_sum += iou_score(preds, masks) * imgs.size(0)
                val_dice_sum += dice_score(preds, masks) * imgs.size(0)
                n += imgs.size(0)
        val_iou = val_iou_sum / n
        val_dice = val_dice_sum / n

        print(f"[Epoch {epoch}/{epochs}] train_loss={train_loss:.4f} val_iou={val_iou:.4f} val_dice={val_dice:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to {save_path} (IoU {best_iou:.4f})")

    return best_iou

def measure_inference_time(model, device, input_size=(1,3,256,256), runs=100):
    """
    Returns avg time per forward in milliseconds.
    """
    model = model.to(device)
    model.eval()
    dummy = torch.randn(*input_size).to(device)
    # warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(runs):
            _ = model(dummy)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t1 = time.time()
    avg_ms = (t1 - t0) / runs * 1000.0
    return avg_ms
