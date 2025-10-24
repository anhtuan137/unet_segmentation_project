# train_unet.py
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import random
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from datasets.dataset import SegmentationDataset
from unet.model import UNet
from utils.mask_generator import create_otsu_mask
from utils.train_utils import train, measure_inference_time
from utils.metrics import iou_score, dice_score


def main():
    # ---- CONFIG ----
    DATA_ROOT = "./data"
    MASK_DIR = "./masks"
    MODELS_DIR = "./models"
    os.makedirs(MASK_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    IMAGE_SIZE = (256, 256)
    BATCH_SIZE = 8
    EPOCHS = 10
    LR = 1e-3

    # ---- gather images ----
    all_imgs = list(Path(DATA_ROOT).rglob("*.bmp"))
    if len(all_imgs) == 0:
        raise SystemExit("❌ No .bmp images found under ./data. Put your .bmp files into data/ subfolders.")

    all_imgs = [str(p) for p in all_imgs]
    random.seed(42)
    random.shuffle(all_imgs)
    n = len(all_imgs)
    train_imgs = all_imgs[:int(0.8*n)]
    val_imgs = all_imgs[int(0.8*n):int(0.9*n)]
    test_imgs = all_imgs[int(0.9*n):]

    print(f"Images: total={n}, train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}")

    # ---- generate pseudo masks (Otsu) ----
    print("🧩 Generating pseudo-masks (Otsu)...")
    for p in train_imgs + val_imgs + test_imgs:
        img_stem = Path(p).stem
        out_mask = Path(MASK_DIR) / f"{img_stem}_mask.png"
        if not out_mask.exists():
            create_otsu_mask(p, out_mask, process_size=IMAGE_SIZE)

    # ---- datasets + loaders ----
    print("📦 Building datasets and dataloaders...")
    train_ds = SegmentationDataset(train_imgs, MASK_DIR, image_size=IMAGE_SIZE)
    val_ds = SegmentationDataset(val_imgs, MASK_DIR, image_size=IMAGE_SIZE)
    test_ds = SegmentationDataset(test_imgs, MASK_DIR, image_size=IMAGE_SIZE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ---- model ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("🚀 Device:", device)
    model = UNet(in_channels=3, out_channels=1, features=[64, 128, 256, 512])

    # ---- train ----
    best_iou = train(model, train_loader, val_loader, device, epochs=EPOCHS, lr=LR, save_path=f"{MODELS_DIR}/unet_best.pth")
    print("✅ Best val IoU:", best_iou)

    # ---- inference time ----
    avg_ms = measure_inference_time(model, device, input_size=(1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1]), runs=50)
    print(f"⚡ U-Net avg inference time (ms): {avg_ms:.2f}")

    # ---- evaluate on test set ----
    print("🔍 Evaluating on test set...")
    model.load_state_dict(torch.load(f"{MODELS_DIR}/unet_best.pth", map_location=device))
    model.eval()
    with torch.no_grad():
        total_iou = 0.0
        total_dice = 0.0
        cnt = 0
        for imgs, masks in test_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            preds = model(imgs)
            total_iou += iou_score(preds, masks) * imgs.size(0)
            total_dice += dice_score(preds, masks) * imgs.size(0)
            cnt += imgs.size(0)
        print(f"📊 Test mIoU: {total_iou/cnt:.4f} | Dice: {total_dice/cnt:.4f}")


if __name__ == "__main__":
    main()
