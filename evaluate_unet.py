# evaluate_unet.py
import torch
import time
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from datasets.dataset import SegmentationDataset
from unet.model import UNet
from utils.metrics import iou_score, dice_score
import matplotlib.pyplot as plt


def visualize_predictions(model, dataloader, device, num_samples=3):
    """
    Hiển thị vài ảnh mẫu: ảnh gốc, mask thật và mask dự đoán
    """
    model.eval()
    shown = 0
    plt.figure(figsize=(10, num_samples * 3))
    with torch.no_grad():
        for imgs, masks in dataloader:
            imgs = imgs.to(device)
            preds = model(imgs)
            preds = (preds > 0.5).float().cpu().numpy()
            imgs = imgs.cpu().permute(0, 2, 3, 1).numpy()
            masks = masks.cpu().numpy()
            for i in range(imgs.shape[0]):
                if shown >= num_samples:
                    plt.show()
                    return
                plt.subplot(num_samples, 3, 3 * shown + 1)
                plt.imshow(imgs[i])
                plt.title("Original Image")
                plt.axis("off")

                plt.subplot(num_samples, 3, 3 * shown + 2)
                plt.imshow(masks[i][0], cmap="gray")
                plt.title("Ground Truth Mask")
                plt.axis("off")

                plt.subplot(num_samples, 3, 3 * shown + 3)
                plt.imshow(preds[i][0], cmap="gray")
                plt.title("Predicted Mask")
                plt.axis("off")

                shown += 1
    plt.show()


if __name__ == "__main__":
    MODEL_PATH = "./models/unet_best.pth"
    MASK_DIR = "./masks"
    DATA_ROOT = "./data"
    IMAGE_SIZE = (256, 256)
    BATCH_SIZE = 8

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 Using device: {device}")

    # ---- Load dataset ----
    test_imgs = [str(p) for p in Path(DATA_ROOT).rglob("*.bmp")]
    ds = SegmentationDataset(test_imgs, MASK_DIR, image_size=IMAGE_SIZE)

    # ⚠️ num_workers=0 để tránh lỗi spawn trên macOS/Windows
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ---- Load model ----
    model = UNet(in_channels=3, out_channels=1)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device).eval()

    # ---- Evaluate ----
    total_iou = 0.0
    total_dice = 0.0
    n = 0
    inference_times = []

    with torch.no_grad():
        for imgs, masks in dl:
            imgs = imgs.to(device)
            masks = masks.to(device)

            start = time.time()
            preds = model(imgs)
            end = time.time()

            inference_times.append((end - start) / imgs.size(0))
            total_iou += iou_score(preds, masks) * imgs.size(0)
            total_dice += dice_score(preds, masks) * imgs.size(0)
            n += imgs.size(0)

    mean_iou = total_iou / n
    mean_dice = total_dice / n
    avg_infer_ms = np.mean(inference_times) * 1000

    print(f"\n📊 Test mIoU: {mean_iou:.4f} | Dice: {mean_dice:.4f}")
    print(f"⚡ Average inference time: {avg_infer_ms:.2f} ms per image")

    # ---- Visualize ----
    visualize_predictions(model, dl, device)
