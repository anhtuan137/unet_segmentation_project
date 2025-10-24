import torch
from pathlib import Path
from torch.utils.data import DataLoader
from datasets.dataset import SegmentationDataset
from unet.model import UNet
from utils.metrics import iou_score, dice_score
import time
import os
import subprocess
import matplotlib.pyplot as plt

# =============================
# Config
# =============================
DATA_ROOT = "./data"
MASK_DIR = "./masks"
UNET_MODEL_PATH = "./models/unet_best.pth"
YOLO_MODEL_PATH = "./models/yolo_best.pt"
IMAGE_SIZE = (256, 256)
BATCH_SIZE = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🧠 Using device: {device}")

# =============================
# Load Dataset
# =============================
test_imgs = [str(p) for p in Path(DATA_ROOT).rglob("*.bmp")]
ds = SegmentationDataset(test_imgs, MASK_DIR, image_size=IMAGE_SIZE)
dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# =============================
# Evaluate UNet
# =============================
print("\n🚀 Evaluating U-Net...")
model_unet = UNet(in_channels=3, out_channels=1)
model_unet.load_state_dict(torch.load(UNET_MODEL_PATH, map_location=device))
model_unet.to(device).eval()

total_iou, total_dice, n = 0.0, 0.0, 0
start_time = time.time()

with torch.no_grad():
    for imgs, masks in dl:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model_unet(imgs)
        total_iou += iou_score(preds, masks) * imgs.size(0)
        total_dice += dice_score(preds, masks) * imgs.size(0)
        n += imgs.size(0)

end_time = time.time()
unet_iou = total_iou / n
unet_dice = total_dice / n
unet_time = (end_time - start_time) / n * 1000

print(f"✅ U-Net -> mIoU: {unet_iou:.4f} | Dice: {unet_dice:.4f} | Avg: {unet_time:.2f} ms/img")

# =============================
# Evaluate YOLO
# =============================
print("\n🚀 Evaluating YOLOv8...")
try:
    from ultralytics import YOLO
except ImportError:
    print("⚙️ Installing ultralytics...")
    subprocess.check_call(["pip", "install", "ultralytics"])
    from ultralytics import YOLO

if not os.path.exists(YOLO_MODEL_PATH):
    print("⬇️ Downloading YOLOv8 segmentation model (yolov8n-seg.pt)...")
    yolo_model = YOLO("yolov8n-seg.pt")
    yolo_model.save(YOLO_MODEL_PATH)
else:
    yolo_model = YOLO(YOLO_MODEL_PATH)

# Evaluate YOLO
try:
    total_iou, total_dice, n = 0.0, 0.0, 0
    start_time = time.time()

    for imgs, masks in dl:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = []
        for img in imgs:
            img_np = (img.cpu().permute(1, 2, 0).numpy() * 255).astype("uint8")
            results = yolo_model.predict(img_np, verbose=False)
            mask_pred = torch.tensor(results[0].masks.data[0].cpu().numpy()).unsqueeze(0).to(device)
            preds.append(mask_pred)
        preds = torch.stack(preds)
        total_iou += iou_score(preds, masks) * imgs.size(0)
        total_dice += dice_score(preds, masks) * imgs.size(0)
        n += imgs.size(0)

    end_time = time.time()
    yolo_iou = total_iou / n
    yolo_dice = total_dice / n
    yolo_time = (end_time - start_time) / n * 1000

    print(f"✅ YOLOv8 -> mIoU: {yolo_iou:.4f} | Dice: {yolo_dice:.4f} | Avg: {yolo_time:.2f} ms/img")

except Exception as e:
    print(f"⚠️ YOLO evaluation skipped due to error: {e}")
    yolo_iou, yolo_dice, yolo_time = 0, 0, 0

# =============================
# Visualization: Bar Chart
# =============================
print("\n📊 Generating comparison chart...")
os.makedirs("results", exist_ok=True)

metrics = ["mIoU", "Dice", "Speed (ms/img)"]
unet_values = [unet_iou, unet_dice, unet_time]
yolo_values = [yolo_iou, yolo_dice, yolo_time]

x = range(len(metrics))
bar_width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x, unet_values, width=bar_width, label="U-Net", color="#4CAF50")
plt.bar([p + bar_width for p in x], yolo_values, width=bar_width, label="YOLOv8", color="#2196F3")

plt.xlabel("Metrics")
plt.ylabel("Scores")
plt.title("Comparison: U-Net vs YOLOv8 Segmentation")
plt.xticks([p + bar_width / 2 for p in x], metrics)
plt.legend()
plt.tight_layout()
plt.savefig("results/compare_metrics.png")
plt.show()

print("✅ Saved comparison chart at: results/compare_metrics.png")

