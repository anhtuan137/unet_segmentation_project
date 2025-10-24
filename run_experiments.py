# run_experiments.py
"""
Simple experiment runner:
- Trains several U-Net variants (change 'features' lists)
- Records val IoU and inference latency to CSV
"""
import csv, time, os
from pathlib import Path
from unet.model import UNet
from datasets.dataset import SegmentationDataset
from utils.train_utils import train, measure_inference_time
from torch.utils.data import DataLoader
import random
from utils.mask_generator import create_otsu_mask
import torch

DATA_ROOT = "./data"
MASK_DIR = "./masks"
MODELS_DIR = "./models"
os.makedirs(MODELS_DIR, exist_ok=True)
IMAGE_SIZE = (256,256)
BATCH_SIZE = 8
EPOCHS = 6   # shorten experiments; increase for final runs
LR = 1e-3

# collect images and split
all_imgs = [str(p) for p in Path(DATA_ROOT).rglob("*.bmp")]
random.seed(42); random.shuffle(all_imgs)
n = len(all_imgs)
train_imgs = all_imgs[:int(0.8*n)]
val_imgs = all_imgs[int(0.8*n):int(0.9*n)]
test_imgs = all_imgs[int(0.9*n):]

# ensure masks
for p in train_imgs + val_imgs + test_imgs:
    out = Path(MASK_DIR) / f"{Path(p).stem}_mask.png"
    if not out.exists():
        create_otsu_mask(p, out, process_size=IMAGE_SIZE)

train_ds = SegmentationDataset(train_imgs, MASK_DIR, image_size=IMAGE_SIZE)
val_ds = SegmentationDataset(val_imgs, MASK_DIR, image_size=IMAGE_SIZE)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

configs = [
    {"name":"unet_small","features":[32,64,128]},
    {"name":"unet_base","features":[64,128,256,512]},
    {"name":"unet_deep","features":[64,128,256,512,1024]},
]

csv_file = Path("experiment_results.csv")
with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["model","features","params","best_val_iou","inference_ms","model_size_mb"])

    for cfg in configs:
        print("Running config:", cfg["name"])
        model = UNet(in_channels=3, out_channels=1, features=cfg["features"])
        params = sum(p.numel() for p in model.parameters())
        save_path = f"{MODELS_DIR}/{cfg['name']}.pth"
        best_val_iou = train(model, train_loader, val_loader, device, epochs=EPOCHS, lr=LR, save_path=save_path)
        avg_ms = measure_inference_time(model, device, input_size=(1,3,IMAGE_SIZE[0],IMAGE_SIZE[1]), runs=50)
        size_mb = os.path.getsize(save_path)/1024/1024 if Path(save_path).exists() else 0.0
        writer.writerow([cfg["name"], str(cfg["features"]), params, best_val_iou, avg_ms, round(size_mb,3)])
        print("Done", cfg["name"])
print("Experiments saved to experiment_results.csv")
