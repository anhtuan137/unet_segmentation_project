# evaluate_unet.py
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from datasets.dataset import SegmentationDataset
from unet.model import UNet
from utils.metrics import iou_score, dice_score

MODEL_PATH = "./models/unet_best.pth"
MASK_DIR = "./masks"
DATA_ROOT = "./data"
IMAGE_SIZE = (256,256)
BATCH_SIZE = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# load test images
test_imgs = [str(p) for p in Path(DATA_ROOT).rglob("*.bmp")]
# If you want only test subset, filter accordingly (here use all)
ds = SegmentationDataset(test_imgs, MASK_DIR, image_size=IMAGE_SIZE)
dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

model = UNet(in_channels=3, out_channels=1)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device).eval()

with torch.no_grad():
    total_iou=0.0; total_dice=0.0; n=0
    for imgs, masks in dl:
        imgs = imgs.to(device); masks = masks.to(device)
        preds = model(imgs)
        total_iou += iou_score(preds, masks) * imgs.size(0)
        total_dice += dice_score(preds, masks) * imgs.size(0)
        n += imgs.size(0)
    print("mIoU:", total_iou / n)
    print("Dice:", total_dice / n)
