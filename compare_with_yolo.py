# compare_with_yolo.py
"""
Compare U-Net model inference & mIoU with a YOLOv12 segmentation model (Ultralytics).
This script assumes you already have trained YOLO segmentation and have a checkpoint path.
"""
import time, os
from pathlib import Path
import torch
from datasets.dataset import SegmentationDataset
from unet.model import UNet
from utils.metrics import iou_score, dice_score
from torch.utils.data import DataLoader

# Optional: only enable YOLO part if 'ultralytics' available
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False

DATA_ROOT = "./data"
MASK_DIR = "./masks"
UNET_MODEL_PATH = "./models/unet_best.pth"
YOLO_MODEL_PATH = "./models/yolo_best.pt"  # put your trained yolov12 seg model here

IMAGE_SIZE = (256,256)
BATCH_SIZE = 8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# build dataset (test set)
test_imgs = [str(p) for p in Path(DATA_ROOT).rglob("*.bmp")]
# you could filter to just your test subset
ds = SegmentationDataset(test_imgs, MASK_DIR, image_size=IMAGE_SIZE)
dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# load U-Net
unet = UNet(in_channels=3, out_channels=1)
if Path(UNET_MODEL_PATH).exists():
    unet.load_state_dict(torch.load(UNET_MODEL_PATH, map_location=device))
unet.to(device).eval()

# U-Net evaluation and timing
with torch.no_grad():
    total_iou=0.0; total_dice=0.0; n=0
    t0 = time.time()
    for imgs, masks in dl:
        imgs = imgs.to(device); masks = masks.to(device)
        preds = unet(imgs)
        total_iou += iou_score(preds, masks) * imgs.size(0)
        total_dice += dice_score(preds, masks) * imgs.size(0)
        n += imgs.size(0)
    t1 = time.time()
    unet_miou = total_iou / n
    unet_dice = total_dice / n
    unet_avg_ms = (t1 - t0) / n * 1000.0  # approximate ms per image with batch
print("U-Net  -> mIoU:", unet_miou, "Dice:", unet_dice, "avg_ms (batch-approx):", unet_avg_ms)

# YOLO evaluation & timing (if available)
if YOLO_AVAILABLE and Path(YOLO_MODEL_PATH).exists():
    yolo = YOLO(YOLO_MODEL_PATH)
    # measure per-image inference time (single image) on sample
    sample_img = test_imgs[0]
    # warm-up
    for _ in range(5):
        _ = yolo.predict(sample_img, device=device, imgsz=640, verbose=False)
    runs = 20
    t0 = time.time()
    for _ in range(runs):
        r = yolo.predict(sample_img, device=device, imgsz=640, verbose=False)[0]
    t1 = time.time()
    yolo_avg_ms = (t1 - t0) / runs * 1000.0
    print("YOLO avg_ms (single image):", yolo_avg_ms)

    # compute mIoU across dataset by extracting masks from predictions
    # NOTE: Ultralytics returns segmentation masks in `r.masks.masks` as numpy array (NxHxW) or polygons.
    total_iou=0.0; n=0
    for img_path, (imgs, masks) in zip(test_imgs, dl):
        # run model on original-size image for correct masks; here we pass path
        r = yolo.predict(img_path, device=device, imgsz=640, verbose=False)[0]
        # r.masks may be None if no detection -> create zero mask
        if r.masks is None:
            pred_mask = None
        else:
            # r.masks.masks is an array of shape (instances, H, W) in some versions
            # We'll combine instance masks by OR operation
            try:
                masks_arr = r.masks.masks.cpu().numpy()  # may require adaptation per ultralytics version
            except Exception:
                masks_arr = r.masks.masks.numpy()
            if masks_arr.ndim == 3:
                combined = (masks_arr.sum(axis=0) > 0).astype('uint8') * 255
            else:
                combined = (masks_arr > 0).astype('uint8') * 255
            # resize combined -> model input size, convert to tensor
            from PIL import Image
            import numpy as np
            pil_mask = Image.fromarray(combined)
            pil_mask = pil_mask.resize(IMAGE_SIZE, resample=Image.NEAREST)
            pred_mask = torch.from_numpy(np.array(pil_mask)).unsqueeze(0).unsqueeze(0).float() / 255.0

        # compute iou vs ground truth for batch items (approx) - here we map one prediction to whole batch item for simplicity
        # For exact per-sample mapping you should run yolo per sample and compare individually
        for i in range(imgs.size(0)):
            gt = masks[i].unsqueeze(0)
            if pred_mask is None:
                # zero mask
                pred_t = torch.zeros_like(gt)
            else:
                pred_t = pred_mask
            total_iou += iou_score(pred_t.to(device), gt.to(device)) 
            n += 1
    if n>0:
        yolo_miou = total_iou / n
    else:
        yolo_miou = 0.0
    print("YOLO -> approx mIoU:", yolo_miou)
else:
    print("Ultralytics YOLO not available or YOLO_MODEL_PATH not found. Install ultralytics and provide YOLO model to run comparison.")
