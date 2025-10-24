# datasets/dataset.py
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class SegmentationDataset(Dataset):
    """
    Dataset expects:
      - image_paths: list of image file paths (.bmp/.jpg/.png)
      - masks in masks_dir with filename <image_stem>_mask.png (or _mask.bmp)
    If mask file missing, returns empty (all-zero) mask.
    """
    def __init__(self, image_paths, masks_dir, image_size=(256,256)):
        self.image_paths = [Path(p) for p in image_paths]
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size

        self.img_tf = T.Compose([
            T.Resize(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
        self.mask_tf = T.Compose([
            T.Resize(image_size, interpolation=Image.NEAREST),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        # mask name: <stem>_mask.png or _mask.bmp
        mask_candidates = [
            self.masks_dir / f"{img_path.stem}_mask.png",
            self.masks_dir / f"{img_path.stem}_mask.bmp",
            self.masks_dir / f"{img_path.stem}_mask.jpg",
        ]
        mask_path = None
        for c in mask_candidates:
            if c.exists():
                mask_path = c
                break

        if mask_path is None:
            # create blank mask same size
            mask = Image.new("L", img.size)
        else:
            mask = Image.open(mask_path).convert("L")

        img_t = self.img_tf(img)
        mask_t = self.mask_tf(mask)
        mask_t = (mask_t > 0.5).float()  # binarize
        return img_t, mask_t
