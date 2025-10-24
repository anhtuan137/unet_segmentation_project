# utils/mask_generator.py
import cv2
from pathlib import Path
import numpy as np

def create_otsu_mask(img_path, out_path, process_size=(256,256), morph_kernel=5):
    """
    Read image, compute Otsu threshold on resized grayscale, apply morphological closing,
    save mask to out_path (binary PNG).
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return False
    h,w = img.shape[:2]
    small = cv2.resize(img, process_size)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel,morph_kernel))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    # scale back to original size
    mask_full = cv2.resize(closed, (w,h), interpolation=cv2.INTER_NEAREST)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), mask_full)
    return True
