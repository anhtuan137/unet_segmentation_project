from pathlib import Path
import shutil
from sklearn.model_selection import train_test_split
import os

# Đường dẫn gốc
DATA_ROOT = Path("./data/bike")   # chỉ train class "bike" thôi
MASK_ROOT = Path("./masks")

# Tạo thư mục đầu ra
YOLO_ROOT = Path("./datasets")
for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
    (YOLO_ROOT / sub).mkdir(parents=True, exist_ok=True)

# Lấy danh sách ảnh
all_imgs = sorted(list(DATA_ROOT.glob("*.bmp")))
if len(all_imgs) == 0:
    raise ValueError(f"Không tìm thấy ảnh trong {DATA_ROOT.resolve()}")

train_imgs, val_imgs = train_test_split(all_imgs, test_size=0.2, random_state=42)

def mask_to_txt(mask_path: Path, label_path: Path):
    """
    Tạo file label YOLO từ mask.
    Ở đây chỉ là placeholder — bạn cần thêm bước chuyển mask sang polygon/bbox thật nếu muốn.
    """
    with open(label_path, "w") as f:
        f.write("")  # tạm thời file rỗng để YOLO không lỗi

def process_split(split_name, img_list):
    for img_path in img_list:
        img_name = img_path.stem  # vd: bike_001
        mask_name = img_name + "_mask.png"
        mask_path = MASK_ROOT / mask_name

        if not mask_path.exists():
            print(f"⚠️ Không tìm thấy mask cho {img_name}")
            continue

        # copy ảnh
        shutil.copy(img_path, YOLO_ROOT / f"images/{split_name}" / img_path.name)

        # tạo label file trống (placeholder)
        label_path = YOLO_ROOT / f"labels/{split_name}" / f"{img_name}.txt"
        mask_to_txt(mask_path, label_path)

process_split("train", train_imgs)
process_split("val", val_imgs)

print("✅ Dataset YOLO đã được tạo trong thư mục ./datasets/")
