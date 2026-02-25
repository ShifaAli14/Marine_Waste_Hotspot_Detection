import os
import shutil
import random
from pathlib import Path
from ultralytics import YOLO

# ── 1. Split data into train / val (80/20) ──────────────────────────────────
IMAGES_SRC = "data/images/train"
LABELS_SRC = "data/labels/train"

IMAGES_VAL = "data/images/val"
LABELS_VAL = "data/labels/val"

os.makedirs(IMAGES_VAL, exist_ok=True)
os.makedirs(LABELS_VAL, exist_ok=True)

all_images = list(Path(IMAGES_SRC).glob("*.jpg")) + \
             list(Path(IMAGES_SRC).glob("*.png")) + \
             list(Path(IMAGES_SRC).glob("*.jpeg"))

random.seed(42)
random.shuffle(all_images)

val_count = max(1, int(len(all_images) * 0.2))
val_images = all_images[:val_count]

moved = 0
for img_path in val_images:
    label_path = Path(LABELS_SRC) / (img_path.stem + ".txt")
    shutil.move(str(img_path), os.path.join(IMAGES_VAL, img_path.name))
    if label_path.exists():
        shutil.move(str(label_path), os.path.join(LABELS_VAL, label_path.name))
    moved += 1

print(f"✅ Split done: {len(all_images) - moved} train / {moved} val images")

# ── 2. Update data.yaml ─────────────────────────────────────────────────────
yaml_content = """path: .
train: data/images/train
val: data/images/val

names:
  0: trash
"""
with open("data.yaml", "w") as f:
    f.write(yaml_content)
print("✅ data.yaml updated with val split")

# ── 3. Train ────────────────────────────────────────────────────────────────
model = YOLO("yolov8n.pt")

model.train(
    data="data.yaml",
    epochs=50,          # proper training run
    imgsz=640,
    batch=8,            # smaller batch for CPU
    patience=15,        # stop early if no improvement
    augment=True,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.7,
    mosaic=1.0,
    lr0=0.01,
    name="train_v2",
    exist_ok=True,
)

print("\n🎉 Training complete!")
print("Best weights saved to: runs/detect/train_v2/weights/best.pt")
print("\nUpdate app.py to load: runs/detect/train_v2/weights/best.pt")