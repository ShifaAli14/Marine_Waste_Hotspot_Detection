import json
import os
from pathlib import Path
import shutil

DATASET_ROOT = "data/archive"
IMAGES_OUT = "data/images/train"
LABELS_OUT = "data/labels/train"

os.makedirs(IMAGES_OUT, exist_ok=True)
os.makedirs(LABELS_OUT, exist_ok=True)

# find json
json_path = None
for root, _, files in os.walk(DATASET_ROOT):
    for f in files:
        if f.endswith(".json"):
            json_path = os.path.join(root, f)
            break

print("Using JSON:", json_path)

with open(json_path) as f:
    coco = json.load(f)

images_info = {img["id"]: img for img in coco["images"]}

# build annotation map
ann_map = {}
for ann in coco["annotations"]:
    ann_map.setdefault(ann["image_id"], []).append(ann)

# index all images on disk once
image_lookup = {}
for root, _, files in os.walk(DATASET_ROOT):
    for f in files:
        if f.lower().endswith((".jpg", ".png", ".jpeg")):
            image_lookup[f] = os.path.join(root, f)

created = 0

for img_id, img in images_info.items():

    filename = Path(img["file_name"]).name

    if filename not in image_lookup:
        continue

    src = image_lookup[filename]
    dst = os.path.join(IMAGES_OUT, filename)
    shutil.copy(src, dst)

    h, w = img["height"], img["width"]
    label_file = os.path.join(LABELS_OUT, Path(filename).stem + ".txt")

    with open(label_file, "w") as lf:
        for ann in ann_map.get(img_id, []):
            x, y, bw, bh = ann["bbox"]

            xc = (x + bw / 2) / w
            yc = (y + bh / 2) / h
            bw /= w
            bh /= h

            lf.write(f"0 {xc} {yc} {bw} {bh}\n")

    created += 1

print("Created labels for:", created, "images ✅")