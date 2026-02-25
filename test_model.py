from ultralytics import YOLO

model = YOLO("runs/detect/train_v2/weights/best.pt")

# Test on your validation set
results = model.val()
print(results.box.map50)  # final mAP50