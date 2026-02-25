import os
import glob
import numpy as np
from pathlib import Path
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import cv2

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

os.makedirs("uploads", exist_ok=True)
os.makedirs("static/results", exist_ok=True)

def load_model():
    candidates = glob.glob("runs/detect/train*/weights/best.pt") + \
                 glob.glob("runs/segment/train*/weights/best.pt")
    if candidates:
        path = sorted(candidates)[-1]
        print(f"✅ Loaded model: {path}")
        return YOLO(path)
    print("⚠️  No trained weights found, using base yolov8n.pt")
    return YOLO("yolov8n.pt")

model = load_model()
ALLOWED = {"jpg", "jpeg", "png", "webp"}

def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED

def generate_heatmap(image_path, detections, img_w, img_h):
    img = cv2.imread(image_path)
    heatmap = np.zeros((img_h, img_w), dtype=np.float32)

    for box in detections:
        x1, y1, x2, y2 = [int(v) for v in box["bbox"]]
        conf = box["confidence"] / 100.0
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        sigma_x = max((x2 - x1) // 2, 1)
        sigma_y = max((y2 - y1) // 2, 1)
        for y in range(max(0, y1), min(img_h, y2)):
            for x in range(max(0, x1), min(img_w, x2)):
                gx = np.exp(-0.5 * ((x - cx) / sigma_x) ** 2)
                gy = np.exp(-0.5 * ((y - cy) / sigma_y) ** 2)
                heatmap[y, x] += conf * gx * gy

    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(img, 0.5, heatmap_color, 0.5, 0)
    return blended

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if not file or not allowed(file.filename):
        return jsonify({"error": "Invalid file type. Use JPG or PNG."}), 400

    filename = secure_filename(file.filename)
    input_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(input_path)

    results = model(input_path, conf=0.25)
    result = results[0]

    out_filename = "result_" + filename
    out_path = os.path.join("static/results", out_filename)
    annotated = result.plot()
    cv2.imwrite(out_path, annotated)

    detections = []
    if result.boxes:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names.get(cls_id, f"class_{cls_id}")
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0]]
            detections.append({
                "label": label,
                "confidence": round(conf * 100, 1),
                "bbox": [x1, y1, x2, y2]
            })

    detections.sort(key=lambda d: d["confidence"], reverse=True)

    img = cv2.imread(input_path)
    h, w = img.shape[:2]

    heatmap_filename = "heatmap_" + filename
    heatmap_path = os.path.join("static/results", heatmap_filename)
    heatmap_img = generate_heatmap(input_path, detections, w, h)
    cv2.imwrite(heatmap_path, heatmap_img)

    return jsonify({
        "result_image": f"/static/results/{out_filename}",
        "heatmap_image": f"/static/results/{heatmap_filename}",
        "detections": detections,
        "count": len(detections),
        "image_size": {"width": w, "height": h},
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)