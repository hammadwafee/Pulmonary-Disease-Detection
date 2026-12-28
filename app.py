import io
import os
import json
import time
import base64
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torchvision import transforms, models
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

app = Flask(__name__)

MODEL_PATH = "models/pulmonary_mobilenetv2.pth"
METRICS_PATH = "models/metrics.json"
TEST_100_DIR = "dataset/test_100"
UPLOAD_DIR = "static/uploads"
IMG_SIZE = 224
BATCH_SIZE = 32

os.makedirs(UPLOAD_DIR, exist_ok=True)

# Device setup (CPU is fast & 100% stable for Flask + Grad-CAM; MPS also supported for batch)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

infer_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Load trained lightweight model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Wait for train.py to finish first!")

checkpoint = torch.load(MODEL_PATH, map_location=device)
CLASS_NAMES = checkpoint["class_names"]

model = models.mobilenet_v2(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, len(CLASS_NAMES))
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return {}


def run_batch_inference(file_items, source_type):
    """
    file_items: list of (filename, filepath)
    Runs batched MobileNetV2 inference for fast 100-image screening.
    """
    t0 = time.time()
    tensors = []
    valid_items = []

    for fname, fpath in file_items:
        try:
            img = Image.open(fpath).convert("RGB")
            tensors.append(infer_tf(img))
            valid_items.append((fname, fpath))
        except Exception:
            continue

    results = []
    class_counts = {c: 0 for c in CLASS_NAMES}
    diseased_count = 0
    normal_count = 0

    with torch.no_grad():
        for start in range(0, len(tensors), BATCH_SIZE):
            batch = torch.stack(tensors[start:start + BATCH_SIZE]).to(device)
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

            for i, prob_vec in enumerate(probs):
                fname, _ = valid_items[start + i]
                pred_idx = int(np.argmax(prob_vec))
                pred_class = CLASS_NAMES[pred_idx]
                confidence = round(float(prob_vec[pred_idx]) * 100, 2)
                is_diseased = pred_class.lower() != "normal"

                class_counts[pred_class] += 1
                if is_diseased:
                    diseased_count += 1
                else:
                    normal_count += 1

                results.append({
                    "filename": fname,
                    "source": source_type,
                    "predicted_class": pred_class,
                    "is_diseased": is_diseased,
                    "confidence": confidence,
                    "probabilities": {
                        CLASS_NAMES[j]: round(float(prob_vec[j]) * 100, 2)
                        for j in range(len(CLASS_NAMES))
                    }
                })

    elapsed = time.time() - t0
    total = len(results)
    avg_ms = (elapsed / total * 1000) if total > 0 else 0

    return {
        "summary": {
            "total": total,
            "diseased": diseased_count,
            "normal": normal_count,
            "class_counts": class_counts,
            "total_time_sec": round(elapsed, 2),
            "avg_ms_per_image": round(avg_ms, 2),
        },
        "results": results,
    }


def generate_gradcam_base64(image_path):
    orig_img = Image.open(image_path).convert("RGB")
    tensor = infer_tf(orig_img).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    model.zero_grad()
    features = model.features(tensor)
    features.retain_grad()
    pooled = nn.functional.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
    logits = model.classifier(pooled)
    probs = torch.softmax(logits, dim=1)[0]
    pred_idx = int(torch.argmax(probs).item())

    score = logits[0, pred_idx]
    score.backward()

    grads = features.grad[0]
    acts = features[0]
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=0)).detach().cpu().numpy()

    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()

    cam_img = Image.fromarray(np.uint8(cam * 255)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    cam_norm = np.array(cam_img, dtype=np.float32) / 255.0
    heatmap = plt.get_cmap("jet")(cam_norm)[:, :, :3]

    orig_resized = np.array(orig_img.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    overlay = np.clip(0.58 * orig_resized + 0.42 * heatmap, 0, 1)
    overlay_pil = Image.fromarray(np.uint8(overlay * 255))

    buf = io.BytesIO()
    overlay_pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "gradcam_image": f"data:image/png;base64,{b64}",
        "predicted_class": CLASS_NAMES[pred_idx],
        "confidence": round(float(probs[pred_idx].item()) * 100, 2),
        "probabilities": {
            CLASS_NAMES[j]: round(float(probs[j].item()) * 100, 2)
            for j in range(len(CLASS_NAMES))
        }
    }


@app.route("/")
def index():
    return render_template("index.html", metrics=load_metrics(), classes=CLASS_NAMES)


@app.route("/api/scan-test-100", methods=["POST"])
def scan_test_100():
    if not os.path.exists(TEST_100_DIR):
        return jsonify({"error": "dataset/test_100 folder not found. Run prepare_test_100.py first."}), 400

    files = sorted([
        f for f in os.listdir(TEST_100_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    if not files:
        return jsonify({"error": "No images found inside dataset/test_100/"}), 400

    file_items = [(f, os.path.join(TEST_100_DIR, f)) for f in files]
    payload = run_batch_inference(file_items, source_type="test_100")
    return jsonify(payload)


@app.route("/api/scan-upload", methods=["POST"])
def scan_upload():
    uploaded_files = request.files.getlist("files")
    if not uploaded_files:
        return jsonify({"error": "No files uploaded"}), 400

    # Clear previous batch uploads
    for old in os.listdir(UPLOAD_DIR):
        old_path = os.path.join(UPLOAD_DIR, old)
        if os.path.isfile(old_path):
            os.remove(old_path)

    file_items = []
    for f in uploaded_files:
        if f.filename and f.filename.lower().endswith((".png", ".jpg", ".jpeg")):
            safe_name = secure_filename(f.filename)
            save_path = os.path.join(UPLOAD_DIR, safe_name)
            f.save(save_path)
            file_items.append((safe_name, save_path))

    if not file_items:
        return jsonify({"error": "Please upload valid PNG/JPG X-ray images."}), 400

    payload = run_batch_inference(file_items, source_type="uploads")
    return jsonify(payload)


@app.route("/api/gradcam", methods=["POST"])
def gradcam():
    data = request.get_json()
    filename = os.path.basename(data.get("filename", ""))
    source = data.get("source", "test_100")

    base_dir = TEST_100_DIR if source == "test_100" else UPLOAD_DIR
    img_path = os.path.join(base_dir, filename)
    if not os.path.exists(img_path):
        return jsonify({"error": "Image file not found"}), 404

    result = generate_gradcam_base64(img_path)
    return jsonify(result)


@app.route("/image/<source>/<filename>")
def serve_image(source, filename):
    base_dir = TEST_100_DIR if source == "test_100" else UPLOAD_DIR
    return send_from_directory(base_dir, os.path.basename(filename))


if __name__ == "__main__":
    print(f"[INFO] Loaded MobileNetV2 ({len(CLASS_NAMES)} classes: {CLASS_NAMES}) on {device}")
    app.run(debug=True, host="127.0.0.1", port=5002)