"""Plantopia - a simple online plant store with AI plant disease detection."""
import io
import json
import os

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "plant_disease_model.keras")
CLASSES_PATH = os.path.join(BASE, "model", "class_names.json")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB uploads


def load_json(*parts):
    with open(os.path.join(BASE, *parts), encoding="utf-8") as f:
        return json.load(f)


PLANTS = load_json("data", "plants.json")
DISEASES = load_json("data", "diseases.json")

# ---- Load the trained CNN if it exists (see train.py) ----
MODEL, CLASS_NAMES = None, []
if os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH):
    try:
        import tensorflow as tf

        MODEL = tf.keras.models.load_model(MODEL_PATH)
        CLASS_NAMES = load_json("model", "class_names.json")
        print("Loaded trained model with", len(CLASS_NAMES), "classes")
    except Exception as e:  # noqa
        print("Could not load model, using demo mode:", e)


def match_disease(class_name):
    """Map a class name like 'Tomato___Early_blight' to an entry in diseases.json."""
    key = class_name.lower().replace(" ", "_")
    if "healthy" in key:
        return "healthy"
    for k in DISEASES:
        if k != "healthy" and k in key:
            return k
    return None


def predict_with_model(img):
    x = np.asarray(img.resize((224, 224)), dtype="float32")[None, ...]
    probs = MODEL.predict(x, verbose=0)[0]
    i = int(np.argmax(probs))
    label = CLASS_NAMES[i]
    key = match_disease(label)
    info = DISEASES.get(key) if key else None
    if info is None:  # class not in our cure database
        info = {
            "name": label.replace("___", " - ").replace("_", " "),
            "healthy": False,
            "symptoms": "Detected by the AI model.",
            "cure": "Remove affected leaves and consult a local nursery or agriculture expert.",
            "prevention": "Keep leaves dry, ensure airflow and avoid overwatering.",
        }
    return info, float(probs[i])


def predict_demo(img):
    """Simple colour-based fallback (used only when no trained model is present)."""
    import cv2

    arr = np.asarray(img.resize((256, 256)).convert("RGB"))
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = ((h >= 35) & (h <= 85) & (s > 40) & (v > 40)).sum()
    yellow = ((h >= 20) & (h < 35) & (s > 60) & (v > 80)).sum()
    brown = ((h >= 5) & (h < 20) & (s > 60) & (v < 200)).sum()
    total = max(green + yellow + brown, 1)
    b, y = brown / total, yellow / total
    if b > 0.25:
        key, conf = "late_blight", 0.55
    elif b > 0.10:
        key, conf = "early_blight", 0.60
    elif y > 0.25:
        key, conf = "yellow_leaf", 0.60
    elif y > 0.10 or b > 0.04:
        key, conf = "leaf_spot", 0.55
    else:
        key, conf = "healthy", 0.70
    return DISEASES[key], conf


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/plants")
def plants():
    return jsonify(PLANTS)


@app.route("/api/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image received"}), 400
    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception:
        return jsonify({"error": "Invalid image file"}), 400

    if MODEL is not None:
        info, conf = predict_with_model(img)
        demo = False
    else:
        info, conf = predict_demo(img)
        demo = True
    return jsonify({**info, "confidence": round(conf * 100, 1), "demo_mode": demo})


if __name__ == "__main__":
    app.run(debug=True)
