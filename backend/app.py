"""Flask backend: serves the web UI and the /api/predict endpoint."""
import csv, io, json
from pathlib import Path

import torch, torch.nn as nn
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms as T

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"
CONF_MIN = 0.60    # top match must be at least this confident
MARGIN_MIN = 0.20  # ...and beat the 2nd guess by this much, otherwise "not recognised"

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB uploads

classes = json.loads((MODEL_DIR / "classes.json").read_text())
with open(BASE / "nutrition.csv", newline="") as f:
    NUTRITION = {r["class"]: {k: float(v) for k, v in r.items() if k != "class"} for r in csv.DictReader(f)}

net = models.efficientnet_b0(weights=None)
net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(classes))
net.load_state_dict(torch.load(MODEL_DIR / "model.pt", map_location="cpu"))
net.eval()

tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
pretty = lambda s: s.replace("_", " ").title()


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.post("/api/predict")
def predict():
    file = request.files.get("image")
    if not file:
        return jsonify(error="Upload an image in the 'image' field."), 400
    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file isn't a readable image."), 400

    with torch.no_grad():
        probs = torch.softmax(net(tf(img).unsqueeze(0)), 1)[0]
    conf, idx = probs.topk(min(5, len(classes)))
    top = [dict(label=pretty(classes[i]), key=classes[i], confidence=round(c, 4))
           for c, i in zip(conf.tolist(), idx.tolist())]
    best = top[0]
    second = top[1]["confidence"] if len(top) > 1 else 0.0
    recognized = best["confidence"] >= CONF_MIN and (best["confidence"] - second) >= MARGIN_MIN
    n = NUTRITION.get(best["key"]) if recognized else None
    return jsonify(
        label=best["label"], confidence=best["confidence"], recognized=recognized,
        uncertain=not recognized, top=top,
        nutrition=None if n is None else dict(
            serving_g=n["serving_g"], kcal=n["kcal"], protein=n["protein"], carbs=n["carbs"], fat=n["fat"]),
    )


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="Image is larger than 8 MB."), 413


if __name__ == "__main__":
    app.run(debug=True, port=5000)
