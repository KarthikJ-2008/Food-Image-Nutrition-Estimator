# NutriCare AI – Flask + neural network

## 1. Install
    python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
    pip install -r requirements.txt

## 2. Train and test the model (creates ./model/)
    python train.py --dataset food101 --epochs 8
Food-101 is about 5 GB and downloads on first run. A GPU is strongly recommended.
Output: model/model.pt, model/classes.json, model/metrics.json (test top-1/top-5 + per-class report).

Own dataset instead:
    data/train/<class>/*.jpg  data/val/<class>/*.jpg  data/test/<class>/*.jpg
    python train.py --dataset folder --data-dir data
Then add one row per class to nutrition.csv (class name must match the folder name).

## 3. Run
    python app.py      ->  http://127.0.0.1:5000

API: POST /api/predict with form field `image` -> JSON {label, confidence, top[], nutrition{}}
