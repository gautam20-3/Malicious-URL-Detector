import os

import joblib
from flask import Flask, jsonify, render_template, request

from utils import entropy

THRESHOLD = 0.95

MODELS_DIR = "models"
VECTORIZER_PATH = os.path.join(MODELS_DIR, "url_vectorizer.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "url_model.joblib")

app = Flask(__name__)

# ---- Load model + vectorizer ----
if not (os.path.exists(VECTORIZER_PATH) and os.path.exists(MODEL_PATH)):
    raise RuntimeError(
        "Model files not found. Run `python train_model.py` first to create them."
    )

vectorizer = joblib.load(VECTORIZER_PATH)
model = joblib.load(MODEL_PATH)

# classes_ could be ['bad','good'] or [0,1] etc.
MODEL_CLASSES = list(model.classes_)


def _get_positive_class_index():
    """
    Figure out which column in predict_proba corresponds to 'malicious'.
    We'll treat these as 'malicious' labels if present.
    """
    positive_candidates = ["bad", "malicious", "phishing", 1, "1", True]

    for cand in positive_candidates:
        if cand in MODEL_CLASSES:
            return MODEL_CLASSES.index(cand)

    # fallback: last column
    return len(MODEL_CLASSES) - 1


POS_INDEX = _get_positive_class_index()


def _normalize_label(raw_label):
    """
    Convert model's raw label (could be 'bad'/'good' or 0/1) to 0/1:
    1 = malicious, 0 = benign
    """
    if isinstance(raw_label, str):
        if raw_label.lower() in ("bad", "malicious", "phishing"):
            return 1
        else:
            return 0
    else:
        # numeric-like
        return int(raw_label)


def predict_url(url: str):
    """
    Returns (label_01, probability_of_malicious)
    label_01: 1 = malicious, 0 = benign
    """
    X = vectorizer.transform([url])

    probas = model.predict_proba(X)[0]
    pos_proba = float(probas[POS_INDEX])  # probability of 'bad'/malicious class

    # Use a manual threshold instead of model.predict's 0.5 cutoff
    is_malicious = pos_proba >= THRESHOLD
    label_01 = 1 if is_malicious else 0

    return label_01, pos_proba



# ---- Routes ----
@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        url = request.form.get("url", "").strip()
        if url:
            label, prob = predict_url(url)
            ent = entropy(url)
            result = {
                "url": url,
                "label": label,
                "probability": prob,
                "entropy": ent,
                "is_malicious": bool(label),
            }

    return render_template("index.html", result=result)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True, silent=False) or {}
    url = data.get("url", "").strip()
    if not url:
        return jsonify({"error": "Field 'url' is required"}), 400

    label, prob = predict_url(url)
    ent = entropy(url)

    return jsonify(
        {
            "url": url,
            "label": label,  # 1 = malicious, 0 = benign
            "is_malicious": bool(label),
            "probability_malicious": prob,
            "entropy": ent,
        }
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
