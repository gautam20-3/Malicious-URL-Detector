# Malicious URL Detector (Cleaned Project)

This is a modernized version of the classic **"Using machine learning to detect malicious URLs"** repo.

## Features

- Uses **TF‑IDF** + custom tokenizer on URL strings (no web crawling needed)
- **Logistic Regression** classifier
- **Flask web UI** to manually check URLs
- **REST API** endpoint for integration with other tools
- Clean project structure with `requirements.txt`

---

## Project structure

```text
malicious_url_detector/
│
├─ app.py                # Flask app (web UI + JSON API)
├─ train_model.py        # Train + save model
├─ utils.py              # Tokenizer + entropy helper
├─ requirements.txt
├─ README.md
│
├─ data/
│   └─ data.csv          # <-- copy this from the original GitHub repo
│
├─ models/
│   ├─ url_vectorizer.joblib   # created after training
│   └─ url_model.joblib        # created after training
│
└─ templates/
    └─ index.html        # HTML for the web UI
```

---

## 1. Setup

Create a virtual environment (recommended):

```bash
python -m venv venv
venv\Scripts\activate        # on Windows
# source venv/bin/activate   # on Mac / Linux
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Copy the dataset

From the original project (`faizann24/Using-machine-learning-to-detect-malicious-URLs`):

- Copy `data/data.csv` into this project's `data/` folder.

The file should look like: `url,label` with **no header row**.

---

## 2. Train the model

```bash
python train_model.py
```

This will:

- Load `data/data.csv`
- Train a Logistic Regression classifier
- Evaluate on a hold‑out test split
- Save:
  - `models/url_vectorizer.joblib`
  - `models/url_model.joblib`

---

## 3. Run the web app

```bash
python app.py
```

Open your browser at:

```text
http://127.0.0.1:5000/
```

Paste a URL and click **Scan URL**.

---

## 4. Use the JSON API

`POST /api/predict`

Example with `curl` (Windows PowerShell):

```bash
curl -X POST http://127.0.0.1:5000/api/predict `
  -H "Content-Type: application/json" `
  -d "{\"url\": \"http://example.com\"}"
```

Example response:

```json
{
  "url": "http://example.com",
  "label": 0,
  "is_malicious": false,
  "probability_malicious": 0.12,
  "entropy": 3.21
}
```

- `label`: `1` = malicious, `0` = benign (depends on dataset labels)
- `probability_malicious`: model's confidence that the URL is malicious
- `entropy`: Shannon entropy of the URL string

---

## 5. How to present this as a cybersecurity project

You can describe it as:

> A **lexical-based malicious URL detection system** that uses TF‑IDF features on URL tokens (host, path, query) and a Logistic Regression model to classify links as benign or malicious. It exposes both a web dashboard and a REST API for integration into security tools.

You can extend it by:

- Adding more lexical features (length, number of digits, special characters, etc.)
- Trying more advanced models (Random Forest, Gradient Boosting, XGBoost)
- Logging predictions for later analysis
- Building a front‑end dashboard with statistics

---

Made for learning + showcasing in portfolios.
