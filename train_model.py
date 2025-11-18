import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from utils import get_tokens

DATA_PATH = "data/data.csv"
MODELS_DIR = "models"
VECTORIZER_PATH = os.path.join(MODELS_DIR, "url_vectorizer.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "url_model.joblib")


def load_data(path=DATA_PATH):
    """
    Load CSV of URLs and labels.
    Expected format: two columns without header: url,label
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Put your data.csv from the original repo into the data/ folder."
        )

    df = pd.read_csv(path, header=None, names=["url", "label"])
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    print("Label counts:")
    print(df["label"].value_counts())
    return df


def train_and_save_model():
    print("[*] Loading data...")
    df = load_data()

    X_urls = df["url"].astype(str).values
    y = df["label"].values

    print("[*] Vectorizing URLs with TF-IDF + custom tokenizer...")
    vectorizer = TfidfVectorizer(tokenizer=get_tokens, token_pattern=None)
    X = vectorizer.fit_transform(X_urls)

    # Decide whether we can safely stratify
    label_counts = df["label"].value_counts()
    can_stratify = label_counts.min() >= 2 and len(label_counts) > 1

    if not can_stratify:
        print(
            "\n[!] Warning: One of the classes has fewer than 2 samples "
            "or there is only one class in the data."
        )
        print("    We'll split without stratify. "
              "Please check that data.csv is the full dataset from GitHub.\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if can_stratify else None,
    )

    print("[*] Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, n_jobs=-1)
    model.fit(X_train, y_train)

    if len(set(y_test)) > 1:
        print("[*] Evaluating...")
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {acc:.4f}")
        print("\nClassification report:\n")
        print(classification_report(y_test, y_pred))
    else:
        print("[!] Test set ended up with only one class. Skipping detailed metrics.")

    os.makedirs(MODELS_DIR, exist_ok=True)

    print(f"[*] Saving vectorizer to {VECTORIZER_PATH}")
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print(f"[*] Saving model to {MODEL_PATH}")
    joblib.dump(model, MODEL_PATH)

    print("[*] Done. Now run:  python app.py")


if __name__ == "__main__":
    train_and_save_model()
