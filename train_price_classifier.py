# train_price_classifier.py
# Trains an XGBoost CLASSIFIER pipeline (OneHotEncoder + XGBClassifier)
# using YOUR CSV column names, and saves ONE pickled model:
#   models/best_model.pkl
#
# This model predicts the categorical label in `price_range` directly
# (e.g., "₹21 – ₹35"), so your Streamlit app will display that cleanly.

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

from xgboost import XGBClassifier

# ----------------------------
# Config (matches your CSV header)
# ----------------------------
DATASET_PATH = "cleaned_zone_data.csv"

FEATURES = [
    "age_group",
    "gender",
    "zone",
    "occupation",
    "income_levels",
    "consume_frequency(weekly)",
    "current_brand",
    "preferable_consumption_size",
    "awareness_of_other_brands",
    "reasons_for_choosing_brands",
    "flavor_preference",
    "purchase_channel",
    "packaging_preference",
    "health_concerns",
    "typical_consumption_situations",
]

TARGET_COL = "price_range"   # categorical label (e.g., "₹21 – ₹35")

MODEL_OUT = os.path.join("models", "best_model.pkl")
REPORT_OUT = os.path.join("models", "last_train_report.json")
RANDOM_STATE = 42

os.makedirs("models", exist_ok=True)


# ----------------------------
# Wrapper class so .predict() returns human labels
# ----------------------------
class PriceRangeClassifier:
    """Thin wrapper to bundle (preprocessor + classifier + label_encoder)
    and expose a sklearn-like .predict() that returns ORIGINAL labels."""

    def __init__(self, pipeline: Pipeline, label_encoder: LabelEncoder):
        self.pipeline = pipeline
        self.label_encoder = label_encoder

    def predict(self, X):
        preds_idx = self.pipeline.predict(X)
        return self.label_encoder.inverse_transform(preds_idx)

    # Optional: expose predict_proba if needed later
    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)


def main():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    print(f"[INFO] Loaded {DATASET_PATH} with shape {df.shape}")

    # Sanity check on required columns
    missing = [c for c in FEATURES + [TARGET_COL] if c not in df.columns]
    if missing:
        raise KeyError(
            "Missing columns in CSV: " + ", ".join(missing) +
            "\nPlease align FEATURES/TARGET_COL with your CSV headers."
        )

    # Keep only what we need
    df = df[FEATURES + [TARGET_COL]].copy()

    # Drop rows with empty target
    df = df.dropna(subset=[TARGET_COL])

    # Make all features strings (OneHotEncoder wants strings for cats)
    for col in FEATURES:
        df[col] = df[col].astype(str)

    # Encode target labels -> integers
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET_COL].astype(str))

    X = df[FEATURES]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Preprocess: one-hot encode ALL features (they are categorical in your CSV)
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    # XGBoost Classifier (good defaults for tabular + OHE)
    xgb = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="multi:softprob",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="mlogloss",
    )

    # Pipeline: OHE -> XGBClassifier
    clf_pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("clf", xgb),
    ])

    print("[INFO] Training classifier...")
    clf_pipe.fit(X_train, y_train)

    # Evaluate
    y_pred_idx = clf_pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred_idx)
    f1 = f1_score(y_test, y_pred_idx, average="weighted")
    print(f"[METRICS] Accuracy: {acc:.4f} | F1(w): {f1:.4f}")
    print("\n[CLASSIFICATION REPORT]\n", classification_report(y_test, y_pred_idx, target_names=le.classes_))

    # Wrap so predict() returns original labels
    final_model = PriceRangeClassifier(clf_pipe, le)

    # Save single artifact
    joblib.dump(final_model, MODEL_OUT)
    print(f"[OK] Saved model to: {MODEL_OUT}")

    # Small report
    report = {
        "dataset": DATASET_PATH,
        "rows_used": int(df.shape[0]),
        "features_used": FEATURES,
        "target": TARGET_COL,
        "metrics": {"accuracy": float(acc), "f1_weighted": float(f1)},
        "classes": le.classes_.tolist(),
        "model_out": MODEL_OUT,
    }
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Wrote {REPORT_OUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[ERROR]", e)
        sys.exit(1)
