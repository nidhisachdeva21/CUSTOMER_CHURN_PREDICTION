"""
evaluate.py
-----------
Generates evaluation visuals for the trained churn model:
1. Confusion matrix heatmap
2. ROC curve
3. Feature importance (works for tree-based models; skipped for Logistic Regression)

Saves all plots into the `reports/` folder as PNG images.
These are great to attach as screenshots in your resume/portfolio/GitHub README.

Run with (after training):
    python src/evaluate.py
"""

import os
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, works without a display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc

from preprocessing import load_raw_data, clean_data, split_features_target

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Telco-Customer-Churn.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "churn_model.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "models", "model_metadata.json")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

RANDOM_STATE = 42


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print("Loading model, metadata, and data...")
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH) as f:
        metadata = json.load(f)

    df = clean_data(load_raw_data(DATA_PATH))
    X, y = split_features_target(df)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # ---------------- Confusion Matrix ----------------
    print("Generating confusion matrix plot...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {metadata['best_model_name']}")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # ---------------- ROC Curve ----------------
    print("Generating ROC curve plot...")
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {metadata['best_model_name']}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "roc_curve.png"), dpi=150)
    plt.close()

    # ---------------- Feature Importance (tree models only) ----------------
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        print("Generating feature importance plot...")
        preprocessor = model.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()
        importances = classifier.feature_importances_

        imp_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False).head(15)

        plt.figure(figsize=(7, 6))
        sns.barplot(data=imp_df, x="importance", y="feature", color="steelblue")
        plt.title(f"Top 15 Feature Importances - {metadata['best_model_name']}")
        plt.xlabel("Importance")
        plt.ylabel("")
        plt.tight_layout()
        plt.savefig(os.path.join(REPORTS_DIR, "feature_importance.png"), dpi=150)
        plt.close()
    else:
        print(f"Skipping feature importance ({metadata['best_model_name']} has no feature_importances_).")

    print(f"\nAll evaluation plots saved to: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
