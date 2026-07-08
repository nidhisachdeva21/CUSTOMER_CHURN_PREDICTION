"""
train_model.py
---------------
End-to-end training pipeline for the Customer Churn Prediction project.

What this script does:
1. Loads and cleans the raw Telco churn dataset (via preprocessing.py)
2. Builds a preprocessing pipeline (OneHotEncoding + Scaling) wrapped inside
   a scikit-learn Pipeline, so preprocessing + model are ONE object.
3. Trains 3 candidate models:
      - Logistic Regression
      - Random Forest
      - Gradient Boosting
   Each one is tuned with GridSearchCV (5-fold cross validation).
4. Picks the best model based on ROC-AUC score on a held-out test set.
5. Saves the best pipeline (preprocessing + model together) to
   models/churn_model.pkl using joblib, along with metadata (metrics,
   feature names, best params) to models/model_metadata.json.

Run with:
    python src/train_model.py
"""

import os
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

from preprocessing import (
    load_raw_data,
    clean_data,
    split_features_target,
    get_feature_lists,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths (all relative to project root, so the script works from anywhere)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Telco-Customer-Churn.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "churn_model.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "models", "model_metadata.json")

RANDOM_STATE = 42


def build_preprocessor(categorical_cols, numeric_cols):
    """Build a ColumnTransformer that:
    - One-hot encodes categorical columns
    - Standard-scales numeric columns
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numeric_cols),
        ]
    )
    return preprocessor


def get_models_and_param_grids():
    """
    Returns a dict of {model_name: (estimator, param_grid)}
    Param grids are intentionally moderate in size so GridSearchCV
    finishes in a reasonable time on a laptop / free-tier machine.
    """
    models = {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            {
                "classifier__C": [0.01, 0.1, 1, 10],
                "classifier__penalty": ["l2"],
                "classifier__solver": ["lbfgs"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [5, 10, None],
                "classifier__min_samples_split": [2, 5],
                "classifier__min_samples_leaf": [1, 2],
            },
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [2, 3],
            },
        ),
    }
    return models


def main():
    print("=" * 70)
    print("CUSTOMER CHURN PREDICTION - MODEL TRAINING PIPELINE")
    print("=" * 70)

    # 1. Load & clean data
    print("\n[1/5] Loading and cleaning data...")
    raw_df = load_raw_data(DATA_PATH)
    df = clean_data(raw_df)
    print(f"    -> Loaded {df.shape[0]} rows, {df.shape[1]} columns")

    X, y = split_features_target(df)
    categorical_cols, numeric_cols = get_feature_lists(X)
    print(f"    -> Categorical features ({len(categorical_cols)}): {categorical_cols}")
    print(f"    -> Numeric features ({len(numeric_cols)}): {numeric_cols}")
    print(f"    -> Churn rate in dataset: {y.mean():.2%}")

    # 2. Train/test split (stratified because churn classes are imbalanced)
    print("\n[2/5] Splitting into train/test sets (80/20, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"    -> Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    # 3. Build preprocessing + try each model with GridSearchCV
    print("\n[3/5] Running GridSearchCV over 3 candidate models...")
    preprocessor = build_preprocessor(categorical_cols, numeric_cols)
    models = get_models_and_param_grids()

    results = {}
    best_overall = {"name": None, "estimator": None, "roc_auc": -1}

    for name, (estimator, param_grid) in models.items():
        print(f"\n    --> Tuning {name} ...")
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ])

        grid_search = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=5,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=0,
        )

        start = time.time()
        grid_search.fit(X_train, y_train)
        elapsed = time.time() - start

        best_pipe = grid_search.best_estimator_
        y_pred = best_pipe.predict(X_test)
        y_proba = best_pipe.predict_proba(X_test)[:, 1]

        metrics = {
            "best_params": grid_search.best_params_,
            "cv_best_roc_auc": grid_search.best_score_,
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred),
            "test_recall": recall_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred),
            "test_roc_auc": roc_auc_score(y_test, y_proba),
            "training_time_seconds": round(elapsed, 2),
        }
        results[name] = metrics

        print(f"        Best params : {grid_search.best_params_}")
        print(f"        CV ROC-AUC  : {grid_search.best_score_:.4f}")
        print(f"        Test ROC-AUC: {metrics['test_roc_auc']:.4f}")
        print(f"        Test F1     : {metrics['test_f1']:.4f}")
        print(f"        Time taken  : {elapsed:.1f}s")

        if metrics["test_roc_auc"] > best_overall["roc_auc"]:
            best_overall = {
                "name": name,
                "estimator": best_pipe,
                "roc_auc": metrics["test_roc_auc"],
            }

    # 4. Report final winner
    print("\n[4/5] Selecting best model...")
    print(f"    -> WINNER: {best_overall['name']} "
          f"(Test ROC-AUC = {best_overall['roc_auc']:.4f})")

    best_pipe = best_overall["estimator"]
    y_pred_final = best_pipe.predict(X_test)

    print("\n    Classification report (best model, test set):")
    print(classification_report(y_test, y_pred_final, target_names=["No Churn", "Churn"]))
    print("    Confusion matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, y_pred_final))

    # 5. Save model + metadata
    print("\n[5/5] Saving model and metadata...")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"    -> Model saved to: {MODEL_PATH}")

    metadata = {
        "best_model_name": best_overall["name"],
        "all_model_results": results,
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "feature_columns": list(X.columns),
        "target_classes": {"0": "No Churn", "1": "Churn"},
        "trained_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"    -> Metadata saved to: {METADATA_PATH}")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
