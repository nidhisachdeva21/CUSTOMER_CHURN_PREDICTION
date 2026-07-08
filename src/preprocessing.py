"""
preprocessing.py
-----------------
Handles all data cleaning and preprocessing for the Telco Customer Churn dataset.

This module is imported by both train_model.py (during training) and
app.py (during inference), so the exact same cleaning logic is applied
every single time -> no train/serve mismatch.
"""

import pandas as pd
import numpy as np


# Columns we do NOT want to feed into the model
DROP_COLS = ["customerID"]

# The target column
TARGET_COL = "Churn"

# Columns that are numeric in nature
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_raw_data(csv_path: str) -> pd.DataFrame:
    """Load the raw CSV file into a pandas DataFrame."""
    df = pd.read_csv(csv_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Telco churn dataframe.

    Key fixes applied:
    1. 'TotalCharges' is read as a string in the raw file because a handful
       of brand-new customers (tenure == 0) have a blank value instead of a
       number. We coerce it to numeric and fill missing values with 0.
    2. Drop the customerID column (pure identifier, no predictive value).
    3. Strip whitespace from string/object columns.
    """
    df = df.copy()

    # Fix TotalCharges: blank strings -> NaN -> 0 (these are new customers, tenure=0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Drop identifier column if present
    for col in DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Strip whitespace on all object (string) columns
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip()

    return df


def split_features_target(df: pd.DataFrame):
    """Split a cleaned dataframe into features (X) and target (y)."""
    df = df.copy()

    # Encode target: Yes -> 1, No -> 0
    y = df[TARGET_COL].map({"Yes": 1, "No": 0})
    X = df.drop(columns=[TARGET_COL])

    return X, y


def get_feature_lists(X: pd.DataFrame):
    """
    Return (categorical_columns, numeric_columns) for a features dataframe.
    Used to build the ColumnTransformer / preprocessing pipeline.
    """
    categorical_cols = [c for c in X.columns if c not in NUMERIC_COLS]
    numeric_cols = [c for c in X.columns if c in NUMERIC_COLS]
    return categorical_cols, numeric_cols
