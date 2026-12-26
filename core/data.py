"""Datasets and data profiling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

BUILTIN = {
    "Breast Cancer Diagnosis (classification)": {
        "target": "diagnosis",
        "about": "569 tumour samples from digitised biopsy images, 30 cell-nucleus measurements. "
                 "Predict whether a tumour is malignant or benign.",
    },
    "Diabetes Progression (regression)": {
        "target": "disease_progression",
        "about": "442 diabetes patients, 10 baseline measurements (age, BMI, blood pressure, blood serum). "
                 "Predict disease progression one year later.",
    },
    "Heart Disease Risk (classification, synthetic)": {
        "target": "heart_disease",
        "about": "1,000 synthetic patients generated with realistic clinical ranges (age, blood pressure, "
                 "cholesterol, smoking...). Includes missing values and categorical columns to show cleaning.",
    },
    "Titanic Survival (classification)": {
        "target": "Survived",
        "about": "891 Titanic passengers. Predict survival from class, sex, age and fare. "
                 "Has missing values and text columns.",
    },
}


def load_builtin(name: str) -> pd.DataFrame:
    if name.startswith("Breast Cancer"):
        raw = datasets.load_breast_cancer(as_frame=True)
        df = raw.frame.copy()
        df["diagnosis"] = np.where(df.pop("target") == 0, "malignant", "benign")
        return df
    if name.startswith("Diabetes"):
        raw = datasets.load_diabetes(as_frame=True, scaled=False)
        df = raw.frame.rename(columns={"target": "disease_progression", "s1": "total_cholesterol",
                                       "s2": "ldl", "s3": "hdl", "s4": "chol_hdl_ratio",
                                       "s5": "log_triglycerides", "s6": "blood_sugar"})
        return df
    if name.startswith("Heart Disease"):
        return synthetic_heart_data()
    if name.startswith("Titanic"):
        return pd.read_csv(DATA_DIR / "titanic.csv")
    raise ValueError(name)


def synthetic_heart_data(n: int = 1000, seed: int = 7) -> pd.DataFrame:
    """Synthetic data: risk rises with age, BP, cholesterol, smoking and diabetes (logistic model)."""
    rng = np.random.default_rng(seed)
    age = rng.integers(29, 80, n)
    sex = rng.choice(["male", "female"], n)
    bp = rng.normal(130, 18, n).round()
    chol = rng.normal(220, 40, n).round()
    bmi = rng.normal(27, 5, n).round(1)
    smoker = rng.choice(["yes", "no"], n, p=[0.3, 0.7])
    diabetic = rng.choice(["yes", "no"], n, p=[0.15, 0.85])
    activity = rng.choice(["low", "moderate", "high"], n, p=[0.4, 0.4, 0.2])
    max_hr = (220 - age - rng.normal(15, 10, n)).round()
    logit = (-11 + 0.07 * age + 0.025 * bp + 0.01 * chol + 0.05 * bmi
             + 0.9 * (smoker == "yes") + 0.8 * (diabetic == "yes") + 0.4 * (sex == "male")
             - 0.5 * (activity == "high") - 0.01 * max_hr)
    disease = rng.random(n) < 1 / (1 + np.exp(-logit))
    df = pd.DataFrame({"age": age, "sex": sex, "resting_bp": bp, "cholesterol": chol, "bmi": bmi,
                       "smoker": smoker, "diabetic": diabetic, "activity_level": activity,
                       "max_heart_rate": max_hr, "heart_disease": np.where(disease, "yes", "no")})
    for col in ["cholesterol", "bmi", "activity_level"]:  # realistic gaps for the cleaning step
        df.loc[rng.random(n) < 0.06, col] = np.nan
    return df


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, missing values, unique values and an example."""
    return pd.DataFrame({
        "type": df.dtypes.astype(str),
        "kind": ["numerical" if pd.api.types.is_numeric_dtype(df[c]) else "categorical" for c in df],
        "missing": df.isna().sum(),
        "missing %": (df.isna().mean() * 100).round(1),
        "unique": df.nunique(),
        "example": [str(df[c].dropna().iloc[0]) if df[c].notna().any() else "" for c in df],
    })


def iqr_outliers(series: pd.Series) -> tuple[int, float, float]:
    """Count values outside 1.5 x IQR, the rule a box plot uses."""
    s = series.dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return int(((s < lo) | (s > hi)).sum()), float(lo), float(hi)


def quality_score(df: pd.DataFrame) -> dict:
    """Simple data-quality checks shown as metrics."""
    total = df.size or 1
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_cells_pct": round(df.isna().sum().sum() / total * 100, 1),
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_columns": [c for c in df if df[c].nunique(dropna=True) <= 1],
        "id_like_columns": [c for c in df if df[c].nunique() == len(df) and not pd.api.types.is_float_dtype(df[c])],
    }
