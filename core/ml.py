"""Supervised learning: preprocessing pipeline, model zoo, evaluation and explainability."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

CLASSIFIERS = {
    "Logistic Regression": lambda s: LogisticRegression(max_iter=2000),
    "K-Nearest Neighbours": lambda s: KNeighborsClassifier(),
    "Naive Bayes": lambda s: GaussianNB(),
    "Decision Tree": lambda s: DecisionTreeClassifier(max_depth=6, random_state=s),
    "Random Forest": lambda s: RandomForestClassifier(n_estimators=200, random_state=s, n_jobs=-1),
    "Gradient Boosting": lambda s: GradientBoostingClassifier(random_state=s),
    "Support Vector Machine": lambda s: SVC(probability=True, random_state=s),
    "Neural Network (MLP)": lambda s: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800,
                                                     early_stopping=True, random_state=s),
}

REGRESSORS = {
    "Linear Regression": lambda s: LinearRegression(),
    "Ridge Regression": lambda s: Ridge(alpha=1.0),
    "K-Nearest Neighbours": lambda s: KNeighborsRegressor(),
    "Decision Tree": lambda s: DecisionTreeRegressor(max_depth=6, random_state=s),
    "Random Forest": lambda s: RandomForestRegressor(n_estimators=200, random_state=s, n_jobs=-1),
    "Gradient Boosting": lambda s: GradientBoostingRegressor(random_state=s),
    "Support Vector Machine": lambda s: SVR(),
    "Neural Network (MLP)": lambda s: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1500,
                                                    early_stopping=True, random_state=s),
}

# Small, fast grids for hyperparameter tuning (the step is prefixed for the pipeline)
PARAM_GRIDS = {
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10]},
    "K-Nearest Neighbours": {"n_neighbors": [3, 5, 9, 15], "weights": ["uniform", "distance"]},
    "Decision Tree": {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 10]},
    "Random Forest": {"n_estimators": [100, 300], "max_depth": [None, 8], "min_samples_leaf": [1, 3]},
    "Gradient Boosting": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]},
    "Support Vector Machine": {"C": [0.1, 1, 10], "gamma": ["scale", 0.01]},
    "Neural Network (MLP)": {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2]},
    "Ridge Regression": {"alpha": [0.1, 1, 10, 100]},
}


def detect_task(y: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 10:
        return "classification"
    return "regression"


def usable_features(df: pd.DataFrame, target: str) -> tuple[list[str], list[str], list[str]]:
    """Returns (numeric, categorical, dropped). Drops IDs, free text and mostly-empty columns."""
    numeric, categorical, dropped = [], [], []
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        if s.isna().mean() > 0.6:
            dropped.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            if s.nunique() == len(s) and pd.api.types.is_integer_dtype(s):
                dropped.append(col)  # an ID column, e.g. PassengerId
            else:
                numeric.append(col)
        elif s.nunique() <= 20:
            categorical.append(col)
        else:
            dropped.append(col)  # free text or high-cardinality, e.g. Name, Ticket
    return numeric, categorical, dropped


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ])


@dataclass
class Prepared:
    task: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    numeric: list[str]
    categorical: list[str]
    dropped: list[str]
    label_encoder: LabelEncoder | None = None

    @property
    def features(self) -> list[str]:
        return self.numeric + self.categorical

    @property
    def classes(self) -> list[str]:
        return list(self.label_encoder.classes_) if self.label_encoder else []


def prepare(df: pd.DataFrame, target: str, test_size: float = 0.2, seed: int = 42) -> Prepared:
    data = df.dropna(subset=[target])
    task = detect_task(data[target])
    numeric, categorical, dropped = usable_features(data, target)
    X = data[numeric + categorical]
    encoder = None
    if task == "classification":
        encoder = LabelEncoder()
        y = encoder.fit_transform(data[target].astype(str))
        stratify = y if np.bincount(y).min() >= 2 else None
    else:
        y = data[target].to_numpy(dtype=float)
        stratify = None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)
    return Prepared(task, X_train, X_test, y_train, y_test, numeric, categorical, dropped, encoder)


@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    metrics: dict
    cv_mean: float
    cv_std: float
    fit_seconds: float
    extras: dict = field(default_factory=dict)


def _cv(prep: Prepared, seed: int, folds: int):
    if prep.task == "classification":
        return StratifiedKFold(folds, shuffle=True, random_state=seed), "f1_weighted"
    return KFold(folds, shuffle=True, random_state=seed), "r2"


def evaluate(pipe: Pipeline, prep: Prepared) -> tuple[dict, dict]:
    pred = pipe.predict(prep.X_test)
    extras: dict = {"pred": pred}
    if prep.task == "classification":
        avg = "binary" if len(prep.classes) == 2 else "weighted"
        metrics = {
            "Accuracy": accuracy_score(prep.y_test, pred),
            "Precision": precision_score(prep.y_test, pred, average=avg, zero_division=0),
            "Recall": recall_score(prep.y_test, pred, average=avg, zero_division=0),
            "F1": f1_score(prep.y_test, pred, average=avg, zero_division=0),
        }
        extras["confusion"] = confusion_matrix(prep.y_test, pred)
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(prep.X_test)
            if len(prep.classes) == 2:
                metrics["ROC AUC"] = roc_auc_score(prep.y_test, proba[:, 1])
                fpr, tpr, _ = roc_curve(prep.y_test, proba[:, 1])
                extras["roc"] = (fpr, tpr)
            else:
                metrics["ROC AUC"] = roc_auc_score(prep.y_test, proba, multi_class="ovr", average="weighted")
    else:
        metrics = {
            "R²": r2_score(prep.y_test, pred),
            "MAE": mean_absolute_error(prep.y_test, pred),
            "RMSE": float(np.sqrt(mean_squared_error(prep.y_test, pred))),
        }
    return {k: float(v) for k, v in metrics.items()}, extras


def train_models(prep: Prepared, names: list[str], seed: int = 42, folds: int = 5) -> list[ModelResult]:
    zoo = CLASSIFIERS if prep.task == "classification" else REGRESSORS
    cv, scoring = _cv(prep, seed, folds)
    results = []
    for name in names:
        pipe = Pipeline([("prep", build_preprocessor(prep.numeric, prep.categorical)), ("model", zoo[name](seed))])
        t0 = time.perf_counter()
        scores = cross_val_score(pipe, prep.X_train, prep.y_train, cv=cv, scoring=scoring)
        pipe.fit(prep.X_train, prep.y_train)
        seconds = time.perf_counter() - t0
        metrics, extras = evaluate(pipe, prep)
        results.append(ModelResult(name, pipe, metrics, float(scores.mean()), float(scores.std()), seconds, extras))
    key = "F1" if prep.task == "classification" else "R²"
    return sorted(results, key=lambda r: r.metrics[key], reverse=True)


def tune(prep: Prepared, name: str, seed: int = 42, folds: int = 5):
    """Grid search over PARAM_GRIDS[name]. Returns (best ModelResult, cv_results DataFrame)."""
    zoo = CLASSIFIERS if prep.task == "classification" else REGRESSORS
    cv, scoring = _cv(prep, seed, folds)
    pipe = Pipeline([("prep", build_preprocessor(prep.numeric, prep.categorical)), ("model", zoo[name](seed))])
    grid = {f"model__{k}": v for k, v in PARAM_GRIDS.get(name, {}).items()}
    t0 = time.perf_counter()
    search = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=-1)
    search.fit(prep.X_train, prep.y_train)
    seconds = time.perf_counter() - t0
    metrics, extras = evaluate(search.best_estimator_, prep)
    best = ModelResult(f"{name} (tuned)", search.best_estimator_, metrics,
                       float(search.best_score_), 0.0, seconds, extras)
    best.extras["best_params"] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    table = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
    table["params"] = table["params"].apply(lambda p: {k.replace("model__", ""): v for k, v in p.items()})
    return best, table.sort_values("rank_test_score")


def feature_importance(result: ModelResult, prep: Prepared, seed: int = 42, repeats: int = 5) -> pd.DataFrame:
    """Permutation importance on the test set: how much the score drops when a column is shuffled."""
    scoring = "f1_weighted" if prep.task == "classification" else "r2"
    imp = permutation_importance(result.pipeline, prep.X_test, prep.y_test, n_repeats=repeats,
                                 random_state=seed, scoring=scoring, n_jobs=-1)
    return (pd.DataFrame({"feature": prep.features, "importance": imp.importances_mean, "std": imp.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def learning_curve_points(result: ModelResult, prep: Prepared, seed: int = 42) -> pd.DataFrame:
    """Train on growing fractions of the data to show whether more data would help."""
    from sklearn.base import clone
    rows = []
    n = len(prep.X_train)
    for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
        k = max(int(n * frac), 20)
        pipe = clone(result.pipeline).fit(prep.X_train.iloc[:k], prep.y_train[:k])
        if prep.task == "classification":
            tr = f1_score(prep.y_train[:k], pipe.predict(prep.X_train.iloc[:k]), average="weighted")
            te = f1_score(prep.y_test, pipe.predict(prep.X_test), average="weighted")
        else:
            tr = r2_score(prep.y_train[:k], pipe.predict(prep.X_train.iloc[:k]))
            te = r2_score(prep.y_test, pipe.predict(prep.X_test))
        rows.append({"training rows": k, "train score": tr, "test score": te})
    return pd.DataFrame(rows)


def predict_one(result: ModelResult, prep: Prepared, values: dict):
    row = pd.DataFrame([values])[prep.features]
    pred = result.pipeline.predict(row)[0]
    if prep.task == "classification":
        label = prep.label_encoder.inverse_transform([int(pred)])[0]
        proba = None
        if hasattr(result.pipeline, "predict_proba"):
            p = result.pipeline.predict_proba(row)[0]
            proba = dict(zip(prep.classes, p))
        return label, proba
    return float(pred), None
