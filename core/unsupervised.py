"""Unsupervised learning: clustering, dimensionality reduction and anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def numeric_matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Impute missing values with the median and standardise, so every feature counts equally."""
    X = SimpleImputer(strategy="median").fit_transform(df[columns])
    return StandardScaler().fit_transform(X)


def elbow(X: np.ndarray, k_max: int = 10, seed: int = 42) -> pd.DataFrame:
    rows = []
    for k in range(2, min(k_max, len(X) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def cluster(X: np.ndarray, method: str, k: int = 3, eps: float = 1.5, min_samples: int = 5,
            linkage: str = "ward", seed: int = 42) -> np.ndarray:
    if method == "K-Means":
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    if method == "Hierarchical (Agglomerative)":
        return AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)
    if method == "DBSCAN":
        return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    raise ValueError(method)


def cluster_quality(X: np.ndarray, labels: np.ndarray) -> dict:
    """Internal metrics (no true labels needed). Noise points (-1) are left out."""
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    if n_clusters < 2 or mask.sum() <= n_clusters:
        return {"clusters": n_clusters, "noise points": int((~mask).sum())}
    return {
        "clusters": n_clusters,
        "noise points": int((~mask).sum()),
        "silhouette": float(silhouette_score(X[mask], labels[mask])),
        "Davies-Bouldin": float(davies_bouldin_score(X[mask], labels[mask])),
        "Calinski-Harabasz": float(calinski_harabasz_score(X[mask], labels[mask])),
    }


def pca(X: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray, PCA]:
    model = PCA(n_components=min(n_components, X.shape[1])).fit(X)
    return model.transform(X), model.explained_variance_ratio_, model


def anomalies(X: np.ndarray, contamination: float = 0.05, seed: int = 42) -> np.ndarray:
    """Isolation Forest: True where a row looks unusual compared with the rest."""
    return IsolationForest(contamination=contamination, random_state=seed).fit_predict(X) == -1


def cluster_profile(df: pd.DataFrame, columns: list[str], labels: np.ndarray) -> pd.DataFrame:
    """Average of each feature per cluster, to describe what each group looks like."""
    out = df[columns].copy()
    out["cluster"] = labels
    return out.groupby("cluster").mean().round(2).assign(size=out.groupby("cluster").size())
