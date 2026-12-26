"""Neural network playground: train a small multilayer perceptron on 2D toy data
and watch its decision boundary and loss curve."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

DATASETS = ["Moons", "Circles", "XOR", "Spiral", "Blobs"]


def make_dataset(name: str, n: int = 400, noise: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    if name == "Moons":
        X, y = make_moons(n, noise=noise, random_state=seed)
    elif name == "Circles":
        X, y = make_circles(n, noise=noise / 2, factor=0.5, random_state=seed)
    elif name == "XOR":
        X = rng.uniform(-1, 1, (n, 2))
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
        X += rng.normal(0, noise / 3, X.shape)
    elif name == "Spiral":
        half = n // 2
        t = np.sqrt(rng.uniform(0, 1, half)) * 3 * np.pi
        a = np.c_[t * np.cos(t), t * np.sin(t)]
        X = np.r_[a, -a] / (3 * np.pi) + rng.normal(0, noise / 5, (2 * half, 2))
        y = np.r_[np.zeros(half), np.ones(half)].astype(int)
    elif name == "Blobs":
        X, y = make_blobs(n, centers=2, cluster_std=1.0 + noise * 3, random_state=seed)
    else:
        raise ValueError(name)
    return StandardScaler().fit_transform(X), y


@dataclass
class NNResult:
    model: object
    train_acc: float
    test_acc: float
    loss_curve: list[float]
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_proba: np.ndarray
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    n_params: int


def train(X, y, hidden_layers: tuple[int, ...], activation: str = "relu", learning_rate: float = 0.01,
          alpha: float = 1e-4, epochs: int = 300, seed: int = 0, linear_baseline: bool = False) -> NNResult:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    if linear_baseline:
        model = LogisticRegression().fit(X_tr, y_tr)
        loss, n_params = [], 3
    else:
        model = MLPClassifier(hidden_layer_sizes=hidden_layers, activation=activation,
                              learning_rate_init=learning_rate, alpha=alpha, max_iter=epochs,
                              solver="adam", random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(X_tr, y_tr)
        loss = list(model.loss_curve_)
        n_params = sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)
    pad = 0.5
    xs = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 120)
    ys = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 120)
    gx, gy = np.meshgrid(xs, ys)
    proba = model.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
    return NNResult(model, model.score(X_tr, y_tr), model.score(X_te, y_te), loss,
                    xs, ys, proba, X_tr, y_tr, X_te, y_te, n_params)
