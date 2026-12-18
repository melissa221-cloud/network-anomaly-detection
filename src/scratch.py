"""From-scratch detectors: logistic regression and a one-hidden-layer network.

Both models are trained with mini-batches and (by default) Adam, which reaches
a good solution in far fewer passes over the data than full-batch gradient
descent. The cost is accumulated from the forward pass that is already needed
for the gradients, so no iteration is paid for twice.
"""

from __future__ import annotations

import numpy as np

FLOAT = np.float32


def stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoid without overflow warnings, safe for large positive/negative z."""
    z = np.asarray(z, dtype=FLOAT)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def binary_cross_entropy(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    eps = 1e-7
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(w * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))


def class_weights(y: np.ndarray, mode: str | None) -> np.ndarray:
    """Per-sample weights, normalized to mean 1 (``balanced`` boosts attacks)."""
    y = np.asarray(y, dtype=FLOAT)
    if mode is None:
        return np.ones_like(y)
    if mode != "balanced":
        raise ValueError("class_weight must be None or 'balanced'")
    counts = np.bincount(y.astype(np.int64), minlength=2).astype(FLOAT)
    weights = len(y) / (2.0 * np.maximum(counts, 1.0))
    return weights[y.astype(np.int64)]


class _Adam:
    """Minimal Adam state for a list of parameter arrays."""

    def __init__(self, params: list[np.ndarray], beta1=0.9, beta2=0.999, eps=1e-8):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.t = 0

    def step(self, params: list[np.ndarray], grads: list[np.ndarray], lr: float) -> None:
        self.t += 1
        c1 = 1.0 - self.beta1 ** self.t
        c2 = 1.0 - self.beta2 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g * g
            p -= lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


class LogisticRegressionGD:
    """Binary logistic regression trained from scratch with mini-batch GD."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        epochs: int = 100,
        batch_size: int = 256,
        l2: float = 1e-4,
        optimizer: str = "adam",
        class_weight: str | None = None,
        patience: int = 8,
        min_delta: float = 1e-5,
        random_state: int = 42,
        verbose: bool = False,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.optimizer = optimizer
        self.class_weight = class_weight
        self.patience = patience
        self.min_delta = min_delta
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y, X_val=None, y_val=None) -> "LogisticRegressionGD":
        X = np.asarray(X, dtype=FLOAT)
        y = np.asarray(y, dtype=FLOAT).ravel()
        w = np.zeros(X.shape[1], dtype=FLOAT)
        b = np.zeros(1, dtype=FLOAT)
        sw = class_weights(y, self.class_weight)
        rng = np.random.default_rng(self.random_state)
        adam = _Adam([w, b]) if self.optimizer == "adam" else None
        best_loss, best_w, best_b, wait = np.inf, w.copy(), b.copy(), 0
        self.history_ = {"loss": [], "val_loss": []}
        n = len(y)

        for epoch in range(self.epochs):
            order = rng.permutation(n)
            total = 0.0
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, yb, wb = X[idx], y[idx], sw[idx]
                m = len(idx)
                p = stable_sigmoid(xb @ w + b)
                total += binary_cross_entropy(yb, p, wb) * m

                err = (p - yb) * wb
                gw = xb.T @ err / m + self.l2 * w
                gb = np.array([err.mean()], dtype=FLOAT)
                if adam is not None:
                    adam.step([w, b], [gw, gb], self.learning_rate)
                else:
                    w -= self.learning_rate * gw
                    b -= self.learning_rate * gb

            train_loss = total / n
            self.history_["loss"].append(train_loss)
            val_loss = train_loss
            if X_val is not None and y_val is not None:
                p_val = stable_sigmoid(np.asarray(X_val, dtype=FLOAT) @ w + b)
                val_loss = binary_cross_entropy(
                    np.asarray(y_val, dtype=FLOAT),
                    p_val,
                    np.ones(len(y_val), dtype=FLOAT),
                )
            self.history_["val_loss"].append(val_loss)
            if self.verbose:
                print(f"epoch {epoch + 1:3d} loss {train_loss:.5f} val {val_loss:.5f}")

            if val_loss < best_loss - self.min_delta:
                best_loss, best_w, best_b, wait = val_loss, w.copy(), b.copy(), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.w_, self.b_ = best_w, best_b
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=FLOAT)
        out = np.empty(len(X), dtype=FLOAT)
        for start in range(0, len(X), 8192):
            out[start:start + 8192] = stable_sigmoid(
                X[start:start + 8192] @ self.w_ + self.b_
            )
        return out

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int8)


class NeuralNetwork:
    """One-hidden-layer ReLU network with a sigmoid output, trained from scratch.

    Improvements over the notebook prototype: He initialization (the old
    ``randn * 0.01`` made ReLU units nearly dead), mini-batches, Adam, L2,
    early stopping with best-weight restore, and optional class weighting.
    """

    def __init__(
        self,
        hidden: int = 32,
        learning_rate: float = 1e-3,
        epochs: int = 40,
        batch_size: int = 256,
        l2: float = 1e-5,
        class_weight: str | None = None,
        patience: int = 8,
        min_delta: float = 1e-5,
        random_state: int = 42,
        verbose: bool = False,
    ):
        self.hidden = hidden
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.class_weight = class_weight
        self.patience = patience
        self.min_delta = min_delta
        self.random_state = random_state
        self.verbose = verbose

    def _init_params(self, n_features: int) -> list[np.ndarray]:
        rng = np.random.default_rng(self.random_state)
        w1 = rng.standard_normal((n_features, self.hidden)).astype(FLOAT)
        w1 *= np.sqrt(2.0 / n_features)
        w2 = rng.standard_normal((self.hidden, 1)).astype(FLOAT)
        w2 *= np.sqrt(1.0 / self.hidden)
        return [w1, np.zeros(self.hidden, FLOAT), w2, np.zeros(1, FLOAT)]

    @staticmethod
    def _forward(X, w1, b1, w2, b2):
        z1 = X @ w1 + b1
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ w2 + b2
        a2 = stable_sigmoid(z2).ravel()
        return z1, a1, z2, a2

    def fit(self, X, y, X_val=None, y_val=None) -> "NeuralNetwork":
        X = np.asarray(X, dtype=FLOAT)
        y = np.asarray(y, dtype=FLOAT).ravel()
        sw = class_weights(y, self.class_weight)
        rng = np.random.default_rng(self.random_state)
        w1, b1, w2, b2 = self._init_params(X.shape[1])
        params = [w1, b1, w2, b2]
        adam = _Adam(params)
        best = (np.inf, [p.copy() for p in params])
        wait = 0
        self.history_ = {"loss": [], "val_loss": []}
        n = len(y)

        for epoch in range(self.epochs):
            order = rng.permutation(n)
            total = 0.0
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, yb, wb = X[idx], y[idx], sw[idx]
                m = len(idx)
                z1, a1, _, p = self._forward(xb, w1, b1, w2, b2)
                total += binary_cross_entropy(yb, p, wb) * m

                dz2 = ((p - yb) * wb).reshape(-1, 1)
                gw2 = a1.T @ dz2 / m + self.l2 * w2
                gb2 = dz2.mean(axis=0)
                dz1 = (dz2 @ w2.T) * (z1 > 0)
                gw1 = xb.T @ dz1 / m + self.l2 * w1
                gb1 = dz1.mean(axis=0)
                adam.step(params, [gw1, gb1, gw2, gb2], self.learning_rate)

            train_loss = total / n
            self.history_["loss"].append(train_loss)
            val_loss = train_loss
            if X_val is not None and y_val is not None:
                _, _, _, p_val = self._forward(
                    np.asarray(X_val, dtype=FLOAT), w1, b1, w2, b2
                )
                val_loss = binary_cross_entropy(
                    np.asarray(y_val, dtype=FLOAT),
                    p_val,
                    np.ones(len(y_val), dtype=FLOAT),
                )
            self.history_["val_loss"].append(val_loss)
            if self.verbose:
                print(f"epoch {epoch + 1:3d} loss {train_loss:.5f} val {val_loss:.5f}")

            if val_loss < best[0] - self.min_delta:
                best = (val_loss, [p.copy() for p in params])
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.w1_, self.b1_, self.w2_, self.b2_ = best[1]
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=FLOAT)
        out = np.empty(len(X), dtype=FLOAT)
        for start in range(0, len(X), 8192):
            chunk = X[start:start + 8192]
            z1 = chunk @ self.w1_ + self.b1_
            a1 = np.maximum(z1, 0.0)
            out[start:start + 8192] = stable_sigmoid(a1 @ self.w2_ + self.b2_).ravel()
        return out

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int8)
