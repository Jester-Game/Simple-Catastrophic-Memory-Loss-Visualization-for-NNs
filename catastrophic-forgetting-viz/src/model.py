"""Two-layer MLP implemented from scratch in NumPy.

No framework. Forward pass, softmax cross-entropy, and manual backprop.
Gradient correctness is verified against numerical gradients in
tests/test_gradients.py.

Gradient identities used (verified symbolically in Wolfram Language):
    d/dz of -log(softmax(z)_y) = softmax(z) - one_hot(y)
    d/dtheta of (lambda/2) * F * (theta - theta_star)^2 = lambda * F * (theta - theta_star)
"""

from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class MLP:
    """input_dim -> hidden_dim (ReLU) -> num_classes (softmax)."""

    PARAM_NAMES = ("W1", "b1", "W2", "b2")

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        # He initialization for the ReLU layer, Xavier-ish for the output.
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / input_dim),
                             size=(input_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim),
            "W2": rng.normal(0.0, np.sqrt(1.0 / hidden_dim),
                             size=(hidden_dim, num_classes)),
            "b2": np.zeros(num_classes),
        }

    # ------------------------------------------------------------------ #
    def forward(self, X: np.ndarray) -> tuple[np.ndarray, dict]:
        """Return class probabilities and a cache for backprop."""
        p = self.params
        z1 = X @ p["W1"] + p["b1"]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ p["W2"] + p["b2"]
        probs = softmax(z2)
        cache = {"X": X, "z1": z1, "a1": a1}
        return probs, cache

    def loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        """Mean cross-entropy. y is an int array of class indices."""
        n = y.shape[0]
        eps = 1e-12
        return float(-np.log(probs[np.arange(n), y] + eps).mean())

    def backward(self, probs: np.ndarray, y: np.ndarray,
                 cache: dict) -> dict[str, np.ndarray]:
        """Gradients of mean cross-entropy w.r.t. all parameters."""
        n = y.shape[0]
        X, z1, a1 = cache["X"], cache["z1"], cache["a1"]

        dz2 = probs.copy()
        dz2[np.arange(n), y] -= 1.0
        dz2 /= n  # mean over batch

        grads = {
            "W2": a1.T @ dz2,
            "b2": dz2.sum(axis=0),
        }
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * (z1 > 0.0)
        grads["W1"] = X.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        return grads

    # ------------------------------------------------------------------ #
    def predict(self, X: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(X)
        return probs.argmax(axis=-1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X) == y).mean())

    # ------------------------------------------------------------------ #
    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([self.params[k].ravel() for k in self.PARAM_NAMES])

    def snapshot(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}
