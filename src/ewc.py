"""Elastic Weight Consolidation (Kirkpatrick et al., 2017, PNAS).

Loss for the current task B given anchors from previous task(s) A:

    L(theta) = L_B(theta) + (lambda / 2) * sum_i F_i * (theta_i - theta*_A,i)^2

F is the diagonal of the (empirical) Fisher information matrix,
estimated as the mean squared per-sample gradient of the log-likelihood
at theta*_A, following the common practice of averaging squared
log-likelihood gradients over the training set.

Penalty gradient (verified symbolically):
    d/dtheta_i = lambda * F_i * (theta_i - theta*_A,i)
"""

from __future__ import annotations

import numpy as np

from .model import MLP


def estimate_diag_fisher(model: MLP, X: np.ndarray, y: np.ndarray,
                         max_samples: int = 512,
                         seed: int = 0) -> dict[str, np.ndarray]:
    """Diagonal empirical Fisher: E[ (d/dtheta -log p(y|x))^2 ].

    Computed per-sample (batch backprop would average gradients before
    squaring, which is wrong), then averaged.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    if n > max_samples:
        idx = rng.choice(n, size=max_samples, replace=False)
        X, y = X[idx], y[idx]

    fisher = {k: np.zeros_like(v) for k, v in model.params.items()}
    for i in range(X.shape[0]):
        xi, yi = X[i:i + 1], y[i:i + 1]
        probs, cache = model.forward(xi)
        grads = model.backward(probs, yi, cache)  # batch of 1 => per-sample grad
        for k in fisher:
            fisher[k] += grads[k] ** 2
    for k in fisher:
        fisher[k] /= X.shape[0]
    return fisher


class EWCRegularizer:
    """Accumulates (Fisher, theta*) anchors after each completed task."""

    def __init__(self, lam: float):
        self.lam = lam
        self.anchors: list[tuple[dict, dict]] = []  # (fisher, theta_star)

    def register_task(self, model: MLP, X: np.ndarray, y: np.ndarray,
                      seed: int = 0) -> None:
        fisher = estimate_diag_fisher(model, X, y, seed=seed)
        self.anchors.append((fisher, model.snapshot()))

    def penalty(self, model: MLP) -> float:
        total = 0.0
        for fisher, theta_star in self.anchors:
            for k in model.params:
                diff = model.params[k] - theta_star[k]
                total += float((fisher[k] * diff ** 2).sum())
        return 0.5 * self.lam * total

    def penalty_grads(self, model: MLP) -> dict[str, np.ndarray]:
        grads = {k: np.zeros_like(v) for k, v in model.params.items()}
        for fisher, theta_star in self.anchors:
            for k in grads:
                grads[k] += self.lam * fisher[k] * (model.params[k] - theta_star[k])
        return grads
