"""Sequential (continual) training loop.

Trains one model across tasks in order, recording after every task:
  - the full accuracy matrix row (accuracy on every task's test set)
  - a parameter snapshot (for weight-change visualization)
"""

from __future__ import annotations

import numpy as np

from .data import Task
from .ewc import EWCRegularizer
from .model import MLP


def _clip_grads(grads: dict, max_norm: float = 5.0) -> None:
    """Global gradient-norm clipping. Plain SGD diverges when a large EWC
    lambda makes the penalty gradient huge; clipping keeps updates bounded
    without changing the descent direction."""
    total = np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
    if total > max_norm:
        scale = max_norm / total
        for k in grads:
            grads[k] *= scale


def train_one_task(model: MLP, task: Task, *, epochs: int, lr: float,
                   batch_size: int, ewc: EWCRegularizer | None,
                   seed: int) -> None:
    rng = np.random.default_rng(seed)
    X, y = task.X_train, task.y_train
    n = X.shape[0]

    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb, yb = X[idx], y[idx]
            probs, cache = model.forward(xb)
            grads = model.backward(probs, yb, cache)
            if ewc is not None and ewc.anchors:
                pgrads = ewc.penalty_grads(model)
                for k in grads:
                    grads[k] = grads[k] + pgrads[k]
            _clip_grads(grads)
            for k in grads:
                model.params[k] -= lr * grads[k]


def run_sequential(tasks: list[Task], *, hidden_dim: int = 128,
                   epochs: int = 40, lr: float = 0.1, batch_size: int = 32,
                   ewc_lambda: float | None = None,
                   seed: int = 0) -> dict:
    """Train sequentially over tasks. Returns accuracy matrix and snapshots.

    acc_matrix[i][j] = accuracy on task j's test set after finishing task i.
    """
    input_dim = tasks[0].X_train.shape[1]
    model = MLP(input_dim, hidden_dim, num_classes=10, seed=seed)
    ewc = EWCRegularizer(ewc_lambda) if ewc_lambda is not None else None

    T = len(tasks)
    acc_matrix = np.zeros((T, T))
    snapshots = [model.snapshot()]  # index 0 = init

    for i, task in enumerate(tasks):
        train_one_task(model, task, epochs=epochs, lr=lr,
                       batch_size=batch_size, ewc=ewc, seed=seed + i)
        if ewc is not None:
            ewc.register_task(model, task.X_train, task.y_train, seed=seed + i)
        snapshots.append(model.snapshot())
        for j, t_eval in enumerate(tasks):
            acc_matrix[i, j] = model.accuracy(t_eval.X_test, t_eval.y_test)

    return {"acc_matrix": acc_matrix, "snapshots": snapshots, "model": model}
