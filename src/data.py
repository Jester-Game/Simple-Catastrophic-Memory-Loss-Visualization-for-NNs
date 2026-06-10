"""Split-Digits continual learning benchmark.

Uses sklearn's bundled 8x8 digits dataset (1797 samples, no download
required) split into 5 sequential binary-pair tasks, mirroring the
standard Split-MNIST protocol:

    Task 0: digits {0, 1}
    Task 1: digits {2, 3}
    Task 2: digits {4, 5}
    Task 3: digits {6, 7}
    Task 4: digits {8, 9}

Single-head protocol: one shared 10-way output layer. This is the
setting where catastrophic forgetting is most visible, because training
on later tasks actively suppresses logits for earlier classes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

TASK_CLASSES = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
ALL_CLASSES = tuple(range(10))


@dataclass
class Task:
    task_id: int
    classes: tuple
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def load_split_digits(test_size: float = 0.25,
                      seed: int = 0) -> list[Task]:
    """Return the 5 Split-Digits tasks with a stratified train/test split."""
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float64) / 16.0  # pixel values are 0..16

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    tasks = []
    for tid, classes in enumerate(TASK_CLASSES):
        tr_mask = np.isin(y_tr, classes)
        te_mask = np.isin(y_te, classes)
        tasks.append(Task(
            task_id=tid,
            classes=classes,
            X_train=X_tr[tr_mask],
            y_train=y_tr[tr_mask],
            X_test=X_te[te_mask],
            y_test=y_te[te_mask],
        ))
    return tasks


def load_permuted_digits(n_tasks: int = 5, test_size: float = 0.25,
                         seed: int = 0) -> list[Task]:
    """Domain-incremental protocol (the original EWC benchmark style).

    Every task is full 10-class digit classification, but each task k > 0
    applies its own fixed random permutation of the 64 input pixels.
    Task 0 uses the identity permutation.
    """
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float64) / 16.0

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    rng = np.random.default_rng(seed)
    tasks = []
    for tid in range(n_tasks):
        perm = (np.arange(X.shape[1]) if tid == 0
                else rng.permutation(X.shape[1]))
        tasks.append(Task(
            task_id=tid,
            classes=ALL_CLASSES,
            X_train=X_tr[:, perm],
            y_train=y_tr,
            X_test=X_te[:, perm],
            y_test=y_te,
        ))
    return tasks
