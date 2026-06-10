"""Tests. The gradient checks are the integrity core of this project:
analytic backprop is compared against central-difference numerical
gradients, so the math cannot silently be wrong."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.data import TASK_CLASSES, load_split_digits
from src.ewc import EWCRegularizer, estimate_diag_fisher
from src.metrics import average_accuracy, average_forgetting, backward_transfer
from src.model import MLP, softmax


def numerical_grad(f, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central differences over every element of arr (modified in place)."""
    g = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    while not it.finished:
        ix = it.multi_index
        old = arr[ix]
        arr[ix] = old + eps
        f_plus = f()
        arr[ix] = old - eps
        f_minus = f()
        arr[ix] = old
        g[ix] = (f_plus - f_minus) / (2 * eps)
        it.iternext()
    return g


def test_softmax_is_a_distribution():
    z = np.random.default_rng(0).normal(size=(7, 10)) * 5
    p = softmax(z)
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=-1), 1.0)


def test_backprop_matches_numerical_gradients():
    rng = np.random.default_rng(1)
    model = MLP(input_dim=6, hidden_dim=5, num_classes=4, seed=1)
    X = rng.normal(size=(8, 6))
    y = rng.integers(0, 4, size=8)

    probs, cache = model.forward(X)
    analytic = model.backward(probs, y, cache)

    def loss_fn():
        p, _ = model.forward(X)
        return model.loss(p, y)

    for k in model.PARAM_NAMES:
        num = numerical_grad(loss_fn, model.params[k])
        denom = np.maximum(np.abs(num) + np.abs(analytic[k]), 1e-8)
        rel_err = np.abs(num - analytic[k]) / denom
        assert rel_err.max() < 1e-5, f"gradient mismatch in {k}: {rel_err.max()}"


def test_ewc_penalty_grad_matches_numerical():
    rng = np.random.default_rng(2)
    model = MLP(input_dim=6, hidden_dim=5, num_classes=4, seed=2)
    X = rng.normal(size=(20, 6))
    y = rng.integers(0, 4, size=20)

    ewc = EWCRegularizer(lam=7.5)
    ewc.register_task(model, X, y, seed=2)
    # Move params away from the anchor so the penalty is nonzero.
    for k in model.params:
        model.params[k] += rng.normal(scale=0.1, size=model.params[k].shape)

    analytic = ewc.penalty_grads(model)
    for k in model.PARAM_NAMES:
        num = numerical_grad(lambda: ewc.penalty(model), model.params[k])
        denom = np.maximum(np.abs(num) + np.abs(analytic[k]), 1e-8)
        rel_err = np.abs(num - analytic[k]) / denom
        assert rel_err.max() < 1e-4, f"EWC grad mismatch in {k}: {rel_err.max()}"


def test_fisher_is_nonnegative_and_shaped():
    rng = np.random.default_rng(3)
    model = MLP(input_dim=6, hidden_dim=5, num_classes=4, seed=3)
    X = rng.normal(size=(30, 6))
    y = rng.integers(0, 4, size=30)
    F = estimate_diag_fisher(model, X, y)
    for k, v in F.items():
        assert v.shape == model.params[k].shape
        assert np.all(v >= 0)
    assert sum(float(v.sum()) for v in F.values()) > 0


def test_split_digits_tasks_are_disjoint_and_correct():
    tasks = load_split_digits(seed=0)
    assert len(tasks) == 5
    for t, classes in zip(tasks, TASK_CLASSES):
        assert set(np.unique(t.y_train)) == set(classes)
        assert set(np.unique(t.y_test)) == set(classes)
        assert len(t.y_train) > 0 and len(t.y_test) > 0
    # No test leakage: train and test rows must not overlap.
    all_train = np.vstack([t.X_train for t in tasks])
    all_test = np.vstack([t.X_test for t in tasks])
    train_keys = {r.tobytes() for r in all_train}
    overlap = sum(r.tobytes() in train_keys for r in all_test)
    # 8x8 digits has a handful of duplicate images; require near-zero overlap.
    assert overlap <= 2, f"train/test overlap too high: {overlap}"


def test_metrics_on_known_matrix():
    R = np.array([
        [1.0, 0.0, 0.0],
        [0.4, 1.0, 0.0],
        [0.2, 0.5, 1.0],
    ])
    assert np.isclose(average_accuracy(R), (0.2 + 0.5 + 1.0) / 3)
    assert np.isclose(backward_transfer(R), ((0.2 - 1.0) + (0.5 - 1.0)) / 2)
    assert np.isclose(average_forgetting(R), ((1.0 - 0.2) + (1.0 - 0.5)) / 2)
