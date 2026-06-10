"""Visualizations that make forgetting tangible.

Four figures:
  1. accuracy_matrix.png   - heatmap of R[i][j] for naive vs EWC
  2. forgetting_curves.png - per-task accuracy as training progresses
  3. weight_changes.png    - |delta W1| heatmaps per task transition (naive)
  4. layer_drift.png       - mean |delta| per layer per transition, naive vs EWC
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import TASK_CLASSES
from .model import MLP

TASK_LABELS = [f"T{i} {c}" for i, c in enumerate(TASK_CLASSES)]


def _annotate(ax, M):
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                color="white" if v < 0.5 else "black", fontsize=8)


def plot_accuracy_matrices(R_naive: np.ndarray, R_ewc: np.ndarray,
                           path: str, labels=None, suptitle="") -> None:
    labels = labels or TASK_LABELS
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, R, title in zip(axes, (R_naive, R_ewc),
                            ("Naive sequential SGD", "EWC")):
        im = ax.imshow(R, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(labels)), labels, rotation=30)
        ax.set_yticks(range(len(labels)),
                      [f"after T{i}" for i in range(len(labels))])
        ax.set_xlabel("evaluated on")
        ax.set_title(title)
        _annotate(ax, R)
    fig.colorbar(im, ax=axes, shrink=0.8, label="test accuracy")
    fig.suptitle(suptitle + "\nAccuracy matrix R[i, j]: accuracy on task j after training task i",
                 y=1.06)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_forgetting_curves(R_naive: np.ndarray, R_ewc: np.ndarray,
                           path: str, labels=None, suptitle="") -> None:
    labels = labels or TASK_LABELS
    T = R_naive.shape[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    stages = np.arange(1, T + 1)
    for ax, R, title in zip(axes, (R_naive, R_ewc),
                            ("Naive sequential SGD", "EWC")):
        for j in range(T):
            accs = [R[i, j] if i >= j else np.nan for i in range(T)]
            ax.plot(stages, accs, marker="o", label=labels[j])
        ax.set_xticks(stages, [f"after T{i}" for i in range(T)])
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.suptitle(suptitle + " — per-task accuracy as training proceeds")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_weight_changes(snapshots: list[dict], path: str) -> None:
    """|delta W1| heatmap for each task transition (naive run).

    W1 is (64 inputs x hidden). Rows = input pixels, columns = hidden units;
    bright columns are hidden units being repurposed by the new task.
    """
    deltas = [np.abs(snapshots[k + 1]["W1"] - snapshots[k]["W1"])
              for k in range(len(snapshots) - 1)]
    vmax = max(d.max() for d in deltas)
    fig, axes = plt.subplots(1, len(deltas), figsize=(4 * len(deltas), 4),
                             sharey=True)
    for k, (ax, d) in enumerate(zip(axes, deltas)):
        im = ax.imshow(d, aspect="auto", cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(f"training T{k} {TASK_CLASSES[k]}")
        ax.set_xlabel("hidden unit")
    axes[0].set_ylabel("input pixel (8x8 flattened)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="|ΔW1|")
    fig.suptitle("Which first-layer weights each task overwrites (naive SGD)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_layer_drift(snap_naive: list[dict], snap_ewc: list[dict],
                     path: str) -> None:
    layers = MLP.PARAM_NAMES
    T = len(snap_naive) - 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    width = 0.18
    x = np.arange(T)
    for ax, snaps, title in zip(axes, (snap_naive, snap_ewc),
                                ("Naive sequential SGD", "EWC")):
        for li, layer in enumerate(layers):
            drift = [np.abs(snaps[k + 1][layer] - snaps[k][layer]).mean()
                     for k in range(T)]
            ax.bar(x + (li - 1.5) * width, drift, width, label=layer)
        ax.set_xticks(x, [f"T{k}" for k in range(T)])
        ax.set_xlabel("task being trained")
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("mean |Δθ| per parameter")
    axes[1].legend()
    fig.suptitle("Parameter drift per layer per task (EWC pins down important weights)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
