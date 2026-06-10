"""Catastrophic Forgetting Visualizer: naive SGD vs EWC on two protocols.

Protocol A — Split-Digits (class-incremental): 5 tasks of 2 new classes
each, single shared head. The hardest scenario; regularization methods
like EWC are known to fail here (van de Ven & Tolias, 2019).

Protocol B — Permuted-Digits (domain-incremental): every task is full
10-class classification under a fixed random pixel permutation. The
scenario EWC was designed for (Kirkpatrick et al., 2017).

Usage:
    python run_experiment.py [--seed 0]

Outputs:
    results/metrics.json
    results/figures/*.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data import TASK_CLASSES, load_permuted_digits, load_split_digits
from src.metrics import average_accuracy, average_forgetting, backward_transfer
from src.train import run_sequential
from src.visualize import (plot_accuracy_matrices, plot_forgetting_curves,
                           plot_layer_drift, plot_weight_changes)


def summarize(R: np.ndarray) -> dict:
    return {
        "acc_matrix": R.tolist(),
        "average_accuracy": average_accuracy(R),
        "backward_transfer": backward_transfer(R),
        "average_forgetting": average_forgetting(R),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ewc-lambda-split", type=float, default=1000.0)
    ap.add_argument("--ewc-lambda-permuted", type=float, default=100.0)
    args = ap.parse_args()

    root = Path(__file__).parent
    figdir = root / "results" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    common = dict(hidden_dim=args.hidden_dim, epochs=args.epochs,
                  lr=args.lr, seed=args.seed)

    results = {"config": vars(args)}

    # ---------- Protocol A: Split-Digits (class-incremental) ----------- #
    split_tasks = load_split_digits(seed=args.seed)
    split_labels = [f"T{i} {c}" for i, c in enumerate(TASK_CLASSES)]
    print("[Split-Digits] naive ...")
    n = run_sequential(split_tasks, ewc_lambda=None, **common)
    print("[Split-Digits] EWC ...")
    e = run_sequential(split_tasks, ewc_lambda=args.ewc_lambda_split, **common)
    results["split_digits"] = {"naive": summarize(n["acc_matrix"]),
                               "ewc": summarize(e["acc_matrix"])}
    plot_accuracy_matrices(n["acc_matrix"], e["acc_matrix"],
                           str(figdir / "split_accuracy_matrix.png"),
                           labels=split_labels,
                           suptitle="Split-Digits (class-incremental)")
    plot_forgetting_curves(n["acc_matrix"], e["acc_matrix"],
                           str(figdir / "split_forgetting_curves.png"),
                           labels=split_labels,
                           suptitle="Split-Digits (class-incremental)")
    plot_weight_changes(n["snapshots"],
                        str(figdir / "split_weight_changes.png"))
    plot_layer_drift(n["snapshots"], e["snapshots"],
                     str(figdir / "split_layer_drift.png"))

    # ---------- Protocol B: Permuted-Digits (domain-incremental) ------- #
    perm_tasks = load_permuted_digits(seed=args.seed)
    perm_labels = [f"perm {i}" for i in range(len(perm_tasks))]
    print("[Permuted-Digits] naive ...")
    n = run_sequential(perm_tasks, ewc_lambda=None, **common)
    print("[Permuted-Digits] EWC ...")
    e = run_sequential(perm_tasks, ewc_lambda=args.ewc_lambda_permuted, **common)
    results["permuted_digits"] = {"naive": summarize(n["acc_matrix"]),
                                  "ewc": summarize(e["acc_matrix"])}
    plot_accuracy_matrices(n["acc_matrix"], e["acc_matrix"],
                           str(figdir / "permuted_accuracy_matrix.png"),
                           labels=perm_labels,
                           suptitle="Permuted-Digits (domain-incremental)")
    plot_forgetting_curves(n["acc_matrix"], e["acc_matrix"],
                           str(figdir / "permuted_forgetting_curves.png"),
                           labels=perm_labels,
                           suptitle="Permuted-Digits (domain-incremental)")
    plot_layer_drift(n["snapshots"], e["snapshots"],
                     str(figdir / "permuted_layer_drift.png"))

    (root / "results" / "metrics.json").write_text(json.dumps(results, indent=2))

    for proto in ("split_digits", "permuted_digits"):
        print(f"\n=== {proto} ===")
        for method in ("naive", "ewc"):
            m = results[proto][method]
            print(f"  {method:>5}: ACC={m['average_accuracy']:.3f}  "
                  f"BWT={m['backward_transfer']:+.3f}  "
                  f"forgetting={m['average_forgetting']:.3f}")


if __name__ == "__main__":
    main()
