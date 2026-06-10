"""Continual learning metrics.

Given the accuracy matrix R where R[i][j] is test accuracy on task j
after training through task i (tasks 0..T-1):

  ACC  = (1/T) * sum_j R[T-1, j]
         Average final accuracy (Lopez-Paz & Ranzato, 2017).

  BWT  = (1/(T-1)) * sum_{j<T-1} ( R[T-1, j] - R[j, j] )
         Backward transfer. Negative BWT == forgetting
         (Lopez-Paz & Ranzato, 2017, "Gradient Episodic Memory").

  FGT  = (1/(T-1)) * sum_{j<T-1} ( max_{i>=j} R[i, j] - R[T-1, j] )
         Average forgetting (Chaudhry et al., 2018).
"""

from __future__ import annotations

import numpy as np


def average_accuracy(R: np.ndarray) -> float:
    return float(R[-1].mean())


def backward_transfer(R: np.ndarray) -> float:
    T = R.shape[0]
    return float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))


def average_forgetting(R: np.ndarray) -> float:
    T = R.shape[0]
    return float(np.mean([R[:, j].max() - R[T - 1, j] for j in range(T - 1)]))
