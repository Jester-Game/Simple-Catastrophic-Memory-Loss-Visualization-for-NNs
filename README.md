# Catastrophic Forgetting Visualizer

When a neural network learns a new task, it usually overwrites what it learned before. This repo makes that visible: a small NumPy MLP learns 5 tasks in sequence, and the output is a set of figures showing exactly when old knowledge collapses, which weights got overwritten to cause it, and whether the standard fix (Elastic Weight Consolidation) actually helps.

Everything is implemented by hand in NumPy. No PyTorch, no TensorFlow. The backprop, Fisher information estimation, and EWC penalty are all written from scratch and checked against numerical gradients in the test suite.

![Permuted-Digits accuracy matrix, naive vs EWC](results/figures/permuted_accuracy_matrix.png)

## Results

Two continual learning protocols on sklearn's bundled 8x8 digits dataset (no downloads needed), 5 tasks each, single model, seed 0:

| Protocol | Method | Avg. accuracy | Backward transfer | Forgetting |
|---|---|---|---|---|
| Split-Digits (class-incremental) | Naive SGD | 0.200 | -0.997 | 0.997 |
| Split-Digits (class-incremental) | EWC (λ=1000) | 0.200 | -0.997 | 0.997 |
| Permuted-Digits (domain-incremental) | Naive SGD | 0.544 | -0.523 | 0.523 |
| Permuted-Digits (domain-incremental) | EWC (λ=100) | **0.755** | **-0.115** | **0.115** |

Two takeaways, both matching the published literature:

1. **Class-incremental forgetting is total.** Training on new digit pairs drives accuracy on old pairs to exactly 0. The shared softmax head learns to suppress logits for classes it never sees anymore.
2. **EWC is protocol-dependent.** It works in the domain-incremental setting it was designed for (Kirkpatrick et al., 2017) and fails completely in the class-incremental setting, matching van de Ven & Tolias (2019). No λ saves it: a sweep over λ from 100 to 100,000 on Split-Digits either left forgetting at ~1.0 or blocked learning entirely.

The permuted-digits EWC gain holds across seeds: naive 0.498 ± 0.043 vs EWC 0.701 ± 0.027 (3 seeds, λ=50).

## Quick start

```bash
git clone https://github.com/Jester-Game/Simple-Catastrophic-Memory-Loss-Visualization-for-NNs.git
cd Simple-Catastrophic-Memory-Loss-Visualization-for-NNs

# create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# run the tests (includes numerical gradient checks)
python -m pytest tests/ -v

# run the full experiment (~1 min on CPU)
python run_experiment.py
```

Output lands in `results/`: a `metrics.json` with the full accuracy matrices, and 7 figures in `results/figures/`.

Useful flags:

```bash
python run_experiment.py --seed 3                    # different seed
python run_experiment.py --ewc-lambda-permuted 50    # change EWC strength
python run_experiment.py --epochs 60 --hidden-dim 256
```

## Figures

- `*_accuracy_matrix.png` — heatmap of R[i,j], accuracy on task j after training task i, naive vs EWC side by side
- `*_forgetting_curves.png` — per-task test accuracy as training proceeds
- `split_weight_changes.png` — |ΔW1| heatmaps showing which first-layer weights each new task overwrites
- `*_layer_drift.png` — mean parameter movement per layer per task. Visibly smaller under EWC, which is the mechanism doing the protecting

## How it works

**Model.** 64 → 128 (ReLU) → 10 (softmax), He init, plain SGD with global gradient-norm clipping. Clipping matters: with a large EWC λ the penalty gradient gets huge and unclipped SGD diverges (λ ≥ 200 blows up without it).

**EWC.** Loss is `L_B(θ) + (λ/2) Σᵢ Fᵢ(θᵢ − θ*ᵢ)²` with the diagonal empirical Fisher `Fᵢ = E[(∂(−log p(y|x))/∂θᵢ)²]`, computed per-sample over up to 512 training examples at each task boundary. Per-sample matters here: averaging gradients over a batch before squaring gives the wrong quantity. One (F, θ*) anchor is stored per completed task.

**Metrics.** Average accuracy and backward transfer from Lopez-Paz & Ranzato (2017), average forgetting from Chaudhry et al. (2018).

**Correctness.** The softmax cross-entropy gradient (∂L/∂z = p − one_hot(y)) and the EWC penalty gradient (λF(θ − θ*)) were verified symbolically before implementation, and the full backprop is tested against central-difference numerical gradients (`tests/test_all.py`).

## Project structure

```
├── run_experiment.py        # dual-protocol experiment runner
├── requirements.txt
├── src/
│   ├── model.py             # from-scratch NumPy MLP + manual backprop
│   ├── data.py              # Split-Digits and Permuted-Digits protocols
│   ├── ewc.py               # diagonal Fisher + EWC penalty
│   ├── train.py             # sequential training loop, snapshots, clipping
│   ├── metrics.py           # ACC, BWT, average forgetting
│   └── visualize.py         # all figure types
├── tests/
│   └── test_all.py          # gradient checks, data integrity, metrics
└── results/
    ├── metrics.json
    └── figures/
```

## Simplifications

- 8x8 digits is a toy dataset, picked on purpose so the whole experiment reproduces in about a minute on CPU with zero downloads.
- Empirical Fisher (true-label gradients) instead of sampling labels from the model's predictions. Standard practice, but an approximation.
- Plain SGD. The original EWC paper used different optimizers, which shifts the useful λ range.
- The class-incremental failure is expected from the literature. The known fix is replay, which would be the natural next module.

## Troubleshooting

**`ModuleNotFoundError: No module named 'numpy.core._multiarray_umath'` or other numpy import crashes inside the venv**

Your shell likely has a global `PYTHONPATH` pointing at another Python install (common with conda/miniforge setups, e.g. PyChrono). `PYTHONPATH` overrides venv isolation, so the venv's Python imports packages compiled for a different Python version. Check and fix:

```bash
echo $PYTHONPATH        # if this prints anything, that's the problem
unset PYTHONPATH
pip install --force-reinstall -r requirements.txt
```

To fix it permanently, remove the `export PYTHONPATH=...` line from your `~/.zshrc` or `~/.bashrc`.

**pip says "Requirement already satisfied" in a path outside `.venv`**

Same root cause as above. After `unset PYTHONPATH`, the force-reinstall puts real copies inside the venv.

**Running under an active conda env**

Deactivate conda (`conda deactivate`) before activating the venv. Stacking `(base)` under a venv usually works but is the most common source of mixed-interpreter bugs like the one above.

## References

- Kirkpatrick et al. (2017). Overcoming catastrophic forgetting in neural networks. PNAS.
- van de Ven & Tolias (2019). Three scenarios for continual learning. arXiv:1904.07734.
- Lopez-Paz & Ranzato (2017). Gradient Episodic Memory for Continual Learning. NeurIPS.
- Chaudhry et al. (2018). Riemannian Walk for Incremental Learning. ECCV.

## License

Apache-2.0
