# Catastrophic Forgetting Visualizer

Trains a from-scratch NumPy MLP sequentially on multiple tasks and
visualizes exactly how performance on earlier tasks collapses, which
weights get overwritten, and when the canonical fix (Elastic Weight
Consolidation) does and does not work.

No frameworks. The network, backprop, Fisher information estimation, and
EWC penalty are all implemented by hand in NumPy and verified against
numerical gradients in the test suite.

## The headline result (reproduced, not claimed)

Two continual learning protocols on sklearn's bundled 8x8 digits dataset
(no downloads required), 5 tasks each, single model, seed 0:

| Protocol | Method | Avg. accuracy | Backward transfer | Forgetting |
|---|---|---|---|---|
| Split-Digits (class-incremental) | Naive SGD | 0.200 | -0.997 | 0.997 |
| Split-Digits (class-incremental) | EWC (λ=1000) | 0.200 | -0.997 | 0.997 |
| Permuted-Digits (domain-incremental) | Naive SGD | 0.544 | -0.523 | 0.523 |
| Permuted-Digits (domain-incremental) | EWC (λ=100) | **0.755** | **-0.115** | **0.115** |

Two findings, both of which replicate the published literature:

1. **Forgetting is total in class-incremental learning.** Training on new
   digit pairs drives accuracy on old pairs to exactly 0. The shared
   softmax head learns to suppress logits for classes it no longer sees.
2. **EWC works in the domain-incremental scenario it was designed for
   (Kirkpatrick et al., 2017) and fails completely in the
   class-incremental scenario** — reproducing van de Ven & Tolias (2019,
   arXiv:1904.07734), who showed regularization-based methods fail when
   task identity must be inferred. No λ rescues it: a sweep over
   λ ∈ {100, 1000, 5000, 20000, 100000} on Split-Digits left forgetting
   at ≈1.0 or destroyed learning entirely.

The permuted-digits EWC effect is robust across seeds:
naive 0.498 ± 0.043 vs EWC 0.701 ± 0.027 (mean ± std over 3 seeds, λ=50).

## Figures (`results/figures/`)

- `*_accuracy_matrix.png` — heatmap of R[i,j] (accuracy on task j after
  training task i), naive vs EWC side by side
- `*_forgetting_curves.png` — per-task test accuracy as training proceeds
- `split_weight_changes.png` — |ΔW1| heatmaps showing which first-layer
  weights each new task overwrites
- `*_layer_drift.png` — mean parameter movement per layer per task;
  visibly smaller under EWC, which is the mechanism doing the protecting

## Method

- **Model:** 64 → 128 (ReLU) → 10 (softmax), He init, SGD with global
  gradient-norm clipping (clipping is required for stability at large
  EWC λ under plain SGD; without it λ ≥ 200 diverges).
- **EWC:** loss `L_B(θ) + (λ/2) Σᵢ Fᵢ(θᵢ − θ*ᵢ)²` with diagonal empirical
  Fisher `Fᵢ = E[(∂(−log p(y|x))/∂θᵢ)²]` computed per-sample (batching
  before squaring would be mathematically wrong) over ≤512 training
  samples at each task boundary. One (F, θ*) anchor accumulated per task.
- **Metrics:** ACC and BWT from Lopez-Paz & Ranzato (2017, GEM);
  average forgetting from Chaudhry et al. (2018).
- **Math verification:** the softmax cross-entropy gradient identity
  (∂L/∂z = p − one_hot(y)) and the EWC penalty gradient
  (λF(θ − θ*)) were verified symbolically in Wolfram Language before
  implementation, and the full backprop is checked against
  central-difference numerical gradients in the test suite.

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests/ -v        # 6 tests incl. numerical gradient checks
python run_experiment.py          # ~1 min on CPU, writes results/
```

## Project structure

```
catastrophic-forgetting-viz/
├── run_experiment.py        # dual-protocol experiment runner
├── requirements.txt
├── src/
│   ├── model.py             # from-scratch NumPy MLP + manual backprop
│   ├── data.py              # Split-Digits and Permuted-Digits protocols
│   ├── ewc.py               # diagonal Fisher + EWC penalty
│   ├── train.py             # sequential training loop, snapshots, clipping
│   ├── metrics.py           # ACC, BWT, average forgetting
│   └── visualize.py         # all four figure types
├── tests/
│   └── test_all.py          # gradient checks, data integrity, metrics
└── results/
    ├── metrics.json         # full accuracy matrices + summary metrics
    └── figures/             # 7 PNGs
```

## References

- Kirkpatrick et al. (2017). Overcoming catastrophic forgetting in neural
  networks. PNAS.
- van de Ven & Tolias (2019). Three scenarios for continual learning.
  arXiv:1904.07734.
- Lopez-Paz & Ranzato (2017). Gradient Episodic Memory for Continual
  Learning. NeurIPS.
- Chaudhry et al. (2018). Riemannian Walk for Incremental Learning. ECCV.

## Limitations (stated, not hidden)

- 8x8 digits is a toy dataset; chosen deliberately so the entire
  experiment reproduces in ~1 minute on CPU with zero downloads.
- Empirical Fisher (true-label gradients) rather than sampling labels
  from the model's predictive distribution; standard practice but an
  approximation.
- Plain SGD; the original EWC results used different optimizers, which
  shifts the useful λ range.
- Class-incremental failure means a replay-based method (the known fix)
  would be the natural next module to add.
