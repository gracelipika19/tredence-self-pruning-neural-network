# The Self-Pruning Neural Network

Case study submission — Tredence Analytics.

## Files
- `prunable.py` — `PrunableLinear` layer + `SelfPruningNet` model definition
- `train.py` — training/evaluation loop across 3 lambda values, saves `results_summary.json` and `best_run_gate_values.npy`
- `plot_gates.py` — generates the gate-value histogram (`gate_distribution.png`) from the saved results
- `REPORT.md` — write-up (L1 explanation, results table, plot, discussion)

## How to run
```bash
pip install -r requirements.txt
python train.py          # trains 3 runs (lambda = 3e-4, 1.5e-3, 7e-3), ~3 min/run on GPU
python plot_gates.py      # generates gate_distribution.png from the best run
```

Recommended: run on a GPU (e.g. free Google Colab) — CPU training is significantly
slower for the full CIFAR-10 training set across 3 runs.

## Approach
- `PrunableLinear` learns a per-weight `gate_scores` parameter alongside the usual
  `weight`/`bias`. Gates are `sigmoid(gate_scores)`, multiplied elementwise into the
  weight before the linear op — so gradients flow to both `weight` and `gate_scores`
  through standard autograd, no custom backward pass needed.
- Total loss = CrossEntropy + `lambda * L1(gates)`, summed across all
  `PrunableLinear` layers in the network.
- A small 3-layer MLP (3072 → 512 → 128 → 10) is used since the task is about the
  pruning mechanism, not architecture.
- `gate_scores` are optimized with a separate, higher learning rate than the main
  weights, and the sparsity penalty is ramped in gradually after a brief warm-up
  (see comments in `train.py`) — without this, gates collapse to the pruning
  threshold in lockstep before the classification loss can differentiate
  important weights from unimportant ones.

## Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|--------------------|---------------------|
| 3e-4   | 51.02              | 99.34               |
| 1.5e-3 | 41.69              | 99.91               |
| 7e-3   | 21.46              | 99.998              |

See `REPORT.md` for the full write-up, including the L1-sparsity explanation
and the gate-value distribution plot.

---

## 👩‍💻 Author & Overview

- **Developer:** Grace Lipika Sakilay
- **Role:** AI Engineering Intern Assessment
- **Company:** Tredence Analytics
- **Repository:** https://github.com/gracelipika19/tredence-self-pruning-neural-network
