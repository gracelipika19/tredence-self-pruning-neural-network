# The Self-Pruning Neural Network — Report

## Why an L1 penalty on sigmoid gates encourages sparsity

Each gate is `g = sigmoid(gate_score) ∈ (0, 1)`. The sparsity loss is the L1 norm
(sum of absolute values) of all gates — since gates are always positive, this is
just `sum(g)`.

L1's key property is that its gradient with respect to each gate has **constant
magnitude** (it's `+1` for any positive value), regardless of how large or small
the gate already is. This is different from an L2 penalty (`sum(g^2)`), whose
gradient is proportional to the gate's value and therefore shrinks toward zero as
`g` shrinks — L2 penalizes big gates a lot and small gates almost not at all, so it
asymptotically approaches zero but rarely reaches it exactly.

L1 keeps pushing every gate toward zero at the same constant rate no matter how
small it gets, until something pushes back. That something is the classification
loss: gates that matter to correct predictions get a strong opposing gradient from
the cross-entropy term, which keeps them near 1. Gates that barely affect the
output get little resistance and the constant L1 pressure drives them all the way
to (numerically near) zero. The result is exactly the bimodal pattern we expect —
most gates parked near 0 (pruned) and a smaller cluster near 1 (kept) — rather than
a smooth spread of mid-range values.

`lambda` controls how strong this constant pressure is relative to the
classification loss: higher `lambda` prunes more aggressively (higher sparsity)
at the cost of removing some genuinely useful connections (lower accuracy).

## Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|--------------------|---------------------|
| 3e-4   | 51.02              | 99.34               |
| 1.5e-3 | 41.69              | 99.91               |
| 7e-3   | 21.46              | 99.998              |

Baseline (no pruning pressure, plain cross-entropy) test accuracy for this
architecture is approximately 54%, so even the lightest pruning setting
(lambda=3e-4) retains most of that accuracy while removing ~99.3% of all
weights.

## Gate value distribution

![Gate value distribution](gate_distribution.png)

The left panel (log-scale count axis) shows the full distribution: the
overwhelming majority of gates collapse to the pruning threshold or below.
The right panel isolates the ~10,761 surviving gates (0.66% of the ~1.63
million total) and shows they spread across the full (0, 1) range rather
than sitting near the threshold — these are weights the network actively
chose to keep, not ones that simply hadn't been pruned yet.

## Discussion

- **Lambda=3e-4 is the best accuracy/sparsity tradeoff** here: it prunes
  99.34% of weights while losing only about 3 points of accuracy relative to
  an unpruned baseline (~54%). Lambda=7e-3 prunes almost everything
  (99.998%) but accuracy collapses to 21.46% — well past the point where
  enough capacity remains to do the task.
- The histogram shows the expected pattern: a large spike at 0 (pruned) and
  a distinct cluster of surviving gates spread across (0, 1), not a smooth
  gradient between the two. This indicates the sparsity loss is making a
  genuine binary keep/prune decision for most weights rather than partially
  down-weighting everything.
- The most notable result is how little accuracy is lost even at 99%+
  sparsity: a plain feed-forward network sized for CIFAR-10 is heavily
  overparameterized, and the vast majority of individual weights turn out to
  be redundant for the task. This matches the motivation described in the
  case study preamble — deployed networks are often far larger than they
  need to be.
- One implementation detail that mattered in practice: gate parameters
  needed their own (higher) learning rate and a brief warm-up period before
  the sparsity penalty was introduced. Without the warm-up, gates — which
  all start at the same initial value — moved toward the pruning threshold
  in lockstep before the classification loss had a chance to differentiate
  important weights from unimportant ones, causing indiscriminate pruning
  regardless of lambda.
