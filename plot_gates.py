"""Generate the gate-value distribution histogram for the report.
Run this after train.py has produced best_run_gate_values.npy.
"""

import json
import numpy as np
import matplotlib.pyplot as plt

gate_values = np.load("best_run_gate_values.npy")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Left: full distribution, log-scale count axis so the small surviving
# cluster is visible next to the much larger spike at 0.
axes[0].hist(gate_values, bins=50, color="#4C72B0", edgecolor="black", linewidth=0.3)
axes[0].set_yscale("log")
axes[0].set_xlabel("Gate value (sigmoid(gate_scores))")
axes[0].set_ylabel("Count (log scale)")
axes[0].set_title("Full distribution")
axes[0].axvline(0.01, color="red", linestyle="--", linewidth=1, label="pruning threshold (0.01)")
axes[0].legend()

# Right: zoom in on the surviving (non-pruned) gates only, to show their shape.
survivors = gate_values[gate_values >= 0.01]
axes[1].hist(survivors, bins=50, color="#DD8452", edgecolor="black", linewidth=0.3)
axes[1].set_xlabel("Gate value (sigmoid(gate_scores))")
axes[1].set_ylabel("Count")
axes[1].set_title(f"Surviving gates only (n={len(survivors):,}, {100*len(survivors)/len(gate_values):.2f}% of total)")

fig.suptitle("Distribution of final gate values (best lambda run)")
plt.tight_layout()
plt.savefig("gate_distribution.png", dpi=150)
print("Saved gate_distribution.png")
print(f"Total gates: {len(gate_values):,} | Pruned: {len(gate_values) - len(survivors):,} | Surviving: {len(survivors):,}")

with open("results_summary.json") as f:
    summary = json.load(f)
print("\nResults summary:")
for r in summary:
    print(r)