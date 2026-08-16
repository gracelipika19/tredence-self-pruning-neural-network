"""
Train the self-pruning network on CIFAR-10 for multiple lambda
(sparsity penalty) values and report the accuracy vs sparsity trade-off.
"""

import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from prunable import SelfPruningNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 15
BATCH_SIZE = 256
LR = 1e-3
GATE_LR = 7e-3                 # gate_scores need a bigger step size than weights, but not
                                # so big that gates race past the classification loss's
                                # ability to differentiate important vs. unimportant weights
SPARSITY_WARMUP_EPOCHS = 1     # brief warm-up: enough to stabilize early training without
                                # letting classification loss entrench every gate near 1
                                # before pruning pressure gets a chance to act
SPARSITY_RAMP_EPOCHS = 2       # linearly ramp lambda from 0 to full over this many epochs
                                # after warm-up, instead of switching it on all at once --
                                # avoids all gates crossing the threshold in lockstep
LAMBDAS = [3e-4, 1.5e-3, 7e-3]   # low, medium, high sparsity pressure
GATE_THRESHOLD = 1e-2


def get_dataloaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_set = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=2)
    return train_loader, test_loader


def evaluate_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100 * correct / total


def train_one_run(lam, train_loader, test_loader):
    model = SelfPruningNet().to(DEVICE)

    # Two param groups: regular weights/biases at the base LR, gate_scores at a
    # higher LR so they can move far enough (init 0 -> below ~-4.6 to prune) in
    # the number of epochs we're training for.
    gate_params = []
    other_params = []
    for name, p in model.named_parameters():
        (gate_params if "gate_scores" in name else other_params).append(p)

    optimizer = torch.optim.Adam([
        {"params": other_params, "lr": LR},
        {"params": gate_params, "lr": GATE_LR},
    ])
    ce_loss_fn = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            ce_loss = ce_loss_fn(logits, y)
            sparsity_loss = model.sparsity_loss()
            # brief warm-up with zero sparsity pressure, then linearly ramp lambda
            # up to full strength -- avoids both extremes: gates collapsing together
            # before CE can differentiate them, and gates getting stuck once CE has
            # fully entrenched them near 1
            ramp_progress = min(1.0, max(0.0, (epoch - SPARSITY_WARMUP_EPOCHS) / SPARSITY_RAMP_EPOCHS))
            effective_lam = lam * ramp_progress
            loss = ce_loss + effective_lam * sparsity_loss
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        sparsity_now = model.sparsity_level(GATE_THRESHOLD)
        print(f"  lambda={lam:.0e} | epoch {epoch+1}/{EPOCHS} | loss={avg_loss:.4f} | sparsity={sparsity_now:.1f}%")

    test_acc = evaluate_accuracy(model, test_loader)
    final_sparsity = model.sparsity_level(GATE_THRESHOLD)
    gate_values = model.all_gate_values().cpu().numpy()

    return {
        "lambda": lam,
        "test_accuracy": test_acc,
        "sparsity_level": final_sparsity,
        "gate_values": gate_values,
    }


def main():
    print(f"Using device: {DEVICE}")
    train_loader, test_loader = get_dataloaders()

    results = []
    for lam in LAMBDAS:
        print(f"\n=== Training with lambda = {lam:.0e} ===")
        start = time.time()
        result = train_one_run(lam, train_loader, test_loader)
        elapsed = time.time() - start
        print(f"  -> test_accuracy={result['test_accuracy']:.2f}%  "
              f"sparsity={result['sparsity_level']:.1f}%  ({elapsed:.1f}s)")
        results.append(result)

    # Save numeric summary (without the raw gate arrays) for the report table.
    summary = [
        {"lambda": r["lambda"], "test_accuracy": r["test_accuracy"], "sparsity_level": r["sparsity_level"]}
        for r in results
    ]
    with open("results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save gate values from the "best" run (pick the one with sparsity closest to 50-90%,
    # falling back to the highest-lambda run) for the histogram plot.
    best = max(results, key=lambda r: r["sparsity_level"] if r["sparsity_level"] < 99 else -1)
    import numpy as np
    np.save("best_run_gate_values.npy", best["gate_values"])
    print(f"\nSaved results_summary.json and best_run_gate_values.npy "
          f"(best run: lambda={best['lambda']:.0e})")

    print("\nFinal summary:")
    print(f"{'Lambda':<10}{'Test Accuracy':<18}{'Sparsity Level':<18}")
    for r in summary:
        print(f"{r['lambda']:<10.0e}{r['test_accuracy']:<18.2f}{r['sparsity_level']:<18.1f}")


if __name__ == "__main__":
    main()