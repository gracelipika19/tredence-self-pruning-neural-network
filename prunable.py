"""
The Self-Pruning Neural Network
--------------------------------
Custom PrunableLinear layer + a small feed-forward net for CIFAR-10
that learns to zero out its own weakest connections during training.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that learns a per-weight gate.

    Forward pass:
        gates = sigmoid(gate_scores)          # in (0, 1), same shape as weight
        pruned_weights = weight * gates        # elementwise
        output = pruned_weights @ x + bias

    Because sigmoid, elementwise multiply, and linear are all standard
    differentiable ops, autograd computes correct gradients for both
    `weight` and `gate_scores` automatically -- no custom backward needed.
    """

    def __init__(self, in_features: int, out_features: int, gate_init: float = 0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        # gate_scores is a learnable parameter, same shape as weight.
        # Initialized to 0 so sigmoid(gate_init) = 0.5 -- gates start at the
        # midpoint, equidistant from "fully open" (1) and "pruned" (0). This
        # gives the sparsity loss room to actually push weak gates to zero
        # within a modest number of epochs, and also sits at the point of
        # maximum sigmoid gradient, so gate_scores are most responsive early
        # in training when it matters most.
        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), gate_init))

        self._reset_parameters()

    def _reset_parameters(self):
        # Same init scheme nn.Linear uses, so training behaves normally.
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = self.in_features
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pruned_weights = self.weight * self.gates()
        return F.linear(x, pruned_weights, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


class SelfPruningNet(nn.Module):
    """Small MLP for CIFAR-10 (32x32x3 -> flattened) built from PrunableLinear layers."""

    def __init__(self, in_dim: int = 32 * 32 * 3, hidden1: int = 512, hidden2: int = 128, num_classes: int = 10):
        super().__init__()
        self.fc1 = PrunableLinear(in_dim, hidden1)
        self.fc2 = PrunableLinear(hidden1, hidden2)
        self.fc3 = PrunableLinear(hidden2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def prunable_layers(self):
        return [self.fc1, self.fc2, self.fc3]

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of all gate values across all PrunableLinear layers.
        Since gates = sigmoid(...) are always positive, the L1 norm is
        simply their sum."""
        total = 0.0
        for layer in self.prunable_layers():
            total = total + layer.gates().sum()
        return total

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """Percentage of gates below `threshold` (i.e. effectively pruned)."""
        all_gates = torch.cat([layer.gates().flatten() for layer in self.prunable_layers()])
        return (all_gates < threshold).float().mean().item() * 100

    def all_gate_values(self) -> torch.Tensor:
        return torch.cat([layer.gates().flatten().detach() for layer in self.prunable_layers()])


if __name__ == "__main__":
    # Quick sanity check: gradients flow to both weight and gate_scores.
    net = SelfPruningNet()
    x = torch.randn(4, 3 * 32 * 32)
    out = net(x)
    loss = out.sum() + 1e-4 * net.sparsity_loss()
    loss.backward()
    for layer in net.prunable_layers():
        assert layer.weight.grad is not None, "no grad on weight!"
        assert layer.gate_scores.grad is not None, "no grad on gate_scores!"
    print("Sanity check passed: gradients flow through weight and gate_scores.")
    print("Output shape:", out.shape)
    print("Initial sparsity level (%):", net.sparsity_level())