from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch


@dataclass
class ModularDataset:
    """Container for deterministic modular arithmetic train/val/test splits."""

    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    p: int
    vocab_size: int
    operation: str
    n_train: int
    n_val: int
    n_test: int

    def to(self, device: torch.device) -> "ModularDataset":
        return ModularDataset(
            train_x=self.train_x.to(device),
            train_y=self.train_y.to(device),
            val_x=self.val_x.to(device),
            val_y=self.val_y.to(device),
            test_x=self.test_x.to(device),
            test_y=self.test_y.to(device),
            p=self.p,
            vocab_size=self.vocab_size,
            operation=self.operation,
            n_train=self.n_train,
            n_val=self.n_val,
            n_test=self.n_test,
        )


def _compute_targets(a: np.ndarray, b: np.ndarray, p: int, operation: str) -> np.ndarray:
    """Compute modular arithmetic targets for supported binary operations."""
    if operation == "add":
        return (a + b) % p
    if operation == "sub":
        return (a - b) % p
    if operation == "mul":
        return (a * b) % p
    if operation == "quad_sum":
        return (a * a + b * b) % p
    if operation == "cubic":
        return (a * a * a + a * b) % p
    raise ValueError(
        f"Unsupported operation '{operation}'. "
        "Choose from: 'add', 'sub', 'mul', 'quad_sum', 'cubic'."
    )


def build_modular_dataset(
    p: int = 97,
    operation: str = "add",
    train_frac: float = 0.50,
    seed: int = 42,
) -> ModularDataset:
    """
    Generate all p x p ordered pairs (a, b) with tokenization [a, op, b, =] -> c.

    Vocabulary:
      - 0 .. p-1 : integer residues
      - p        : operator token (`op`)
      - p + 1    : equals token (`=`)
    """
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")

    op_token = p
    eq_token = p + 1
    vocab_size = p + 2

    grid_a, grid_b = np.meshgrid(np.arange(p, dtype=np.int64), np.arange(p, dtype=np.int64), indexing="ij")
    a = grid_a.reshape(-1)
    b = grid_b.reshape(-1)
    c = _compute_targets(a, b, p=p, operation=operation)

    n_total = len(a)
    inputs = np.stack(
        [
            a,
            np.full(n_total, op_token, dtype=np.int64),
            b,
            np.full(n_total, eq_token, dtype=np.int64),
        ],
        axis=1,
    )

    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_total)
    inputs = inputs[perm]
    c = c[perm]

    n_train = int(round(n_total * train_frac))
    n_rem = n_total - n_train
    n_val = n_rem // 2
    n_test = n_rem - n_val

    train_x = torch.from_numpy(inputs[:n_train]).long()
    train_y = torch.from_numpy(c[:n_train]).long()

    val_x = torch.from_numpy(inputs[n_train : n_train + n_val]).long()
    val_y = torch.from_numpy(c[n_train : n_train + n_val]).long()

    test_x = torch.from_numpy(inputs[n_train + n_val :]).long()
    test_y = torch.from_numpy(c[n_train + n_val :]).long()

    return ModularDataset(
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
        p=p,
        vocab_size=vocab_size,
        operation=operation,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
    )