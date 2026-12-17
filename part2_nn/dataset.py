"""
part2_nn/dataset.py
-------------------
Loads the Part I dataset (dataset/*.npz) for PyTorch.

Each .npz file (made by Part I) contains, for N games:
    A, B          (N, 12, 12)  payoffs, zero-padded to 12x12, values in [0, 1]
    x, y          (N, 12)      ONE Nash equilibrium per game (zero-padded)
    m, n          (N,)         true size of each game
    family        (N,)         "random", "zero_sum", "planted", "covariant_neg", "classic"
    regret        (N,)         regret of (x, y), ~1e-16 -> labels are exact
    has_pure      (N,)         True if the game has a pure equilibrium
    n_equilibria  (N,)         number of equilibria, -1 = not enumerated

Splits: train (sizes 2..8), val, test (same sizes), test_unseen_sizes (9..12 and
rectangular sizes like 3x10, never seen in training).

Games do not all have the same size, so in a batch we pad up to the largest
game of the batch and keep MASKS saying what is real. A batch contains:
    G        (Bt, M, N, 2)  each cell = (a_ij, b_ij), zeros in the padding
    row_mask (Bt, M)        True = real row
    col_mask (Bt, N)        True = real column
    eq_x     (Bt, 1, M)     the labelled equilibrium (K = 1 here)
    eq_y     (Bt, 1, N)
    eq_mask  (Bt, 1)        always True (kept so losses.py works unchanged)
    sizes    (Bt, 2)        true (m, n)
    family   (Bt,)          index in FAMILIES
"""
from functools import partial

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

FAMILIES = ["random", "zero_sum", "planted", "covariant_neg", "classic"]
SPLITS = ["train", "val", "test", "test_unseen_sizes"]


class GameDataset(Dataset):
    """One game at a time, cropped to its true size m x n.

    augment=True (train only) applies transformations that do NOT change the
    problem, useful mainly for the flat MLP baseline:
      - random permutation of rows and columns (equilibrium permuted the same way)
      - swapping the players: game (B^T, A^T) has equilibrium (y, x)
    """

    def __init__(self, path, augment=False):
        d = np.load(path, allow_pickle=False)
        self.A, self.B = d["A"], d["B"]
        self.x, self.y = d["x"], d["y"]
        self.m, self.n = d["m"].astype(int), d["n"].astype(int)
        self.family = np.array([FAMILIES.index(f) if f in FAMILIES else -1
                                for f in d["family"]])
        self.n_equilibria = d["n_equilibria"]
        self.augment = augment

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        m, n = self.m[i], self.n[i]
        A, B = self.A[i, :m, :n], self.B[i, :m, :n]
        x, y = self.x[i, :m], self.y[i, :n]
        if self.augment:
            pr, pc = np.random.permutation(m), np.random.permutation(n)
            A, B, x, y = A[pr][:, pc], B[pr][:, pc], x[pr], y[pc]
            if np.random.rand() < 0.5:  # swap roles of the players
                A, B, x, y = B.T, A.T, y, x
        return {
            "G": torch.tensor(np.stack([A, B], -1), dtype=torch.float32),
            "eq_x": torch.tensor(x, dtype=torch.float32)[None],  # (1, m)
            "eq_y": torch.tensor(y, dtype=torch.float32)[None],  # (1, n)
            "family": int(self.family[i]),
        }


def collate_games(batch, pad_to=None):
    """Groups games of different sizes into one padded batch.
    pad_to=(M, N) forces a fixed size (needed for the flat MLP baseline)."""
    Bt = len(batch)
    ms = [b["G"].shape[0] for b in batch]
    ns = [b["G"].shape[1] for b in batch]
    M, N = (max(ms), max(ns)) if pad_to is None else pad_to

    G = torch.zeros(Bt, M, N, 2)
    row_mask = torch.zeros(Bt, M, dtype=torch.bool)
    col_mask = torch.zeros(Bt, N, dtype=torch.bool)
    eq_x = torch.zeros(Bt, 1, M)
    eq_y = torch.zeros(Bt, 1, N)
    for i, b in enumerate(batch):
        m, n = ms[i], ns[i]
        G[i, :m, :n] = b["G"]
        row_mask[i, :m] = True
        col_mask[i, :n] = True
        eq_x[i, :, :m] = b["eq_x"]
        eq_y[i, :, :n] = b["eq_y"]
    return {
        "G": G, "row_mask": row_mask, "col_mask": col_mask,
        "eq_x": eq_x, "eq_y": eq_y, "eq_mask": torch.ones(Bt, 1, dtype=torch.bool),
        "sizes": torch.tensor(list(zip(ms, ns))),
        "family": torch.tensor([b["family"] for b in batch]),
    }


def to_device(batch, device):
    """Moves every tensor of the batch to the GPU (or CPU)."""
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def make_loaders(data_dir="dataset", batch_size=256, augment=False, pad_to=None,
                 num_workers=0, pin_memory=None):
    """DataLoaders for train / val / test / test_unseen_sizes in one line.

    pad_to=(8, 8) for the flat MLP baseline (test_unseen_sizes is then skipped:
    the MLP cannot handle games bigger than 8x8).
    """
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    collate = partial(collate_games, pad_to=pad_to)
    loaders = {}
    for split in SPLITS:
        if pad_to is not None and split == "test_unseen_sizes":
            continue
        try:
            ds = GameDataset(f"{data_dir}/{split}.npz", augment=(augment and split == "train"))
        except FileNotFoundError:
            continue
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                                    collate_fn=collate, num_workers=num_workers,
                                    pin_memory=pin_memory)
    return loaders
