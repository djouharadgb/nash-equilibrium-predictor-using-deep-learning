"""
part2_nn/dataset.py
-------------------
Bridge between the .pkl files (generate_dataset.py) and PyTorch.

Problem: games do NOT all have the same size (2x3, 6x6, ...) and do not all
have the same number of equilibria (1, 3, 7, ...). To put them in the same
batch we PAD with zeros up to the largest size in the batch, and keep MASKS
saying what is real.

A batch (dictionary returned by collate_games) contains:
    G        (Bt, M, N, 2)  each cell = (a_ij, b_ij), zeros in the padding
    row_mask (Bt, M)        True = real row (action of the row player)
    col_mask (Bt, N)        True = real column
    eq_x     (Bt, K, M)     the K equilibria of each game (row side), padded
    eq_y     (Bt, K, N)     same for the column player
    eq_mask  (Bt, K)        True = real equilibrium (games have different K)
    sizes    (Bt, 2)        the true (m, n) of each game
"""
import pickle
from functools import partial

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class GameDataset(Dataset):
    """Loads a .pkl file and returns one game at a time as tensors.

    augment=True applies two transformations that do NOT change the problem
    (useful mainly for the flat MLP baseline, which does not know the symmetry):
      - random permutation of rows and of columns (equilibria permuted the same way)
      - swapping the two players: game (B^T, A^T) has equilibria (y, x)
    """

    def __init__(self, path_or_list, augment=False, max_equilibria=None):
        if isinstance(path_or_list, str):
            with open(path_or_list, "rb") as f:
                self.data = pickle.load(f)
        else:
            self.data = path_or_list
        self.augment = augment
        self.max_equilibria = max_equilibria  # optional cap to save memory

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        d = self.data[idx]
        A, B = d["A"], d["B"]
        eqs = d["equilibria"]
        if self.max_equilibria is not None:
            eqs = eqs[: self.max_equilibria]
        X = np.stack([x for x, _ in eqs])  # (K, m)
        Y = np.stack([y for _, y in eqs])  # (K, n)

        if self.augment:
            m, n = A.shape
            pr, pc = np.random.permutation(m), np.random.permutation(n)
            A, B, X, Y = A[pr][:, pc], B[pr][:, pc], X[:, pr], Y[:, pc]
            if np.random.rand() < 0.5:  # swap roles of the players
                A, B, X, Y = B.T, A.T, Y, X

        G = np.stack([A, B], axis=-1)  # (m, n, 2)
        return {
            "G": torch.tensor(G, dtype=torch.float32),
            "eq_x": torch.tensor(X, dtype=torch.float32),
            "eq_y": torch.tensor(Y, dtype=torch.float32),
        }


def collate_games(batch, pad_to=None):
    """Groups several games of different sizes into one padded batch.

    pad_to=(M, N) forces a fixed size (needed for the flat MLP baseline);
    otherwise we pad to the largest game of the batch.
    """
    Bt = len(batch)
    ms = [b["G"].shape[0] for b in batch]
    ns = [b["G"].shape[1] for b in batch]
    ks = [b["eq_x"].shape[0] for b in batch]
    M, N = (max(ms), max(ns)) if pad_to is None else pad_to
    K = max(ks)

    G = torch.zeros(Bt, M, N, 2)
    row_mask = torch.zeros(Bt, M, dtype=torch.bool)
    col_mask = torch.zeros(Bt, N, dtype=torch.bool)
    eq_x = torch.zeros(Bt, K, M)
    eq_y = torch.zeros(Bt, K, N)
    eq_mask = torch.zeros(Bt, K, dtype=torch.bool)

    for i, b in enumerate(batch):
        m, n, k = ms[i], ns[i], ks[i]
        G[i, :m, :n] = b["G"]
        row_mask[i, :m] = True
        col_mask[i, :n] = True
        eq_x[i, :k, :m] = b["eq_x"]
        eq_y[i, :k, :n] = b["eq_y"]
        eq_mask[i, :k] = True

    return {
        "G": G, "row_mask": row_mask, "col_mask": col_mask,
        "eq_x": eq_x, "eq_y": eq_y, "eq_mask": eq_mask,
        "sizes": torch.tensor(list(zip(ms, ns))),
    }


def to_device(batch, device):
    """Moves every tensor of the batch to the GPU (or CPU).
    non_blocking=True overlaps the copy with computation when pin_memory=True."""
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def make_loaders(data_dir="data", batch_size=128, augment=False, pad_to=None,
                 num_workers=0, pin_memory=None):
    """Creates the DataLoaders for every split in one line.

    pad_to=(6, 6) for the flat MLP baseline (test_large is then skipped,
    the MLP cannot handle 7x7/8x8).
    num_workers: 0 is safest on Windows/Jupyter; 2-4 is faster on Linux.
    pin_memory: defaults to True when a GPU is available (faster CPU->GPU copy).
    """
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    # partial (not a lambda) so it can be pickled by worker processes on Windows
    collate = partial(collate_games, pad_to=pad_to)

    loaders = {}
    for split in ["train", "val", "test", "test_large", "classic"]:
        if pad_to is not None and split == "test_large":
            continue
        try:
            ds = GameDataset(f"{data_dir}/{split}.pkl",
                             augment=(augment and split == "train"))
        except FileNotFoundError:
            continue
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            collate_fn=collate, num_workers=num_workers, pin_memory=pin_memory,
        )
    return loaders
