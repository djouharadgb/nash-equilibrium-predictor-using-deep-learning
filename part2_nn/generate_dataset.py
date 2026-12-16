"""
part2_nn/generate_dataset.py
----------------------------
Builds the dataset for the neural network: games (A, B) + all their Nash equilibria.

Usage (from the repository root):
    python -m part2_nn.generate_dataset                    # default sizes
    python -m part2_nn.generate_dataset --n-games 2000     # small quick test

Output in data/:
    train.pkl, val.pkl, test.pkl   -> sizes 2..6 (80% / 10% / 10%)
    test_large.pkl                 -> sizes 7x7 and 8x8, NEVER seen in training
    classic.pkl                    -> the 6 classic games (sanity check)
    info.json                      -> parameters used + statistics

Each .pkl file is a list of dictionaries:
    {"A": (m,n) array, "B": (m,n) array,
     "equilibria": [(x, y), ...],   # all equilibria (labels)
     "name": str}                   # "random" or the classic game's name
"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

# so that "common" can be imported when the script is run directly
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.games import random_game, random_size, classic_games  # noqa: E402
from common.equilibrium import compute_equilibria  # noqa: E402


def make_example(args):
    """Creates ONE game and computes its equilibria (run in parallel)."""
    seed, min_size, max_size, fixed_size = args
    rng = np.random.default_rng(seed)  # one seed per game -> reproducible
    if fixed_size is None:
        m, n = random_size(min_size, max_size, rng)
    else:
        m, n = fixed_size
    A, B = random_game(m, n, rng)
    eqs = compute_equilibria(A, B)
    return {"A": A, "B": B, "equilibria": eqs, "name": "random"}


def generate(n_games, seed, min_size=2, max_size=6, fixed_sizes=None, workers=None):
    """Generates n_games examples. fixed_sizes = list of (m, n) to cycle through."""
    tasks = []
    for k in range(n_games):
        size = fixed_sizes[k % len(fixed_sizes)] if fixed_sizes else None
        tasks.append((seed + k, min_size, max_size, size))
    with Pool(workers) as pool:
        data = pool.map(make_example, tasks, chunksize=20)
    # drop the rare games with no equilibrium found (should not happen)
    return [d for d in data if len(d["equilibria"]) > 0]


def stats(data):
    """A few numbers to check the dataset looks right."""
    n_eq = [len(d["equilibria"]) for d in data]
    sizes = [d["A"].shape for d in data]
    pure = sum(1 for d in data for x, y in d["equilibria"]
               if x.max() > 1 - 1e-9 and y.max() > 1 - 1e-9)
    return {
        "n_games": len(data),
        "mean_n_equilibria": float(np.mean(n_eq)),
        "max_n_equilibria": int(np.max(n_eq)),
        "share_unique_equilibrium": float(np.mean(np.array(n_eq) == 1)),
        "share_pure_equilibria": pure / max(sum(n_eq), 1),
        "n_distinct_sizes": len(set(sizes)),
    }


def save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-games", type=int, default=20000, help="games of size 2..6")
    p.add_argument("--n-large", type=int, default=500, help="7x7 / 8x8 test games")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=os.path.join(ROOT, "data"))
    p.add_argument("--workers", type=int, default=None, help="CPU processes (default: all)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    print(f"[1/3] {args.n_games} random games, sizes 2..6 ...")
    data = generate(args.n_games, args.seed, 2, 6, workers=args.workers)

    # shuffle then split 80 / 10 / 10
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(data))
    n_tr, n_va = int(0.8 * len(data)), int(0.1 * len(data))
    splits = {
        "train": [data[i] for i in idx[:n_tr]],
        "val": [data[i] for i in idx[n_tr:n_tr + n_va]],
        "test": [data[i] for i in idx[n_tr + n_va:]],
    }

    print(f"[2/3] {args.n_large} games of size 7x7 and 8x8 (generalization) ...")
    # different seed range so these games never overlap with the others
    splits["test_large"] = generate(args.n_large, args.seed + 10_000_000,
                                    fixed_sizes=[(7, 7), (8, 8)], workers=args.workers)

    print("[3/3] classic games + saving ...")
    splits["classic"] = [{"A": A, "B": B, "equilibria": compute_equilibria(A, B), "name": name}
                         for name, (A, B) in classic_games().items()]

    info = {"params": vars(args), "time_sec": round(time.time() - t0, 1)}
    for name, d in splits.items():
        save(d, os.path.join(args.out, f"{name}.pkl"))
        info[name] = stats(d)
        print(f"  {name:11s}: {info[name]}")
    with open(os.path.join(args.out, "info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"Done in {info['time_sec']} s -> {args.out}")


if __name__ == "__main__":
    main()
