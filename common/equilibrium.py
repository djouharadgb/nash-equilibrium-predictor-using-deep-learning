"""
common/equilibrium.py
---------------------
Computing and checking Nash equilibria.

- compute_equilibria : all equilibria of a game (via nashpy), used as LABELS
- payoffs            : expected payoffs x^T A y and x^T B y
- regret             : how much each player could gain by deviating
- nash_gap           : regret_row + regret_col (0 <=> exact Nash equilibrium)
- distance_to_nearest: distance from (x, y) to the closest known equilibrium

These are the same functions used to build the dataset, write the losses
and evaluate the model, so all three measure the same quantity.
"""
import warnings

import numpy as np
import nashpy as nash


def compute_equilibria(A, B, method="vertex", tol=1e-8):
    """Returns the list of Nash equilibria [(x, y), ...] of the game (A, B).

    method="vertex"  : vertex enumeration (default). Finds ALL equilibria of a
                       nondegenerate game. About 0.1 s for 6x6, 1.5 s for 8x8.
    method="support" : support enumeration. In our tests nashpy's version
                       MISSED equilibria on 4x4 to 6x6 games (even counts, while
                       a nondegenerate game always has an odd number), so we do
                       not use it by default.
    method="lemke"   : Lemke-Howson only, finds ONE equilibrium, very fast.

    Every candidate is re-checked with nash_gap. If nothing is found (degenerate
    game), we fall back to Lemke-Howson so every game gets at least one label.
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    game = nash.Game(A, B)
    eqs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # nashpy warns on degenerate games
        if method == "vertex":
            candidates = game.vertex_enumeration()
        elif method == "support":
            candidates = game.support_enumeration(tol=tol)
        else:
            candidates = []
        for x, y in candidates:
            x, y = _clean(x), _clean(y)
            if np.all(np.isfinite(x)) and np.all(np.isfinite(y)) \
                    and nash_gap(A, B, x, y) < 1e-6:
                eqs.append((x, y))
        if not eqs:
            for k in range(A.shape[0] + A.shape[1]):
                try:
                    x, y = game.lemke_howson(initial_dropped_label=k)
                except Exception:
                    continue
                if np.all(np.isfinite(x)) and nash_gap(A, B, x, y) < 1e-6:
                    eqs.append((np.asarray(x, float), np.asarray(y, float)))
                    break
    return _deduplicate(eqs)


def _clean(p):
    """Removes tiny negative values (-1e-17) left by numerics and renormalizes."""
    p = np.clip(np.asarray(p, float), 0.0, None)
    return p / p.sum() if p.sum() > 0 else p


def _deduplicate(eqs, tol=1e-6):
    """Removes equilibria that appear twice (numerically identical)."""
    unique = []
    for x, y in eqs:
        if not any(np.allclose(x, u, atol=tol) and np.allclose(y, v, atol=tol)
                   for u, v in unique):
            unique.append((x, y))
    return unique


def payoffs(A, B, x, y):
    """Expected payoffs (row player, column player) for mixed strategies x, y."""
    return float(x @ A @ y), float(x @ B @ y)


def regret(A, B, x, y):
    """Regret of each player = best payoff from a pure deviation - current payoff.

    regret_row = max_i (A y)_i - x^T A y   (>= 0)
    regret_col = max_j (x^T B)_j - x^T B y (>= 0)
    (x, y) is a Nash equilibrium  <=>  both regrets are 0.
    """
    Ay = A @ y
    xB = x @ B
    r_row = float(Ay.max() - x @ Ay)
    r_col = float(xB.max() - xB @ y)
    return r_row, r_col


def nash_gap(A, B, x, y):
    """Sum of the two regrets (also called NashConv / exploitability)."""
    r_row, r_col = regret(A, B, x, y)
    return r_row + r_col


def is_nash(A, B, x, y, tol=1e-6):
    return nash_gap(A, B, x, y) <= tol


def distance_to_nearest(x, y, equilibria):
    """L1 distance from (x, y) to the closest equilibrium in the list.

    Returns (distance, index of the closest equilibrium).
    We use the closest one because a game can have several equilibria
    and they are all valid answers.
    """
    dists = [np.abs(x - ex).sum() + np.abs(y - ey).sum() for ex, ey in equilibria]
    k = int(np.argmin(dists))
    return float(dists[k]), k
