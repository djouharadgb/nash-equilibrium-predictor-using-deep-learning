"""nash_common.py -- shared tools for the Nash-equilibrium project (Part I).

Conventions
-----------
* Row player has payoff matrix A (m x n), column player has B (m x n).
* x in simplex(m) is the row player's mixed strategy, y in simplex(n) the column player's.
* Expected payoffs: row player  x^T A y,  column player  x^T B y.
* Every game is stored NORMALISED (each matrix affinely rescaled to [0, 1]).
  Nash equilibria are invariant under positive scaling + shifting of each
  player's payoffs, so this changes nothing, and regrets become comparable
  across games.
"""
import itertools
import math
import time
from functools import partial

import numpy as np


# ======================================================================
# 1. Simplex utilities
# ======================================================================
def simplex_theta(v):
    """Return theta such that sum(max(v - theta, 0)) == 1 (sort-based)."""
    v = np.asarray(v, dtype=float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    ind = np.arange(1, v.size + 1)
    cond = u - css / ind > 0
    k = ind[cond][-1]
    return css[cond][-1] / k


def project_simplex(v):
    """Euclidean projection of v onto the probability simplex."""
    v = np.asarray(v, dtype=float)
    return np.maximum(v - simplex_theta(v), 0.0)


def random_simplex(n, rng):
    return rng.dirichlet(np.ones(n))


def is_distribution(p, tol=1e-8):
    p = np.asarray(p)
    return bool(np.all(np.isfinite(p)) and p.min() >= -tol and abs(p.sum() - 1) <= 1e-6)


# ======================================================================
# 2. The verifier: regret / exploitability
# ======================================================================
def regrets(A, B, x, y):
    """(r1, r2): how much each player could gain by switching to a best pure reply."""
    Ay = A @ y
    xB = x @ B
    return float(Ay.max() - x @ Ay), float(xB.max() - xB @ y)


def max_regret(A, B, x, y):
    """epsilon such that (x, y) is an epsilon-Nash equilibrium. 0 <=> exact Nash."""
    return max(regrets(A, B, x, y))


def exploitability(A, B, x, y):
    """Sum of both regrets (a smoother-to-optimise scalar than the max)."""
    return sum(regrets(A, B, x, y))


def regret_batch(A, B, X, Y):
    """Vectorised exploitability for a population. X: (P, m), Y: (P, n) -> (P,)."""
    AY = Y @ A.T      # (P, m): row-player payoff of each pure row against y_p
    XB = X @ B        # (P, n): column-player payoff of each pure column against x_p
    r1 = AY.max(axis=1) - (X * AY).sum(axis=1)
    r2 = XB.max(axis=1) - (Y * XB).sum(axis=1)
    return r1 + r2


def normalize_game(A, B):
    """Affinely rescale each payoff matrix to [0, 1] (Nash equilibria unchanged)."""
    def f(M):
        lo, hi = M.min(), M.max()
        return (M - lo) / (hi - lo) if hi > lo else np.zeros_like(M)
    return f(np.asarray(A, float)), f(np.asarray(B, float))


def pure_nash_cells(A, B, tol=1e-12):
    """List of pure-strategy Nash equilibria (i, j)."""
    mask = (A >= A.max(axis=0, keepdims=True) - tol) & (B >= B.max(axis=1, keepdims=True) - tol)
    return [(int(i), int(j)) for i, j in np.argwhere(mask)]


def has_pure_nash(A, B, tol=1e-12):
    return len(pure_nash_cells(A, B, tol)) > 0


# ======================================================================
# 3. Classical games with known equilibria (used for validation, not for benchmarking)
# ======================================================================
def _eq(x, y):
    return np.array(x, float), np.array(y, float)


def known_games():
    """name -> dict(A, B, known_eq=[(x, y), ...]).  known_eq lists known equilibria
    (not claimed to be exhaustive for every game)."""
    G = {}
    A = np.array([[1, -1], [-1, 1]], float)
    G["Matching Pennies"] = dict(A=A, B=-A, known_eq=[_eq([.5, .5], [.5, .5])])
    A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)
    G["Rock-Paper-Scissors"] = dict(A=A, B=-A, known_eq=[_eq([1/3]*3, [1/3]*3)])
    G["Battle of the Sexes"] = dict(
        A=np.array([[2, 0], [0, 1]], float), B=np.array([[1, 0], [0, 2]], float),
        known_eq=[_eq([1, 0], [1, 0]), _eq([0, 1], [0, 1]), _eq([2/3, 1/3], [1/3, 2/3])])
    A = np.array([[3, 0], [5, 1]], float)
    G["Prisoner's Dilemma"] = dict(A=A, B=A.T.copy(), known_eq=[_eq([0, 1], [0, 1])])
    A = np.array([[0, -1], [1, -10]], float)
    G["Chicken"] = dict(A=A, B=A.T.copy(),
                        known_eq=[_eq([0, 1], [1, 0]), _eq([1, 0], [0, 1]), _eq([.9, .1], [.9, .1])])
    I = np.eye(2)
    G["Pure coordination 2x2"] = dict(A=I, B=I.copy(),
                                      known_eq=[_eq([1, 0], [1, 0]), _eq([0, 1], [0, 1]), _eq([.5, .5], [.5, .5])])
    G["Shapley 3x3"] = dict(A=np.eye(3), B=np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float),
                            known_eq=[_eq([1/3]*3, [1/3]*3)])
    for g in G.values():           # keep raw payoffs; normalise only on request
        g["A"], g["B"] = np.asarray(g["A"], float), np.asarray(g["B"], float)
    return G


# ======================================================================
# 4. Game generators ("families")
# ======================================================================
def random_game(m, n, rng):
    """i.i.d. uniform payoffs (GAMUT's 'RandomGame' is of this kind)."""
    return normalize_game(rng.uniform(size=(m, n)), rng.uniform(size=(m, n)))


def zero_sum_game(m, n, rng):
    A = rng.uniform(size=(m, n))
    return normalize_game(A, -A)


def covariant_game(m, n, rng, r=0.0):
    """Payoff pairs are correlated Gaussians with correlation r in [-1, 1].
    r<0 -> conflict (close to zero-sum, many mixed equilibria); r>0 -> cooperation."""
    A = rng.normal(size=(m, n))
    B = r * A + math.sqrt(max(1 - r * r, 0.0)) * rng.normal(size=(m, n))
    return normalize_game(A, B)


def coordination_game(m, n, rng):
    """Random game with a boosted diagonal -> many PURE equilibria (an 'easy' family)."""
    A, B = rng.uniform(size=(m, n)), rng.uniform(size=(m, n))
    d = min(m, n)
    A[np.arange(d), np.arange(d)] += 1.0
    B[np.arange(d), np.arange(d)] += 1.0
    return normalize_game(A, B)


def planted_game(m, n, rng, support_size=None, margin=0.15, min_prob=0.05, spread=0.3):
    """Build a game in which a CHOSEN mixed pair (x*, y*) is a Nash equilibrium.

    Key fact used: the row player's expected payoff vector is A @ y*, and adding a
    constant c_i to row i of A shifts (A @ y*)_i by exactly c_i (because sum(y*) = 1).
    So we can set (A y*)_i to ANY target we like, independently for every row (and the
    same trick with columns for B and x*).  Targets: equal on the support (indifference),
    strictly lower off the support (by at least `margin`).

    Returns a dict with normalised A, B, the planted x, y and the supports S, T.
    Note: the planted pair is *an* equilibrium, not necessarily the only one.
    """
    k = support_size if support_size is not None else int(rng.integers(2, min(m, n) + 1))
    k = max(1, min(k, m, n))
    if k * min_prob >= 1:
        raise ValueError("min_prob too large for this support size")
    S = np.sort(rng.choice(m, k, replace=False))
    T = np.sort(rng.choice(n, k, replace=False))
    x = np.zeros(m)
    y = np.zeros(n)
    x[S] = min_prob + (1 - k * min_prob) * rng.dirichlet(np.ones(k))
    y[T] = min_prob + (1 - k * min_prob) * rng.dirichlet(np.ones(k))

    A = rng.uniform(size=(m, n))
    B = rng.uniform(size=(m, n))

    c = rng.uniform(0.4, 0.8)
    tgt_rows = np.full(m, c)
    off = np.setdiff1d(np.arange(m), S)
    tgt_rows[off] = c - margin - rng.uniform(0, spread, size=off.size)
    A = A + (tgt_rows - A @ y)[:, None]

    d = rng.uniform(0.4, 0.8)
    tgt_cols = np.full(n, d)
    offc = np.setdiff1d(np.arange(n), T)
    tgt_cols[offc] = d - margin - rng.uniform(0, spread, size=offc.size)
    B = B + (tgt_cols - x @ B)[None, :]

    A, B = normalize_game(A, B)
    return dict(A=A, B=B, x=x, y=y, S=S, T=T)


def planted_family(m, n, rng, **kw):
    g = planted_game(m, n, rng, **kw)
    return g["A"], g["B"]


FAMILIES = {
    "random": random_game,
    "zero_sum": zero_sum_game,
    "covariant_neg": partial(covariant_game, r=-0.7),
    "covariant_pos": partial(covariant_game, r=0.7),
    "coordination": coordination_game,
    "planted": planted_family,
}


def make_suite(family, m, n, n_games, seed=0, mixed_only=False, max_attempts=100000):
    """List of games (dicts with normalised A, B).  mixed_only=True rejects games that
    have any pure-strategy Nash equilibrium (those flatter solvers: see GAMUT discussion)."""
    rng = np.random.default_rng(seed)
    games, attempts = [], 0
    while len(games) < n_games:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"could not build {n_games} games of family {family!r} "
                               f"({m}x{n}, mixed_only={mixed_only})")
        extra = {}
        if family == "planted":
            g = planted_game(m, n, rng)
            A, B = g["A"], g["B"]
            extra = dict(planted=(g["x"], g["y"]))
        else:
            A, B = FAMILIES[family](m, n, rng)
        if mixed_only and has_pure_nash(A, B):
            continue
        games.append(dict(A=A, B=B, m=m, n=n, family=family, **extra))
    return games


# ======================================================================
# 5. Oracle for SMALL games: exact support enumeration (equal-size supports)
#    -> use it to COUNT equilibria and to check solvers; it is not a competitor.
# ======================================================================
def _solve_indiff(M):
    """Solve  M z = v * 1,  sum(z) = 1  for (z, v), M square (k x k). None if singular."""
    k = M.shape[0]
    K = np.zeros((k + 1, k + 1))
    K[:k, :k] = M
    K[:k, k] = -1.0
    K[k, :k] = 1.0
    rhs = np.zeros(k + 1)
    rhs[k] = 1.0
    try:
        sol = np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(sol)):
        return None
    return sol[:k], sol[k]


def try_support(A, B, S, T, tol=1e-9):
    """Exact test of one candidate support pair (|S| == |T|).
    Returns (x, y) if it carries a Nash equilibrium, else None."""
    S, T = list(S), list(T)
    m, n = A.shape
    r1 = _solve_indiff(A[np.ix_(S, T)])          # y_T, v1 : row player indifferent over S
    r2 = _solve_indiff(B[np.ix_(S, T)].T)        # x_S, v2 : column player indifferent over T
    if r1 is None or r2 is None:
        return None
    yT, v1 = r1
    xS, v2 = r2
    if yT.min() < -tol or xS.min() < -tol:
        return None
    x = np.zeros(m); y = np.zeros(n)
    x[S] = np.maximum(xS, 0); y[T] = np.maximum(yT, 0)
    x /= x.sum(); y /= y.sum()
    if (A @ y).max() > v1 + tol or (x @ B).max() > v2 + tol:     # off-support deviations
        return None
    return x, y


def all_equilibria_small(A, B, tol=1e-9, max_k=None):
    """All equilibria with equal-size supports (= all of them for nondegenerate games).
    Cost ~ sum_k C(m,k)*C(n,k): keep m, n <= 6 or so."""
    m, n = A.shape
    K = min(m, n) if max_k is None else min(max_k, m, n)
    found, seen = [], set()
    for k in range(1, K + 1):
        for S in itertools.combinations(range(m), k):
            for T in itertools.combinations(range(n), k):
                res = try_support(A, B, S, T, tol)
                if res is None:
                    continue
                key = tuple(np.round(np.concatenate(res), 6))
                if key not in seen:
                    seen.add(key)
                    found.append(res)
    return found


# ======================================================================
# 5b. Hybrid helper: exact local polish of an approximate solution
# ======================================================================
def polish(A, B, x, y, thr=1e-3):
    """Read the support off the approximate solution and solve the indifference equations
    exactly on it (equalising the two support sizes if needed). Keep it only if it improves."""
    S = np.where(x > thr)[0]
    T = np.where(y > thr)[0]
    if len(S) == 0 or len(T) == 0:
        return x, y
    cands = []
    k = min(len(S), len(T))
    S_small = S[np.argsort(-x[S])[:k]]
    T_small = T[np.argsort(-y[T])[:k]]
    cands.append((np.sort(S_small), np.sort(T_small)))
    best, best_reg = (x, y), max_regret(A, B, x, y)
    for S_, T_ in cands:
        res = try_support(A, B, S_, T_, tol=1e-7)
        if res is not None:
            reg = max_regret(A, B, *res)
            if reg < best_reg:
                best, best_reg = res, reg
    return best


# ======================================================================
# 6. Benchmark harness (same games, same seeds, same metric for every solver)
# ======================================================================
def run_benchmark(solvers, games, tol=1e-6, seed=0):
    """solvers: dict name -> f(A, B, rng) -> (x, y).  Returns a pandas DataFrame."""
    import pandas as pd
    rows = []
    for name, solver in solvers.items():
        for gi, g in enumerate(games):
            rng = np.random.default_rng(seed * 100003 + gi)
            t0 = time.perf_counter()
            try:
                x, y = solver(g["A"], g["B"], rng)
                ok = is_distribution(x) and is_distribution(y)
            except Exception as e:           # a crashing solver counts as a failure
                x = y = None
                ok = False
            dt = time.perf_counter() - t0
            reg = max_regret(g["A"], g["B"], x, y) if ok else np.inf
            rows.append(dict(method=name, game=gi, family=g["family"], m=g["m"], n=g["n"],
                             regret=reg, solved=bool(reg <= tol), time=dt))
    return pd.DataFrame(rows)


def summarize(df, by=("method", "family", "m", "n")):
    return (df.groupby(list(by))
              .agg(success=("solved", "mean"), median_regret=("regret", "median"),
                   median_time=("time", "median"), n_games=("solved", "size"))
              .reset_index())
