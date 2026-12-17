"""solver_support.py -- Method 1: support-based indifference equations + least squares.

For a GUESSED support pair (S, T) the equilibrium conditions are
    row player indifferent over S :  A[S,T] @ y_T = v1 * 1 ,  sum(y_T) = 1
    column player indifferent over T:  B[S,T].T @ x_S = v2 * 1 ,  sum(x_S) = 1
Each system is LINEAR in its own unknowns and the two players' systems are decoupled.
What remains hard is the choice of support; we search supports in the order suggested
by Porter-Nudelman-Shoham (small supports first) under a time budget.
"""
import math
import time
import numpy as np
from nash_common import max_regret


# ---------------------------------------------------------------- inner solvers
def indifference_system(M):
    """Matrix K and rhs such that K @ [z; v] = rhs  <=>  M z = v*1 and sum(z) = 1."""
    k = M.shape[0]
    K = np.zeros((k + 1, k + 1))
    K[:k, :k] = M
    K[:k, k] = -1.0
    K[k, :k] = 1.0
    rhs = np.zeros(k + 1)
    rhs[k] = 1.0
    return K, rhs


def solve_direct(K, rhs):
    """Newton / Gauss-Newton step on 0.5*||K z - rhs||^2 : exact in one step (linear residual)."""
    try:
        return np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError:
        return None


def solve_gd(K, rhs, iters=2000, z0=None, tol=1e-12):
    """Plain gradient descent on 0.5*||K z - rhs||^2 (for comparison; slower).
    Returns (z, history of residual norms)."""
    L = np.linalg.norm(K, 2) ** 2          # Lipschitz constant of the gradient
    z = np.zeros(K.shape[1]) if z0 is None else z0.copy()
    hist = []
    for _ in range(iters):
        r = K @ z - rhs
        hist.append(np.linalg.norm(r))
        if hist[-1] < tol:
            break
        z -= (1.0 / L) * (K.T @ r)
    return z, hist


# ---------------------------------------------------------------- one support pair
def candidate_from_support(A, B, S, T, inner="direct", tol=1e-9):
    """Solve both systems for support pair (S, T). Returns (x, y, valid, residual)
    where `valid` means: non-negative, and no profitable deviation outside the support."""
    S, T = list(S), list(T)
    m, n = A.shape
    K1, b1 = indifference_system(A[np.ix_(S, T)])
    K2, b2 = indifference_system(B[np.ix_(S, T)].T)
    if inner == "direct":
        z1, z2 = solve_direct(K1, b1), solve_direct(K2, b2)
    else:
        z1, z2 = solve_gd(K1, b1)[0], solve_gd(K2, b2)[0]
    if z1 is None or z2 is None or not (np.all(np.isfinite(z1)) and np.all(np.isfinite(z2))):
        return None
    k = len(S)
    yT, v1 = z1[:k], z1[k]
    xS, v2 = z2[:k], z2[k]
    res = np.linalg.norm(K1 @ z1 - b1) + np.linalg.norm(K2 @ z2 - b2)
    if yT.min() < -tol or xS.min() < -tol:
        return None
    x = np.zeros(m); y = np.zeros(n)
    x[S] = np.maximum(xS, 0); y[T] = np.maximum(yT, 0)
    if x.sum() <= 0 or y.sum() <= 0:
        return None
    x /= x.sum(); y /= y.sum()
    valid = (A @ y).max() <= v1 + tol and (x @ B).max() <= v2 + tol
    return x, y, valid, res


# ---------------------------------------------------------------- support search
def iter_supports(m, n, rng, max_k=None, enum_limit=200_000):
    """Yield (S, T) with |S| == |T|, smallest sizes first (Porter et al. heuristic).
    Inside a size class the order is random; huge classes are sampled instead of listed."""
    import itertools
    K = min(m, n) if max_k is None else min(max_k, m, n)
    for k in range(1, K + 1):
        total = math.comb(m, k) * math.comb(n, k)
        if total <= enum_limit:
            pairs = [(S, T) for S in itertools.combinations(range(m), k)
                            for T in itertools.combinations(range(n), k)]
            for i in rng.permutation(len(pairs)):
                yield pairs[i]
        else:
            for _ in range(enum_limit):
                yield (tuple(sorted(rng.choice(m, k, replace=False))),
                       tuple(sorted(rng.choice(n, k, replace=False))))


def make_support_solver(time_limit=5.0, max_k=None, inner="direct", tol=1e-9):
    """Return solver(A, B, rng) -> (x, y). Stops at the first valid equilibrium."""
    def solver(A, B, rng):
        m, n = A.shape
        t0 = time.perf_counter()
        best, best_reg = (np.full(m, 1 / m), np.full(n, 1 / n)), np.inf
        for S, T in iter_supports(m, n, rng, max_k):
            if time.perf_counter() - t0 > time_limit:
                break
            out = candidate_from_support(A, B, S, T, inner, tol)
            if out is None:
                continue
            x, y, valid, _ = out
            reg = max_regret(A, B, x, y)
            if reg < best_reg:
                best, best_reg = (x, y), reg
            if valid:
                return x, y
        return best
    return solver
