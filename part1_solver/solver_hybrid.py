"""solver_hybrid.py -- better polish step and optimisation-guided support search.

Needs nash_common, solver_metaheuristic and solver_ms (notebooks 00, 02, 03).

1. polish_plus : several readings of the support + active-set repair + one-swap neighbours.
2. guided_search : visit support pairs from the most to the least plausible according to an
   approximate solution; each pair is verified by solving the indifference equations exactly.
3. make_hybrid_solver : optimiser proposes, exact solve verifies, new restart if it fails.
"""
import heapq
import itertools
import time

import numpy as np

from nash_common import try_support, max_regret, random_simplex, polish
from solver_ms import projected_gradient
from solver_metaheuristic import differential_evolution

DONE = 1e-9


def scores(A, B, x, y, tau=0.02):
    """How plausible is each strategy in the support? A strategy is plausible if it has
    probability in the approximate solution OR is close to a best reply to it."""
    gx = (A @ y).max() - A @ y
    gy = (x @ B).max() - x @ B
    return x + 0.5 * np.exp(-gx / tau), y + 0.5 * np.exp(-gy / tau)


def _top(score, k):
    return tuple(sorted(int(i) for i in np.argsort(-score, kind="stable")[:k]))


def _solve_raw(A, B, S, T):
    """Indifference solutions WITHOUT sign or best-reply checks (used by the repair loop)."""
    k = len(S)
    out = []
    for M in (B[np.ix_(S, T)].T, A[np.ix_(S, T)]):      # -> x_S, then y_T
        K = np.zeros((k + 1, k + 1))
        K[:k, :k], K[:k, k], K[k, :k] = M, -1.0, 1.0
        rhs = np.zeros(k + 1)
        rhs[k] = 1.0
        try:
            out.append(np.linalg.solve(K, rhs))
        except np.linalg.LinAlgError:
            return None
    return out


def active_set(A, B, S, T, max_iter=30):
    """Repair a support: drop negative probabilities, add violated best replies."""
    m, n = A.shape
    S, T = list(S), list(T)
    seen = set()
    for _ in range(max_iter):
        key = (tuple(sorted(S)), tuple(sorted(T)))
        if key in seen or not S or len(S) != len(T):
            return None
        seen.add(key)
        res = try_support(A, B, S, T, tol=1e-9)
        if res is not None:
            return res
        raw = _solve_raw(A, B, S, T)
        if raw is None:
            return None
        xs, ys = raw[0][:-1], raw[1][:-1]
        if xs.min() < -1e-9 or ys.min() < -1e-9:       # drop one strategy on each side
            if len(S) == 1:
                return None
            del S[int(np.argmin(xs))]
            del T[int(np.argmin(ys))]
        else:                                          # add the two most profitable deviations
            x, y = np.zeros(m), np.zeros(n)
            x[S], y[T] = np.maximum(xs, 0), np.maximum(ys, 0)
            out_r = [i for i in range(m) if i not in S]
            out_c = [j for j in range(n) if j not in T]
            if not out_r or not out_c:
                return None
            Ay, xB = A @ y, x @ B
            S.append(max(out_r, key=lambda i: Ay[i]))
            T.append(max(out_c, key=lambda j: xB[j]))
    return None


def polish_plus(A, B, x, y, thresholds=(1e-6, 1e-4, 1e-3, 1e-2, 0.05), neighbours=True):
    """Never returns something worse than its input."""
    m, n = A.shape
    best, best_reg = (x, y), max_regret(A, B, x, y)
    sx, sy = scores(A, B, x, y)
    K = min(m, n)
    cands = []
    for thr in thresholds:                             # several readings of the support
        a, b = int((x > thr).sum()), int((y > thr).sum())
        for k in {min(a, b), min(max(a, b), K)}:       # equalise downwards AND upwards
            if k > 0:
                cands.append((_top(sx, k), _top(sy, k)))
                cands.append((_top(x, k), _top(y, k)))
    cands = list(dict.fromkeys(cands))

    def keep(res):
        nonlocal best, best_reg
        if res is not None:
            reg = max_regret(A, B, *res)
            if reg < best_reg:
                best, best_reg = res, reg
        return best_reg <= DONE

    for S, T in cands:
        if keep(active_set(A, B, S, T)):
            return best
    if neighbours:                                     # swap one row and/or one column
        for S, T in cands:
            rows = [S] + [tuple(sorted(set(S) - {i} | {j})) for i in S for j in range(m) if j not in S]
            cols = [T] + [tuple(sorted(set(T) - {i} | {j})) for i in T for j in range(n) if j not in T]
            for S2, T2 in itertools.product(rows, cols):
                if keep(try_support(A, B, S2, T2)):
                    return best
    return best


def _ranked(score, k):
    """All subsets of size k, most plausible first, with their log-plausibility."""
    p = np.clip(score / (score.max() + 1e-12), 1e-4, 1 - 1e-4)
    logit = np.log(p / (1 - p))
    combos = np.array(list(itertools.combinations(range(score.size), k)))
    vals = logit[combos].sum(axis=1) + np.log(1 - p).sum()
    order = np.argsort(-vals, kind="stable")
    return combos[order], vals[order]


def guided_search(A, B, x, y, max_tries=3000, time_limit=None):
    """Best-first search over equal-size support pairs. Complete if max_tries is unlimited."""
    m, n = A.shape
    sx, sy = scores(A, B, x, y)
    lists, heap, seen = {}, [], set()
    for k in range(1, min(m, n) + 1):
        lists[k] = (_ranked(sx, k), _ranked(sy, k))
        (_, va), (_, vb) = lists[k]
        heapq.heappush(heap, (-(va[0] + vb[0]), k, 0, 0))
        seen.add((k, 0, 0))
    t0 = time.perf_counter()
    for _ in range(max_tries):
        if not heap or (time_limit and time.perf_counter() - t0 > time_limit):
            break
        _, k, a, b = heapq.heappop(heap)
        (ca, va), (cb, vb) = lists[k]
        res = try_support(A, B, ca[a], cb[b])
        if res is not None:
            return res
        for a2, b2 in ((a + 1, b), (a, b + 1)):
            if a2 < len(va) and b2 < len(vb) and (k, a2, b2) not in seen:
                seen.add((k, a2, b2))
                heapq.heappush(heap, (-(va[a2] + vb[b2]), k, a2, b2))
    return None


def propose_ms(A, B, rng, rhos=(10, 50, 250, 1000), iters=400):
    x, y = random_simplex(A.shape[0], rng), random_simplex(A.shape[1], rng)
    for rho in rhos:
        x, y = projected_gradient(A, B, x, y, rho, iters)
    return x, y


def propose_de(A, B, rng, budget=20000):
    x, y, _ = differential_evolution(A, B, rng, budget=budget)
    return x, y


def make_hybrid_solver(proposer="ms", restarts=5, max_tries=3000, do_polish=True,
                       do_search=True, time_limit=10.0):
    propose = {"ms": propose_ms, "de": propose_de}[proposer]

    def solver(A, B, rng):
        t0 = time.perf_counter()
        best, best_reg = None, np.inf
        for _ in range(restarts):
            x, y = propose(A, B, rng)
            if do_polish:
                x, y = polish_plus(A, B, x, y)
            if do_search and max_regret(A, B, x, y) > DONE:
                res = guided_search(A, B, x, y, max_tries=max_tries)
                if res is not None:
                    x, y = res
            reg = max_regret(A, B, x, y)
            if reg < best_reg:
                best, best_reg = (x, y), reg
            if best_reg <= DONE or time.perf_counter() - t0 > time_limit:
                break
        return best
    return solver
