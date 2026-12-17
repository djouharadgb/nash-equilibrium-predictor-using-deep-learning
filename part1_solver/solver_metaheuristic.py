"""solver_metaheuristic.py -- Method 2: regret objective + population-based metaheuristics.

Search space : v in [LO, HI]^(m+n)   (first m genes -> x, last n genes -> y)
Decoding     : negative genes are clipped to 0 (so EXACT zeros are reachable), each block
               is normalised to sum 1 (uniform if the block is all zero).
Objective    : exploitability  r1 + r2  (>= 0, equal to 0 exactly at a Nash equilibrium).
Every method gets the same budget of objective evaluations.
"""
import numpy as np
from nash_common import regret_batch, max_regret, polish

LO, HI = -0.5, 1.0


def decode(V, m, n):
    Wx = np.maximum(V[:, :m], 0.0)
    Wy = np.maximum(V[:, m:], 0.0)
    sx = Wx.sum(axis=1, keepdims=True)
    sy = Wy.sum(axis=1, keepdims=True)
    X = np.where(sx > 0, Wx / np.where(sx > 0, sx, 1.0), 1.0 / m)
    Y = np.where(sy > 0, Wy / np.where(sy > 0, sy, 1.0), 1.0 / n)
    return X, Y


def objective(V, A, B):
    m, n = A.shape
    X, Y = decode(V, m, n)
    return regret_batch(A, B, X, Y)


# ---------------------------------------------------------------- Differential evolution
def differential_evolution(A, B, rng, budget=20000, pop=None, F=0.6, CR=0.9, tol=1e-10):
    m, n = A.shape
    d = m + n
    P = pop or int(np.clip(8 * d, 20, 150))
    V = rng.uniform(LO, HI, size=(P, d))
    f = objective(V, A, B)
    evals, hist = P, []
    idx = np.arange(P)
    while evals + P <= budget and f.min() > tol:
        r = rng.random((P, P))
        r[idx, idx] = 2.0                               # never pick the target itself
        a, b, c = r.argsort(axis=1)[:, :3].T
        mutant = V[a] + F * (V[b] - V[c])
        cross = rng.random((P, d)) < CR
        cross[idx, rng.integers(0, d, P)] = True        # at least one gene from the mutant
        U = np.clip(np.where(cross, mutant, V), LO, HI)
        fu = objective(U, A, B)
        evals += P
        better = fu <= f
        V[better], f[better] = U[better], fu[better]
        hist.append(f.min())
    best = V[f.argmin()][None, :]
    X, Y = decode(best, m, n)
    return X[0], Y[0], np.array(hist)


# ---------------------------------------------------------------- Particle swarm
def particle_swarm(A, B, rng, budget=20000, pop=None, w=0.72, c1=1.49, c2=1.49, tol=1e-10):
    m, n = A.shape
    d = m + n
    P = pop or int(np.clip(6 * d, 20, 100))
    pos = rng.uniform(LO, HI, size=(P, d))
    vel = rng.uniform(-0.25, 0.25, size=(P, d))
    f = objective(pos, A, B)
    pbest, pbest_f = pos.copy(), f.copy()
    g = pbest[pbest_f.argmin()].copy()
    evals, hist = P, []
    while evals + P <= budget and pbest_f.min() > tol:
        r1, r2 = rng.random((P, d)), rng.random((P, d))
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (g - pos)
        vel = np.clip(vel, -0.5, 0.5)
        pos = np.clip(pos + vel, LO, HI)
        f = objective(pos, A, B)
        evals += P
        imp = f < pbest_f
        pbest[imp], pbest_f[imp] = pos[imp], f[imp]
        g = pbest[pbest_f.argmin()].copy()
        hist.append(pbest_f.min())
    X, Y = decode(g[None, :], m, n)
    return X[0], Y[0], np.array(hist)


def make_solver(method="de", budget=20000, restarts=1, do_polish=False, **kw):
    fn = {"de": differential_evolution, "pso": particle_swarm}[method]

    def solver(A, B, rng):
        best, best_reg = None, np.inf
        for _ in range(restarts):
            x, y, _ = fn(A, B, rng, budget=budget // restarts, **kw)
            if do_polish:
                x, y = polish(A, B, x, y)
            reg = max_regret(A, B, x, y)
            if reg < best_reg:
                best, best_reg = (x, y), reg
            if best_reg < 1e-10:
                break
        return best
    return solver
