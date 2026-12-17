"""solver_ms.py -- Method 3: Mangasarian-Stone programme + projected (accelerated) gradient.

Mangasarian & Stone (1964): (x, y) is a Nash equilibrium of the bimatrix game (A, B)
iff it is a global minimiser, with optimal value 0, of
    min   p + q - x^T (A + B) y
    s.t.  A y <= p * 1 ,   B^T x <= q * 1 ,   x in simplex(m),  y in simplex(n).
(p, q are the players' equilibrium payoffs.)  The objective is nonconvex (bilinear),
the constraints are linear.

We handle the inequality constraints with a quadratic penalty of weight rho and
eliminate p, q EXACTLY and in closed form:
    p*(v) = argmin_p  p + rho/2 * sum(max(0, v - p)^2)     (v = A y)
which is a 'sparsemax'-type threshold, computed with the same sort-based routine as the
simplex projection.  By the envelope theorem the gradient of the reduced objective is
    d/dy = A^T w1 - (A + B)^T x ,   d/dx = B w2 - (A + B) y ,
with w1 = rho*max(0, A y - p*), w2 = rho*max(0, B^T x - q*)   (both are probability vectors).
For any rho the reduced objective G_rho satisfies  R - 1/rho <= G_rho <= R  where
R = r1 + r2 is the exploitability, so global minimisers have exploitability <= 1/rho.
Hence: increase rho gradually (continuation).
"""
import numpy as np
from nash_common import simplex_theta, project_simplex, max_regret, random_simplex, polish


def smooth_max(v, rho):
    """Return (value, w): value = min_p [p + rho/2 sum max(0, v-p)^2],  w = d value / d v."""
    theta = simplex_theta(rho * v)
    p = theta / rho
    w = np.maximum(rho * v - theta, 0.0)             # sums to 1 by construction
    return p + np.sum(w ** 2) / (2 * rho), w


def reduced_objective(A, B, x, y, rho):
    v1, w1 = smooth_max(A @ y, rho)
    v2, w2 = smooth_max(B.T @ x, rho)
    AB = A + B
    G = v1 + v2 - x @ AB @ y
    gx = B @ w2 - AB @ y
    gy = A.T @ w1 - AB.T @ x
    return G, gx, gy


def projected_gradient(A, B, x, y, rho, iters, momentum=True):
    """Accelerated projected gradient with function-value restart (nonconvex-safe)."""
    L = rho * (np.linalg.norm(A, 2) ** 2 + np.linalg.norm(B, 2) ** 2) + np.linalg.norm(A + B, 2) + 1e-12
    step = 1.0 / L
    xk, yk = x.copy(), y.copy()
    zx, zy = x.copy(), y.copy()
    t = 1.0
    Gk, _, _ = reduced_objective(A, B, xk, yk, rho)
    for _ in range(iters):
        _, gx, gy = reduced_objective(A, B, zx, zy, rho)
        xn = project_simplex(zx - step * gx)
        yn = project_simplex(zy - step * gy)
        Gn, _, _ = reduced_objective(A, B, xn, yn, rho)
        if momentum:
            if Gn > Gk:                               # restart momentum
                t = 1.0
                zx, zy = xk.copy(), yk.copy()
                continue
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
            beta = (t - 1) / tn
            zx = xn + beta * (xn - xk)
            zy = yn + beta * (yn - yk)
            t = tn
        else:
            zx, zy = xn, yn
        xk, yk, Gk = xn, yn, Gn
    return xk, yk


def make_ms_solver(restarts=10, rhos=(10, 50, 250, 1000), iters=400, do_polish=False):
    def solver(A, B, rng):
        m, n = A.shape
        best, best_reg = None, np.inf
        for _ in range(restarts):
            x, y = random_simplex(m, rng), random_simplex(n, rng)
            for rho in rhos:
                x, y = projected_gradient(A, B, x, y, rho, iters)
            if do_polish:
                x, y = polish(A, B, x, y)
            reg = max_regret(A, B, x, y)
            if reg < best_reg:
                best, best_reg = (x, y), reg
            if best_reg < 1e-10:
                break
        return best
    return solver
