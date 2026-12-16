"""
part2_nn/losses.py
------------------
Loss functions and evaluation metrics, computed on a whole batch (GPU friendly).

Same quantities as common/equilibrium.py, rewritten in PyTorch so that
they are differentiable and vectorized over the batch.

Three losses, to compare in the training notebook:
  "distance" : distance to the NEAREST known equilibrium (supervised, uses labels)
  "regret"   : Nash gap = regret_row + regret_col (no labels needed!)
  "combined" : distance + lam * regret
"""
import torch

NEG_INF = float("-inf")


def regrets(x, y, G, row_mask, col_mask):
    """Regret of each player, for each game of the batch -> (Bt,), (Bt,).

    regret_row = max_i (A y)_i - x^T A y
    regret_col = max_j (x^T B)_j - x^T B y
    Padded actions are excluded from the max (otherwise their value 0 could count).
    """
    A, B = G[..., 0], G[..., 1]
    Ay = torch.einsum("bmn,bn->bm", A, y)        # payoff of each pure row vs y
    xB = torch.einsum("bm,bmn->bn", x, B)        # payoff of each pure column vs x
    v_row = (x * Ay).sum(-1)                     # x^T A y
    v_col = (xB * y).sum(-1)                     # x^T B y
    best_row = Ay.masked_fill(~row_mask, NEG_INF).amax(-1)
    best_col = xB.masked_fill(~col_mask, NEG_INF).amax(-1)
    return best_row - v_row, best_col - v_col


def nash_gap(x, y, G, row_mask, col_mask):
    r_row, r_col = regrets(x, y, G, row_mask, col_mask)
    return r_row + r_col                          # (Bt,), 0 <=> Nash equilibrium


def distance_to_nearest(x, y, eq_x, eq_y, eq_mask, p=2):
    """Distance from (x, y) to the closest equilibrium of each game -> (Bt,).

    p=2 : squared L2 (smooth, used for training)
    p=1 : L1 (more readable, used for evaluation)
    eq_x (Bt, K, M), eq_mask (Bt, K): padded equilibria are ignored.
    """
    dx = x[:, None, :] - eq_x                     # (Bt, K, M)
    dy = y[:, None, :] - eq_y                     # (Bt, K, N)
    if p == 1:
        d = dx.abs().sum(-1) + dy.abs().sum(-1)
    else:
        d = (dx ** 2).sum(-1) + (dy ** 2).sum(-1)
    d = d.masked_fill(~eq_mask, float("inf"))
    return d.min(dim=1).values                    # nearest equilibrium


def compute_loss(x, y, batch, kind="combined", lam=1.0):
    """Returns (loss scalar to backprop, dict of logged values)."""
    gap = nash_gap(x, y, batch["G"], batch["row_mask"], batch["col_mask"])
    dist = distance_to_nearest(x, y, batch["eq_x"], batch["eq_y"], batch["eq_mask"], p=2)
    if kind == "distance":
        loss = dist.mean()
    elif kind == "regret":
        loss = gap.mean()
    elif kind == "combined":
        loss = dist.mean() + lam * gap.mean()
    else:
        raise ValueError(f"unknown loss kind: {kind}")
    return loss, {"loss": loss.item(), "dist": dist.mean().item(), "gap": gap.mean().item()}


@torch.no_grad()
def evaluate(model, loader, device, eps=(0.01, 0.05)):
    """Evaluation metrics over a whole DataLoader.

    mean_gap      : mean Nash gap (lower = better, 0 = perfect)
    median_gap    : median Nash gap
    mean_dist_l1  : mean L1 distance to the nearest equilibrium
    eps_nash@e    : share of games where gap <= e (an "e-Nash equilibrium")
    Also returns the mean gap per game size, to compare seen vs unseen sizes.
    """
    from .dataset import to_device  # local import to avoid a cycle
    model.eval()
    gaps, dists, sizes = [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        x, y = model(batch["G"], batch["row_mask"], batch["col_mask"])
        gaps.append(nash_gap(x, y, batch["G"], batch["row_mask"], batch["col_mask"]).cpu())
        dists.append(distance_to_nearest(x, y, batch["eq_x"], batch["eq_y"],
                                         batch["eq_mask"], p=1).cpu())
        sizes.append(batch["sizes"].cpu())
    gaps, dists, sizes = torch.cat(gaps), torch.cat(dists), torch.cat(sizes)
    res = {
        "mean_gap": gaps.mean().item(),
        "median_gap": gaps.median().item(),
        "mean_dist_l1": dists.mean().item(),
    }
    for e in eps:
        res[f"eps_nash@{e}"] = (gaps <= e).float().mean().item()
    per_size = {}
    for m, n in sizes.unique(dim=0).tolist():
        sel = (sizes[:, 0] == m) & (sizes[:, 1] == n)
        per_size[f"{m}x{n}"] = gaps[sel].mean().item()
    res["gap_per_size"] = per_size
    return res


def uniform_baseline(batch):
    """Trivial reference: play every action with equal probability.
    The model must do clearly better than this to be useful."""
    x = batch["row_mask"].float()
    y = batch["col_mask"].float()
    return x / x.sum(-1, keepdim=True), y / y.sum(-1, keepdim=True)
