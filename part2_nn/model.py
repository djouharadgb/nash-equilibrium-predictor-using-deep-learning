"""
part2_nn/model.py
-----------------
Two models that take a game (A, B) and output mixed strategies (x, y).

1. EquivariantNashNet (main model)
   - Works for ANY size m x n (same weights for 2x2 and 8x8).
   - Permutation-equivariant: permuting the rows of the game permutes x the
     same way (same for columns / y). The order of actions has no meaning,
     so the network respects that by construction.
   - Each cell (i, j) has a hidden vector h_ij. A layer updates it using:
       h_ij itself, the mean of its row, the mean of its column, the global mean.

2. FlatMLP (baseline)
   - Pads every game to 8x8, flattens (128 numbers), plain MLP.
   - Does not know the symmetry and CANNOT handle sizes > 8.

Both are called as:  x, y = model(G, row_mask, col_mask)
    G (Bt, M, N, 2), row_mask (Bt, M), col_mask (Bt, N)  -> see dataset.py
    x (Bt, M), y (Bt, N): probabilities, exactly 0 on padded actions, sum to 1.
"""
import torch
import torch.nn as nn


def masked_softmax(logits, mask):
    """Softmax that gives probability 0 to padded (non-existent) actions."""
    logits = logits.masked_fill(~mask, float("-inf"))
    return torch.softmax(logits, dim=-1)


def masked_mean(h, mask, dim):
    """Mean of h over `dim`, counting only the real cells.
    h (..., d), mask broadcastable to h[..., 0]."""
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(dim=dim) / m.sum(dim=dim).clamp(min=1.0)


def mlp(d_in, d_hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


class EquivariantLayer(nn.Module):
    """One message-passing layer over the cells of the game matrix."""

    def __init__(self, d):
        super().__init__()
        self.update = mlp(4 * d, 2 * d, d)  # shared by ALL cells
        self.norm = nn.LayerNorm(d)

    def forward(self, h, cell_mask):
        # h (Bt, M, N, d), cell_mask (Bt, M, N)
        M, N = h.shape[1], h.shape[2]
        row = masked_mean(h, cell_mask, dim=2)              # (Bt, M, d)  mean over columns
        col = masked_mean(h, cell_mask, dim=1)              # (Bt, N, d)  mean over rows
        glob = masked_mean(row, cell_mask.any(2), dim=1)    # (Bt, d)     whole game
        feats = torch.cat([
            h,
            row[:, :, None, :].expand(-1, -1, N, -1),
            col[:, None, :, :].expand(-1, M, -1, -1),
            glob[:, None, None, :].expand(-1, M, N, -1),
        ], dim=-1)
        h = self.norm(h + self.update(feats))               # residual + LayerNorm
        return h * cell_mask.unsqueeze(-1)                  # keep padding at 0


class EquivariantNashNet(nn.Module):
    def __init__(self, d=64, n_layers=5):
        super().__init__()
        self.embed = nn.Linear(2, d)                         # (a_ij, b_ij) -> h_ij
        self.layers = nn.ModuleList([EquivariantLayer(d) for _ in range(n_layers)])
        self.row_head = mlp(2 * d, d, 1)                     # score of each row
        self.col_head = mlp(2 * d, d, 1)                     # score of each column

    def forward(self, G, row_mask, col_mask):
        cell_mask = row_mask[:, :, None] & col_mask[:, None, :]   # (Bt, M, N)
        h = self.embed(G) * cell_mask.unsqueeze(-1)
        for layer in self.layers:
            h = layer(h, cell_mask)

        row = masked_mean(h, cell_mask, dim=2)               # (Bt, M, d)
        col = masked_mean(h, cell_mask, dim=1)               # (Bt, N, d)
        glob = masked_mean(row, row_mask, dim=1)             # (Bt, d)
        M, N = row.shape[1], col.shape[1]
        row_logits = self.row_head(torch.cat([row, glob[:, None].expand(-1, M, -1)], -1)).squeeze(-1)
        col_logits = self.col_head(torch.cat([col, glob[:, None].expand(-1, N, -1)], -1)).squeeze(-1)
        return masked_softmax(row_logits, row_mask), masked_softmax(col_logits, col_mask)


class FlatMLP(nn.Module):
    """Baseline: needs games padded to exactly (max_m, max_n) -> make_loaders(pad_to=(8, 8))."""

    def __init__(self, max_m=8, max_n=8, hidden=256, n_layers=3):
        super().__init__()
        self.max_m, self.max_n = max_m, max_n
        d_in = max_m * max_n * 2 + max_m + max_n   # payoffs + which actions exist
        layers, d = [], d_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers.append(nn.Linear(d, max_m + max_n))
        self.net = nn.Sequential(*layers)

    def forward(self, G, row_mask, col_mask):
        if G.shape[1] != self.max_m or G.shape[2] != self.max_n:
            raise ValueError(f"FlatMLP needs games padded to {self.max_m}x{self.max_n}, "
                             f"got {G.shape[1]}x{G.shape[2]} (use pad_to in make_loaders)")
        inp = torch.cat([G.flatten(1), row_mask.float(), col_mask.float()], dim=1)
        out = self.net(inp)
        row_logits, col_logits = out[:, : self.max_m], out[:, self.max_m:]
        return masked_softmax(row_logits, row_mask), masked_softmax(col_logits, col_mask)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
