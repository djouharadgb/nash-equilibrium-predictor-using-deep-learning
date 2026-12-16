"""
common/games.py
---------------
Creating bimatrix games (A, B).

A game is two matrices of the same shape (m, n):
  - A[i, j] = payoff of the ROW player when row i and column j are played
  - B[i, j] = payoff of the COLUMN player for the same pair

This module only creates games. Computing equilibria is in equilibrium.py.
"""
import numpy as np


def random_game(m, n, rng=None, low=-1.0, high=1.0):
    """Random game of size m x n with payoffs drawn uniformly from [low, high].

    Continuous random payoffs make the game "nondegenerate" with probability 1,
    so it has a finite, odd number of Nash equilibria (which matters for nashpy).
    """
    rng = np.random.default_rng(rng)
    A = rng.uniform(low, high, size=(m, n))
    B = rng.uniform(low, high, size=(m, n))
    return A, B


def random_size(min_size=2, max_size=6, rng=None):
    """Draws a random size (m, n), with m and n chosen independently."""
    rng = np.random.default_rng(rng)
    m = int(rng.integers(min_size, max_size + 1))
    n = int(rng.integers(min_size, max_size + 1))
    return m, n


def normalize_game(A, B):
    """Rescales payoffs to [-1, 1] (one shared factor for A and B).

    Multiplying every payoff by a positive constant does not change the Nash
    equilibria, so this rescaling loses nothing. It keeps the network inputs
    on the same scale as the random games.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    scale = max(np.abs(A).max(), np.abs(B).max(), 1e-12)
    return A / scale, B / scale


# ---------------------------------------------------------------------------
# Classic games (sanity checks: we know their equilibria by heart)
# ---------------------------------------------------------------------------
def classic_games():
    """Dictionary name -> (A, B) of well-known games, normalized to [-1, 1]."""
    games = {
        # Unique equilibrium: (Defect, Defect) -> pure strategy
        "prisoners_dilemma": (
            [[-1, -3], [0, -2]],
            [[-1, 0], [-3, -2]],
        ),
        # Zero-sum, unique mixed equilibrium x = y = (1/2, 1/2)
        "matching_pennies": (
            [[1, -1], [-1, 1]],
            [[-1, 1], [1, -1]],
        ),
        # Two pure equilibria + one mixed equilibrium
        "battle_of_sexes": (
            [[3, 0], [0, 2]],
            [[2, 0], [0, 3]],
        ),
        # Two pure equilibria (both swerve/straight combos) + one mixed
        "chicken": (
            [[0, -1], [1, -10]],
            [[0, 1], [-1, -10]],
        ),
        # Stag hunt: two pure equilibria + one mixed
        "stag_hunt": (
            [[4, 0], [3, 3]],
            [[4, 3], [0, 3]],
        ),
        # Rock-paper-scissors (3x3): unique equilibrium (1/3, 1/3, 1/3)
        "rock_paper_scissors": (
            [[0, -1, 1], [1, 0, -1], [-1, 1, 0]],
            [[0, 1, -1], [-1, 0, 1], [1, -1, 0]],
        ),
    }
    return {name: normalize_game(A, B) for name, (A, B) in games.items()}
