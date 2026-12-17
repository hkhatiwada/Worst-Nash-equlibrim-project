# Random common-interest games and their pure Nash equilibria.
#
# A game has n players, each with k actions. All players get the same payoff W(a),
# so we store the game as one numpy array W with n axes of length k.

import itertools

import numpy as np


# payoff distributions we use (name -> parameters)
DISTRIBUTIONS = {
    "uniform": {"low": 0.0, "high": 1.0},
    "beta": {"a": 2.0, "b": 2.0},
    "exponential": {"scale": 1.0},
    "twovalue": {"low": 0.0, "high": 1.0, "p_high": 0.5},       # 0/1 payoffs, p = 0.5
    "twovalue_rare": {"low": 0.0, "high": 1.0, "p_high": 0.1},  # 0/1 payoffs, p = 0.1
}

CONTINUOUS = ["uniform", "beta", "exponential"]
TWO_VALUE = ["twovalue", "twovalue_rare"]


def make_game(n, k, dist, rng):
    """Random payoff array of shape (k, k, ..., k) with n axes."""
    shape = (k,) * n
    p = DISTRIBUTIONS[dist]

    if dist == "uniform":
        W = rng.uniform(p["low"], p["high"], size=shape)
    elif dist == "beta":
        W = rng.beta(p["a"], p["b"], size=shape)
    elif dist == "exponential":
        W = rng.exponential(p["scale"], size=shape)
    elif dist in TWO_VALUE:
        # each profile is "high" with prob p_high, otherwise "low"
        high = rng.random(size=shape) < p["p_high"]
        W = np.where(high, float(p["high"]), float(p["low"]))
    else:
        raise ValueError("unknown distribution: " + dist)

    # the ratios only make sense for payoffs >= 0
    if not np.all(np.isfinite(W)) or not np.all(W >= 0):
        raise ValueError("payoffs must be non-negative")
    return W


def find_nash(W):
    """True/False array, True where the profile is a pure NE.

    A profile is a NE if no player can do strictly better by changing only their
    own action. Since everyone has the same payoff, player i's best deviation is
    just the max of W along axis i.
    """
    is_ne = np.ones(W.shape, dtype=bool)
    for i in range(W.ndim):
        best_dev = W.max(axis=i, keepdims=True)
        is_ne &= W >= best_dev   # >= so that ties don't break an equilibrium
    return is_ne


def find_nash_slow(W):
    """Same as find_nash but checks every profile and every deviation one by one.
    Only used in the tests to make sure find_nash that is ritten above is right."""
    is_ne = np.zeros(W.shape, dtype=bool)
    for a in itertools.product(*[range(s) for s in W.shape]):
        ok = True
        for i in range(W.ndim):
            for b in range(W.shape[i]):
                a2 = list(a)
                a2[i] = b
                if W[tuple(a2)] > W[a]:
                    ok = False
        is_ne[a] = ok
    return is_ne


def game_stats(W):
    """nmbers we record for one game."""
    is_ne = find_nash(W)
    ne_vals = W[is_ne]   # never empty, the best profile is always a NE
    worst_ne = float(ne_vals.min())
    best = float(W.max())
    avg = float(W.mean())

    # if every payoff is 0 (can happen with 0/1 payoffs) all profiles are optimal,
    # so we set both ratios to 1 instead of dividing 0 by 0
    ratio = worst_ne / best if best > 0 else 1.0
    ratio_avg = worst_ne / avg if avg > 0 else 1.0

    return {
        "ratio": ratio,             # worst NE / best payoff
        "count": int(is_ne.sum()),  # number of pure NE
        "best": best,
        "worst_ne": worst_ne,
        "mean_ne": float(ne_vals.mean()),
        "average": avg,             # mean payoff over all profiles
        "ratio_to_avg": ratio_avg,  # worst NE / average payoff
    }


# ---- formulas for the expected number of pure NE ----
# ---- two formulas one for other payoffs and another for the 0/1 payoffs with p 0.1 and 0.5 ----


def expected_ne_continuous(n, k):
    # Proposition 1: k^n / (1 + n(k-1))
    return k**n / (1 + n * (k - 1))


def expected_ne_two_value(n, k, p):
    # Proposition 2: k^n * (p + (1-p)^(1 + n(k-1)))
    return k**n * (p + (1 - p) ** (1 + n * (k - 1)))


def expected_ne(n, k, dist):
    if dist in CONTINUOUS:
        return expected_ne_continuous(n, k)
    if dist in TWO_VALUE:
        return expected_ne_two_value(n, k, DISTRIBUTIONS[dist]["p_high"])
    return float("nan")
