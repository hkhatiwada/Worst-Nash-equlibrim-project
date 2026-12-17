# Tests for the simulation code. Run with:  pytest -q

import numpy as np
import pytest

from games import (expected_ne, expected_ne_continuous, expected_ne_two_value,
                   find_nash, find_nash_slow, game_stats, make_game)
from simulate import run_setting, summarize

SEED = 2024


def rng():
    return np.random.default_rng(SEED)


# ---- small games worked out by hand ----

def test_hand_game_two_ne():
    # [[1,0],[0,0]]: NE at (0,0) and (1,1), the tie keeps (1,1) stable
    W = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.array_equal(find_nash(W), np.array([[True, False], [False, True]]))
    s = game_stats(W)
    assert s == {"ratio": 0.0, "count": 2, "best": 1.0, "worst_ne": 0.0, "mean_ne": 0.5,
                 "average": 0.25, "ratio_to_avg": 0.0}


def test_hand_game_positive():
    # [[4,1],[2,3]]: NE are 4 and 3
    s = game_stats(np.array([[4.0, 1.0], [2.0, 3.0]]))
    assert s["count"] == 2
    assert s["ratio"] == pytest.approx(0.75)
    assert s["mean_ne"] == pytest.approx(3.5)
    assert s["average"] == pytest.approx(2.5)
    assert s["ratio_to_avg"] == pytest.approx(1.2)


def test_hand_game_unique_ne():
    # [[3,1],[2,0]]: only (0,0) is a NE
    s = game_stats(np.array([[3.0, 1.0], [2.0, 0.0]]))
    assert s["count"] == 1
    assert s["ratio"] == 1.0


def test_hand_game_three_players():
    # 2x2x2 game where only (0,0,0) and (1,1,1) are NE
    W = np.array([[[5.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 2.0]]])
    assert game_stats(W)["count"] == 2
    assert game_stats(W)["ratio"] == pytest.approx(0.4)


def test_all_zero_game():
    s = game_stats(np.zeros((3, 3, 3)))
    assert s["count"] == 27
    assert s["ratio"] == 1.0 and s["ratio_to_avg"] == 1.0


# ---- fast NE finder vs. the slow brute-force one ----

@pytest.mark.parametrize("n,k", [(2, 2), (3, 3), (4, 3), (2, 5)])
def test_fast_matches_slow(n, k):
    r = rng()
    for _ in range(200):
        W = make_game(n, k, "uniform", r)
        assert np.array_equal(find_nash(W), find_nash_slow(W))


def test_fast_matches_slow_with_ties():
    # ties are where >= vs > matters
    r = rng()
    for _ in range(200):
        W = r.integers(1, 4, size=(3, 3, 3)).astype(float)
        assert np.array_equal(find_nash(W), find_nash_slow(W))
    for _ in range(200):
        W = make_game(3, 3, "twovalue", r)
        assert np.array_equal(find_nash(W), find_nash_slow(W))


@pytest.mark.parametrize("dist", ["uniform", "exponential", "twovalue"])
def test_stats_match_slow(dist):
    r = rng()
    for _ in range(100):
        W = make_game(3, 3, dist, r)
        ne = W[find_nash_slow(W)]
        s = game_stats(W)
        assert s["count"] == ne.size
        assert s["worst_ne"] == ne.min() and s["best"] == W.max()
        assert s["mean_ne"] == pytest.approx(ne.mean())
        if W.max() > 0:
            assert s["ratio"] == ne.min() / W.max()


@pytest.mark.parametrize("dist", ["uniform", "beta", "exponential", "twovalue", "twovalue_rare"])
def test_best_profile_is_ne(dist):
    r = rng()
    for _ in range(200):
        W = make_game(3, 4, dist, r)
        assert find_nash(W)[np.unravel_index(np.argmax(W), W.shape)]


# ---- payoffs ----

def test_two_value_payoffs():
    W = make_game(4, 10, "twovalue", rng())
    assert set(np.unique(W)) <= {0.0, 1.0}
    assert W.mean() == pytest.approx(0.5, abs=0.02)


def test_ratio_range():
    out = run_setting((4, 3, "exponential", 500))[1]
    assert np.all(out["R"] > 0) and np.all(out["R"] <= 1)
    assert np.all(out["C"] >= 1)
    assert np.all(out["WN"] <= out["MNE"]) and np.all(out["MNE"] <= out["B"])


def test_two_value_ratio_is_0_or_1():
    out = run_setting((3, 3, "twovalue", 500))[1]
    assert set(np.unique(out["R"])) <= {0.0, 1.0}


def test_two_value_never_unique():
    # Proposition 3: 0/1 games never have exactly one NE
    out = run_setting((3, 3, "twovalue_rare", 2000))[1]
    assert not np.any(out["C"] == 1)


# ---- formulas ----

def test_formula_values():
    assert expected_ne_continuous(4, 3) == 9.0
    assert expected_ne_continuous(2, 2) == pytest.approx(4 / 3)
    assert expected_ne(4, 3, "exponential") == 9.0
    assert expected_ne_two_value(2, 2, 0.5) == pytest.approx(2.5)
    assert expected_ne(2, 2, "twovalue_rare") == pytest.approx(4 * (0.1 + 0.9**3))


@pytest.mark.parametrize("n,k,dist", [(3, 3, "uniform"), (2, 4, "beta"), (4, 2, "exponential")])
def test_count_matches_continuous_formula(n, k, dist):
    out = run_setting((n, k, dist, 10000))[1]
    se = out["C"].std(ddof=1) / np.sqrt(10000)
    assert abs(out["C"].mean() - expected_ne_continuous(n, k)) < 4 * se


@pytest.mark.parametrize("n,k,dist", [(2, 2, "twovalue"), (3, 3, "twovalue"), (2, 4, "twovalue_rare"),
                                      (3, 3, "twovalue_rare")])
def test_count_matches_two_value_formula(n, k, dist):
    out = run_setting((n, k, dist, 10000))[1]
    se = out["C"].std(ddof=1) / np.sqrt(10000)
    assert abs(out["C"].mean() - expected_ne(n, k, dist)) < 4 * se


# ---- reproducibility and the summary ----

def test_same_seed_same_numbers():
    a = run_setting((3, 3, "uniform", 100))[1]
    b = run_setting((3, 3, "uniform", 100))[1]
    for name in ["R", "C", "B", "WN", "MNE", "AV", "RA"]:
        assert np.array_equal(a[name], b[name])


def test_parallel_same_as_serial():
    from multiprocessing import Pool
    settings = [(2, 2, "uniform", 50), (3, 3, "beta", 50), (2, 3, "twovalue", 50)]
    serial = [run_setting(s) for s in settings]
    with Pool(3) as pool:
        parallel = pool.map(run_setting, settings)
    for (k1, d1), (k2, d2) in zip(serial, parallel):
        assert k1 == k2
        assert np.array_equal(d1["R"], d2["R"]) and np.array_equal(d1["C"], d2["C"])


def test_summarize_small_example():
    d = {"R": np.array([1.0, 0.5, 0.0, 1.0]), "C": np.array([1, 2, 3, 1]),
         "B": np.array([1.0, 1.0, 1.0, 1.0]), "WN": np.array([1.0, 0.5, 0.0, 1.0]),
         "MNE": np.array([1.0, 0.75, 0.5, 1.0]), "AV": np.array([0.5, 0.5, 0.5, 0.5]),
         "RA": np.array([2.0, 1.0, 0.0, 2.0]), "T": 1.5}
    s = summarize(2, 2, "uniform", d)
    assert s["mean_ratio"] == pytest.approx(0.625)
    assert s["frac_below_0.5"] == 0.25 and s["frac_below_0.9"] == 0.5
    assert s["frac_unique_ne"] == 0.5 and s["frac_all_ne_optimal"] == 0.5
    assert s["mean_ratio_to_avg"] == pytest.approx(1.25)


def test_summarize_all_zero_games():
    d = {"R": np.array([1.0, 0.0, 1.0]), "C": np.array([4, 2, 3]),
         "B": np.array([0.0, 1.0, 1.0]), "WN": np.array([0.0, 0.0, 1.0]),
         "MNE": np.array([0.0, 0.5, 1.0]), "AV": np.array([0.0, 0.25, 0.75]),
         "RA": np.array([1.0, 0.0, 4 / 3]), "T": 0.0}
    s = summarize(2, 2, "twovalue", d)
    assert s["frac_all_zero"] == pytest.approx(1 / 3)
    assert s["mean_ratio"] == pytest.approx(2 / 3)
    assert s["mean_ratio_excl_all_zero"] == pytest.approx(0.5)


def test_negative_payoffs_rejected(monkeypatch):
    import games
    monkeypatch.setitem(games.DISTRIBUTIONS, "uniform", {"low": -1.0, "high": -0.5})
    with pytest.raises(ValueError):
        make_game(2, 2, "uniform", rng())
