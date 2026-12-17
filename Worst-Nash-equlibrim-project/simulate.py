# Runs all the experiments and writes the two result tables.
#
#   python simulate.py                 # full run, one setting at a time
#   python simulate.py --workers 32    # full run, 32 settings in parallel
#   python simulate.py --quick         # small test run
#
# Output (in results/ by default):
#   summary_table.csv   - one row per (n, k, distribution)
#   count_vs_theory.csv - simulated mean number of NE vs. our formulas

import argparse
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from games import DISTRIBUTIONS, expected_ne, game_stats, make_game

SEED = 12345
NUM_GAMES = 10000
PLAYERS = range(2, 11)     # n = 2..10
ACTIONS = range(2, 11)     # k = 2..10
MAX_PROFILES = 2**20       # skip games with more than 2^20 action profiles (memory/time)


def make_rng(n, k, dist):
    # every setting gets its own seed from (SEED, n, k, distribution name), so the
    # numbers don't depend on which other settings run or in what order
    return np.random.default_rng(np.random.SeedSequence([SEED, n, k, zlib.crc32(dist.encode())]))


def run_setting(setting):
    """Play num_games random games for one (n, k, dist) and keep the numbers of every game."""
    n, k, dist, num_games = setting
    rng = make_rng(n, k, dist)
    start = time.perf_counter()

    R = np.empty(num_games)                # worst NE / best
    C = np.empty(num_games, dtype=int)     # number of NE
    B = np.empty(num_games)                # best payoff
    WN = np.empty(num_games)               # worst NE payoff
    MNE = np.empty(num_games)              # mean NE payoff
    AV = np.empty(num_games)               # mean payoff over all profiles
    RA = np.empty(num_games)               # worst NE / average payoff

    for g in range(num_games):
        s = game_stats(make_game(n, k, dist, rng))
        R[g], C[g], B[g] = s["ratio"], s["count"], s["best"]
        WN[g], MNE[g], AV[g], RA[g] = s["worst_ne"], s["mean_ne"], s["average"], s["ratio_to_avg"]

    secs = time.perf_counter() - start
    return (n, k, dist), {"R": R, "C": C, "B": B, "WN": WN, "MNE": MNE, "AV": AV, "RA": RA, "T": secs}


def mean_ci(x):
    # mean, standard error and 95% confidence interval
    m = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(len(x)))
    return m, se, m - 1.96 * se, m + 1.96 * se


def summarize(n, k, dist, d):
    """One row of the summary table."""
    R, C = d["R"], d["C"]
    row = {"n": n, "k": k, "dist": dist, "num_profiles": k**n, "num_games": len(R)}

    m, se, lo, hi = mean_ci(R)
    row["mean_ratio"] = m
    row["se_ratio"] = se
    row["ci_low"] = lo
    row["ci_high"] = hi
    row["median_ratio"] = float(np.median(R))
    row["p10_ratio"] = float(np.percentile(R, 10))
    row["min_ratio"] = float(np.min(R))
    row["frac_below_0.5"] = float(np.mean(R < 0.5))
    row["frac_below_0.9"] = float(np.mean(R < 0.9))

    # number of equilibria, compared with the formula
    theory = expected_ne(n, k, dist)
    se_count = float(np.std(C, ddof=1) / np.sqrt(len(C)))
    row["mean_num_ne"] = float(np.mean(C))
    row["frac_unique_ne"] = float(np.mean(C == 1))
    row["theory_num_ne"] = theory
    row["se_num_ne"] = se_count
    if np.isnan(theory) or se_count == 0:
        row["z_num_ne"] = float("nan")
    else:
        row["z_num_ne"] = (row["mean_num_ne"] - theory) / se_count   # how many SEs off

    # payoff levels
    row["frac_all_ne_optimal"] = float(np.mean(d["WN"] == d["B"]))
    row["mean_best"] = float(np.mean(d["B"]))
    row["mean_worst_ne"] = float(np.mean(d["WN"]))
    row["mean_ne_payoff"] = float(np.mean(d["MNE"]))
    row["mean_avg_payoff"] = float(np.mean(d["AV"]))

    # worst NE compared with the average payoff
    m, se, lo, hi = mean_ci(d["RA"])
    row["mean_ratio_to_avg"] = m
    row["se_ratio_to_avg"] = se
    row["ci_low_ratio_to_avg"] = lo
    row["ci_high_ratio_to_avg"] = hi
    if row["mean_avg_payoff"] > 0:
        row["ratio_of_means_worst_to_avg"] = row["mean_worst_ne"] / row["mean_avg_payoff"]
    else:
        row["ratio_of_means_worst_to_avg"] = float("nan")

    # games where every payoff is 0 (ratios were set to 1 there), and the means without them
    nonzero = d["B"] > 0
    row["frac_all_zero"] = float(np.mean(d["B"] == 0))
    row["mean_ratio_excl_all_zero"] = float(np.mean(R[nonzero])) if nonzero.any() else float("nan")
    row["mean_ratio_to_avg_excl_all_zero"] = float(np.mean(d["RA"][nonzero])) if nonzero.any() else float("nan")

    row["seconds"] = float(d["T"])
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1, help="settings to run at the same time")
    parser.add_argument("--games", type=int, default=NUM_GAMES, help="games per setting")
    parser.add_argument("--out", default="results", help="output folder")
    parser.add_argument("--quick", action="store_true", help="small test run (n=3,4, k=3, 200 games)")
    args = parser.parse_args()

    players, actions, num_games = PLAYERS, ACTIONS, args.games
    if args.quick:
        players, actions, num_games = [3, 4], [3], 200

    # all settings, in the order of the table: distribution, then k, then n
    settings = []
    for dist in DISTRIBUTIONS:
        for k in actions:
            for n in players:
                if k**n <= MAX_PROFILES:
                    settings.append((n, k, dist, num_games))
    print(len(settings), "settings,", num_games, "games each")

    # run the biggest games first so the parallel run finishes sooner
    todo = sorted(settings, key=lambda s: s[0] * s[1] ** s[0], reverse=True)
    results = {}
    start = time.perf_counter()
    with Pool(args.workers) as pool:
        for key, d in pool.imap_unordered(run_setting, todo):
            results[key] = d
            print(f"[{len(results)}/{len(settings)}] n={key[0]} k={key[1]} {key[2]}: {d['T']:.1f}s")
    print(f"done in {time.perf_counter() - start:.0f}s")

    os.makedirs(args.out, exist_ok=True)
    table = pd.DataFrame([summarize(n, k, dist, results[(n, k, dist)]) for n, k, dist, _ in settings])
    table.to_csv(os.path.join(args.out, "summary_table.csv"), index=False)

    # simulation vs. formula for the number of equilibria
    cols = ["n", "k", "dist", "num_profiles", "theory_num_ne", "mean_num_ne", "se_num_ne", "z_num_ne"]
    counts = table[cols].copy()
    counts["difference"] = counts["mean_num_ne"] - counts["theory_num_ne"]
    counts["relative_difference"] = counts["difference"] / counts["theory_num_ne"]
    counts["within_2_se"] = counts["z_num_ne"].abs() <= 2
    counts.to_csv(os.path.join(args.out, "count_vs_theory.csv"), index=False)

    print(f"{counts['within_2_se'].sum()} of {len(counts)} settings: mean NE count within 2 SE of the formula")
    print("saved tables to", args.out)


if __name__ == "__main__":
    main()
