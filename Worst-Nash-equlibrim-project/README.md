# Worst pure Nash equilibria in random common-interest games

CS 5730 (Game Theory) project, Hemant Khatiwada and Abin Acharya.

In a common-interest game all players get the same payoff W(a). The best outcome is
always a pure Nash equilibrium, but there can also be bad ones. We generate random
games and measure how bad the worst pure equilibrium is:

    r(G) = (payoff of the worst pure NE) / (best payoff in the game)

We ran every n = 2..10 players and k = 2..10 actions with at most 2^20 action profiles
(61 game sizes), 5 payoff distributions, and 10,000 games per setting (3.05 million games).

## Files

| File | What it does |
|---|---|
| `games.py` | random games, finding pure NE, per-game numbers, formulas for E[#NE] |
| `simulate.py` | runs all settings and writes the result tables |
| `make_plots.py` | draws the figures in the report from `results/summary_table.csv` |
| `test_games.py` | tests (hand-solved games, fast vs. brute-force NE finder, formulas, reproducibility) |
| `results/` | our final tables and figures |

Payoff distributions: Uniform[0,1], Beta(2,2), Exponential(1), and 0/1 payoffs with
P(payoff = 1) = 0.5 or 0.1.

## How to run

```
pip install -r requirements.txt
pytest -q                          # 35 tests, a few seconds
python simulate.py --quick         # small test run
python simulate.py --workers 48    # full run (about 17 min on 48 cores)
python make_plots.py
```

`simulate.py` with no `--workers` runs one setting at a time, which takes a lot longer
(the biggest games have about a million profiles). Each setting has its own random seed
made from (12345, n, k, distribution), so you get the same numbers with any number of workers.

## Results

- `results/summary_table.csv` - one row per (n, k, distribution). Main columns:
  - `mean_ratio`, `ci_low`, `ci_high`: average r(G) and its 95% confidence interval
  - `mean_ratio_to_avg`: average of (worst NE payoff / average payoff over all profiles)
  - `mean_num_ne`, `theory_num_ne`, `z_num_ne`: simulated and predicted number of NE
  - `frac_unique_ne`: share of games with exactly one NE
  - `mean_best`, `mean_ne_payoff`, `mean_worst_ne`, `mean_avg_payoff`: payoff levels
  - `frac_all_zero`: 0/1 games where every payoff is 0 (we count r = 1 for those)
- `results/count_vs_theory.csv` - simulated mean number of NE vs. the formulas
  k^n / (1 + n(k-1)) (continuous payoffs) and k^n (p + (1-p)^(1+n(k-1))) (0/1 payoffs)
- `results/figures/` - the three figures in the report
