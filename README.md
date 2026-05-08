# Correction Analysis

This project studies whether market corrections are tradeable by buying an asset after it drops more than a threshold over a fixed lookback window.

Default strategy:

- Download daily prices from `yfinance`.
- Signal when `close / close.shift(lookback_days) - 1 <= -drop_threshold`.
- Enter at that close and hold for `hold_days`.
- Do not overlap trades for the same asset.
- Split each asset chronologically: 80% train and 20% test.
- Use the final 15% of the train block as validation.
- Optimize `lookback_days`, `drop_threshold`, and `hold_days` using only the train optimization block.
- Rank candidates with validation-aware scoring:

```text
score = sqrt(ROI_train * ROI_val)
```

Only candidates with `n_train > 20`, `n_val > 20`, `ROI_train > 0`, and `ROI_val > 0` are eligible. A sensitivity penalty is applied by comparing each candidate with neighboring grid points across all three optimized dimensions: `lookback_days`, `drop_threshold`, and `hold_days`.

## Run

```bash
python -m correction_analysis.study
```

Common options:

```bash
python -m correction_analysis.study \
  --assets SPY QQQ DIA IWM TLT GLD BTC-USD ETH-USD \
  --start 2000-01-01 \
  --lookback-days 2 3 5 7 10 14 20 30 40 50 60 75 90 105 120 150 180 210 240 252 \
  --drop-thresholds 0.01 0.015 0.02 0.025 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10 0.12 0.14 0.16 0.18 0.20 0.23 0.26 0.30 \
  --hold-days 2 3 5 7 10 14 20 30 40 50 60 75 90 105 120 150 180 210 240 252 \
  --output-dir results
```

Outputs:

- `results/correction_threshold_rankings.csv`: scored parameter triples per asset.
- `results/correction_best_by_asset.csv`: top ranked candidate per asset.
- `results/correction_trades.csv`: all simulated trades.
- `results/portfolio_comparison_summary.csv`: equal-weight buy-and-hold portfolio vs buy-and-hold plus 50% correction-trade overlay.
- `results/portfolio_comparison_equity.csv`: daily equity curves for the portfolio comparison.
- `results/portfolio_overlay_trades.csv`: temporary overlay trades used in the comparison.

## Portfolio comparison

The portfolio comparison uses the best valid parameter triple per asset and compares each asset on its own train, validation, and test split dates:

- Buy and hold: invested in the asset at the start of each segment.
- Buy and hold plus overlay: same base position, plus temporary correction trades.

By default, each overlay trade is sized at 50% of current portfolio equity:

```text
overlay_notional = 0.50 * current_portfolio_equity
```

The base position is not sold. Overlay P&L is marked while open and added to the portfolio when the trade exits after `hold_days`.
