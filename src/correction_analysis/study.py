from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from correction_analysis.plotting import build_equity_overlay_gif


DEFAULT_ASSETS = [
    "SPY",
    "QQQ",
    "DIA",
    "IWM",
    "TLT",
    "GLD",
    "SLV",
    "USO",
    "BTC-USD",
    "ETH-USD",
]
DEFAULT_LOOKBACK_DAYS = [2, 3, 5, 7, 10, 14, 20, 30, 40, 50, 60, 75, 90, 105, 120, 150, 180, 210, 240, 252]
DEFAULT_DROP_THRESHOLDS = [
    0.01,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
    0.06,
    0.07,
    0.08,
    0.09,
    0.10,
    0.12,
    0.14,
    0.16,
    0.18,
    0.20,
    0.23,
    0.26,
    0.30,
]
DEFAULT_HOLD_DAYS = [2, 3, 5, 7, 10, 14, 20, 30, 40, 50, 60, 75, 90, 105, 120, 150, 180, 210, 240, 252]
DEFAULT_OVERLAY_TRADE_FRACTION = 0.50


@dataclass(frozen=True)
class SplitBounds:
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    test_start: pd.Timestamp


def download_prices(
    assets: Iterable[str],
    start: str,
    end: str | None = None,
) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    data: dict[str, pd.DataFrame] = {}
    for ticker in assets:
        raw = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        close_col = "Close" if "Close" in raw.columns else "Adj Close"
        prices = raw[[close_col]].rename(columns={close_col: "close"}).dropna()
        prices.index = pd.to_datetime(prices.index).tz_localize(None)
        data[ticker] = prices
    return data


def split_bounds(index: pd.DatetimeIndex, train_fraction: float = 0.80, validation_fraction_of_train: float = 0.15) -> SplitBounds:
    if len(index) < 100:
        raise ValueError("Need at least 100 price rows for a meaningful chronological split.")
    train_end_pos = int(len(index) * train_fraction)
    validation_start_pos = int(train_end_pos * (1.0 - validation_fraction_of_train))
    return SplitBounds(
        train_end=index[train_end_pos - 1],
        validation_start=index[validation_start_pos],
        test_start=index[train_end_pos],
    )


def simulate_trades(
    prices: pd.DataFrame,
    asset: str,
    lookback_days: int,
    drop_threshold: float,
    hold_days: int,
) -> pd.DataFrame:
    close = prices["close"].astype(float)
    lookback_return = close / close.shift(lookback_days) - 1.0
    signal_positions = np.flatnonzero((lookback_return <= -drop_threshold).to_numpy())

    rows = []
    next_available_entry = lookback_days
    last_exit_pos = -1
    for entry_pos in signal_positions:
        exit_pos = entry_pos + hold_days
        if entry_pos <= last_exit_pos or entry_pos < next_available_entry or exit_pos >= len(close):
            continue
        entry_price = float(close.iloc[entry_pos])
        exit_price = float(close.iloc[exit_pos])
        trade_return = exit_price / entry_price - 1.0
        rows.append(
            {
                "asset": asset,
                "entry_date": close.index[entry_pos],
                "exit_date": close.index[exit_pos],
                "lookback_days": lookback_days,
                "drop_threshold": drop_threshold,
                "hold_days": hold_days,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "trade_return": trade_return,
            }
        )
        last_exit_pos = exit_pos

    return pd.DataFrame(rows)


def trade_metrics(trades: pd.DataFrame) -> dict[str, float]:
    if trades.empty:
        return {
            "n": 0,
            "roi": 0.0,
            "avg_return": 0.0,
            "win_rate": 0.0,
            "median_return": 0.0,
            "max_drawdown": 0.0,
        }
    returns = trades["trade_return"].astype(float)
    equity = (1.0 + returns).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    return {
        "n": int(len(returns)),
        "roi": float(equity.iloc[-1] - 1.0),
        "avg_return": float(returns.mean()),
        "win_rate": float((returns > 0).mean()),
        "median_return": float(returns.median()),
        "max_drawdown": float(drawdown.min()),
    }


def _slice_trades(trades: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
    if trades.empty:
        return trades
    mask = pd.Series(True, index=trades.index)
    if start is not None:
        mask &= trades["entry_date"] >= start
    if end is not None:
        mask &= trades["entry_date"] <= end
    return trades.loc[mask]


def score_candidates(
    prices_by_asset: dict[str, pd.DataFrame],
    lookback_days_grid: list[int],
    drop_thresholds: list[float],
    hold_days_grid: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    results = []
    all_trades = []

    for asset, prices in prices_by_asset.items():
        bounds = split_bounds(prices.index)
        for lookback_days in lookback_days_grid:
            for drop_threshold in drop_thresholds:
                for hold_days in hold_days_grid:
                    trades = simulate_trades(prices, asset, lookback_days, drop_threshold, hold_days)
                    if not trades.empty:
                        all_trades.append(trades)

                    train_trades = _slice_trades(trades, None, bounds.validation_start - pd.Timedelta(days=1))
                    val_trades = _slice_trades(trades, bounds.validation_start, bounds.train_end)
                    test_trades = _slice_trades(trades, bounds.test_start, None)

                    train = trade_metrics(train_trades)
                    val = trade_metrics(val_trades)
                    test = trade_metrics(test_trades)
                    valid = train["n"] > 20 and val["n"] > 20 and train["roi"] > 0.0 and val["roi"] > 0.0
                    score = math.sqrt(train["roi"] * val["roi"]) if valid else np.nan

                    results.append(
                        {
                            "asset": asset,
                            "lookback_days": lookback_days,
                            "drop_threshold": drop_threshold,
                            "hold_days": hold_days,
                            "valid_for_ranking": valid,
                            "score": score,
                            "train_start": prices.index[0],
                            "train_optimisation_end": bounds.validation_start - pd.Timedelta(days=1),
                            "validation_start": bounds.validation_start,
                            "validation_end": bounds.train_end,
                            "test_start": bounds.test_start,
                            "test_end": prices.index[-1],
                            **{f"train_{k}": v for k, v in train.items()},
                            **{f"val_{k}": v for k, v in val.items()},
                            **{f"test_{k}": v for k, v in test.items()},
                        }
                    )

    rankings = pd.DataFrame(results)
    rankings = add_stability_penalty(rankings, lookback_days_grid, drop_thresholds, hold_days_grid)
    trades_out = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    return rankings, trades_out


def add_stability_penalty(
    rankings: pd.DataFrame,
    lookback_days_grid: list[int],
    drop_thresholds: list[float],
    hold_days_grid: list[int],
) -> pd.DataFrame:
    if rankings.empty:
        return rankings

    lookback_index = {value: idx for idx, value in enumerate(lookback_days_grid)}
    drop_index = {value: idx for idx, value in enumerate(drop_thresholds)}
    hold_index = {value: idx for idx, value in enumerate(hold_days_grid)}
    score_lookup = {
        (row.asset, row.lookback_days, row.drop_threshold, row.hold_days): row.score
        for row in rankings.itertuples()
        if pd.notna(row.score)
    }

    stabilities = []
    for row in rankings.itertuples():
        if pd.isna(row.score) or row.score <= 0:
            stabilities.append(np.nan)
            continue

        neighbor_scores = []
        l_idx = lookback_index[row.lookback_days]
        d_idx = drop_index[row.drop_threshold]
        h_idx = hold_index[row.hold_days]
        for next_l_idx in (l_idx - 1, l_idx + 1):
            if 0 <= next_l_idx < len(lookback_days_grid):
                neighbor_scores.append(
                    score_lookup.get((row.asset, lookback_days_grid[next_l_idx], row.drop_threshold, row.hold_days))
                )
        for next_d_idx in (d_idx - 1, d_idx + 1):
            if 0 <= next_d_idx < len(drop_thresholds):
                neighbor_scores.append(
                    score_lookup.get((row.asset, row.lookback_days, drop_thresholds[next_d_idx], row.hold_days))
                )
        for next_h_idx in (h_idx - 1, h_idx + 1):
            if 0 <= next_h_idx < len(hold_days_grid):
                neighbor_scores.append(
                    score_lookup.get((row.asset, row.lookback_days, row.drop_threshold, hold_days_grid[next_h_idx]))
                )

        available = [value for value in neighbor_scores if value is not None and pd.notna(value)]
        if not available:
            stabilities.append(1.0)
            continue
        stabilities.append(float(min(min(available) / row.score, 1.0)))

    out = rankings.copy()
    out["stability"] = stabilities
    out["penalized_score"] = out["score"] * out["stability"]
    out = out.sort_values(["asset", "penalized_score", "score"], ascending=[True, False, False])
    out["rank"] = out.groupby("asset")["penalized_score"].rank(method="first", ascending=False)
    return out


def write_outputs(rankings: pd.DataFrame, trades: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(output_dir / "correction_threshold_rankings.csv", index=False)
    best = rankings[rankings["rank"] == 1].sort_values("penalized_score", ascending=False)
    best.to_csv(output_dir / "correction_best_by_asset.csv", index=False)
    trades.to_csv(output_dir / "correction_trades.csv", index=False)


def _portfolio_metrics(equity: pd.Series) -> dict[str, float]:
    if equity.empty:
        return {"roi": 0.0, "max_drawdown": 0.0, "annualized_return": 0.0, "volatility": 0.0, "sharpe": 0.0}
    daily_returns = equity.pct_change().dropna()
    total_roi = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    drawdown = equity / equity.cummax() - 1.0
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    annualized_return = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)
    volatility = float(daily_returns.std() * math.sqrt(252.0)) if not daily_returns.empty else 0.0
    sharpe = float((daily_returns.mean() / daily_returns.std()) * math.sqrt(252.0)) if daily_returns.std() > 0 else 0.0
    return {
        "roi": total_roi,
        "max_drawdown": float(drawdown.min()),
        "annualized_return": annualized_return,
        "volatility": volatility,
        "sharpe": sharpe,
    }


def _aligned_close_frame(prices_by_asset: dict[str, pd.DataFrame], assets: list[str]) -> pd.DataFrame:
    close = pd.concat({asset: prices_by_asset[asset]["close"] for asset in assets}, axis=1).dropna()
    close.columns = close.columns.get_level_values(0)
    return close.astype(float)


def _open_overlay_return(
    close: pd.DataFrame,
    asset: str,
    entry_date: pd.Timestamp,
    current_date: pd.Timestamp,
) -> float:
    return float(close.loc[current_date, asset] / close.loc[entry_date, asset] - 1.0)


def simulate_buy_hold_with_overlay(
    prices_by_asset: dict[str, pd.DataFrame],
    selected_params: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_capital: float = 1000.0,
    overlay_trade_fraction: float = DEFAULT_OVERLAY_TRADE_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    assets = [asset for asset in selected_params["asset"].tolist() if asset in prices_by_asset]
    if not assets:
        return pd.DataFrame(), pd.DataFrame(), {}

    close = _aligned_close_frame(prices_by_asset, assets)
    close = close.loc[(close.index >= start) & (close.index <= end)]
    if len(close) < 2:
        return pd.DataFrame(), pd.DataFrame(), {}

    params = selected_params.set_index("asset")
    units = (initial_capital / len(assets)) / close.iloc[0]
    realized_overlay_pnl = 0.0
    open_trades: list[dict[str, object]] = []
    closed_trades: list[dict[str, object]] = []
    next_available_entry = {asset: close.index[0] for asset in assets}
    equity_rows = []

    for date in close.index:
        base_equity = float((units * close.loc[date]).sum())

        still_open = []
        unrealized_overlay_pnl = 0.0
        for trade in open_trades:
            asset = str(trade["asset"])
            if date >= trade["exit_date"]:
                exit_price = float(close.loc[date, asset])
                trade_return = exit_price / float(trade["entry_price"]) - 1.0
                pnl = float(trade["notional"]) * trade_return
                realized_overlay_pnl += pnl
                closed_trades.append(
                    {
                        **trade,
                        "exit_date": date,
                        "exit_price": exit_price,
                        "trade_return": trade_return,
                        "pnl": pnl,
                    }
                )
            else:
                unrealized_overlay_pnl += float(trade["notional"]) * _open_overlay_return(
                    close, asset, pd.Timestamp(trade["entry_date"]), date
                )
                still_open.append(trade)
        open_trades = still_open

        buy_hold_equity = base_equity
        overlay_equity = base_equity + realized_overlay_pnl + unrealized_overlay_pnl

        for asset in assets:
            lookback_days = int(params.loc[asset, "lookback_days"])
            if date < next_available_entry[asset]:
                continue
            date_pos = close.index.get_loc(date)
            exit_pos = date_pos + int(params.loc[asset, "hold_days"])
            if date_pos < lookback_days or exit_pos >= len(close):
                continue
            lookback_return = close[asset].iloc[date_pos] / close[asset].iloc[date_pos - lookback_days] - 1.0
            if lookback_return > -float(params.loc[asset, "drop_threshold"]):
                continue

            notional = overlay_trade_fraction * overlay_equity
            open_trades.append(
                {
                    "asset": asset,
                    "entry_date": date,
                    "planned_exit_date": close.index[exit_pos],
                    "exit_date": close.index[exit_pos],
                    "lookback_days": lookback_days,
                    "drop_threshold": float(params.loc[asset, "drop_threshold"]),
                    "hold_days": int(params.loc[asset, "hold_days"]),
                    "entry_price": float(close.loc[date, asset]),
                    "notional": float(notional),
                }
            )
            if exit_pos + 1 < len(close):
                next_available_entry[asset] = close.index[exit_pos + 1]

        unrealized_overlay_pnl = sum(
            float(trade["notional"])
            * _open_overlay_return(close, str(trade["asset"]), pd.Timestamp(trade["entry_date"]), date)
            for trade in open_trades
        )
        equity_rows.append(
            {
                "date": date,
                "buy_hold_equity": buy_hold_equity,
                "overlay_equity": base_equity + realized_overlay_pnl + unrealized_overlay_pnl,
                "base_equity": base_equity,
                "realized_overlay_pnl": realized_overlay_pnl,
                "unrealized_overlay_pnl": unrealized_overlay_pnl,
                "open_overlay_trades": len(open_trades),
            }
        )

    equity_curve = pd.DataFrame(equity_rows).set_index("date")
    overlay_trades = pd.DataFrame(closed_trades)
    metrics = {
        "start": close.index[0],
        "end": close.index[-1],
        "assets": ",".join(assets),
        "asset_count": len(assets),
        "overlay_trade_fraction": overlay_trade_fraction,
        "overlay_trade_count": int(len(overlay_trades)),
        "buy_hold_final_equity": float(equity_curve["buy_hold_equity"].iloc[-1]),
        "overlay_final_equity": float(equity_curve["overlay_equity"].iloc[-1]),
    }
    metrics.update({f"buy_hold_{key}": value for key, value in _portfolio_metrics(equity_curve["buy_hold_equity"]).items()})
    metrics.update({f"overlay_{key}": value for key, value in _portfolio_metrics(equity_curve["overlay_equity"]).items()})
    metrics["overlay_minus_buy_hold_roi"] = metrics["overlay_roi"] - metrics["buy_hold_roi"]
    return equity_curve, overlay_trades, metrics


def compare_portfolios(
    prices_by_asset: dict[str, pd.DataFrame],
    rankings: pd.DataFrame,
    initial_capital: float = 1000.0,
    overlay_trade_fraction: float = DEFAULT_OVERLAY_TRADE_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selected = rankings[rankings["rank"] == 1].copy()
    selected = selected[selected["valid_for_ranking"]]
    if selected.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    rows = []
    curves = []
    trades = []
    segment_specs = {
        "train_optimisation": ("train_start", "train_optimisation_end"),
        "validation": ("validation_start", "validation_end"),
        "test": ("test_start", "test_end"),
    }
    for asset_row in selected.itertuples():
        asset_selected = selected[selected["asset"] == asset_row.asset]
        for segment, (start_col, end_col) in segment_specs.items():
            start = pd.Timestamp(getattr(asset_row, start_col))
            end = pd.Timestamp(getattr(asset_row, end_col))
            equity_curve, overlay_trades, metrics = simulate_buy_hold_with_overlay(
                prices_by_asset,
                asset_selected,
                start=start,
                end=end,
                initial_capital=initial_capital,
                overlay_trade_fraction=overlay_trade_fraction,
            )
            if not metrics:
                continue
            metrics["segment"] = segment
            metrics["asset"] = asset_row.asset
            rows.append(metrics)
            curves.append(equity_curve.reset_index().assign(segment=segment, asset=asset_row.asset))
            if not overlay_trades.empty:
                trades.append(overlay_trades.assign(segment=segment))

    summary = pd.DataFrame(rows)
    equity = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    overlay_trades_out = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    return summary, equity, overlay_trades_out


def write_portfolio_outputs(summary: pd.DataFrame, equity: pd.DataFrame, trades: pd.DataFrame, output_dir: Path) -> None:
    if summary.empty:
        return
    summary.to_csv(output_dir / "portfolio_comparison_summary.csv", index=False)
    equity.to_csv(output_dir / "portfolio_comparison_equity.csv", index=False)
    trades.to_csv(output_dir / "portfolio_overlay_trades.csv", index=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Study buy-the-correction thresholds on famous assets using yfinance.")
    parser.add_argument("--assets", nargs="+", default=DEFAULT_ASSETS)
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--lookback-days", nargs="+", type=int, default=DEFAULT_LOOKBACK_DAYS)
    parser.add_argument("--drop-thresholds", nargs="+", type=float, default=DEFAULT_DROP_THRESHOLDS)
    parser.add_argument("--hold-days", nargs="+", type=int, default=DEFAULT_HOLD_DAYS)
    parser.add_argument("--initial-capital", type=float, default=1000.0)
    parser.add_argument("--overlay-trade-fraction", type=float, default=DEFAULT_OVERLAY_TRADE_FRACTION)
    parser.add_argument("--skip-gif", action="store_true")
    parser.add_argument("--gif-frames-per-asset", type=int, default=32)
    parser.add_argument("--gif-fps", type=int, default=5)
    parser.add_argument("--gif-top-n", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prices = download_prices(args.assets, start=args.start, end=args.end)
    if not prices:
        raise SystemExit("No yfinance data was downloaded. Check tickers, dates, or network access.")

    rankings, trades = score_candidates(
        prices,
        lookback_days_grid=sorted(args.lookback_days),
        drop_thresholds=sorted(args.drop_thresholds),
        hold_days_grid=sorted(args.hold_days),
    )
    write_outputs(rankings, trades, args.output_dir)
    portfolio_summary, portfolio_equity, portfolio_trades = compare_portfolios(
        prices,
        rankings,
        initial_capital=args.initial_capital,
        overlay_trade_fraction=args.overlay_trade_fraction,
    )
    write_portfolio_outputs(portfolio_summary, portfolio_equity, portfolio_trades, args.output_dir)
    gif_path = None
    if not args.skip_gif and not portfolio_equity.empty:
        gif_result = build_equity_overlay_gif(
            best_path=args.output_dir / "correction_best_by_asset.csv",
            equity_path=args.output_dir / "portfolio_comparison_equity.csv",
            trades_path=args.output_dir / "portfolio_overlay_trades.csv",
            output_path=args.output_dir / "equity_overlay_showcase.gif",
            frames_per_asset=args.gif_frames_per_asset,
            fps=args.gif_fps,
            top_n=args.gif_top_n,
        )
        gif_path = gif_result.output_path

    best = rankings[rankings["rank"] == 1].sort_values("penalized_score", ascending=False)
    display_cols = [
        "asset",
        "lookback_days",
        "drop_threshold",
        "hold_days",
        "penalized_score",
        "score",
        "stability",
        "train_roi",
        "val_roi",
        "test_roi",
        "train_n",
        "val_n",
        "test_n",
    ]
    print(best[display_cols].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if not portfolio_summary.empty:
        portfolio_cols = [
            "asset",
            "segment",
            "start",
            "end",
            "buy_hold_roi",
            "overlay_roi",
            "overlay_minus_buy_hold_roi",
            "buy_hold_max_drawdown",
            "overlay_max_drawdown",
            "overlay_trade_count",
        ]
        print("\nPortfolio comparison:")
        print(portfolio_summary[portfolio_cols].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if gif_path is not None:
        print(f"\nWrote GIF to {gif_path.resolve()}")
    print(f"\nWrote results to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
