import pandas as pd

from correction_analysis.study import compare_portfolios, score_candidates, simulate_trades, split_bounds


def synthetic_prices(rows: int = 300) -> pd.DataFrame:
    index = pd.date_range("2020-01-01", periods=rows, freq="D")
    close = []
    price = 100.0
    for i in range(rows):
        if i % 30 == 10:
            price *= 0.92
        elif i % 30 in {11, 12, 13, 14, 15}:
            price *= 1.025
        else:
            price *= 1.001
        close.append(price)
    return pd.DataFrame({"close": close}, index=index)


def test_split_bounds_places_validation_inside_train():
    prices = synthetic_prices(300)
    bounds = split_bounds(prices.index)
    assert bounds.validation_start == prices.index[204]
    assert bounds.train_end == prices.index[239]
    assert bounds.test_start == prices.index[240]


def test_simulate_trades_does_not_overlap():
    prices = synthetic_prices(200)
    trades = simulate_trades(prices, "TEST", lookback_days=5, drop_threshold=0.03, hold_days=10)
    assert not trades.empty
    assert (trades["entry_date"].iloc[1:].to_numpy() > trades["exit_date"].iloc[:-1].to_numpy()).all()


def test_score_candidates_outputs_penalized_rankings():
    prices = {"TEST": synthetic_prices(7000)}
    rankings, trades = score_candidates(
        prices,
        lookback_days_grid=[3, 5, 10],
        drop_thresholds=[0.02, 0.04, 0.06],
        hold_days_grid=[5, 10, 15],
    )
    assert not rankings.empty
    assert not trades.empty
    assert "penalized_score" in rankings.columns
    assert set(rankings["lookback_days"]) == {3, 5, 10}
    assert rankings["rank"].notna().any()


def test_compare_portfolios_outputs_all_segments():
    prices = {"TEST": synthetic_prices(7000)}
    rankings, _ = score_candidates(
        prices,
        lookback_days_grid=[3, 5, 10],
        drop_thresholds=[0.02, 0.04, 0.06],
        hold_days_grid=[5, 10, 15],
    )
    summary, equity, overlay_trades = compare_portfolios(prices, rankings)
    assert set(summary["segment"]) == {"train_optimisation", "validation", "test"}
    assert {"buy_hold_roi", "overlay_roi", "overlay_trade_count"}.issubset(summary.columns)
    assert {"buy_hold_equity", "overlay_equity"}.issubset(equity.columns)
    assert not overlay_trades.empty
