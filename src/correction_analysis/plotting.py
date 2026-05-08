from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/correction_analysis_mpl")

import imageio.v2 as imageio
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GifResult:
    output_path: Path
    asset_count: int
    frame_count: int


def _palette() -> dict[str, str]:
    return {
        "bg": "#070B18",
        "panel": "#0B1020",
        "grid": "#22314D",
        "text": "#F4F7FB",
        "muted": "#9AA7BD",
        "buy_hold": "#00E5FF",
        "overlay": "#FFD400",
        "green": "#00FF9F",
        "red": "#FF2D55",
        "accent": "#B8FF6A",
    }


def _segment_order() -> dict[str, int]:
    return {"train_optimisation": 0, "validation": 1, "test": 2}


def _stitch_asset_equity(equity: pd.DataFrame, asset: str) -> pd.DataFrame:
    work = equity[equity["asset"] == asset].copy()
    if work.empty:
        return work
    work["date"] = pd.to_datetime(work["date"])
    work["_segment_order"] = work["segment"].map(_segment_order()).fillna(99)
    work = work.sort_values(["_segment_order", "date"])

    stitched = []
    last_buy_hold = 1000.0
    last_overlay = 1000.0
    for _, segment_df in work.groupby("segment", sort=False):
        segment_df = segment_df.sort_values("date").copy()
        buy_hold_start = float(segment_df["buy_hold_equity"].iloc[0])
        overlay_start = float(segment_df["overlay_equity"].iloc[0])
        segment_df["buy_hold_stitched"] = segment_df["buy_hold_equity"] / buy_hold_start * last_buy_hold
        segment_df["overlay_stitched"] = segment_df["overlay_equity"] / overlay_start * last_overlay
        last_buy_hold = float(segment_df["buy_hold_stitched"].iloc[-1])
        last_overlay = float(segment_df["overlay_stitched"].iloc[-1])
        stitched.append(segment_df)

    out = pd.concat(stitched, ignore_index=True)
    return out.drop(columns=["_segment_order"])


def _asset_trades(trades: pd.DataFrame, asset: str) -> pd.DataFrame:
    if trades.empty:
        return trades
    work = trades[trades["asset"] == asset].copy()
    if work.empty:
        return work
    work["entry_date"] = pd.to_datetime(work["entry_date"])
    work["exit_date"] = pd.to_datetime(work["exit_date"])
    return work.sort_values("entry_date")


def _split_dates(best: pd.DataFrame, asset: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    row = best[best["asset"] == asset].iloc[0]
    return pd.Timestamp(row["train_optimisation_end"]), pd.Timestamp(row["validation_end"])


def _format_return(value: float) -> str:
    return f"{value * 100:+.1f}%"


def _render_asset_frame(
    asset: str,
    asset_equity: pd.DataFrame,
    asset_trades: pd.DataFrame,
    train_end: pd.Timestamp,
    val_end: pd.Timestamp,
    frame_index: int,
    frame_count: int,
    output_dir: Path,
) -> np.ndarray:
    colors = _palette()
    visible_count = max(2, int(np.ceil((frame_index + 1) / frame_count * len(asset_equity))))
    visible = asset_equity.iloc[:visible_count]
    current_date = pd.Timestamp(visible["date"].iloc[-1])

    fig, ax = plt.subplots(figsize=(13.5, 7.0), facecolor=colors["bg"])
    ax.set_facecolor(colors["panel"])

    for trade in asset_trades.itertuples():
        entry = pd.Timestamp(trade.entry_date)
        exit_date = pd.Timestamp(trade.exit_date)
        if entry > current_date:
            break
        clipped_exit = min(exit_date, current_date)
        if clipped_exit < visible["date"].iloc[0]:
            continue
        shade = colors["green"] if float(trade.pnl) >= 0 else colors["red"]
        ax.axvspan(entry, clipped_exit, color=shade, alpha=0.095, lw=0)

    ax.plot(
        visible["date"],
        visible["buy_hold_stitched"],
        color=colors["buy_hold"],
        lw=2.6,
        label="Buy & hold",
    )
    ax.plot(
        visible["date"],
        visible["overlay_stitched"],
        color=colors["overlay"],
        lw=2.8,
        label="Buy & hold + correction overlay",
    )

    ax.axvline(train_end, color=colors["accent"], lw=1.8, linestyle=(0, (4, 4)), alpha=0.95)
    ax.axvline(val_end, color=colors["accent"], lw=1.8, linestyle=(0, (4, 4)), alpha=0.95)
    ymin, ymax = ax.get_ylim()
    ax.text(train_end, ymax, "  train end", color=colors["accent"], va="top", fontsize=10)
    ax.text(val_end, ymax, "  val end", color=colors["accent"], va="top", fontsize=10)

    final_buy_hold = float(visible["buy_hold_stitched"].iloc[-1])
    final_overlay = float(visible["overlay_stitched"].iloc[-1])
    diff = final_overlay / final_buy_hold - 1.0 if final_buy_hold else np.nan
    completed = asset_trades[asset_trades["exit_date"] <= current_date]
    wins = int((completed["pnl"] > 0).sum()) if not completed.empty else 0
    losses = int((completed["pnl"] <= 0).sum()) if not completed.empty else 0

    ax.set_title(
        f"{asset} | Buy & hold vs correction overlay",
        color=colors["text"],
        fontsize=18,
        fontweight="bold",
        pad=14,
    )
    subtitle = (
        f"Date {current_date.date()} | Overlay vs B&H {_format_return(diff)} | "
        f"Trades closed {len(completed)} ({wins}W / {losses}L)"
    )
    ax.text(0.015, 0.945, subtitle, transform=ax.transAxes, color=colors["muted"], fontsize=11, va="top")

    ax.set_ylabel("Stitched equity, start = 1000", color=colors["text"])
    ax.tick_params(colors=colors["text"])
    ax.grid(True, color=colors["grid"], alpha=0.34, linestyle="--", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color(colors["grid"])

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_xlim(asset_equity["date"].iloc[0], asset_equity["date"].iloc[-1])
    y_min = min(asset_equity["buy_hold_stitched"].min(), asset_equity["overlay_stitched"].min())
    y_max = max(asset_equity["buy_hold_stitched"].max(), asset_equity["overlay_stitched"].max())
    padding = max(10.0, 0.08 * (y_max - y_min))
    ax.set_ylim(y_min - padding, y_max + padding)

    legend = ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.015, 0.885),
        frameon=True,
        facecolor="#111827",
        edgecolor=colors["accent"],
        framealpha=0.95,
        fontsize=11,
    )
    for text in legend.get_texts():
        text.set_color(colors["text"])

    fig.autofmt_xdate()
    fig.tight_layout()
    frame_path = output_dir / f"_correction_overlay_{asset}_{frame_index:03d}.png"
    fig.savefig(frame_path, dpi=145, facecolor=colors["bg"])
    plt.close(fig)
    frame = imageio.imread(frame_path)
    frame_path.unlink(missing_ok=True)
    return frame


def build_equity_overlay_gif(
    best_path: str | Path,
    equity_path: str | Path,
    trades_path: str | Path,
    output_path: str | Path,
    frames_per_asset: int = 32,
    fps: int = 5,
    assets: list[str] | None = None,
    top_n: int | None = None,
) -> GifResult:
    best = pd.read_csv(best_path)
    equity = pd.read_csv(equity_path)
    trades = pd.read_csv(trades_path) if Path(trades_path).exists() else pd.DataFrame()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame_dir = output_path.parent / "_gif_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)

    ranked_assets = best.sort_values("penalized_score", ascending=False)["asset"].astype(str).tolist()
    if assets is not None:
        requested = set(assets)
        ranked_assets = [asset for asset in ranked_assets if asset in requested]
    if top_n is not None:
        ranked_assets = ranked_assets[:top_n]
    frames: list[np.ndarray] = []
    for asset in ranked_assets:
        asset_equity = _stitch_asset_equity(equity, asset)
        if asset_equity.empty:
            continue
        train_end, val_end = _split_dates(best, asset)
        trades_for_asset = _asset_trades(trades, asset)
        for frame_index in range(frames_per_asset):
            frames.append(
                _render_asset_frame(
                    asset=asset,
                    asset_equity=asset_equity,
                    asset_trades=trades_for_asset,
                    train_end=train_end,
                    val_end=val_end,
                    frame_index=frame_index,
                    frame_count=frames_per_asset,
                    output_dir=frame_dir,
                )
            )

    if not frames:
        raise ValueError("No frames were generated for the equity overlay GIF.")
    imageio.mimsave(output_path, frames, duration=1.0 / max(fps, 1))
    return GifResult(output_path=output_path, asset_count=len(ranked_assets), frame_count=len(frames))
