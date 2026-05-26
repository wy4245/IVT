"""
Step 12.6: BM 대비 누적 성과 차트.

최종 step12 threshold grid 산출물(daily_returns_th_*.parquet)을 읽어서
S&P500 BM, gross overlay, 10bp 비용 차감 net overlay, BM+net overlay를 함께 저장한다.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

import numpy as np
import pandas as pd

from configs.paths import OUTPUT_DIR

STEP_NAME = "step12_6_plot_benchmark_excess"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)


parser = argparse.ArgumentParser(description="BM 대비 누적 초과수익 차트 생성")
parser.add_argument(
    "--grid-dir",
    type=str,
    default="",
    help="threshold_grid 디렉터리. 기본: OUTPUT_DIR/phase3/backtest/threshold_grid",
)
parser.add_argument(
    "--thresholds",
    type=float,
    nargs="+",
    default=[2.5],
    help="차트로 그릴 threshold 목록",
)
parser.add_argument("--cost-bps", type=float, default=10.0, help="net active return 비용(bp)")
parser.add_argument(
    "--output-prefix",
    type=str,
    default="benchmark_excess",
    help="저장 파일 prefix",
)


def _threshold_tag(threshold: float) -> str:
    return f"{threshold:.1f}".replace(".", "_")


def _max_drawdown(cum_ret: pd.Series) -> float:
    wealth = 1.0 + cum_ret
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    return float(dd.min())


def _load_threshold_daily(grid_dir: Path, threshold: float) -> pd.DataFrame:
    p = grid_dir / f"daily_returns_th_{_threshold_tag(threshold)}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"daily returns 없음: {p}")
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def _load_threshold_perf(grid_dir: Path, threshold: float, cost_bps: float) -> pd.Series | None:
    p = grid_dir / f"performance_th_{_threshold_tag(threshold)}.parquet"
    if not p.exists():
        return None
    perf = pd.read_parquet(p)
    if "cost_bps" not in perf.columns:
        return None
    row = perf[np.isclose(perf["cost_bps"].astype(float), float(cost_bps))]
    return row.iloc[0] if not row.empty else None


def _build_plot_df(
    daily: pd.DataFrame,
    perf_row: pd.Series | None,
    cost_bps: float,
) -> pd.DataFrame:
    out = daily[["date", "sp500_ret", "gross_active_ret"]].copy()

    n_days = len(out)
    entry_notional = float(perf_row.get("entry_notional", 0.0)) if perf_row is not None else 0.0
    avg_daily_slippage = float(perf_row.get("avg_daily_slippage", 0.0)) if perf_row is not None else 0.0
    daily_trade_cost = (float(cost_bps) / 10_000.0) * 2.0 * entry_notional / max(n_days, 1)

    out["net_active_ret"] = out["gross_active_ret"] - avg_daily_slippage - daily_trade_cost
    out["bm_cum_ret"] = (1.0 + out["sp500_ret"].fillna(0.0)).cumprod() - 1.0
    out["gross_active_cum"] = out["gross_active_ret"].fillna(0.0).cumsum()
    out["net_active_cum"] = out["net_active_ret"].fillna(0.0).cumsum()
    out["bm_plus_net_cum"] = (1.0 + out["sp500_ret"].fillna(0.0) + out["net_active_ret"].fillna(0.0)).cumprod() - 1.0
    out["bm_plus_gross_cum"] = (1.0 + out["sp500_ret"].fillna(0.0) + out["gross_active_ret"].fillna(0.0)).cumprod() - 1.0
    return out


def _summary_row(threshold: float, plot_df: pd.DataFrame, perf_row: pd.Series | None) -> dict:
    return {
        "threshold": threshold,
        "bm_cum_return": float(plot_df["bm_cum_ret"].iloc[-1]),
        "gross_active_cum": float(plot_df["gross_active_cum"].iloc[-1]),
        "net_active_cum": float(plot_df["net_active_cum"].iloc[-1]),
        "bm_plus_net_cum_return": float(plot_df["bm_plus_net_cum"].iloc[-1]),
        "net_active_max_drawdown": _max_drawdown(plot_df["net_active_cum"]),
        "bm_plus_net_max_drawdown": _max_drawdown(plot_df["bm_plus_net_cum"]),
        "net_excess_return_ann": float(perf_row.get("net_excess_return_ann", np.nan)) if perf_row is not None else np.nan,
        "information_ratio": float(perf_row.get("information_ratio", np.nan)) if perf_row is not None else np.nan,
        "annual_1way_turnover": float(perf_row.get("annual_1way_turnover", np.nan)) if perf_row is not None else np.nan,
    }


def main() -> None:
    args = parser.parse_args()
    backtest_dir = OUTPUT_DIR / "phase3" / "backtest"
    grid_dir = Path(args.grid_dir) if args.grid_dir else backtest_dir / "threshold_grid"
    out_dir = backtest_dir / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib이 필요합니다. 먼저 `uv sync` 또는 `uv add matplotlib`을 실행하세요.") from exc

    summary_rows = []
    combined_frames = []

    for threshold in args.thresholds:
        daily = _load_threshold_daily(grid_dir, threshold)
        perf_row = _load_threshold_perf(grid_dir, threshold, args.cost_bps)
        plot_df = _build_plot_df(daily, perf_row, args.cost_bps)
        plot_df.insert(1, "threshold", threshold)
        combined_frames.append(plot_df)
        summary_rows.append(_summary_row(threshold, plot_df, perf_row))

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        fig.suptitle(f"BM vs Enhanced Index Overlay | threshold={threshold:.1f}, cost={args.cost_bps:.0f}bp")

        axes[0].plot(plot_df["date"], plot_df["bm_cum_ret"] * 100.0, label="S&P500 BM", linewidth=1.5)
        axes[0].plot(plot_df["date"], plot_df["bm_plus_net_cum"] * 100.0, label="BM + net overlay", linewidth=1.5)
        axes[0].set_ylabel("Cumulative return (%)")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(loc="upper left")

        axes[1].plot(plot_df["date"], plot_df["gross_active_cum"] * 100.0, label="Gross active vs BM", linewidth=1.4)
        axes[1].plot(plot_df["date"], plot_df["net_active_cum"] * 100.0, label=f"Net active vs BM ({args.cost_bps:.0f}bp)", linewidth=1.6)
        axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        axes[1].set_ylabel("Cumulative excess return (%)")
        axes[1].grid(True, alpha=0.25)
        axes[1].legend(loc="upper left")

        fig.autofmt_xdate()
        fig.tight_layout()
        out_png = out_dir / f"{args.output_prefix}_th_{_threshold_tag(threshold)}.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        logger.info(f"차트 저장: {out_png}")

    combined = pd.concat(combined_frames, ignore_index=True)
    combined_csv = out_dir / f"{args.output_prefix}_timeseries.csv"
    summary_csv = out_dir / f"{args.output_prefix}_summary.csv"
    combined.to_csv(combined_csv, index=False)
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    logger.info(f"시계열 저장: {combined_csv}")
    logger.info(f"요약 저장: {summary_csv}")


if __name__ == "__main__":
    main()
