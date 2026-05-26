"""
Step 12.5 — Enhanced Index threshold별 연도별 성과 분해.
========================================================
step12 threshold grid 산출물을 이용해 특정 threshold들의 연도별
gross/net 성과, drawdown, turnover, 거래 수, slippage를 비교한다.

실행:
  uv run python scripts/step12_5_backtest_report.py --thresholds 2.3 2.4
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

import argparse
import logging

import numpy as np
import pandas as pd

from configs.paths import OUTPUT_DIR

STEP_NAME = "step12_5_backtest_report"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description="Step 12.5: threshold별 연도별 성과 분해")
parser.add_argument("--thresholds", type=float, nargs="+", default=[2.3, 2.4],
                    help="분석할 threshold 목록")
parser.add_argument("--cost-bps", type=float, nargs="+", default=[0.0, 5.0, 10.0, 20.0],
                    help="연도별 net 계산 비용 시나리오")
parser.add_argument("--grid-dir", type=str, default="",
                    help="threshold_grid 디렉터리. 기본은 data/result/phase3/backtest/threshold_grid")
parser.add_argument("--output-prefix", type=str, default="",
                    help="출력 파일 prefix")
args = parser.parse_args()


def _tag(threshold: float) -> str:
    return str(round(float(threshold), 1)).replace(".", "_")


def _max_drawdown(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return np.nan
    cum = np.cumsum(arr)
    peak = np.maximum.accumulate(cum)
    return float((cum - peak).min())


def _load_optional(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _yearly_for_threshold(threshold: float, grid_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tag = _tag(threshold)
    daily_path = grid_dir / f"daily_returns_th_{tag}.parquet"
    perf_path = grid_dir / f"performance_th_{tag}.parquet"
    trades_path = grid_dir / f"trades_th_{tag}.parquet"
    slippage_path = grid_dir / f"slippage_th_{tag}.parquet"
    active_path = grid_dir / f"active_positions_th_{tag}.parquet"

    if not daily_path.exists():
        raise FileNotFoundError(f"daily_returns 파일 없음: {daily_path}")

    daily = pd.read_parquet(daily_path)
    daily["date"] = pd.to_datetime(daily["date"])
    daily["year"] = daily["date"].dt.year

    trades = _load_optional(trades_path)
    if not trades.empty:
        trades["date"] = pd.to_datetime(trades["date"])
        trades["year"] = trades["date"].dt.year
        entry_trades = trades[trades["direction"].isin(["short", "long"])].copy()
    else:
        entry_trades = pd.DataFrame()

    slippage = _load_optional(slippage_path)
    if not slippage.empty:
        slippage["trade_date"] = pd.to_datetime(slippage["trade_date"])
        slippage["year"] = slippage["trade_date"].dt.year

    active = _load_optional(active_path)
    if not active.empty:
        active["date"] = pd.to_datetime(active["date"])
        active["year"] = active["date"].dt.year

    perf = _load_optional(perf_path)
    if not perf.empty:
        if "threshold" not in perf.columns:
            perf.insert(0, "threshold", threshold)
        else:
            perf["threshold"] = threshold

    rows: list[dict] = []
    for year, g in daily.groupby("year"):
        gross_arr = g["gross_active_ret"].to_numpy()
        n_days = len(g)

        if not entry_trades.empty:
            year_entries = entry_trades[entry_trades["year"] == year]
            n_entry_trades = int(len(year_entries))
            entry_notional = float(year_entries["active_weight"].abs().sum())
        else:
            n_entry_trades = np.nan
            entry_notional = np.nan

        if not slippage.empty and "weighted_slippage" in slippage.columns:
            sl_by_date = (
                slippage[slippage["year"] == year]
                .groupby("trade_date")["weighted_slippage"]
                .sum()
            )
            slippage_arr = g["date"].map(sl_by_date).fillna(0.0).to_numpy()
            avg_daily_slippage = float(slippage_arr.mean()) if len(slippage_arr) else 0.0
            total_slippage = float(slippage_arr.sum())
        else:
            slippage_arr = np.zeros(n_days)
            avg_daily_slippage = np.nan
            total_slippage = np.nan

        if not active.empty:
            active_year = active[active["year"] == year]
            avg_active_positions = (
                float(active_year.groupby("date")["permno"].count().mean())
                if not active_year.empty else np.nan
            )
        else:
            avg_active_positions = np.nan

        base = {
            "threshold": threshold,
            "year": int(year),
            "gross_excess_return": float(gross_arr.sum()),
            "gross_excess_return_ann": float(gross_arr.mean() * 252),
            "tracking_error_ann": float(gross_arr.std(ddof=1) * np.sqrt(252)) if len(gross_arr) > 1 else np.nan,
            "positive_day_ratio": float((gross_arr > 0).mean()) if len(gross_arr) else np.nan,
            "n_days": int(n_days),
            "n_entry_trades": n_entry_trades,
            "entry_notional": entry_notional,
            "annual_1way_turnover": float(entry_notional * 252 / n_days) if n_days and not np.isnan(entry_notional) else np.nan,
            "avg_active_positions": avg_active_positions,
            "avg_residual_proceeds_ratio": float(g["residual_proceeds_ratio"].mean()) if "residual_proceeds_ratio" in g else np.nan,
            "avg_long_dilution_ratio": float(g["long_dilution_ratio"].mean()) if "long_dilution_ratio" in g else np.nan,
            "avg_daily_slippage": avg_daily_slippage,
            "total_slippage": total_slippage,
        }

        te = base["tracking_error_ann"]
        for cost_bp in args.cost_bps:
            if not np.isnan(entry_notional):
                daily_cost = (cost_bp / 10_000.0) * 2.0 * entry_notional / max(n_days, 1)
            else:
                daily_cost = 0.0
            net_arr = gross_arr - slippage_arr - daily_cost
            suffix = f"{int(cost_bp)}bp"
            base[f"net_excess_return_{suffix}"] = float(net_arr.sum())
            base[f"net_excess_return_ann_{suffix}"] = float(net_arr.mean() * 252)
            base[f"information_ratio_{suffix}"] = (
                float((net_arr.mean() * 252) / te) if te and te > 0 else np.nan
            )
            base[f"max_drawdown_{suffix}"] = _max_drawdown(net_arr)

        rows.append(base)

    return pd.DataFrame(rows), perf


def main() -> None:
    out_dir = OUTPUT_DIR / "phase3" / "backtest"
    grid_dir = Path(args.grid_dir) if args.grid_dir else out_dir / "threshold_grid"
    if not grid_dir.exists():
        raise FileNotFoundError(f"threshold_grid 디렉터리 없음: {grid_dir}")

    yearly_rows: list[pd.DataFrame] = []
    perf_rows: list[pd.DataFrame] = []
    for th in args.thresholds:
        logger.info(f"threshold={th:.1f} 연도별 분해")
        yearly, perf = _yearly_for_threshold(float(th), grid_dir)
        yearly_rows.append(yearly)
        if not perf.empty:
            perf_rows.append(perf)

    yearly_df = pd.concat(yearly_rows, ignore_index=True)
    prefix = args.output_prefix or "threshold_"

    yearly_path = out_dir / f"{prefix}yearly_report.csv"
    yearly_df.to_csv(yearly_path, index=False)
    yearly_df.to_parquet(out_dir / f"{prefix}yearly_report.parquet", index=False)

    net_col = "net_excess_return_ann_10bp"
    pivot = yearly_df.pivot_table(
        index="threshold",
        columns="year",
        values=net_col if net_col in yearly_df.columns else "gross_excess_return_ann",
        aggfunc="first",
    ).reset_index()
    pivot_path = out_dir / f"{prefix}yearly_report_pivot.csv"
    pivot.to_csv(pivot_path, index=False)

    summary_agg = {
        "gross_excess_return_ann": "mean",
        "positive_day_ratio": "mean",
        "n_entry_trades": "mean",
        "annual_1way_turnover": "mean",
        "avg_active_positions": "mean",
    }
    for cost_bp in args.cost_bps:
        suffix = f"{int(cost_bp)}bp"
        summary_agg[f"net_excess_return_ann_{suffix}"] = "mean"
        summary_agg[f"information_ratio_{suffix}"] = "mean"
        summary_agg[f"max_drawdown_{suffix}"] = "min"

    summary = yearly_df.groupby("threshold").agg(summary_agg).reset_index()
    summary_path = out_dir / f"{prefix}comparison_summary.csv"
    summary.to_csv(summary_path, index=False)

    if perf_rows:
        perf_df = pd.concat(perf_rows, ignore_index=True)
        perf_df.to_csv(out_dir / f"{prefix}full_period_performance.csv", index=False)

    logger.info(f"저장: {yearly_path}")
    logger.info(f"저장: {pivot_path}")
    logger.info(f"저장: {summary_path}")

    logger.info("\n" + "=" * 86)
    logger.info("연도별 평균 비교 (10bp 기준):")
    logger.info(f"{'Th':>4} | {'GrossAnn':>9} | {'NetAnn':>8} | {'IR':>6} | {'MaxDD':>7} | {'Turnover':>8} | {'Trades/Y':>8}")
    logger.info("-" * 86)
    for _, row in summary.iterrows():
        logger.info(
            f"{row['threshold']:>4.1f} | "
            f"{row['gross_excess_return_ann']*100:>8.2f}% | "
            f"{row.get('net_excess_return_ann_10bp', np.nan)*100:>7.2f}% | "
            f"{row.get('information_ratio_10bp', np.nan):>6.2f} | "
            f"{row.get('max_drawdown_10bp', np.nan)*100:>6.2f}% | "
            f"{row['annual_1way_turnover']:>8.2f} | "
            f"{row['n_entry_trades']:>8.0f}"
        )
    logger.info("=" * 86 + "\n")
    logger.info(f"[{STEP_NAME}] 완료.")


if __name__ == "__main__":
    main()
