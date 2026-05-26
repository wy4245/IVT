"""
Step 10.5 — 단일 시그널 연도별 성과/turnover 리포트.
=====================================================
step10 산출물(all_signals, selected_features/threshold grid)을 이용해
모든 지표 또는 selected 지표의 threshold별 연도별 전략 성과를 정리한다.

출력:
  data/result/phase3/signal_validation/yearly_signal_performance.csv
  data/result/phase3/signal_validation/yearly_signal_performance_pivot.csv
  data/result/phase3/signal_validation/signal_turnover_summary.csv
  data/result/phase3/signal_validation/signal_report_summary.csv

실행:
  uv run python scripts/step10_5_signal_report.py --mode selected
  uv run python scripts/step10_5_signal_report.py --mode all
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

from configs.paths import CACHE_DIR, OUTPUT_DIR, REFERENCE_DIR
from configs.periods import START_YEAR, END_YEAR
from IVT.models.data_loader import LocalDataLoader
from IVT.modules.signal_validation import DEFAULT_THRESHOLD_GRID, run_signal_backtest_series
from IVT.utils.date_utils import build_weekly_ret_from_daily, compute_weekly_return_windows

STEP_NAME = "step10_5_signal_report"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description="Step 10.5: 지표별 연도별 성과/turnover 리포트")
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end", type=int, default=END_YEAR)
parser.add_argument("--mode", choices=["selected", "all"], default="selected",
                    help="selected=selected_features의 best threshold만, all=모든 signal x 2.1~3.0")
parser.add_argument("--eval-start", type=str, default="2010-01-01")
parser.add_argument("--max-hold-weeks", type=int, default=4)
parser.add_argument("--cost-bps", type=float, default=10.0)
parser.add_argument("--top-k", type=int, default=0,
                    help="selected mode에서 상위 K개만 사용. 0이면 전체 selected 사용")
parser.add_argument("--signals-file", type=str, default="all_signals.parquet",
                    help="CACHE_DIR/signals 아래 파일명 또는 전체 경로")
parser.add_argument("--selected-features", type=str, default="",
                    help="selected_features 파일 경로. 기본은 phase3/signal_validation/selected_features")
parser.add_argument("--output-prefix", type=str, default="",
                    help="출력 파일 prefix. 미지정 시 mode별 기본 이름")
parser.add_argument("--stable-top-k", type=int, default=15,
                    help="all mode에서 안정성 기준 selected feature 저장 개수")
args = parser.parse_args()


def _load_signals() -> pd.DataFrame:
    path = Path(args.signals_file)
    if not path.is_absolute():
        path = CACHE_DIR / "signals" / args.signals_file
    if not path.exists():
        raise FileNotFoundError(f"signals 파일 없음: {path}")

    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= pd.Timestamp(args.eval_start)].copy()
    if "permno" in df.columns and "date" in df.columns:
        df = df.set_index(["permno", "date"])
    logger.info(f"signals 로드: {path} {df.shape}")
    return df


def _load_selected_features() -> pd.DataFrame:
    base = OUTPUT_DIR / "phase3" / "signal_validation"
    candidates = [
        Path(args.selected_features) if args.selected_features else None,
        base / "selected_features.parquet",
        base / "selected_features.csv",
        base / "threshold_optimization_top3.csv",
    ]
    path = next((p for p in candidates if p is not None and p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            "selected feature 파일 없음. 먼저 step10을 실행하거나 --mode all을 사용하세요."
        )

    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    df = df.rename(columns={
        "threshold": "best_threshold",
        "net_excess_return_ann": "best_net_excess_return_ann",
        "gross_excess_return_ann": "best_gross_excess_return_ann",
    })
    if "signal_col" not in df.columns or "best_threshold" not in df.columns:
        raise ValueError(f"selected feature 필수 컬럼 누락: {path}")
    sort_cols = [c for c in ["best_net_excess_return_ann", "n_trades"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols, ascending=[False] * len(sort_cols))
    if args.top_k and args.top_k > 0:
        df = df.head(args.top_k)
    logger.info(f"selected features 로드: {path} ({len(df)}개)")
    return df[["signal_col", "best_threshold"]].copy()


def _load_weekly_returns(loader: LocalDataLoader) -> pd.DataFrame:
    trading_days = pd.DatetimeIndex(sorted(loader.load_trading_days(args.start, args.end)))
    windows = compute_weekly_return_windows(trading_days)
    crsp_daily = loader.load_crsp_for_weekly_ret(args.start, args.end)
    weekly_ret = build_weekly_ret_from_daily(crsp_daily, windows)
    weekly_ret = weekly_ret.rename(columns={"week_end_tue": "date", "ret_weekly": "weekly_ret"})
    weekly_ret["date"] = pd.to_datetime(weekly_ret["date"])
    weekly_ret = weekly_ret[weekly_ret["date"] >= pd.Timestamp(args.eval_start)].copy()
    logger.info(f"주별 수익률 로드: {len(weekly_ret):,} rows")
    return weekly_ret


def _load_sp500_weekly_ret(loader: LocalDataLoader) -> pd.Series | None:
    for p in [REFERENCE_DIR / "sp500_return.csv", CACHE_DIR / "sp500_return.parquet"]:
        if p.exists():
            df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)
            df["date"] = pd.to_datetime(df.iloc[:, 0])
            ret_col = [c for c in df.columns if c.lower() in ("ret", "return", "weekly_ret", "sp500_ret")]
            if not ret_col:
                ret_col = [df.columns[-1]]
            df = df[["date", ret_col[0]]].rename(columns={ret_col[0]: "sp500_ret"}).sort_values("date")
            df["sp500_ret"] = pd.to_numeric(df["sp500_ret"], errors="coerce")
            df = df.dropna(subset=["sp500_ret"])

            trading_days = pd.DatetimeIndex(sorted(loader.load_trading_days(args.start, args.end)))
            windows = compute_weekly_return_windows(trading_days)
            mapped = pd.merge_asof(
                df.sort_values("date"),
                windows.sort_values("ret_start_date"),
                left_on="date",
                right_on="ret_start_date",
                direction="backward",
            )
            mapped = mapped[
                (mapped["date"] > mapped["ret_start_date"])
                & (mapped["date"] <= mapped["ret_end_date"])
            ].copy()
            if mapped.empty:
                return None
            mapped["log1r"] = np.log1p(mapped["sp500_ret"])
            sp_ret = mapped.groupby("week_end_tue")["log1r"].sum().pipe(np.expm1).rename("sp500_ret")
            sp_ret.index = pd.to_datetime(sp_ret.index)
            sp_ret = sp_ret[sp_ret.index >= pd.Timestamp(args.eval_start)]
            logger.info(f"S&P500 주별 수익률 로드: {len(sp_ret):,} weeks")
            return sp_ret
    logger.warning("S&P500 return 파일 없음. short-only benchmark leg는 0으로 처리됨.")
    return None


def _build_jobs(signals_df: pd.DataFrame) -> list[tuple[str, float]]:
    signal_cols = list(signals_df.columns)
    if args.mode == "all":
        return [(col, float(th)) for col in signal_cols for th in DEFAULT_THRESHOLD_GRID]

    selected = _load_selected_features()
    jobs: list[tuple[str, float]] = []
    for _, row in selected.iterrows():
        col = str(row["signal_col"])
        if col not in signals_df.columns:
            logger.warning(f"selected signal이 all_signals에 없음: {col}")
            continue
        jobs.append((col, float(row["best_threshold"])))
    return jobs


def _aggregate_yearly(series_df: pd.DataFrame, signal_col: str, threshold: float) -> pd.DataFrame:
    if series_df.empty:
        return pd.DataFrame()
    df = series_df.copy()
    df["year"] = df["date"].dt.year
    rows: list[dict] = []
    for year, g in df.groupby("year"):
        net = g["net_excess_ret"].to_numpy()
        gross = g["gross_excess_ret"].to_numpy()
        cum = np.cumsum(net)
        peak = np.maximum.accumulate(cum) if len(cum) else np.array([])
        max_dd = float((cum - peak).min()) if len(cum) else np.nan
        rows.append({
            "signal_col": signal_col,
            "threshold": threshold,
            "year": int(year),
            "gross_excess_return": float(gross.sum()),
            "net_excess_return_10bp": float(net.sum()),
            "gross_excess_return_ann": float(gross.mean() * 52),
            "net_excess_return_ann_10bp": float(net.mean() * 52),
            "hit_rate": float((net > 0).mean()) if len(net) else np.nan,
            "max_drawdown": max_dd,
            "n_weeks": int(len(g)),
            "n_entry_trades": int(g["n_entry_trades"].sum()),
            "n_new_short_entries": int(g["n_new_short_entries"].sum()),
            "n_new_long_entries": int(g["n_new_long_entries"].sum()),
            "avg_active_names": float(g["active_slots"].mean()),
            "avg_short_names": float(g["n_short"].mean()),
            "avg_long_names": float(g["n_long"].mean()),
            "turnover_proxy": float(g["turnover_proxy"].sum()),
            "avg_weekly_turnover_proxy": float(g["turnover_proxy"].mean()),
            "cost_drag": float(g["cost_ret"].sum()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    out_dir = OUTPUT_DIR / "phase3" / "signal_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    signals_df = _load_signals()
    loader = LocalDataLoader()
    weekly_ret = _load_weekly_returns(loader)
    sp500_ret = _load_sp500_weekly_ret(loader)
    jobs = _build_jobs(signals_df)
    logger.info(f"리포트 대상 조합: {len(jobs):,}개 (mode={args.mode})")

    yearly_rows: list[pd.DataFrame] = []
    for idx, (signal_col, threshold) in enumerate(jobs, start=1):
        if idx == 1 or idx % 25 == 0:
            logger.info(f"[{idx}/{len(jobs)}] {signal_col} threshold={threshold:.1f}")
        sig_df = signals_df[[signal_col]].dropna()
        series_df = run_signal_backtest_series(
            signal_df=sig_df,
            returns_df=weekly_ret,
            signal_col=signal_col,
            sp500_ret=sp500_ret,
            max_hold_weeks=args.max_hold_weeks,
            cost_bps=args.cost_bps,
            abs_threshold=threshold,
        )
        yearly = _aggregate_yearly(series_df, signal_col, threshold)
        if not yearly.empty:
            yearly_rows.append(yearly)

    if not yearly_rows:
        logger.warning("연도별 리포트 결과 없음.")
        return

    yearly_df = pd.concat(yearly_rows, ignore_index=True)
    prefix = args.output_prefix or (f"{args.mode}_" if args.mode != "selected" else "")

    yearly_path = out_dir / f"{prefix}yearly_signal_performance.csv"
    yearly_df.to_csv(yearly_path, index=False)
    yearly_df.to_parquet(out_dir / f"{prefix}yearly_signal_performance.parquet", index=False)

    pivot = yearly_df.pivot_table(
        index=["signal_col", "threshold"],
        columns="year",
        values="net_excess_return_10bp",
        aggfunc="first",
    ).reset_index()
    pivot_path = out_dir / f"{prefix}yearly_signal_performance_pivot.csv"
    pivot.to_csv(pivot_path, index=False)

    summary = yearly_df.groupby(["signal_col", "threshold"]).agg(
        avg_annual_net=("net_excess_return_ann_10bp", "mean"),
        median_annual_net=("net_excess_return_ann_10bp", "median"),
        positive_year_ratio=("net_excess_return_10bp", lambda x: float((x > 0).mean())),
        total_net=("net_excess_return_10bp", "sum"),
        worst_year_net=("net_excess_return_10bp", "min"),
        best_year_net=("net_excess_return_10bp", "max"),
        avg_turnover_proxy=("turnover_proxy", "mean"),
        avg_trades_per_year=("n_entry_trades", "mean"),
        avg_active_names=("avg_active_names", "mean"),
        max_drawdown=("max_drawdown", "min"),
        n_years=("year", "nunique"),
    ).reset_index()
    positive_total = summary["total_net"].clip(lower=0.0).replace(0.0, np.nan)
    summary["max_year_contribution_ratio"] = (
        summary["best_year_net"].clip(lower=0.0) / positive_total
    ).replace([np.inf, -np.inf], np.nan)
    concentration = summary["max_year_contribution_ratio"].fillna(1.0).clip(lower=0.0)
    summary["stability_score"] = (
        summary["median_annual_net"].fillna(0.0)
        + 0.50 * summary["avg_annual_net"].fillna(0.0)
        + 0.02 * summary["positive_year_ratio"].fillna(0.0)
        - 0.50 * summary["worst_year_net"].fillna(0.0).abs()
        - 0.001 * summary["avg_turnover_proxy"].fillna(0.0)
        - 0.02 * concentration
    )
    summary = summary.sort_values(
        ["stability_score", "median_annual_net", "positive_year_ratio"],
        ascending=[False, False, False],
    )
    summary_path = out_dir / f"{prefix}signal_report_summary.csv"
    summary.to_csv(summary_path, index=False)
    summary.to_parquet(out_dir / f"{prefix}signal_report_summary.parquet", index=False)

    if args.mode == "all":
        stable = summary[
            (summary["median_annual_net"] > 0)
            & (summary["avg_annual_net"] > 0)
            & (summary["positive_year_ratio"] >= 0.50)
        ].copy()
        if stable.empty:
            stable = summary.head(args.stable_top_k).copy()
            stable["selection_reason"] = "fallback_top_stability_score"
        else:
            stable = stable.drop_duplicates("signal_col", keep="first").head(args.stable_top_k).copy()
            stable["selection_reason"] = "yearly_stability_filter"
        stable["best_threshold"] = stable["threshold"]
        stable["selected"] = True
        stable_cols = [
            "signal_col", "best_threshold", "stability_score",
            "avg_annual_net", "median_annual_net", "positive_year_ratio",
            "worst_year_net", "best_year_net", "total_net",
            "max_year_contribution_ratio", "avg_turnover_proxy",
            "avg_trades_per_year", "avg_active_names", "max_drawdown",
            "n_years", "selected", "selection_reason",
        ]
        stable = stable[[c for c in stable_cols if c in stable.columns]]
        stable_path = out_dir / "selected_features_stable.csv"
        stable.to_csv(stable_path, index=False)
        stable.to_parquet(out_dir / "selected_features_stable.parquet", index=False)
        logger.info(f"stable selected features 저장: {stable_path} ({len(stable)}개)")

    turnover = yearly_df[[
        "signal_col", "threshold", "year", "n_entry_trades",
        "avg_active_names", "turnover_proxy", "avg_weekly_turnover_proxy",
        "cost_drag",
    ]].copy()
    turnover_path = out_dir / f"{prefix}signal_turnover_summary.csv"
    turnover.to_csv(turnover_path, index=False)

    logger.info(f"저장: {yearly_path} ({len(yearly_df):,} rows)")
    logger.info(f"저장: {pivot_path}")
    logger.info(f"저장: {summary_path}")
    logger.info(f"저장: {turnover_path}")
    logger.info(f"[{STEP_NAME}] 완료.")


if __name__ == "__main__":
    main()
