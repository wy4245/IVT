"""
Step 06 - Persistence Analysis
- 재현 대상: Table 4 (Xing, Zhang, Zhao 2010)
- 입력: cache/skew/weekly_skew_all.parquet, cache/controls/controls_all.parquet,
        CRSP daily, FF3
- 출력: output/phase1/step06_{period}_panel_a_fm.csv,
        output/phase1/step06_{period}_panel_b_holding.csv,
        output/phase1/step06_{period}_panel_c_autocorr.csv,
        cache/scripts/step06_persistence.parquet

Panel A: FM regression with n-week forward returns (n=1,4,8,12,16,20,24)
Panel B: Portfolio cumulative holding period returns (n=4,8,12,16,20,24,28)
Panel C: SKEW autocorrelation (AR1-AR8)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import argparse
import logging

import numpy as np
import pandas as pd

from configs.paths import CACHE_DIR, OUTPUT_DIR
from configs.params import NW_LAG_DEFAULT
from configs.periods import START_YEAR, END_YEAR, PAPER_START, PAPER_END
from IVT.models.data_loader import LocalDataLoader
from IVT.modules.fama_macbeth import (
    run_fama_macbeth,
    CONTROL_COLS,
    step06_compute_n_week_forward_return,
)
from IVT.modules.portfolio import (
    compute_holding_period_returns,
    compute_portfolio_alpha,
    step05_apply_delisting_returns,
)
from IVT.utils.date_utils import compute_weekly_return_windows, build_weekly_ret_from_daily

# ── config ────────────────────────────────────────────────────────
STEP_NAME  = "step06_persistence"
HORIZONS_A = [1, 4, 8, 12, 16, 20, 24]   # Panel A: FM regression horizons (weeks)
HORIZONS_B = [4, 8, 12, 16, 20, 24, 28]  # Panel B: holding-period horizons (weeks)
TARGETS_A  = {1: -0.0089, 4: -0.0067, 8: -0.0040, 12: -0.0026, 16: -0.0043, 24: -0.0038}
TARGETS_B  = {4: 6.52, 8: 6.0, 12: 6.5, 16: 6.5, 20: 7.0, 24: 6.5, 28: 6.0}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
parser.add_argument("--freq",  type=str, default="W", choices=["D", "W"],
                    help="W=weekly (default), D=daily (Phase 2, 단위: 영업일)")
args = parser.parse_args()
start_year, end_year, freq = args.start, args.end, args.freq

if freq == "D":
    raise NotImplementedError(
        "--freq D (일별 지속성 분석) 는 Phase 2에서 구현 예정."
    )

# ── init ──────────────────────────────────────────────────────────
skew_path = CACHE_DIR / "skew" / "weekly_skew_all.parquet"
ctrl_path = CACHE_DIR / "controls" / "controls_all.parquet"
if not skew_path.exists():
    raise FileNotFoundError(f"Weekly SKEW 파일 없음: {skew_path}")
if not ctrl_path.exists():
    raise FileNotFoundError(f"Controls 파일 없음: {ctrl_path}")
loader = LocalDataLoader()

# ── fetch ─────────────────────────────────────────────────────────
logger.info("데이터 로드 중...")
weekly_skew = pd.read_parquet(skew_path)
weekly_skew["week_end_tue"] = pd.to_datetime(weekly_skew["week_end_tue"])

controls = pd.read_parquet(ctrl_path)
controls["week_end_tue"] = pd.to_datetime(controls["week_end_tue"])

trading_days   = pd.DatetimeIndex(sorted(loader.load_trading_days(start_year, end_year)))
windows        = compute_weekly_return_windows(trading_days)
crsp_daily_ret = loader.load_crsp_for_weekly_ret(start_year, end_year)
dlret          = loader.load_dlret()
mktcap         = loader.load_crsp_mktcap(start_year, end_year)
ff_weekly      = loader.load_ff_factors(freq="W", week_windows=windows)

# ── main ──────────────────────────────────────────────────────────
crsp_daily_ret = step05_apply_delisting_returns(crsp_daily_ret, dlret)
weekly_ret     = build_weekly_ret_from_daily(crsp_daily_ret, windows)
logger.info(f"주별 수익률: {len(weekly_ret):,} rows")

out_dir = OUTPUT_DIR / "phase1" / "weekly"
out_dir.mkdir(parents=True, exist_ok=True)
all_meta = {}

for period_name, yr_start, yr_end in [
    ("paper", PAPER_START, PAPER_END),
    ("full",  start_year,  end_year),
]:
    logger.info(f"\n{'='*60}\nPeriod: {period_name} ({yr_start}-{yr_end})\n{'='*60}")

    skew_sub = weekly_skew[
        (weekly_skew["week_end_tue"].dt.year >= yr_start)
        & (weekly_skew["week_end_tue"].dt.year <= yr_end)
    ].copy()
    if skew_sub.empty:
        logger.warning(f"{period_name} 기간 SKEW 데이터 없음")
        continue

    # ── Panel A: FM regression with n-week forward returns ────────
    logger.info("\n--- Panel A: FM regression with n-week forward returns ---")
    panel_a_results = []

    for n in HORIZONS_A:
        fwd_col = f"fwd_ret_{n}w"
        fwd_ret = step06_compute_n_week_forward_return(weekly_ret, n_weeks=n)
        if fwd_ret.empty:
            continue

        fm_panel = (
            skew_sub[["permno", "week_end_tue", "skew_weekly"]]
            .merge(controls, on=["permno", "week_end_tue"], how="inner")
            .merge(fwd_ret,  on=["permno", "week_end_tue"], how="inner")
        )
        if len(fm_panel) < 100:
            continue

        nw_lag             = max(0, n - 1)
        available_controls = [c for c in CONTROL_COLS if c in fm_panel.columns]
        fm_result          = run_fama_macbeth(fm_panel, y_col=fwd_col, signal_col="skew_weekly",
                                              control_cols=available_controls, nw_lag=nw_lag)
        if fm_result["summary"].empty:
            continue

        summary   = fm_result["summary"]
        skew_coef = summary.loc["skew_weekly", "mean"]   if "skew_weekly" in summary.index else float("nan")
        skew_t    = summary.loc["skew_weekly", "t_stat"] if "skew_weekly" in summary.index else float("nan")

        panel_a_results.append({
            "n_weeks": n, "skew_coef": skew_coef, "skew_t": skew_t,
            "nw_lag": nw_lag, "avg_r2": fm_result["avg_r2"],
            "n_weeks_used": fm_result["n_weeks"], "n_avg_firms": fm_result["n_avg_firms"],
        })
        logger.info(f"  n={n}: SKEW coef={skew_coef:.6f}, t={skew_t:.2f}")

    if panel_a_results:
        panel_a_df = pd.DataFrame(panel_a_results)
        logger.info(f"\n=== Panel A Summary ({period_name}) ===\n{panel_a_df.to_string(index=False)}")
        panel_a_df.to_csv(out_dir / f"step06_{period_name}_panel_a_fm.csv", index=False)
        if period_name == "paper":
            logger.info("\n=== Validation vs Table 4 Panel A ===")
            for _, row in panel_a_df.iterrows():
                n = int(row["n_weeks"])
                logger.info(f"  n={n}: coef={row['skew_coef']:.6f} (목표 {TARGETS_A.get(n,'?')}), t={row['skew_t']:.2f}")

    # ── Panel B: Portfolio cumulative holding period returns ───────
    logger.info("\n--- Panel B: Portfolio cumulative holding period returns ---")
    panel_b_results = []

    for n in HORIZONS_B:
        holding_port = compute_holding_period_returns(skew_sub, weekly_ret, mktcap, n_weeks=n)
        if holding_port.empty:
            continue

        nw_lag = max(0, n - 1)
        ff_sub = ff_weekly.loc[ff_weekly.index.isin(holding_port["week_end_tue"].unique())]
        try:
            alpha = compute_portfolio_alpha(holding_port, ff_sub, nw_lag=nw_lag)
        except Exception as e:
            logger.warning(f"  n={n} alpha 계산 실패: {e}")
            continue

        ls_row = alpha[alpha["quintile"] == "Q1-Q5"]
        if ls_row.empty:
            continue

        alpha_weekly = ls_row["alpha"].values[0]
        alpha_t      = ls_row["alpha_t"].values[0]
        alpha_annual = alpha_weekly * (52 / n)

        panel_b_results.append({
            "n_weeks": n, "alpha_weekly": alpha_weekly, "alpha_t": alpha_t,
            "alpha_annual": alpha_annual, "alpha_annual_pct": alpha_annual * 100,
            "nw_lag": nw_lag,
        })
        logger.info(f"  n={n}: Q1-Q5 alpha={alpha_weekly*10000:.1f}bp, t={alpha_t:.2f}, annual={alpha_annual*100:.2f}%")

    if panel_b_results:
        panel_b_df = pd.DataFrame(panel_b_results)
        panel_b_df.to_csv(out_dir / f"step06_{period_name}_panel_b_holding.csv", index=False)
        if period_name == "paper":
            logger.info("\n=== Validation vs Table 4 Panel B ===")
            for _, row in panel_b_df.iterrows():
                n = int(row["n_weeks"])
                logger.info(f"  n={n}: {row['alpha_annual_pct']:.2f}% (목표 ~{TARGETS_B.get(n,'?')}%)")

    # ── Panel C: SKEW autocorrelation ─────────────────────────────
    logger.info("\n--- Panel C: SKEW autocorrelation ---")
    skew_sorted = skew_sub.sort_values(["permno", "week_end_tue"])
    panel_c = {}
    for lag in range(1, 9):
        ac = (
            skew_sorted.groupby("permno")["skew_weekly"]
            .apply(lambda x: x.autocorr(lag=lag) if len(x) > lag else float("nan"))
            .dropna()
        )
        panel_c[f"AR{lag}"] = {
            "lag": lag, "mean_autocorr": ac.mean(),
            "median_autocorr": ac.median(), "n_firms": len(ac),
        }
        logger.info(f"  AR{lag}: mean={ac.mean():.4f}, median={ac.median():.4f}, n={len(ac)}")

    panel_c_df = pd.DataFrame(panel_c).T
    if not panel_c_df.empty:
        panel_c_df.to_csv(out_dir / f"step06_{period_name}_panel_c_autocorr.csv", index=False)
    if period_name == "paper" and "AR1" in panel_c:
        logger.info(f"\n=== Validation: AR1={panel_c['AR1']['mean_autocorr']:.4f} (논문 ~0.660) ===")

    all_meta[period_name] = {
        "panel_a_n_horizons": len(panel_a_results),
        "panel_b_n_horizons": len(panel_b_results),
        "panel_c_n_lags":     len(panel_c),
    }

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
pd.DataFrame(all_meta).T.to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet", index=False)
logger.info(f"캐시 저장: {CACHE_DIR / 'scripts' / STEP_NAME}.parquet")
