"""
Phase 2 Step: Out-of-Sample Analysis + Alpha Decay
- 6.1 In-sample vs Out-of-sample 비교
- IS : 1996-2005 (논문 원본 샘플)
- OOS: 2006-2025 (논문 이후 기간)
- Alpha Decay: 5년 단위 rolling window (1996-2000, 2001-2005, ..., 2021-2025)

- 입력:
    cache/skew/weekly_skew_all.parquet
    cache/controls/controls_all.parquet
    CRSP daily (via DataLoader)
    FF3 weekly (via DataLoader)
- 출력:
    output/phase2/oos_fm_comparison.csv      ← FM: IS vs OOS SKEW 계수
    output/phase2/oos_portfolio_alpha.csv    ← Portfolio alpha: IS vs OOS
    output/phase2/alpha_decay_5y.csv         ← 5년 rolling alpha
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
from configs.periods import START_YEAR, END_YEAR
from IVT.models.data_loader import LocalDataLoader
from IVT.modules.fama_macbeth import run_fama_macbeth, CONTROL_COLS
from IVT.modules.portfolio import (
    build_weekly_portfolio,
    compute_portfolio_alpha,
    step05_apply_delisting_returns,
)
from IVT.utils.date_utils import compute_weekly_return_windows, build_weekly_ret_from_daily

# ── config ────────────────────────────────────────────────────────
STEP_NAME = "step_phase2_oos"
IS_START, IS_END   = 1996, 2005
OOS_START, OOS_END = 2006, 2025
WINDOW_SIZE        = 5  # 5년 단위 alpha decay

# 6.4 OOS 성과 기준
OOS_FM_SIGN_CHECK    = "negative"    # OOS FM SKEW 계수 부호
OOS_ALPHA_THRESH     = 1.65          # t > 1.65 (one-sided 5%)
OOS_IS_SHARPE_THRESH = 0.40          # OOS/IS Sharpe ratio > 0.40

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
args = parser.parse_args()
start_year, end_year = args.start, args.end

# ── init ──────────────────────────────────────────────────────────
skew_path = CACHE_DIR / "skew" / "weekly_skew_all.parquet"
ctrl_path = CACHE_DIR / "controls" / "controls_all.parquet"
if not skew_path.exists():
    raise FileNotFoundError(f"Weekly SKEW 파일 없음: {skew_path}  (step02 먼저 실행)")
if not ctrl_path.exists():
    raise FileNotFoundError(f"Controls 파일 없음: {ctrl_path}  (step03 먼저 실행)")
loader = LocalDataLoader()

# ── fetch ─────────────────────────────────────────────────────────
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

panel = (
    weekly_skew.merge(weekly_ret, on=["permno", "week_end_tue"], how="inner")
    .merge(controls, on=["permno", "week_end_tue"], how="left")
)
logger.info(f"패널 구성 완료: {len(panel):,} rows")

out_dir = OUTPUT_DIR / "phase2"
out_dir.mkdir(parents=True, exist_ok=True)

# ── 1. IS vs OOS FM 비교 ─────────────────────────────────────────
fm_summary_rows = []

for label, yr_s, yr_e in [
    ("IS (1996-2005)",  IS_START,  IS_END),
    ("OOS (2006-2025)", OOS_START, OOS_END),
    ("Full (1996-2025)", start_year, end_year),
]:
    sub = panel[
        (panel["week_end_tue"].dt.year >= yr_s)
        & (panel["week_end_tue"].dt.year <= yr_e)
    ].copy()
    if sub.empty:
        logger.warning(f"{label}: 데이터 없음")
        continue

    avail_ctrl = [c for c in CONTROL_COLS if c in sub.columns]
    reg1 = run_fama_macbeth(sub, y_col="ret_weekly", signal_col="skew_weekly",
                            control_cols=None, nw_lag=NW_LAG_DEFAULT)
    reg2 = run_fama_macbeth(sub, y_col="ret_weekly", signal_col="skew_weekly",
                            control_cols=avail_ctrl, nw_lag=NW_LAG_DEFAULT)

    for reg_name, reg in [("Reg I", reg1), ("Reg II", reg2)]:
        if reg["summary"].empty or "skew_weekly" not in reg["summary"].index:
            continue
        row = reg["summary"].loc["skew_weekly"]
        fm_summary_rows.append({
            "period": label, "regression": reg_name,
            "skew_coef": row["mean"], "skew_t": row["t_stat"],
            "avg_r2": reg["avg_r2"], "n_weeks": reg["n_weeks"],
        })
        logger.info(f"{label} {reg_name}: coef={row['mean']:.6f}, t={row['t_stat']:.2f}")

if fm_summary_rows:
    fm_df = pd.DataFrame(fm_summary_rows)
    fm_df.to_csv(out_dir / "oos_fm_comparison.csv", index=False)
    logger.info(f"[Phase2] FM IS/OOS 비교 저장: {out_dir / 'oos_fm_comparison.csv'}")

    # 판단 기준 6.4
    oos_reg2 = fm_df[(fm_df["period"].str.startswith("OOS")) & (fm_df["regression"] == "Reg II")]
    if not oos_reg2.empty:
        oos_coef = oos_reg2["skew_coef"].values[0]
        logger.info(f"\n=== OOS 성과 판단 (6.4 기준) ===")
        logger.info(f"OOS FM SKEW 계수 부호: {'음수 (PASS)' if oos_coef < 0 else '양수 (FAIL)'}")

# ── 2. IS vs OOS Portfolio Alpha ──────────────────────────────────
alpha_rows = []

for label, yr_s, yr_e in [
    ("IS (1996-2005)",  IS_START,  IS_END),
    ("OOS (2006-2025)", OOS_START, OOS_END),
]:
    skew_sub = weekly_skew[
        (weekly_skew["week_end_tue"].dt.year >= yr_s)
        & (weekly_skew["week_end_tue"].dt.year <= yr_e)
    ].copy()
    ret_sub = weekly_ret[
        (weekly_ret["week_end_tue"].dt.year >= yr_s)
        & (weekly_ret["week_end_tue"].dt.year <= yr_e)
    ].copy()
    mc_sub = mktcap[
        (mktcap["date"].dt.year >= yr_s)
        & (mktcap["date"].dt.year <= yr_e)
    ].copy()

    if skew_sub.empty or ret_sub.empty:
        logger.warning(f"{label}: 데이터 부족")
        continue

    port = build_weekly_portfolio(skew_sub, ret_sub, mc_sub)
    ff_sub = ff_weekly.loc[ff_weekly.index.isin(port["week_end_tue"].unique())]
    alpha_df = compute_portfolio_alpha(port, ff_sub, nw_lag=NW_LAG_DEFAULT)

    ls_row = alpha_df[alpha_df["quintile"] == "Q1-Q5"]
    if not ls_row.empty:
        alpha_val = ls_row["alpha"].values[0]
        t_val     = ls_row["alpha_t"].values[0]
        alpha_ann = alpha_val * 52 * 100
        alpha_rows.append({
            "period": label, "alpha_weekly": alpha_val,
            "alpha_t": t_val, "alpha_annual_pct": alpha_ann,
        })
        logger.info(f"{label}: Q1-Q5 FF3 alpha={alpha_val*10000:.1f}bp/week, "
                    f"t={t_val:.2f}, annual={alpha_ann:.2f}%")
        if label.startswith("OOS"):
            logger.info(f"  OOS alpha t>1.65: {'PASS' if abs(t_val) > OOS_ALPHA_THRESH else 'WARN (t<1.65)'}")

if alpha_rows:
    alpha_port_df = pd.DataFrame(alpha_rows)
    alpha_port_df.to_csv(out_dir / "oos_portfolio_alpha.csv", index=False)

    # OOS/IS Sharpe ratio 비교
    if len(alpha_rows) >= 2:
        is_val  = next((r["alpha_weekly"] for r in alpha_rows if "IS" in r["period"]), None)
        oos_val = next((r["alpha_weekly"] for r in alpha_rows if "OOS" in r["period"]), None)
        if is_val and oos_val and is_val != 0:
            ratio = oos_val / is_val
            logger.info(f"\n=== OOS/IS Alpha 비율: {ratio:.3f} (기준: > {OOS_IS_SHARPE_THRESH}) ===")
            logger.info(f"  {'PASS' if ratio > OOS_IS_SHARPE_THRESH else 'WARN'}")

# ── 3. Alpha Decay: 5년 단위 rolling window ───────────────────────
logger.info("\n--- Alpha Decay: 5년 단위 rolling window ---")
decay_rows = []

all_years = range(start_year, end_year + 1)
windows_5y = [
    (y, y + WINDOW_SIZE - 1)
    for y in all_years
    if y + WINDOW_SIZE - 1 <= end_year
    and (y + WINDOW_SIZE - 1 - y + 1) == WINDOW_SIZE
]
# 5년 구간만 (non-overlapping): 1996-2000, 2001-2005, ...
windows_5y_nonoverlap = [
    (y, y + WINDOW_SIZE - 1)
    for y in range(start_year, end_year + 1, WINDOW_SIZE)
    if y + WINDOW_SIZE - 1 <= end_year
]

for yr_s, yr_e in windows_5y_nonoverlap:
    skew_sub = weekly_skew[
        (weekly_skew["week_end_tue"].dt.year >= yr_s)
        & (weekly_skew["week_end_tue"].dt.year <= yr_e)
    ].copy()
    ret_sub = weekly_ret[
        (weekly_ret["week_end_tue"].dt.year >= yr_s)
        & (weekly_ret["week_end_tue"].dt.year <= yr_e)
    ].copy()
    mc_sub = mktcap[
        (mktcap["date"].dt.year >= yr_s)
        & (mktcap["date"].dt.year <= yr_e)
    ].copy()
    pan_sub = panel[
        (panel["week_end_tue"].dt.year >= yr_s)
        & (panel["week_end_tue"].dt.year <= yr_e)
    ].copy()

    label = f"{yr_s}-{yr_e}"

    # FM SKEW 계수
    fm_coef, fm_t = np.nan, np.nan
    if len(pan_sub) >= 100:
        avail_ctrl = [c for c in CONTROL_COLS if c in pan_sub.columns]
        reg = run_fama_macbeth(pan_sub, y_col="ret_weekly", signal_col="skew_weekly",
                               control_cols=avail_ctrl, nw_lag=NW_LAG_DEFAULT)
        if not reg["summary"].empty and "skew_weekly" in reg["summary"].index:
            fm_coef = reg["summary"].loc["skew_weekly", "mean"]
            fm_t    = reg["summary"].loc["skew_weekly", "t_stat"]

    # Portfolio alpha
    alpha_val, alpha_t = np.nan, np.nan
    if not skew_sub.empty and not ret_sub.empty:
        try:
            port = build_weekly_portfolio(skew_sub, ret_sub, mc_sub)
            ff_sub = ff_weekly.loc[ff_weekly.index.isin(port["week_end_tue"].unique())]
            alpha_df = compute_portfolio_alpha(port, ff_sub, nw_lag=NW_LAG_DEFAULT)
            ls_row = alpha_df[alpha_df["quintile"] == "Q1-Q5"]
            if not ls_row.empty:
                alpha_val = ls_row["alpha"].values[0]
                alpha_t   = ls_row["alpha_t"].values[0]
        except Exception as e:
            logger.warning(f"  {label}: portfolio alpha 실패 — {e}")

    decay_rows.append({
        "window": label, "yr_start": yr_s, "yr_end": yr_e,
        "fm_skew_coef": fm_coef, "fm_skew_t": fm_t,
        "alpha_weekly": alpha_val, "alpha_t": alpha_t,
        "alpha_annual_pct": alpha_val * 52 * 100 if not np.isnan(alpha_val) else np.nan,
    })
    alpha_str = f"{alpha_val*10000:.1f}bp" if not np.isnan(alpha_val) else "NaN"
    logger.info(
        f"  {label}: FM coef={fm_coef:.6f} (t={fm_t:.2f}), "
        f"alpha={alpha_str} (t={alpha_t:.2f})"
    )

if decay_rows:
    decay_df = pd.DataFrame(decay_rows)
    decay_df.to_csv(out_dir / "alpha_decay_5y.csv", index=False)
    logger.info(f"\n[Phase2] Alpha Decay 저장: {out_dir / 'alpha_decay_5y.csv'}")
    logger.info(f"\n{decay_df[['window','fm_skew_coef','fm_skew_t','alpha_annual_pct','alpha_t']].to_string(index=False)}")

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
pd.DataFrame([{
    "n_panel_rows": len(panel),
    "n_fm_rows": len(fm_summary_rows),
    "n_decay_windows": len(decay_rows),
}]).to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet", index=False)
logger.info(f"캐시 저장: {CACHE_DIR / 'scripts' / STEP_NAME}.parquet")
