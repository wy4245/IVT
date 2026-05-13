"""
Phase 2 Step: Volume-Weighted SKEW Analysis
- 논문 Table 2 Panel B (FM 회귀, VW SKEW) 재현
- 논문 Table 3 Panel B (포트폴리오, VW SKEW) 재현

입력: raw/options_{year}.parquet (via load_options_with_prices)
출력:
    cache/skew/daily_vw_skew_all.parquet
    cache/skew/weekly_vw_skew_all.parquet
    output/phase2/vw_skew_fm_{period}.csv       ← Table 2 Panel B
    output/phase2/vw_skew_portfolio_{period}.csv ← Table 3 Panel B

검증 목표 (논문 Table 2 Panel B, 1996-2005):
  Reg I (VW, no controls): coef=-0.0223, t=-4.30
  Reg II (VW, controls):   coef=-0.0216, t=-4.09
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import argparse
import logging

import pandas as pd

from configs.paths import CACHE_DIR, OUTPUT_DIR
from configs.params import NW_LAG_DEFAULT
from configs.periods import START_YEAR, END_YEAR, PAPER_START, PAPER_END
from IVT.models.data_loader import LocalDataLoader
from IVT.modules.weekly_skew import (
    compute_vw_skew,
    compute_weekly_vw_skew,
)
from IVT.modules.fama_macbeth import run_fama_macbeth, CONTROL_COLS
from IVT.modules.portfolio import (
    build_weekly_portfolio,
    compute_portfolio_alpha,
    compute_portfolio_excess_ret,
    step05_apply_delisting_returns,
)
from IVT.utils.date_utils import compute_weekly_return_windows, build_weekly_ret_from_daily

# ── config ────────────────────────────────────────────────────────
STEP_NAME = "step_phase2_vw_skew"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
args = parser.parse_args()
start_year, end_year = args.start, args.end

# ── init ──────────────────────────────────────────────────────────
loader = LocalDataLoader()
skew_dir = CACHE_DIR / "skew"
skew_dir.mkdir(parents=True, exist_ok=True)
out_dir = OUTPUT_DIR / "phase2"
out_dir.mkdir(parents=True, exist_ok=True)

# ── fetch: VW SKEW 계산 ───────────────────────────────────────────
all_daily_vw = []
for y in range(start_year, end_year + 1):
    logger.info(f"Processing VW SKEW {y}...")
    try:
        opts_y = loader.load_options_with_prices(y, y)
        if opts_y.empty:
            logger.warning(f"Year {y}: no options data, skipping.")
            continue
        daily_vw_y = compute_vw_skew(opts_y)
        tmp = skew_dir / f"daily_vw_skew_{y}.parquet.tmp"
        out = skew_dir / f"daily_vw_skew_{y}.parquet"
        daily_vw_y.to_parquet(tmp, index=False)
        tmp.replace(out)
        all_daily_vw.append(daily_vw_y)
        logger.info(f"  Year {y}: {len(daily_vw_y):,} rows, {daily_vw_y['permno'].nunique()} stocks")
    except Exception as e:
        logger.warning(f"Year {y} VW SKEW error: {e}")

if not all_daily_vw:
    raise RuntimeError("No VW SKEW data produced.")

daily_vw_all = pd.concat(all_daily_vw, ignore_index=True)
weekly_vw_all = compute_weekly_vw_skew(daily_vw_all)

tmp = skew_dir / "daily_vw_skew_all.parquet.tmp"
daily_vw_all.to_parquet(tmp, index=False)
tmp.replace(skew_dir / "daily_vw_skew_all.parquet")

tmp = skew_dir / "weekly_vw_skew_all.parquet.tmp"
weekly_vw_all.to_parquet(tmp, index=False)
tmp.replace(skew_dir / "weekly_vw_skew_all.parquet")

logger.info(
    f"VW SKEW 저장 완료: daily {len(daily_vw_all):,} rows, "
    f"weekly {len(weekly_vw_all):,} rows"
)

# ── fetch: 수익률 / FF3 ────────────────────────────────────────────
trading_days   = pd.DatetimeIndex(sorted(loader.load_trading_days(start_year, end_year)))
windows        = compute_weekly_return_windows(trading_days)
crsp_daily_ret = loader.load_crsp_for_weekly_ret(start_year, end_year)
dlret          = loader.load_dlret()
mktcap         = loader.load_crsp_mktcap(start_year, end_year)
ff_weekly      = loader.load_ff_factors(freq="W", week_windows=windows)

crsp_daily_ret = step05_apply_delisting_returns(crsp_daily_ret, dlret)
weekly_ret     = build_weekly_ret_from_daily(crsp_daily_ret, windows)

# controls (optional — for FM Panel B comparison)
ctrl_path = CACHE_DIR / "controls" / "controls_all.parquet"
if ctrl_path.exists():
    controls = pd.read_parquet(ctrl_path)
    controls["week_end_tue"] = pd.to_datetime(controls["week_end_tue"])
else:
    controls = None
    logger.warning("Controls 파일 없음 — FM Reg II (VW+controls) 건너뜀")

# ── main ──────────────────────────────────────────────────────────
# VW SKEW 컬럼을 skew_weekly 이름으로 rename하여 FM / portfolio 함수 재사용
weekly_vw = weekly_vw_all.rename(columns={"skew_vw_weekly": "skew_weekly"})
weekly_vw["week_end_tue"] = pd.to_datetime(weekly_vw["week_end_tue"])

for period_name, yr_start, yr_end in [
    ("paper", PAPER_START, PAPER_END),
    ("full",  start_year,  end_year),
]:
    logger.info(f"\n{'='*60}\nPeriod: {period_name} ({yr_start}-{yr_end})\n{'='*60}")

    vw_sub = weekly_vw[
        (weekly_vw["week_end_tue"].dt.year >= yr_start)
        & (weekly_vw["week_end_tue"].dt.year <= yr_end)
    ].copy()
    if vw_sub.empty:
        logger.warning(f"{period_name}: VW SKEW 데이터 없음")
        continue

    # ── Table 2 Panel B: FM 회귀 ────────────────────────────────
    panel = vw_sub.merge(
        weekly_ret[["permno", "week_end_tue", "ret_weekly"]],
        on=["permno", "week_end_tue"], how="inner",
    )
    if controls is not None:
        panel = panel.merge(controls, on=["permno", "week_end_tue"], how="left")

    fm_rows = []
    for reg_name, ctrl in [("Reg_I_noctl", None), ("Reg_II_withctl", CONTROL_COLS if controls is not None else None)]:
        avail = [c for c in (ctrl or []) if ctrl and c in panel.columns]
        reg = run_fama_macbeth(panel, y_col="ret_weekly", signal_col="skew_weekly",
                               control_cols=avail or None, nw_lag=NW_LAG_DEFAULT)
        if reg["summary"].empty or "skew_weekly" not in reg["summary"].index:
            continue
        row = reg["summary"].loc["skew_weekly"]
        fm_rows.append({
            "regression": reg_name, "skew_coef": row["mean"], "skew_t": row["t_stat"],
            "avg_r2": reg["avg_r2"], "n_weeks": reg["n_weeks"],
        })
        logger.info(f"  {reg_name}: coef={row['mean']:.4f}, t={row['t_stat']:.2f}")

    if period_name == "paper" and fm_rows:
        logger.info("\n=== Validation vs Table 2 Panel B ===")
        for r in fm_rows:
            if "noctl" in r["regression"]:
                logger.info(f"  Reg I : coef={r['skew_coef']:.4f} (목표: -0.0223), t={r['skew_t']:.2f} (목표: -4.30)")
            else:
                logger.info(f"  Reg II: coef={r['skew_coef']:.4f} (목표: -0.0216), t={r['skew_t']:.2f} (목표: -4.09)")

    if fm_rows:
        pd.DataFrame(fm_rows).to_csv(out_dir / f"vw_skew_fm_{period_name}.csv", index=False)

    # ── Table 3 Panel B: 포트폴리오 ─────────────────────────────
    ret_sub = weekly_ret[
        (weekly_ret["week_end_tue"].dt.year >= yr_start)
        & (weekly_ret["week_end_tue"].dt.year <= yr_end)
    ].copy()
    mc_sub = mktcap[
        (mktcap["date"].dt.year >= yr_start)
        & (mktcap["date"].dt.year <= yr_end)
    ].copy()

    if not ret_sub.empty:
        port = build_weekly_portfolio(vw_sub, ret_sub, mc_sub)
        ff_sub = ff_weekly.loc[ff_weekly.index.isin(port["week_end_tue"].unique())]

        excess = compute_portfolio_excess_ret(port, ff_sub)
        alpha  = compute_portfolio_alpha(port, ff_sub, nw_lag=NW_LAG_DEFAULT)

        logger.info(f"\n=== {period_name} VW SKEW Portfolio (Table 3 Panel B) ===")
        logger.info(excess[["quintile", "mean", "t_stat"]].to_string(index=False))
        ls_a = alpha[alpha["quintile"] == "Q1-Q5"]
        if not ls_a.empty:
            logger.info(
                f"  Q1-Q5 FF3 alpha: {ls_a['alpha'].values[0]*10000:.1f}bp, "
                f"t={ls_a['alpha_t'].values[0]:.2f}"
            )

        excess.to_csv(out_dir / f"vw_skew_portfolio_excess_{period_name}.csv", index=False)
        alpha.to_csv(out_dir / f"vw_skew_portfolio_alpha_{period_name}.csv", index=False)

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
pd.DataFrame([{
    "n_daily_vw": len(daily_vw_all),
    "n_weekly_vw": len(weekly_vw_all),
    "permnos": weekly_vw_all["permno"].nunique(),
}]).to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet", index=False)
logger.info(f"캐시 저장: {CACHE_DIR / 'scripts' / STEP_NAME}.parquet")
