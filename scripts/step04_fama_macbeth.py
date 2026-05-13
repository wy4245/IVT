"""
Step 04 - Fama-MacBeth Regression (Table 2 Panel A)
- 재현 대상: Table 2 Panel A
  - Reg I : SKEW only          → coef -0.0061, t=-2.50
  - Reg II: SKEW + 10 controls → coef -0.0089, t=-3.86, Adj R²=8.52%
- 입력: cache/skew/weekly_skew_all.parquet, cache/controls/controls_all.parquet,
        raw/crsp_daily_{year}.parquet
- 출력: output/phase1/step04_{period}_{reg}_summary.csv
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
from IVT.modules.fama_macbeth import (
    run_fama_macbeth,
    CONTROL_COLS,
    step04_validate_inputs,
    step04_validate_outputs,
)
from IVT.utils.date_utils import compute_weekly_return_windows, build_weekly_ret_from_daily

# ── config ────────────────────────────────────────────────────────
STEP_NAME = "step04_fama_macbeth"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
parser.add_argument("--freq",  type=str, default="W", choices=["D", "W"],
                    help="W=weekly FM (default, Phase 1), D=daily FM (Phase 2)")
args = parser.parse_args()
start_year, end_year, freq = args.start, args.end, args.freq

if freq == "D":
    raise NotImplementedError(
        "--freq D (일별 FM 회귀) 는 Phase 2에서 구현 예정."
    )

# ── init ──────────────────────────────────────────────────────────
step04_validate_inputs(CACHE_DIR)
loader = LocalDataLoader()

# ── fetch ─────────────────────────────────────────────────────────
weekly_skew = pd.read_parquet(CACHE_DIR / "skew" / "weekly_skew_all.parquet")
controls    = pd.read_parquet(CACHE_DIR / "controls" / "controls_all.parquet")
logger.info(f"Loaded weekly SKEW: {len(weekly_skew):,} rows, controls: {len(controls):,} rows")

trading_days = pd.DatetimeIndex(sorted(loader.load_trading_days(start_year, end_year)))
windows      = compute_weekly_return_windows(trading_days)
crsp_daily   = loader.load_crsp_for_weekly_ret(start_year, end_year)
weekly_ret   = build_weekly_ret_from_daily(crsp_daily, windows)
logger.info(f"Weekly returns: {len(weekly_ret):,} rows")

# ── main ──────────────────────────────────────────────────────────
# SKEW(T) + ret(T) join (same week_end_tue, no additional shift)
panel = weekly_skew.merge(weekly_ret, on=["permno", "week_end_tue"], how="inner")
logger.info(f"Panel after SKEW-return merge: {len(panel):,} rows")

panel = panel.merge(controls, on=["permno", "week_end_tue"], how="left")
logger.info(f"Panel after controls merge: {len(panel):,} rows")

panel["fm_week"] = panel["week_end_tue"]
paper_mask = (
    (panel["fm_week"].dt.year >= PAPER_START)
    & (panel["fm_week"].dt.year <= PAPER_END)
)

results = {}
for period_name, mask in [
    ("paper", paper_mask),
    ("full",  pd.Series(True, index=panel.index)),
]:
    sub = panel[mask].copy()
    if sub.empty:
        logger.warning(f"{period_name} period: no data, skipping.")
        continue

    logger.info(f"\n{'='*50}\n{period_name}: {len(sub):,} obs, {sub['fm_week'].nunique()} weeks\n{'='*50}")

    reg1 = run_fama_macbeth(sub, y_col="ret_weekly", signal_col="skew_weekly",
                            control_cols=None, nw_lag=NW_LAG_DEFAULT, time_col="fm_week")

    available_controls = [c for c in CONTROL_COLS if c in sub.columns]
    missing_controls   = [c for c in CONTROL_COLS if c not in sub.columns]
    if missing_controls:
        logger.warning(f"Missing controls: {missing_controls}")

    reg2 = run_fama_macbeth(sub, y_col="ret_weekly", signal_col="skew_weekly",
                            control_cols=available_controls, nw_lag=NW_LAG_DEFAULT,
                            time_col="fm_week")

    results[period_name] = {"reg1": reg1, "reg2": reg2}

    for reg_name, reg in [("Reg I", reg1), ("Reg II", reg2)]:
        if "skew_weekly" in reg["summary"].index:
            logger.info(
                f"{reg_name}: SKEW coef={reg['summary'].loc['skew_weekly','mean']:.4f}, "
                f"t={reg['summary'].loc['skew_weekly','t_stat']:.2f}, "
                f"Avg R2={reg.get('avg_r2', float('nan')):.4f}"
            )

step04_validate_outputs(results)

out_dir = OUTPUT_DIR / "phase1" / "weekly"
out_dir.mkdir(parents=True, exist_ok=True)
for period_name, res in results.items():
    for reg_name, reg in res.items():
        out_path = out_dir / f"step04_{period_name}_{reg_name}_summary.csv"
        reg["summary"].to_csv(out_path)
        logger.info(f"Saved: {out_path}")

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
panel_cols = [c for c in ["permno", "week_end_tue", "fm_week", "skew_weekly", "ret_weekly"]
              if c in panel.columns]
panel[panel_cols].to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet", index=False)
