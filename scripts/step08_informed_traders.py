"""
Step 08 - Informed Traders Analysis
- 재현 대상: Table 7 (Xing, Zhang, Zhao 2010)
- 입력: cache/skew/weekly_skew_all.parquet, cache/controls/controls_all.parquet,
        CRSP daily, options (delta)
- 출력: output/phase1/step08_turnover_interaction.csv,
        output/phase1/step08_delta_interaction.csv,
        cache/scripts/step08_informed_traders.parquet

FM regression with interaction terms (Eq. 3):
  RET = b0 + (b1 + c1*TURNOVER)*SKEW + b2'CONTROLS + ε
  RET = b0 + (b1 + c2*DELTA)*SKEW   + b2'CONTROLS + ε

검증 (Table 7, 1996-2005):  SKEW × TURNOVER coefficient: negative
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
    run_fama_macbeth_with_interaction,
    CONTROL_COLS,
    step08_build_regression_panel,
)
from IVT.modules.controls import step08_compute_weekly_delta
from IVT.utils.date_utils import compute_weekly_return_windows, build_weekly_ret_from_daily

# ── config ────────────────────────────────────────────────────────
STEP_NAME = "step08_informed_traders"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
parser.add_argument("--freq",  type=str, default="W", choices=["D", "W"],
                    help="W=weekly (default), D=daily (Phase 2)")
args = parser.parse_args()
start_year, end_year, freq = args.start, args.end, args.freq

if freq == "D":
    raise NotImplementedError("--freq D (일별 정보거래자 분석) 는 Phase 2에서 구현 예정.")

# ── init ──────────────────────────────────────────────────────────
skew_path = CACHE_DIR / "skew" / "weekly_skew_all.parquet"
ctrl_path = CACHE_DIR / "controls" / "controls_all.parquet"
if not skew_path.exists():
    raise FileNotFoundError(f"Weekly SKEW 파일 없음: {skew_path}")
if not ctrl_path.exists():
    raise FileNotFoundError(f"Controls 파일 없음: {ctrl_path}")
loader = LocalDataLoader()

# ── fetch ─────────────────────────────────────────────────────────
weekly_skew = pd.read_parquet(skew_path)
weekly_skew["week_end_tue"] = pd.to_datetime(weekly_skew["week_end_tue"])

controls = pd.read_parquet(ctrl_path)
controls["week_end_tue"] = pd.to_datetime(controls["week_end_tue"])

trading_days   = pd.DatetimeIndex(sorted(loader.load_trading_days(start_year, end_year)))
windows        = compute_weekly_return_windows(trading_days)
crsp_daily_ret = loader.load_crsp_for_weekly_ret(start_year, end_year)
weekly_ret     = build_weekly_ret_from_daily(crsp_daily_ret, windows)
logger.info(f"주별 수익률: {len(weekly_ret):,} rows")

delta_cache = CACHE_DIR / "controls" / "weekly_delta.parquet"
if delta_cache.exists():
    logger.info(f"DELTA 캐시 사용: {delta_cache}")
    weekly_delta = pd.read_parquet(delta_cache)
    weekly_delta["week_end_tue"] = pd.to_datetime(weekly_delta["week_end_tue"])
else:
    weekly_delta = step08_compute_weekly_delta(loader, start_year, end_year)
    if not weekly_delta.empty:
        delta_cache.parent.mkdir(parents=True, exist_ok=True)
        weekly_delta.to_parquet(delta_cache, index=False)
        logger.info(f"DELTA 캐시 저장: {delta_cache}")

# ── main ──────────────────────────────────────────────────────────
panel = step08_build_regression_panel(weekly_skew, controls, weekly_ret, weekly_delta)
logger.info(f"회귀 패널: {len(panel):,} rows, {panel['week_end_tue'].nunique()} weeks")

panel_paper = panel[
    (panel["week_end_tue"].dt.year >= PAPER_START)
    & (panel["week_end_tue"].dt.year <= PAPER_END)
].copy()
logger.info(f"Paper 기간 패널: {len(panel_paper):,} rows")

if panel_paper.empty or len(panel_paper) < 100:
    raise RuntimeError("Paper 기간 패널 데이터 부족 — 이전 스텝 결과를 확인하세요.")

out_dir = OUTPUT_DIR / "phase1" / "weekly"
out_dir.mkdir(parents=True, exist_ok=True)

available_controls = [c for c in CONTROL_COLS if c in panel_paper.columns]

baseline = run_fama_macbeth(panel_paper, y_col="ret_weekly", signal_col="skew_weekly",
                            control_cols=available_controls, nw_lag=NW_LAG_DEFAULT)
if not baseline["summary"].empty:
    logger.info(f"\nBaseline FM:\n{baseline['summary'].to_string()}")

for period_name, sub_panel in [("paper", panel_paper), ("full", panel)]:
    logger.info(f"\n{'='*60}\nPeriod: {period_name}\n{'='*60}")
    avail_ctrl = [c for c in CONTROL_COLS if c in sub_panel.columns]

    # TURNOVER interaction: RET = b0 + (b1 + c1*TURNOVER)*SKEW + b2'CONTROLS + ε
    if "TURNOVER" in sub_panel.columns:
        result_turnover = run_fama_macbeth_with_interaction(
            sub_panel, y_col="ret_weekly", signal_col="skew_weekly",
            interact_col="TURNOVER",
            control_cols=[c for c in avail_ctrl if c != "TURNOVER"],
            nw_lag=NW_LAG_DEFAULT,
        )
        if not result_turnover["summary"].empty:
            logger.info(f"\nSKEW × TURNOVER:\n{result_turnover['summary'].to_string()}")
            interact_key = "skew_weekly_x_TURNOVER"
            if interact_key in result_turnover["summary"].index:
                coef   = result_turnover["summary"].loc[interact_key, "mean"]
                t_stat = result_turnover["summary"].loc[interact_key, "t_stat"]
                logger.info(f"  SKEW × TURNOVER: coef={coef:.6f}, t={t_stat:.2f}")
                if period_name == "paper":
                    logger.info(f"  {'PASS' if coef < 0 else 'WARN'}: coef {'negative (expected)' if coef < 0 else 'positive (unexpected)'}")
            suffix = "_full" if period_name == "full" else ""
            result_turnover["summary"].to_csv(
                out_dir / f"step08_turnover_interaction{suffix}.csv"
            )

    # DELTA interaction: RET = b0 + (b1 + c2*DELTA)*SKEW + b2'CONTROLS + ε
    if "DELTA" in sub_panel.columns and sub_panel["DELTA"].notna().sum() >= 100:
        sub_with_delta = sub_panel.dropna(subset=["DELTA"]).copy()
        result_delta = run_fama_macbeth_with_interaction(
            sub_with_delta, y_col="ret_weekly", signal_col="skew_weekly",
            interact_col="DELTA", control_cols=avail_ctrl, nw_lag=NW_LAG_DEFAULT,
        )
        if not result_delta["summary"].empty:
            logger.info(f"\nSKEW × DELTA:\n{result_delta['summary'].to_string()}")
            suffix = "_full" if period_name == "full" else ""
            result_delta["summary"].to_csv(
                out_dir / f"step08_delta_interaction{suffix}.csv"
            )

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
pd.DataFrame([{
    "n_panel_rows": len(panel_paper),
    "n_weeks":      panel_paper["week_end_tue"].nunique(),
    "n_permnos":    panel_paper["permno"].nunique(),
    "has_turnover": "TURNOVER" in panel_paper.columns,
    "has_delta":    "DELTA"    in panel_paper.columns,
    "n_controls":   len(available_controls),
}]).to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet", index=False)
logger.info(f"캐시 저장: {CACHE_DIR / 'scripts' / STEP_NAME}.parquet")
