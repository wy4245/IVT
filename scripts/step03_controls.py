"""
Step 03 - FM Control Variables
- 재현 대상: Table 2 Panel A (10 control variables)
- 입력: cache/skew/weekly_skew_all.parquet, raw/crsp_daily_{year}.parquet,
        raw/options_{year}.parquet, raw/book_value.parquet
- 출력: cache/controls/controls_all.parquet, output/phase1/step03_controls_stats.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import argparse
import logging

import pandas as pd

from configs.paths import CACHE_DIR, OUTPUT_DIR
from configs.periods import START_YEAR, END_YEAR, PAPER_START, PAPER_END
from IVT.models.data_loader import LocalDataLoader
from IVT.modules.controls import (
    compute_all_controls,
    step03_validate_inputs,
    step03_validate_outputs,
)

# ── config ────────────────────────────────────────────────────────
STEP_NAME    = "step03_controls"
CONTROL_VARS = [
    "LOGSIZE", "BM", "LRET", "VOL_STOCK",
    "TURNOVER", "HSKEW", "PCR", "PVOL", "VOLUME", "OPEN",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
parser.add_argument("--freq",  type=str, default="W", choices=["D", "W"],
                    help="W=weekly controls (default, Phase 1), D=daily controls (Phase 2)")
args = parser.parse_args()
start_year, end_year, freq = args.start, args.end, args.freq

if freq == "D":
    raise NotImplementedError(
        "--freq D (일별 통제변수) 는 Phase 2에서 구현 예정.\n"
        "controls_all_daily.parquet 산출은 step_phase2_vw_skew.py 참조."
    )

# ── init ──────────────────────────────────────────────────────────
step03_validate_inputs(CACHE_DIR)
loader = LocalDataLoader()

# ── fetch ─────────────────────────────────────────────────────────
weekly_skew = pd.read_parquet(CACHE_DIR / "skew" / "weekly_skew_all.parquet")
logger.info(f"Loaded weekly SKEW: {len(weekly_skew):,} rows")

crsp_daily  = loader.load_crsp_daily(start_year, end_year)
logger.info(f"Loaded CRSP daily: {len(crsp_daily):,} rows")

opts        = loader.load_options_for_controls(start_year, end_year)
logger.info(f"Loaded options for controls: {len(opts):,} rows")

book_value  = loader.load_book_value()
logger.info(f"Loaded book value: {len(book_value):,} rows")

# ── main ──────────────────────────────────────────────────────────
controls = compute_all_controls(crsp_daily, opts, book_value, weekly_skew)
logger.info(f"Controls computed: {len(controls):,} rows, {controls['permno'].nunique()} stocks")

(CACHE_DIR / "controls").mkdir(parents=True, exist_ok=True)
controls.to_parquet(CACHE_DIR / "controls" / "controls_all.parquet", index=False)
logger.info(f"controls_all.parquet 저장 완료: {len(controls):,} rows")

stats = {}
for var in CONTROL_VARS:
    if var in controls.columns:
        col = controls[var]
        stats[var] = {
            "missing_rate": col.isna().mean(),
            "mean":         col.mean(),
            "std":          col.std(),
            "median":       col.median(),
            "min":          col.min(),
            "max":          col.max(),
            "count":        col.notna().sum(),
        }
        logger.info(f"{var}: missing={col.isna().mean():.4f}, mean={col.mean():.4f}, std={col.std():.4f}")
    else:
        logger.warning(f"{var} not found in controls output")

stats_df = pd.DataFrame(stats).T
out_dir = OUTPUT_DIR / "phase1" / "weekly"
out_dir.mkdir(parents=True, exist_ok=True)
stats_df.to_csv(out_dir / "step03_controls_stats.csv")

step03_validate_outputs(stats_df)

if "week_end_tue" in controls.columns:
    paper_mask = (
        (controls["week_end_tue"].dt.year >= PAPER_START)
        & (controls["week_end_tue"].dt.year <= PAPER_END)
    )
    paper_sub = controls[paper_mask]
    logger.info(
        f"Paper period ({PAPER_START}-{PAPER_END}): "
        f"{len(paper_sub):,} rows, {paper_sub['permno'].nunique()} stocks"
    )

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
controls.to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet", index=False)
