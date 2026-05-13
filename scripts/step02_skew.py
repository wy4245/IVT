"""
Step 02 - SKEW Computation (Daily-First)
- 재현 대상: Table 1 (Summary Statistics)
- 입력: raw/options_{year}.parquet (via load_options_with_prices)
- 출력 (--freq W 기본):
    cache/skew/daily_skew_all.parquet   ← 1차 산출물 (항상 저장)
    cache/skew/weekly_skew_all.parquet  ← derived (--freq W 시 추가 저장)
    output/phase1/weekly/step02_skew_stats.csv
- 출력 (--freq D):
    cache/skew/daily_skew_all.parquet 만 저장
    output/phase1/daily/step02_skew_stats.csv

Daily-First 원칙: daily_skew_all.parquet이 유일한 1차 산출물.
weekly_skew_all.parquet은 derived artifact.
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
from IVT.modules.weekly_skew import (
    compute_daily_skew,
    compute_weekly_skew,
    step02_validate_inputs,
    step02_validate_outputs,
)

# ── config ────────────────────────────────────────────────────────
STEP_NAME = "step02_skew"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
parser.add_argument("--freq",  type=str, default="W", choices=["D", "W"],
                    help="D=daily only, W=daily+weekly (default)")
args = parser.parse_args()
start_year, end_year, freq = args.start, args.end, args.freq

# ── init ──────────────────────────────────────────────────────────
loader = LocalDataLoader()
step02_validate_inputs(loader, start_year)

skew_dir = CACHE_DIR / "skew"
skew_dir.mkdir(parents=True, exist_ok=True)

out_dir = OUTPUT_DIR / "phase1" / ("daily" if freq == "D" else "weekly")
out_dir.mkdir(parents=True, exist_ok=True)

# ── fetch + main ──────────────────────────────────────────────────
all_daily = []
for y in range(start_year, end_year + 1):
    logger.info(f"Processing {y}...")
    try:
        opts_y = loader.load_options_with_prices(y, y)
        if opts_y.empty:
            logger.warning(f"Year {y}: no options data, skipping.")
            continue
        daily_y = compute_daily_skew(opts_y)
        tmp_path = skew_dir / f"daily_skew_{y}.parquet.tmp"
        out_path = skew_dir / f"daily_skew_{y}.parquet"
        daily_y.to_parquet(tmp_path, index=False)
        tmp_path.replace(out_path)
        all_daily.append(daily_y)
        logger.info(f"  Year {y}: {len(daily_y):,} rows, {daily_y['permno'].nunique()} stocks")
    except Exception as e:
        logger.warning(f"Year {y} error: {e}")

if not all_daily:
    raise RuntimeError("No daily SKEW data produced for any year.")

daily_all = pd.concat(all_daily, ignore_index=True)

# 1차 산출물: daily (항상 저장)
tmp = skew_dir / "daily_skew_all.parquet.tmp"
daily_all.to_parquet(tmp, index=False)
tmp.replace(skew_dir / "daily_skew_all.parquet")
logger.info(
    f"Saved daily_skew_all: {len(daily_all):,} rows, "
    f"{daily_all['permno'].nunique()} stocks"
)

# -- freq D 종료 또는 freq W 계속 --
if freq == "D":
    logger.info("[--freq D] daily_skew_all.parquet 저장 완료. 종료.")
    sys.exit(0)

# freq == W: weekly도 계산·저장
weekly_all = compute_weekly_skew(daily_all)

tmp_w = skew_dir / "weekly_skew_all.parquet.tmp"
weekly_all.to_parquet(tmp_w, index=False)
tmp_w.replace(skew_dir / "weekly_skew_all.parquet")
logger.info(
    f"Saved weekly_skew_all: {len(weekly_all):,} rows, "
    f"{weekly_all['permno'].nunique()} stocks, "
    f"{weekly_all['week_end_tue'].nunique()} weeks"
)

# ── 검증 통계 (논문 Table 1 기준, 1996-2005 서브샘플) ─────────────
paper_mask = (
    (weekly_all["week_end_tue"].dt.year >= PAPER_START)
    & (weekly_all["week_end_tue"].dt.year <= PAPER_END)
)
paper_sub = weekly_all[paper_mask]
paper_stats = {
    "skew_mean":           paper_sub["skew_weekly"].mean(),
    "skew_median":         paper_sub["skew_weekly"].median(),
    "skew_positive_ratio": (paper_sub["skew_weekly"] > 0).mean(),
    "n_obs_total":         len(paper_sub),
    "n_weeks":             paper_sub["week_end_tue"].nunique(),
    "avg_stocks_per_week": paper_sub.groupby("week_end_tue")["permno"].nunique().mean(),
}
if "iv_call_weekly" in paper_sub.columns:
    paper_stats["vol_atmc_mean"] = paper_sub["iv_call_weekly"].mean()
if "iv_put_weekly" in paper_sub.columns:
    paper_stats["vol_otmp_mean"] = paper_sub["iv_put_weekly"].mean()

step02_validate_outputs(paper_stats)

pd.DataFrame([paper_stats]).to_csv(out_dir / "step02_skew_stats_paper.csv", index=False)

full_stats = {
    "period": f"{start_year}-{end_year}",
    "skew_mean":           weekly_all["skew_weekly"].mean(),
    "skew_median":         weekly_all["skew_weekly"].median(),
    "skew_positive_ratio": (weekly_all["skew_weekly"] > 0).mean(),
    "n_obs_total":         len(weekly_all),
    "n_weeks":             weekly_all["week_end_tue"].nunique(),
    "avg_stocks_per_week": weekly_all.groupby("week_end_tue")["permno"].nunique().mean(),
}
pd.DataFrame([full_stats]).to_csv(out_dir / "step02_skew_stats_full.csv", index=False)
logger.info(f"Full period ({start_year}-{end_year}): {full_stats}")

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
weekly_all.to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet", index=False)
