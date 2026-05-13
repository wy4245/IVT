"""
Step 07 - Earnings Surprise Analysis
- 재현 대상: Table 5 (Xing, Zhang, Zhao 2010)
- 입력: cache/skew/weekly_skew_all.parquet, IBES consensus, CRSP daily
- 출력: output/phase1/step07_{period}_panel_a_earnings.csv,
        output/phase1/step07_{period}_panel_b_fm.csv,
        cache/scripts/step07_earnings.parquet

Panel A: SKEW 분위별 n주 이내 어닝 서프라이즈 비교
Panel B: UE ~ SKEW + controls FM 회귀

검증 (n=12, 1996-2005):
  UE 차이 (Q1-Q5): $0.0063, t=3.04  |  SUE 차이 (Q1-Q5): 0.3369, t=2.88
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
from IVT.modules.controls import (
    step07_compute_earnings_surprise,
    step07_map_ibes_to_permno,
    step07_save_empty_results,
)
from IVT.modules.portfolio import step07_quintile_earnings_analysis
from IVT.modules.fama_macbeth import run_fama_macbeth, CONTROL_COLS
from IVT.utils.date_utils import assign_week_end_tuesday

# ── config ────────────────────────────────────────────────────────
STEP_NAME = "step07_earnings"
HORIZONS  = [4, 8, 12, 16, 20, 24]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
parser.add_argument("--freq",  type=str, default="W", choices=["D", "W"],
                    help="W=weekly (default), D=daily (Phase 2, 어닝 발표일 전후 영업일 기준)")
args = parser.parse_args()
start_year, end_year, freq = args.start, args.end, args.freq

if freq == "D":
    raise NotImplementedError("--freq D (일별 어닝 분석) 는 Phase 2에서 구현 예정.")

# ── init ──────────────────────────────────────────────────────────
skew_path = CACHE_DIR / "skew" / "weekly_skew_all.parquet"
if not skew_path.exists():
    raise FileNotFoundError(f"Weekly SKEW 파일 없음: {skew_path}")
loader = LocalDataLoader()

# ── fetch ─────────────────────────────────────────────────────────
weekly_skew = pd.read_parquet(skew_path)
weekly_skew["week_end_tue"] = pd.to_datetime(weekly_skew["week_end_tue"])
logger.info(f"Weekly SKEW: {len(weekly_skew):,} rows")

try:
    ibes_raw = loader.load_ibes()
    logger.info(f"IBES 원시 데이터: {len(ibes_raw):,} rows")
except Exception as e:
    logger.error(f"IBES 데이터 로드 실패: {e}")
    logger.error(
        "Table 5 재현에는 IBES 컨센서스 EPS 데이터가 필요합니다.\n"
        "WRDS SQL (fpi='6', 분기 EPS):\n"
        "  SELECT ticker, statpers, fpedats, numest, meanest, stdev, actual\n"
        "  FROM ibes.statsumu_epsus\n"
        "  WHERE fiscalp='QTR' AND fpi='6'"
    )
    step07_save_empty_results(OUTPUT_DIR, CACHE_DIR, STEP_NAME)
    sys.exit(0)

if ibes_raw.empty:
    logger.warning("IBES 데이터 비어 있음 — Table 5 재현 불가")
    step07_save_empty_results(OUTPUT_DIR, CACHE_DIR, STEP_NAME)
    sys.exit(0)

ctrl_path = CACHE_DIR / "controls" / "controls_all.parquet"
if ctrl_path.exists():
    controls = pd.read_parquet(ctrl_path)
    controls["week_end_tue"] = pd.to_datetime(controls["week_end_tue"])
else:
    controls = None
    logger.warning(f"Controls 파일 없음: {ctrl_path} — Panel B 건너뜀")

# ── main ──────────────────────────────────────────────────────────
ibes = step07_map_ibes_to_permno(ibes_raw, loader)
if ibes.empty:
    logger.error("IBES -> permno 매핑 실패 — Table 5 재현 불가")
    step07_save_empty_results(OUTPUT_DIR, CACHE_DIR, STEP_NAME)
    sys.exit(0)

earnings = step07_compute_earnings_surprise(ibes)
if earnings.empty:
    logger.error("어닝 서프라이즈 계산 실패")
    step07_save_empty_results(OUTPUT_DIR, CACHE_DIR, STEP_NAME)
    sys.exit(0)

logger.info(f"어닝 서프라이즈: {len(earnings):,} rows, {earnings['permno'].nunique()} permnos")

out_dir = OUTPUT_DIR / "phase1" / "weekly"
out_dir.mkdir(parents=True, exist_ok=True)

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
        continue

    # ── Panel A: quintile-based earnings surprise ──────────────────
    logger.info("\n--- Panel A: Quintile-based earnings surprise ---")
    panel_a_all = []
    for n in HORIZONS:
        result = step07_quintile_earnings_analysis(skew_sub, earnings, n_weeks=n)
        if result.empty:
            continue
        result["n_weeks"] = n
        panel_a_all.append(result)
        logger.info(f"  n={n}:\n{result.to_string(index=False)}")

        if n == 12 and period_name == "paper":
            ls_row = result[result["quintile"] == "Q1-Q5"]
            if not ls_row.empty:
                logger.info(f"\n=== Validation (n=12, {period_name}) ===")
                logger.info(f"  UE diff:  {ls_row['UE_mean'].values[0]:.4f}  (논문: 0.0063)")
                logger.info(f"  UE t:     {ls_row['UE_t'].values[0]:.2f}  (논문: 3.04)")
                logger.info(f"  SUE diff: {ls_row['SUE_mean'].values[0]:.4f}  (논문: 0.3369)")
                logger.info(f"  SUE t:    {ls_row['SUE_t'].values[0]:.2f}  (논문: 2.88)")

    if panel_a_all:
        pd.concat(panel_a_all, ignore_index=True).to_csv(
            out_dir / f"step07_{period_name}_panel_a_earnings.csv", index=False
        )

    # ── Panel B: FM regression (UE ~ SKEW + controls) ─────────────
    logger.info("\n--- Panel B: FM regression (UE ~ SKEW + controls) ---")
    panel_b_results = []

    if controls is not None:
        for n in HORIZONS:
            n_days = n * 7
            earn_sub              = earnings[["permno", "ann_date", "UE"]].copy()
            earn_sub["ann_date"]  = pd.to_datetime(earn_sub["ann_date"])
            earn_sub["earn_week"] = assign_week_end_tuesday(earn_sub["ann_date"])

            base_panel = (
                skew_sub[["permno", "week_end_tue", "skew_weekly"]]
                .merge(controls, on=["permno", "week_end_tue"], how="inner")
            )

            # 연도별 분할 merge — permno 기준 전체 교차결합 시 OOM
            chunks = []
            for yr in sorted(base_panel["week_end_tue"].dt.year.unique()):
                bp_yr    = base_panel[base_panel["week_end_tue"].dt.year == yr]
                yr_start = pd.Timestamp(year=yr, month=1, day=1)
                yr_end   = pd.Timestamp(year=yr, month=12, day=31) + pd.Timedelta(days=n_days)
                earn_yr  = earn_sub[(earn_sub["ann_date"] >= yr_start) & (earn_sub["ann_date"] <= yr_end)]
                if bp_yr.empty or earn_yr.empty:
                    continue
                m = bp_yr.merge(earn_yr, on="permno", how="inner")
                m["days_diff"] = (m["ann_date"] - m["week_end_tue"]).dt.days
                m = m[(m["days_diff"] > 0) & (m["days_diff"] <= n_days)]
                if not m.empty:
                    chunks.append(m)

            if not chunks:
                continue
            earn_matched = pd.concat(chunks, ignore_index=True)
            if len(earn_matched) < 100:
                continue

            agg_dict = {"UE": "mean", "skew_weekly": "first"}
            agg_dict.update({c: "first" for c in CONTROL_COLS if c in earn_matched.columns})
            earn_panel = earn_matched.groupby(["permno", "week_end_tue"]).agg(agg_dict).reset_index()

            available_controls = [c for c in CONTROL_COLS if c in earn_panel.columns]
            fm_result = run_fama_macbeth(earn_panel, y_col="UE", signal_col="skew_weekly",
                                         control_cols=available_controls, nw_lag=NW_LAG_DEFAULT)
            if fm_result["summary"].empty:
                continue

            summary   = fm_result["summary"]
            skew_coef = summary.loc["skew_weekly", "mean"]   if "skew_weekly" in summary.index else float("nan")
            skew_t    = summary.loc["skew_weekly", "t_stat"] if "skew_weekly" in summary.index else float("nan")

            panel_b_results.append({
                "n_weeks": n, "skew_coef": skew_coef, "skew_t": skew_t,
                "avg_r2": fm_result["avg_r2"],
                "n_weeks_used": fm_result["n_weeks"], "n_avg_firms": fm_result["n_avg_firms"],
            })
            logger.info(f"  n={n}: SKEW coef on UE={skew_coef:.6f}, t={skew_t:.2f}")

    if panel_b_results:
        pd.DataFrame(panel_b_results).to_csv(
            out_dir / f"step07_{period_name}_panel_b_fm.csv", index=False
        )

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
pd.DataFrame([{
    "n_ibes_rows":       len(earnings),
    "n_permnos_mapped":  earnings["permno"].nunique(),
}]).to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet", index=False)
logger.info(f"캐시 저장: {CACHE_DIR / 'scripts' / STEP_NAME}.parquet")
