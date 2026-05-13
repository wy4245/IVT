"""
Step 05 - Long-Short Portfolio Strategy
- 재현 대상: Table 3 Panel A (Xing, Zhang, Zhao 2010)
- 입력: cache/skew/weekly_skew_all.parquet, CRSP daily, dlret, FF3
- 출력: output/phase1/step05_{period}_excess_ret.csv,
        output/phase1/step05_{period}_ff3_alpha.csv,
        output/phase1/step05_survivorship.csv,
        cache/scripts/step05_portfolio.parquet

검증 목표 (Table 3, Panel A, 1996-2005):
  Q1 excess ret: 24bp/week  |  Q5 excess ret: 8bp/week  |  Q1-Q5: 16bp/week
  FF3 Alpha Q1-Q5: 21bp/week ± 10bp, t=2.93  |  Annualized: 10.90%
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
from IVT.modules.portfolio import (
    build_weekly_portfolio,
    compute_portfolio_alpha,
    compute_portfolio_excess_ret,
    step05_apply_delisting_returns,
    step05_validate_paper_results,
    step05_survivorship_diagnosis,
)
from IVT.utils.date_utils import compute_weekly_return_windows, build_weekly_ret_from_daily

# ── config ────────────────────────────────────────────────────────
STEP_NAME = "step05_portfolio"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
parser.add_argument("--freq",  type=str, default="W", choices=["D", "W"],
                    help="W=weekly portfolio (default, Phase 1), D=daily portfolio (Phase 2)")
args = parser.parse_args()
start_year, end_year, freq = args.start, args.end, args.freq

if freq == "D":
    raise NotImplementedError(
        "--freq D (일별 포트폴리오) 는 Phase 2에서 구현 예정.\n"
        "일별 리밸런싱은 회전율 약 5배 → gross alpha와 break-even 비용 함께 제시 필수."
    )

# ── init ──────────────────────────────────────────────────────────
skew_path = CACHE_DIR / "skew" / "weekly_skew_all.parquet"
if not skew_path.exists():
    raise FileNotFoundError(f"Weekly SKEW 파일 없음: {skew_path}")
loader = LocalDataLoader()

# ── fetch ─────────────────────────────────────────────────────────
weekly_skew = pd.read_parquet(skew_path)
weekly_skew["week_end_tue"] = pd.to_datetime(weekly_skew["week_end_tue"])
logger.info(f"Weekly SKEW: {len(weekly_skew):,} rows, {weekly_skew['permno'].nunique()} permnos")

trading_days    = pd.DatetimeIndex(sorted(loader.load_trading_days(start_year, end_year)))
windows         = compute_weekly_return_windows(trading_days)
crsp_daily_ret  = loader.load_crsp_for_weekly_ret(start_year, end_year)
dlret           = loader.load_dlret()
mktcap          = loader.load_crsp_mktcap(start_year, end_year)
ff_weekly       = loader.load_ff_factors(freq="W", week_windows=windows)

# ── main ──────────────────────────────────────────────────────────
crsp_daily_ret = step05_apply_delisting_returns(crsp_daily_ret, dlret)
weekly_ret     = build_weekly_ret_from_daily(crsp_daily_ret, windows)
logger.info(f"주별 수익률: {len(weekly_ret):,} rows, {weekly_ret['permno'].nunique()} permnos")
logger.info(f"시가총액: {len(mktcap):,} rows")

portfolio = build_weekly_portfolio(weekly_skew, weekly_ret, mktcap)
logger.info(f"포트폴리오: {len(portfolio):,} rows, {portfolio['week_end_tue'].nunique()} weeks")

ff_weekly = ff_weekly.loc[ff_weekly.index.isin(portfolio["week_end_tue"].unique())]
logger.info(f"FF3 주별 팩터: {len(ff_weekly)} weeks")

out_dir = OUTPUT_DIR / "phase1" / "weekly"
out_dir.mkdir(parents=True, exist_ok=True)

for period_name, yr_start, yr_end in [
    ("paper", PAPER_START, PAPER_END),
    ("full",  start_year,  end_year),
]:
    period_mask = (
        (portfolio["week_end_tue"].dt.year >= yr_start)
        & (portfolio["week_end_tue"].dt.year <= yr_end)
    )
    period_sub = portfolio[period_mask]
    if period_sub.empty:
        logger.warning(f"{period_name} 기간 데이터 없음 ({yr_start}-{yr_end})")
        continue

    logger.info(f"\n{'='*60}\n  Period: {period_name} ({yr_start}-{yr_end})\n  Weeks: {period_sub['week_end_tue'].nunique()}\n{'='*60}")

    excess = compute_portfolio_excess_ret(period_sub, ff_weekly)
    exc = excess.copy()
    exc["mean_bp"] = exc["mean"] * 10000
    logger.info(f"\n=== {period_name} Excess Returns (bp/week) ===")
    logger.info(exc[["quintile", "mean_bp", "t_stat", "n"]].to_string(index=False))
    excess.to_csv(out_dir / f"step05_{period_name}_excess_ret.csv", index=False)

    alpha = compute_portfolio_alpha(period_sub, ff_weekly, nw_lag=NW_LAG_DEFAULT)
    alp = alpha.copy()
    alp["alpha_bp"]         = alp["alpha"] * 10000
    alp["alpha_annual_pct"] = alp["alpha_annual"] * 100
    logger.info(f"\n=== {period_name} FF3 Alpha ===")
    logger.info(alp[["quintile", "alpha_bp", "alpha_t", "alpha_annual_pct", "n"]].to_string(index=False))
    alpha.to_csv(out_dir / f"step05_{period_name}_ff3_alpha.csv", index=False)

    if period_name == "paper":
        step05_validate_paper_results(excess, alpha)

step05_survivorship_diagnosis(weekly_skew, dlret, portfolio, out_dir.parent.parent)

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
portfolio.to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet", index=False)
logger.info(f"캐시 저장: {CACHE_DIR / 'scripts' / STEP_NAME}.parquet")
