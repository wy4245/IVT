"""
Step 12 — Enhanced Index 백테스트.
====================================
composite score(step11)를 사용하여 인덱스 오버레이 백테스트 실행.
  - SHORT → 보유 포지션 0% 축소 (매도 대금 = proceeds_pool)
  - LONG  → proceeds_pool로 overweight (기본)
  - bearish-only는 ablation 비교용
  - 5거래일 Time-based Exit, Signal Exit + reentry_block
  - VIX 리스크 오버라이드 (Hard stop: VIX>60, Soft: 40<VIX≤60)
  - 거래비용 시나리오: 0/5/10/20bp (Realistic=10bp 기준)
  - 슬리피지: overnight gap + bid-ask + market impact 3성분

출력:
  data/result/phase3/backtest/daily_returns.parquet
  data/result/phase3/backtest/performance.parquet
  data/result/phase3/backtest/trades.parquet
  data/result/phase3/backtest/slippage.parquet

실행:
  python scripts/step12_enhanced_index_backtest.py
  python scripts/step12_enhanced_index_backtest.py --bearish-only
  python scripts/step12_enhanced_index_backtest.py --signal-exit-alpha 0.5
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

import argparse
import logging

import pandas as pd
import numpy as np

from configs.paths import CACHE_DIR, OUTPUT_DIR, RAW_DIR
from configs.periods import START_YEAR, END_YEAR
from IVT.models.data_loader import LocalDataLoader
from IVT.modules.enhanced_portfolio import run_enhanced_backtest

_ROOT = Path(__file__).resolve().parent.parent

STEP_NAME = "step12_enhanced_index_backtest"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description="Step 12: Enhanced Index 백테스트")
parser.add_argument("--start",             type=int,   default=START_YEAR)
parser.add_argument("--end",               type=int,   default=END_YEAR)
parser.add_argument("--max-hold-days",     type=int,   default=5)
parser.add_argument("--abs-hi",            type=float, default=2.0,
                    help="절대 SHORT 진입 임계값 (default B: +2.0)")
parser.add_argument("--abs-lo",            type=float, default=-2.0,
                    help="절대 LONG 진입 임계값 (default B: -2.0)")
parser.add_argument("--entry-pctile",      type=float, default=0.95,
                    help="Deprecated. 과거 cross-sectional fill 인자이며 현재 사용하지 않음")
parser.add_argument("--signal-exit-alpha", type=float, default=0.25,
                    help="Signal Exit 임계값 배율. 0=비활성, 0.25=25%%, 0.5=50%%")
parser.add_argument("--bearish-only",      action="store_true",
                    help="LONG leg를 끄고 bearish-only ablation 실행")
parser.add_argument("--eval-start",        type=str,   default="2010-01-01",
                    help="성과 평가 시작일")
args = parser.parse_args()
start_year: int  = args.start
end_year: int    = args.end


# ── 보조 로드 ─────────────────────────────────────────────────────────────────

def load_composite_score() -> pd.DataFrame:
    score_path = CACHE_DIR / "signals" / "composite_score.parquet"
    if score_path.exists():
        df = pd.read_parquet(score_path)
        logger.info(f"ML composite score 로드: {len(df):,} rows")
        return df

    # ML 없으면 단순 ZS_base_252 사용 (fallback)
    all_sig_path = CACHE_DIR / "signals" / "all_signals.parquet"
    if not all_sig_path.exists():
        raise FileNotFoundError(
            "composite_score.parquet 없음. step11 먼저 실행하거나\n"
            "all_signals.parquet (step10 출력)가 있어야 합니다."
        )
    df = pd.read_parquet(all_sig_path)
    df["date"] = pd.to_datetime(df["date"])

    # ZS_base_252 또는 첫 번째 ZS 컬럼을 score로 사용
    zs_cols = [c for c in df.columns if c.startswith("ZS_base") and "252" in c]
    if not zs_cols:
        zs_cols = [c for c in df.columns if c.startswith("ZS")]
    if not zs_cols:
        raise ValueError("사용 가능한 ZS 시그널 없음.")

    score_col = zs_cols[0]
    logger.warning(f"ML score 없음. fallback: {score_col} 을 composite score로 사용.")
    result = df[["permno", "date", score_col]].rename(columns={score_col: "score"}).dropna()
    return result


def load_sp500_weights(loader: LocalDataLoader) -> pd.DataFrame:
    """S&P 500 point-in-time 가중치 로드."""
    # CRSP dsp500list 기반 시가총액 가중치
    try:
        sp500 = loader.load_sp500_pit(start_year, end_year)
        if not sp500.empty and "weight" in sp500.columns:
            logger.info(f"S&P500 가중치 로드: {len(sp500):,} rows")
            return sp500
    except Exception as exc:
        logger.warning(f"load_sp500_pit 실패: {exc}")

    # Fallback: sp500_list.csv + CRSP 시가총액 계산
    sp500_csv = _ROOT / "data" / "reference" / "sp500_list.csv"
    if sp500_csv.exists():
        sp_list = pd.read_csv(sp500_csv)
        sp_list["start"] = pd.to_datetime(sp_list["start"])
        sp_list["ending"] = pd.to_datetime(sp_list["ending"])

        crsp = loader.load_crsp_daily(start_year, end_year)
        crsp["date"] = pd.to_datetime(crsp["date"])
        crsp["mktcap"] = crsp["prc_abs"] * crsp["shrout"].fillna(0)

        # 날짜별 구성종목 필터링 (point-in-time)
        result_rows: list[dict] = []
        for d in crsp["date"].unique():
            members = sp_list[
                (sp_list["start"] <= d) & (sp_list["ending"] >= d)
            ]["permno"].tolist()
            day_crsp = crsp[(crsp["date"] == d) & (crsp["permno"].isin(members))]
            total_mktcap = day_crsp["mktcap"].sum()
            if total_mktcap > 0:
                for _, row in day_crsp.iterrows():
                    result_rows.append({
                        "date": d,
                        "permno": int(row["permno"]),
                        "weight": float(row["mktcap"] / total_mktcap),
                    })
        sp500_df = pd.DataFrame(result_rows)
        logger.info(f"S&P500 가중치 계산 완료: {len(sp500_df):,} rows")
        return sp500_df

    logger.warning("S&P500 가중치 계산 불가. 동일가중 fallback.")
    # 마지막 fallback: 옵션 데이터 보유 종목 동일가중
    crsp = loader.load_crsp_daily(start_year, end_year)
    crsp["date"] = pd.to_datetime(crsp["date"])
    daily_counts = crsp.groupby("date")["permno"].count()
    rows = []
    for d, cnt in daily_counts.items():
        day_crsp = crsp[crsp["date"] == d]
        for perm in day_crsp["permno"]:
            rows.append({"date": d, "permno": int(perm), "weight": 1.0 / cnt})
    return pd.DataFrame(rows)


def load_vix() -> pd.DataFrame:
    for p in [CACHE_DIR / "vix.parquet", RAW_DIR / "vix.parquet"]:
        if p.exists():
            df = pd.read_parquet(p)
            df["date"] = pd.to_datetime(df["date"])
            rename = {c: "vix" for c in df.columns if c.lower() in ("close", "vix", "vixcls")}
            df = df.rename(columns=rename)
            if "vix" not in df.columns:
                df.columns = ["date", "vix"]
            logger.info(f"VIX 로드: {len(df):,} rows")
            return df[["date", "vix"]]
    logger.warning("VIX 없음 — 리스크 오버라이드 비활성.")
    return pd.DataFrame(columns=["date", "vix"])


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main() -> None:
    out_dir = OUTPUT_DIR / "phase3" / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = LocalDataLoader()

    # ── 데이터 로드 ───────────────────────────────────────────────────────
    composite_score_df = load_composite_score()
    sp500_weights_df   = load_sp500_weights(loader)
    crsp_df            = loader.load_crsp_daily(start_year, end_year)
    vix_df             = load_vix()

    logger.info(
        f"백테스트 설정:\n"
        f"  max_hold_days={args.max_hold_days}\n"
        f"  abs_hi_threshold={args.abs_hi} (절대 SHORT 임계값)\n"
        f"  abs_lo_threshold={args.abs_lo} (절대 LONG 임계값)\n"
        f"  entry_pctile={args.entry_pctile} (deprecated, unused)\n"
        f"  signal_exit_alpha={args.signal_exit_alpha}\n"
        f"  bullish={not args.bearish_only}\n"
        f"  eval_start={args.eval_start}"
    )

    # ── 백테스트 실행 ─────────────────────────────────────────────────────
    results = run_enhanced_backtest(
        composite_score_df=composite_score_df,
        sp500_weights_df=sp500_weights_df,
        crsp_df=crsp_df,
        vix_df=vix_df,
        max_hold_days=args.max_hold_days,
        abs_hi_threshold=args.abs_hi,
        abs_lo_threshold=args.abs_lo,
        entry_pctile=args.entry_pctile,
        signal_exit_alpha=args.signal_exit_alpha,
        cost_bps_list=[0.0, 5.0, 10.0, 20.0],
        bullish=not args.bearish_only,
        eval_start=args.eval_start,
    )

    # ── 결과 저장 ─────────────────────────────────────────────────────────
    def _save(df: pd.DataFrame, name: str) -> None:
        p = out_dir / f"{name}.parquet"
        tmp = out_dir / f"{name}.parquet.tmp"
        df.to_parquet(tmp, index=False)
        tmp.replace(p)
        logger.info(f"저장: {p} ({len(df):,} rows)")

    _save(results["daily_returns"],      "daily_returns")
    _save(results["active_positions"],   "active_positions")
    _save(results["trades"],             "trades")
    _save(results["slippage_breakdown"], "slippage")
    _save(results["performance"],        "performance")

    # ── 성과 요약 ─────────────────────────────────────────────────────────
    perf = results["performance"]
    if not perf.empty:
        logger.info(f"\n{'='*65}")
        logger.info("거래비용 시나리오별 성과 (2010년 이후):")
        logger.info(f"{'Cost':>5} | {'Gross Excess':>12} | {'Net Excess':>10} | {'IR':>6} | {'TE':>6} | {'MaxDD':>7}")
        logger.info("-" * 65)
        for _, row in perf.iterrows():
            logger.info(
                f"{int(row['cost_bps']):>4}bp | "
                f"{row['gross_excess_return_ann']*100:>11.2f}% | "
                f"{row['net_excess_return_ann']*100:>9.2f}% | "
                f"{row['information_ratio']:>6.2f} | "
                f"{row['tracking_error_ann']*100:>5.2f}% | "
                f"{row['max_active_drawdown']*100:>6.2f}%"
            )
        logger.info(f"{'='*65}\n")

    # 캐시
    scripts_cache = CACHE_DIR / "scripts"
    scripts_cache.mkdir(parents=True, exist_ok=True)
    perf.to_parquet(scripts_cache / f"{STEP_NAME}.parquet", index=False)

    logger.info(f"[{STEP_NAME}] 완료.")


if __name__ == "__main__":
    main()
