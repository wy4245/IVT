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

from configs.paths import CACHE_DIR, OUTPUT_DIR, RAW_DIR, REFERENCE_DIR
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
parser.add_argument("--score-file",        type=str,   default="composite_score.parquet",
                    help="CACHE_DIR/signals 아래 score 파일명 또는 전체 경로")
parser.add_argument("--threshold-grid",    action="store_true",
                    help="abs threshold 2.1~3.0 grid를 실행하고 threshold별 성과를 저장")
parser.add_argument("--grid-start",        type=float, default=2.1,
                    help="threshold grid 시작값")
parser.add_argument("--grid-end",          type=float, default=3.0,
                    help="threshold grid 종료값")
parser.add_argument("--grid-step",         type=float, default=0.1,
                    help="threshold grid 간격")
parser.add_argument("--run-label",         type=str,   default="",
                    help="비교 실험용 출력 label. 지정 시 threshold_grid_<label> 폴더/파일에 저장")
parser.add_argument("--entry-frequency",   type=str,   default="daily",
                    choices=["daily", "weekly"],
                    help="신규 진입 주기. daily=매일, weekly=주 1회")
parser.add_argument("--rebalance-weekday", type=int,   default=0,
                    help="weekly 진입 요일. Monday=0, Friday=4")
parser.add_argument("--size-mode",         type=str,   default="equal",
                    choices=["equal", "score_strength"],
                    help="active weight 산정 방식")
parser.add_argument("--score-size-cap",    type=float, default=4.0,
                    help="score_strength sizing이 100%% cap에 도달하는 절대 score")
args = parser.parse_args()
start_year: int  = args.start
end_year: int    = args.end


# ── 보조 로드 ─────────────────────────────────────────────────────────────────

def load_composite_score() -> pd.DataFrame:
    score_path = Path(args.score_file)
    if not score_path.is_absolute():
        score_path = CACHE_DIR / "signals" / args.score_file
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
    sp500_csv = REFERENCE_DIR / "sp500_list.csv"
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

    if args.threshold_grid:
        run_label = args.run_label.strip()
        label_suffix = f"_{run_label}" if run_label else ""
        grid_dir = out_dir / f"threshold_grid{label_suffix}"
        grid_dir.mkdir(parents=True, exist_ok=True)

        thresholds = np.round(
            np.arange(args.grid_start, args.grid_end + args.grid_step / 2, args.grid_step),
            1,
        )
        logger.info(
            f"threshold grid 실행: {thresholds.tolist()} "
            f"(score_file={args.score_file})"
        )

        perf_rows: list[pd.DataFrame] = []
        for th in thresholds:
            logger.info(f"=== threshold={th:.1f} 실행 ===")
            results = run_enhanced_backtest(
                composite_score_df=composite_score_df,
                sp500_weights_df=sp500_weights_df,
                crsp_df=crsp_df,
                vix_df=vix_df,
                max_hold_days=args.max_hold_days,
                abs_hi_threshold=float(th),
                abs_lo_threshold=-float(th),
                entry_pctile=args.entry_pctile,
                signal_exit_alpha=args.signal_exit_alpha,
                cost_bps_list=[0.0, 5.0, 10.0, 20.0],
                bullish=not args.bearish_only,
                eval_start=args.eval_start,
                entry_frequency=args.entry_frequency,
                rebalance_weekday=args.rebalance_weekday,
                size_mode=args.size_mode,
                score_size_cap=args.score_size_cap,
            )

            tag = str(th).replace(".", "_")
            perf = results["performance"].copy()
            perf.insert(0, "threshold", float(th))
            perf_rows.append(perf)

            perf.to_parquet(grid_dir / f"performance_th_{tag}.parquet", index=False)
            results["daily_returns"].to_parquet(
                grid_dir / f"daily_returns_th_{tag}.parquet",
                index=False,
            )
            results["trades"].to_parquet(
                grid_dir / f"trades_th_{tag}.parquet",
                index=False,
            )
            results["active_positions"].to_parquet(
                grid_dir / f"active_positions_th_{tag}.parquet",
                index=False,
            )
            results["slippage_breakdown"].to_parquet(
                grid_dir / f"slippage_th_{tag}.parquet",
                index=False,
            )

            r10 = perf[perf["cost_bps"] == 10.0]
            if not r10.empty:
                row = r10.iloc[0]
                logger.info(
                    f"threshold={th:.1f} 10bp | "
                    f"gross={row['gross_excess_return_ann']*100:.2f}% "
                    f"net={row['net_excess_return_ann']*100:.2f}% "
                    f"IR={row['information_ratio']:.2f} "
                    f"turnover={row['annual_1way_turnover']:.2f} "
                    f"trades={int(row['n_entry_trades'])}"
                )

        if perf_rows:
            grid_perf = pd.concat(perf_rows, ignore_index=True)
            score_stem = Path(args.score_file).stem
            out_csv = out_dir / f"threshold_optimization_step12_{score_stem}{label_suffix}.csv"
            out_parquet = out_dir / f"threshold_optimization_step12_{score_stem}{label_suffix}.parquet"
            grid_perf.to_csv(out_csv, index=False)
            grid_perf.to_parquet(out_parquet, index=False)
            logger.info(f"threshold grid 통합 저장: {out_csv}")

            logger.info("\n" + "=" * 92)
            logger.info("threshold grid 성과 요약 (10bp 기준):")
            logger.info(
                f"{'Th':>4} | {'Gross':>8} | {'Net':>8} | {'IR':>6} | "
                f"{'TE':>6} | {'MaxDD':>7} | {'Turnover':>8} | {'Trades':>8}"
            )
            logger.info("-" * 92)
            r10 = grid_perf[grid_perf["cost_bps"] == 10.0].sort_values("threshold")
            for _, row in r10.iterrows():
                logger.info(
                    f"{row['threshold']:>4.1f} | "
                    f"{row['gross_excess_return_ann']*100:>7.2f}% | "
                    f"{row['net_excess_return_ann']*100:>7.2f}% | "
                    f"{row['information_ratio']:>6.2f} | "
                    f"{row['tracking_error_ann']*100:>5.2f}% | "
                    f"{row['max_active_drawdown']*100:>6.2f}% | "
                    f"{row['annual_1way_turnover']:>8.2f} | "
                    f"{int(row['n_entry_trades']):>8}"
                )
            logger.info("=" * 92 + "\n")

            scripts_cache = CACHE_DIR / "scripts"
            scripts_cache.mkdir(parents=True, exist_ok=True)
            grid_perf.to_parquet(
                scripts_cache / f"{STEP_NAME}_threshold_grid.parquet",
                index=False,
            )
        logger.info(f"[{STEP_NAME}] threshold grid 완료.")
        return

    logger.info(
        f"백테스트 설정:\n"
        f"  max_hold_days={args.max_hold_days}\n"
        f"  abs_hi_threshold={args.abs_hi} (절대 SHORT 임계값)\n"
        f"  abs_lo_threshold={args.abs_lo} (절대 LONG 임계값)\n"
        f"  entry_pctile={args.entry_pctile} (deprecated, unused)\n"
        f"  signal_exit_alpha={args.signal_exit_alpha}\n"
        f"  bullish={not args.bearish_only}\n"
        f"  eval_start={args.eval_start}\n"
        f"  entry_frequency={args.entry_frequency}\n"
        f"  rebalance_weekday={args.rebalance_weekday}\n"
        f"  size_mode={args.size_mode}\n"
        f"  score_size_cap={args.score_size_cap}"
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
        entry_frequency=args.entry_frequency,
        rebalance_weekday=args.rebalance_weekday,
        size_mode=args.size_mode,
        score_size_cap=args.score_size_cap,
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
