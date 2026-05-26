"""
Step 10 — 56개 시그널 계산 + 개별 시그널 검증.
================================================
4종 SKEW 기반(SKEW_base, SKEW_VW, VS_base, VS_VW) × 13 variant
+ PCR_resid × 2 + IVRVspread_resid × 2 = 56개 시그널 산출.

입력:
  CACHE_DIR/skew/daily_skew_4bases_all.parquet  (step09 출력)
  CACHE_DIR/vix.parquet                          (VS 계산용)
  CRSP 일별 (LocalDataLoader)
  옵션 일별 (PCR 계산 시)

출력:
  CACHE_DIR/signals/all_signals.parquet          (56개 전체)
  CACHE_DIR/signals/validated_signals.parquet    (통과 시그널)
  data/result/phase3/signal_validation/          (시그널별 CSV + summary.csv)

실행:
  uv run python scripts/step10_compute_signals.py --start 1996 --end 2024
  uv run python scripts/step10_compute_signals.py --start 1996 --end 2024 --skip-pcr --skip-iv-rv
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

import argparse
import logging

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from configs.paths import CACHE_DIR, OUTPUT_DIR, RAW_DIR, REFERENCE_DIR
from configs.periods import START_YEAR, END_YEAR
from IVT.models.data_loader import LocalDataLoader
from IVT.modules.signal_features import compute_all_signals
from IVT.modules.signal_validation import (
    DEFAULT_THRESHOLD_GRID,
    run_threshold_grid_for_signal,
    select_features_from_threshold_grid,
    validate_all_signals,
)

STEP_NAME = "step10_compute_signals"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description="Step 10: 56개 시그널 계산 + 개별 검증")
parser.add_argument("--start",       type=int,  default=START_YEAR)
parser.add_argument("--end",         type=int,  default=END_YEAR)
parser.add_argument("--skip-pcr",    action="store_true")
parser.add_argument("--skip-iv-rv",  action="store_true")
parser.add_argument("--resid-window", type=int, default=504, help="PCR/IVRV residualization 창")
parser.add_argument("--skip-threshold-grid", action="store_true",
                    help="2.1~3.0 threshold grid 및 selected_features 산출을 건너뜀")
parser.add_argument("--selection-top-k", type=int, default=15,
                    help="threshold grid 기반 selected feature 최대 개수")
parser.add_argument("--eval-start", type=str, default="2010-01-01",
                    help="개별 시그널 검증/threshold grid 평가 시작일")
args = parser.parse_args()
start_year: int  = args.start
end_year: int    = args.end
skip_pcr: bool   = args.skip_pcr
skip_iv_rv: bool = args.skip_iv_rv
resid_window: int = args.resid_window
skip_threshold_grid: bool = args.skip_threshold_grid
selection_top_k: int = args.selection_top_k
eval_start_arg: str = args.eval_start


# ── 보조 로드 함수 ────────────────────────────────────────────────────────────

def write_multiindex_parquet(df: pd.DataFrame, path: Path) -> None:
    """
    MultiIndex DataFrame을 pandas reset_index() 없이 Parquet으로 저장.

    signals_df 규모에서는 reset_index()가 내부 block consolidation을 유발해
    수 GiB의 임시 float 배열을 추가로 만들 수 있다.
    """
    if not isinstance(df.index, pd.MultiIndex) or df.index.names != ["permno", "date"]:
        df.to_parquet(path, index=False)
        return

    arrays: list[pa.Array] = [
        pa.array(df.index.get_level_values("permno").to_numpy(copy=False), from_pandas=True),
        pa.array(df.index.get_level_values("date").to_numpy(copy=False), from_pandas=True),
    ]
    names = ["permno", "date"]

    for col in df.columns:
        arrays.append(pa.array(df[col].to_numpy(copy=False), from_pandas=True))
        names.append(str(col))

    table = pa.Table.from_arrays(arrays, names=names)
    pq.write_table(table, path)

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
    logger.warning("VIX 없음 — VS 시그널 건너뜀.")
    return pd.DataFrame(columns=["date", "vix"])


def load_weekly_returns(loader: LocalDataLoader) -> pd.DataFrame:
    """주별 수익률 로드 (수요일 기준 close-to-close)."""
    from IVT.utils.date_utils import compute_weekly_return_windows, build_weekly_ret_from_daily
    trading_days = pd.DatetimeIndex(sorted(loader.load_trading_days(start_year, end_year)))
    windows = compute_weekly_return_windows(trading_days)
    crsp_daily = loader.load_crsp_for_weekly_ret(start_year, end_year)
    weekly_ret = build_weekly_ret_from_daily(crsp_daily, windows)
    weekly_ret = weekly_ret.rename(columns={"week_end_tue": "date", "ret_weekly": "weekly_ret"})
    logger.info(f"주별 수익률: {len(weekly_ret):,} rows")
    return weekly_ret


def load_sp500_weekly_ret(loader: LocalDataLoader) -> pd.Series | None:
    for p in [REFERENCE_DIR / "sp500_return.csv", CACHE_DIR / "sp500_return.parquet"]:
        if p.exists():
            df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)
            df["date"] = pd.to_datetime(df.iloc[:, 0])
            ret_col = [c for c in df.columns if c.lower() in ("ret", "return", "weekly_ret", "sp500_ret")]
            if not ret_col:
                ret_col = [df.columns[-1]]
            df = df[["date", ret_col[0]]].rename(columns={ret_col[0]: "sp500_ret"}).sort_values("date")
            df["sp500_ret"] = pd.to_numeric(df["sp500_ret"], errors="coerce")
            df = df.dropna(subset=["sp500_ret"])

            from IVT.utils.date_utils import compute_weekly_return_windows

            trading_days = pd.DatetimeIndex(sorted(loader.load_trading_days(start_year, end_year)))
            windows = compute_weekly_return_windows(trading_days)
            if windows.empty:
                logger.warning("S&P500 주별 수익률: weekly windows 없음.")
                return None

            mapped = pd.merge_asof(
                df.sort_values("date"),
                windows.sort_values("ret_start_date"),
                left_on="date",
                right_on="ret_start_date",
                direction="backward",
            )
            mapped = mapped[
                (mapped["date"] > mapped["ret_start_date"])
                & (mapped["date"] <= mapped["ret_end_date"])
            ].copy()
            if mapped.empty:
                logger.warning("S&P500 주별 수익률: 매핑 결과 없음.")
                return None
            mapped["log1r"] = np.log1p(mapped["sp500_ret"])
            sp_ret = mapped.groupby("week_end_tue")["log1r"].sum().pipe(np.expm1).rename("sp500_ret")
            sp_ret.index = pd.to_datetime(sp_ret.index)
            logger.info(f"S&P500 주별 수익률: {len(sp_ret):,} weeks")
            return sp_ret
    logger.warning("S&P500 수익률 파일 없음.")
    return None


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main() -> None:
    signals_dir = CACHE_DIR / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)

    val_dir = OUTPUT_DIR / "phase3" / "signal_validation"
    val_dir.mkdir(parents=True, exist_ok=True)

    # ── 4종 SKEW 기반 로드 ────────────────────────────────────────────────────
    bases_path = CACHE_DIR / "skew" / "daily_skew_4bases_all.parquet"
    if not bases_path.exists():
        # 구버전 호환: 단일 base 파일
        bases_path = CACHE_DIR / "skew" / "daily_skew_all.parquet"
        if not bases_path.exists():
            raise FileNotFoundError(
                f"4종 SKEW 기반 파일 없음. step09 먼저 실행:\n"
                f"  uv run python scripts/step09_build_daily_skew.py"
            )
        logger.warning(f"4기반 파일 없음. 단일 base 사용: {bases_path}")

    logger.info(f"SKEW 기반 로드: {bases_path}")
    all_bases_df = pd.read_parquet(bases_path)
    all_bases_df["date"] = pd.to_datetime(all_bases_df["date"])

    # 구버전 컬럼명 호환 (skew → skew_base)
    if "skew" in all_bases_df.columns and "skew_base" not in all_bases_df.columns:
        all_bases_df = all_bases_df.rename(columns={"skew": "skew_base", "iv_put": "iv_put", "iv_call": "iv_call"})
    logger.info(f"  {len(all_bases_df):,} rows, {all_bases_df['permno'].nunique()} 종목")

    # ── 보조 데이터 로드 ──────────────────────────────────────────────────────
    vix_df = load_vix()
    loader = LocalDataLoader()

    # 모듈 수준 플래그를 함수 지역 변수로 복사 (재할당 시 UnboundLocalError 방지)
    _skip_pcr   = skip_pcr
    _skip_iv_rv = skip_iv_rv

    # 옵션 일별 데이터 (PCR용)
    options_df = None
    if not _skip_pcr:
        try:
            opts_raw = loader.load_options_for_controls_daily(start_year, end_year)
            options_df = opts_raw[["permno", "date", "put_vol", "call_vol"]].copy()
            logger.info(f"옵션 일별 로드: {len(options_df):,} rows (PCR용)")
        except Exception as exc:
            logger.warning(f"옵션 데이터 로드 실패: {exc}. PCR 건너뜀.")
            _skip_pcr = True

    # CRSP 일별 (IV-RV Spread용)
    crsp_df = None
    if not _skip_iv_rv and "iv_call" in all_bases_df.columns:
        try:
            crsp_df = loader.load_crsp_daily(start_year, end_year)
            logger.info(f"CRSP 일별 로드: {len(crsp_df):,} rows (IV-RV용)")
        except Exception as exc:
            logger.warning(f"CRSP 로드 실패: {exc}. IV-RV 건너뜀.")
            _skip_iv_rv = True

    # ── 56개 시그널 산출 ──────────────────────────────────────────────────────
    logger.info("=== 56개 시그널 계산 시작 ===")
    signals_df, diagnostics = compute_all_signals(
        all_bases_df=all_bases_df,
        vix_df=vix_df if not vix_df.empty else None,
        crsp_df=crsp_df,
        options_df=options_df,
        resid_window=resid_window,
        skip_pcr=_skip_pcr,
        skip_iv_rv=_skip_iv_rv,
    )

    if signals_df.empty:
        logger.error("시그널 계산 결과 없음.")
        return

    logger.info(f"총 {len(signals_df.columns)}개 시그널 산출 완료 (목표: 56)")
    logger.info(f"  시그널 목록: {sorted(signals_df.columns.tolist())}")

    # 전체 시그널 저장
    all_sig_path = signals_dir / "all_signals.parquet"
    tmp_all = signals_dir / "all_signals.parquet.tmp"
    write_multiindex_parquet(signals_df, tmp_all)
    tmp_all.replace(all_sig_path)
    logger.info(f"전체 시그널 저장: {all_sig_path}")

    # ── 주별 수익률 로드 (개별 시그널 검증용) ────────────────────────────────
    try:
        weekly_ret = load_weekly_returns(loader)
        sp500_ret  = load_sp500_weekly_ret(loader)
    except Exception as exc:
        logger.warning(f"주별 수익률 로드 실패: {exc}. 시그널 검증 건너뜀.")
        return

    # ── 개별 시그널 검증 (2010년 이후, plan.md 분석 기간) ────────────────────
    logger.info("=== 개별 시그널 검증 (2010년~ net excess return > 0% 기준) ===")
    eval_start = pd.Timestamp(eval_start_arg)

    # signals_df를 dict로 변환 (각 컬럼 → 개별 DataFrame)
    # 2010년 이후 필터링
    date_index = pd.to_datetime(signals_df.index.get_level_values("date"))
    eval_mask = date_index >= eval_start
    signals_dict_eval: dict[str, pd.DataFrame] = {}
    for col in signals_df.columns:
        df_eval = signals_df.loc[eval_mask, [col]]
        if not df_eval.empty:
            signals_dict_eval[col] = df_eval

    weekly_ret_eval = weekly_ret[pd.to_datetime(weekly_ret["date"]) >= eval_start]

    summary_df = validate_all_signals(
        signals_dict=signals_dict_eval,
        returns_df=weekly_ret_eval,
        sp500_ret=sp500_ret,
        entry_pctile=0.95,
        max_hold_weeks=4,
        cost_bps=10.0,
        pcr_diagnostics=diagnostics.get("pcr"),
        save_csv=True,
    )

    if summary_df.empty:
        logger.warning("시그널 검증 결과 없음.")
        return

    # ── plan_enhanced.md: threshold 2.1~3.0 grid + selected feature 산출 ──
    if not skip_threshold_grid:
        logger.info("=== threshold grid 검증 (2.1~3.0, plan_enhanced) ===")
        grid_rows: list[pd.DataFrame] = []
        for signal_col, sig_df in signals_dict_eval.items():
            logger.info(f"threshold grid: {signal_col}")
            try:
                grid_rows.append(
                    run_threshold_grid_for_signal(
                        signal_df=sig_df,
                        returns_df=weekly_ret_eval,
                        signal_col=signal_col,
                        sp500_ret=sp500_ret,
                        thresholds=DEFAULT_THRESHOLD_GRID,
                        max_hold_weeks=4,
                        cost_bps=10.0,
                    )
                )
            except Exception as exc:
                logger.warning(f"[{signal_col}] threshold grid 실패: {exc}")

        if grid_rows:
            threshold_grid_df = pd.concat(grid_rows, ignore_index=True)
            threshold_grid_path = val_dir / "threshold_grid_all_signals.csv"
            threshold_grid_df.to_csv(threshold_grid_path, index=False)
            threshold_grid_df.to_parquet(val_dir / "threshold_grid_all_signals.parquet", index=False)
            logger.info(f"threshold grid 저장: {threshold_grid_path}")

            selected_df = select_features_from_threshold_grid(
                threshold_grid_df,
                top_k=selection_top_k,
                min_trades=100,
            )
            selected_path = val_dir / "selected_features.csv"
            selected_df.to_csv(selected_path, index=False)
            selected_df.to_parquet(val_dir / "selected_features.parquet", index=False)
            logger.info(f"selected features 저장: {selected_path} ({len(selected_df)}개)")
        else:
            logger.warning("threshold grid 결과 없음.")

    # ── 진단 보고 (plan.md: 참고용 — 앙상블 투입 기준 아님) ──────────────────
    passed_ref = summary_df[summary_df["pass"]] if "pass" in summary_df.columns else summary_df.iloc[:0]
    failed_ref = summary_df[~summary_df["pass"]] if "pass" in summary_df.columns else summary_df

    logger.info(f"\n{'='*70}")
    logger.info(f"[진단] net>0% 통과 시그널 ({len(passed_ref)}개) — 참고용, 앙상블에는 전체 {len(summary_df)}개 투입:")
    for _, row in passed_ref.sort_values("net_excess_return_ann", ascending=False).iterrows():
        logger.info(
            f"  {row['signal_col']:25s} | "
            f"gross={row.get('gross_excess_return_ann', np.nan)*100:.2f}% "
            f"net={row.get('net_excess_return_ann', np.nan)*100:.2f}% "
            f"t={row.get('t_stat', np.nan):.2f} "
            f"hit={row.get('hit_rate', np.nan):.2%}"
        )
    logger.info(f"\n[진단] net<=0% 시그널 ({len(failed_ref)}개) — 앙상블에 그대로 투입:")
    for _, row in failed_ref.iterrows():
        logger.info(f"  {row['signal_col']:25s} | {row.get('exclude_reason', '')}")
    logger.info(f"{'='*70}\n")

    # ── validated_signals 저장 (plan.md: 56개 전부 앙상블 투입 → all_signals 동일) ──
    # include_in_ensemble = True 항상이므로 validated = all signals
    # step11은 이 파일을 로드하여 앙상블 학습에 사용
    val_path = signals_dir / "validated_signals.parquet"
    tmp_val  = signals_dir / "validated_signals.parquet.tmp"
    write_multiindex_parquet(signals_df, tmp_val)
    tmp_val.replace(val_path)
    logger.info(
        f"전체 시그널 저장 (validated=all): {val_path} "
        f"({len(signals_df.columns)}개 — plan.md: 56개 전부 앙상블 투입)"
    )
    # 진단: net > 0% 통과/미통과 분포 로깅 (앙상블 투입 기준 아님)
    n_pass = int(summary_df["pass"].sum()) if "pass" in summary_df.columns else 0
    logger.info(f"[진단] net>0% 통과: {n_pass}개, 미통과: {len(summary_df)-n_pass}개 (앙상블 제외 없음)")

    # ── 캐시 저장 ─────────────────────────────────────────────────────────────
    scripts_cache = CACHE_DIR / "scripts"
    scripts_cache.mkdir(parents=True, exist_ok=True)
    summary_df.to_parquet(scripts_cache / f"{STEP_NAME}.parquet", index=False)
    logger.info(f"캐시: {scripts_cache / f'{STEP_NAME}.parquet'}")

    logger.info(f"[{STEP_NAME}] 완료.")


if __name__ == "__main__":
    main()
