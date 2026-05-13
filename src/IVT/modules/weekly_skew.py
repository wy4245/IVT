"""
일별/주별 SKEW 계산 — 논문 Appendix + Section II 기준.
modules 계층: models의 DataFrame을 받아 가공.
"""
import pandas as pd
import numpy as np
import logging

from configs.params import (
    OTM_PUT_LO, OTM_PUT_HI,
    ATM_CALL_LO, ATM_CALL_HI,
    WEEKLY_SKEW_MIN_OBS,
)
from IVT.utils.date_utils import assign_week_end_tuesday

logger = logging.getLogger(__name__)


def compute_daily_skew(df: pd.DataFrame) -> pd.DataFrame:
    """
    일별 SKEW = IV(OTM put) - IV(ATM call).

    Parameters
    ----------
    df : load_options_with_prices() 결과.
         필수 컬럼: permno, date, cp_flag, moneyness, impl_volatility

    OTM put: K/S ∈ (0.80, 0.95) → 0.95에 가장 가까운 것 (1개 선택)
             open interval: 0.80 < K/S < 0.95 (경계값 제외)
    ATM call: K/S ∈ (0.95, 1.05) → 1.00에 가장 가까운 것 (1개 선택)
              open interval: 0.95 < K/S < 1.05 (경계값 제외)

    Returns
    -------
    DataFrame: permno, date, iv_put, iv_call, skew
    """
    # OTM put: dist = 0.95 - moneyness (0.95에 가장 가까운 것 = dist 최소)
    put_cand = df[
        (df["cp_flag"] == "P")
        & (df["moneyness"] > OTM_PUT_LO)
        & (df["moneyness"] < OTM_PUT_HI)
    ].copy()
    put_cand["dist"] = OTM_PUT_HI - put_cand["moneyness"]
    otm_put = (
        put_cand.sort_values("dist")
        .groupby(["permno", "date"], sort=False)
        .first()
        .rename(columns={"impl_volatility": "iv_put"})
    )

    # ATM call: dist = |moneyness - 1.00| (1.00에 가장 가까운 것)
    call_cand = df[
        (df["cp_flag"] == "C")
        & (df["moneyness"] > ATM_CALL_LO)
        & (df["moneyness"] < ATM_CALL_HI)
    ].copy()
    call_cand["dist"] = (1.00 - call_cand["moneyness"]).abs()
    atm_call = (
        call_cand.sort_values("dist")
        .groupby(["permno", "date"], sort=False)
        .first()
        .rename(columns={"impl_volatility": "iv_call"})
    )

    # inner join: OTM put + ATM call 동시 보유 종목만
    skew = otm_put[["iv_put"]].join(atm_call[["iv_call"]], how="inner")
    skew["skew"] = skew["iv_put"] - skew["iv_call"]

    result = skew.reset_index()  # permno, date, iv_put, iv_call, skew
    logger.info(
        f"일별 SKEW 계산 완료: {len(result):,} rows, "
        f"고유 종목 {result['permno'].nunique():,}개"
    )
    return result


def compute_weekly_skew(
    daily_skew: pd.DataFrame, agg_method: str = "mean"
) -> pd.DataFrame:
    """
    화요일 기준 주별 SKEW 집계.

    Parameters
    ----------
    daily_skew : compute_daily_skew() 결과.
                 필수 컬럼: permno, date, skew
    agg_method : 집계 방식. "mean" (논문 기본), "median" 또는 기타.
                 Phase 2+ 실험용 파라미터.

    Returns
    -------
    DataFrame: permno, week_end_tue, skew_weekly, iv_put_weekly, iv_call_weekly, n_obs
    """
    df = daily_skew.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["week_end_tue"] = assign_week_end_tuesday(df["date"])

    agg_dict: dict = {
        "skew": [agg_method, "count"],
    }
    if "iv_put" in df.columns:
        agg_dict["iv_put"] = agg_method
    if "iv_call" in df.columns:
        agg_dict["iv_call"] = agg_method

    weekly = df.groupby(["permno", "week_end_tue"]).agg(agg_dict)
    weekly.columns = ["_".join(col).strip("_") for col in weekly.columns]
    rename_map = {
        f"skew_{agg_method}": "skew_weekly",
        "skew_count": "n_obs",
        f"iv_put_{agg_method}": "iv_put_weekly",
        f"iv_call_{agg_method}": "iv_call_weekly",
    }
    weekly = weekly.rename(columns={k: v for k, v in rename_map.items() if k in weekly.columns})

    weekly = weekly[weekly["n_obs"] >= WEEKLY_SKEW_MIN_OBS].copy()
    weekly = weekly.reset_index()

    logger.info(
        f"주별 SKEW 계산 완료 ({agg_method}): {len(weekly):,} rows, "
        f"고유 종목 {weekly['permno'].nunique():,}개"
    )
    return weekly


def compute_vw_skew(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volume-Weighted SKEW (일별) — 논문 Table 2/3 Panel B 기준.

    VW_IV(OTM put) = sum(volume × IV) / sum(volume) for OTM puts
    VW_IV(ATM call) = sum(volume × IV) / sum(volume) for ATM calls
    VW_SKEW = VW_IV(OTM put) - VW_IV(ATM call)

    volume = 0인 옵션은 자동 제외 (weight = 0).

    Parameters
    ----------
    df : load_options_with_prices() 결과.
         필수 컬럼: permno, date, cp_flag, moneyness, impl_volatility, volume

    Returns
    -------
    DataFrame: permno, date, iv_put_vw, iv_call_vw, skew_vw
    """
    put_cand = df[
        (df["cp_flag"] == "P")
        & (df["moneyness"] > OTM_PUT_LO)
        & (df["moneyness"] < OTM_PUT_HI)
        & (df["volume"] > 0)
    ].copy()
    call_cand = df[
        (df["cp_flag"] == "C")
        & (df["moneyness"] > ATM_CALL_LO)
        & (df["moneyness"] < ATM_CALL_HI)
        & (df["volume"] > 0)
    ].copy()

    put_cand["vol_iv"] = put_cand["volume"] * put_cand["impl_volatility"]
    call_cand["vol_iv"] = call_cand["volume"] * call_cand["impl_volatility"]

    put_agg = (
        put_cand.groupby(["permno", "date"])
        .agg(sum_vol_iv=("vol_iv", "sum"), sum_vol=("volume", "sum"))
        .reset_index()
    )
    put_agg["iv_put_vw"] = put_agg["sum_vol_iv"] / put_agg["sum_vol"]

    call_agg = (
        call_cand.groupby(["permno", "date"])
        .agg(sum_vol_iv=("vol_iv", "sum"), sum_vol=("volume", "sum"))
        .reset_index()
    )
    call_agg["iv_call_vw"] = call_agg["sum_vol_iv"] / call_agg["sum_vol"]

    skew = put_agg[["permno", "date", "iv_put_vw"]].merge(
        call_agg[["permno", "date", "iv_call_vw"]],
        on=["permno", "date"],
        how="inner",
    )
    skew["skew_vw"] = skew["iv_put_vw"] - skew["iv_call_vw"]

    result = skew[["permno", "date", "iv_put_vw", "iv_call_vw", "skew_vw"]]
    logger.info(
        f"일별 VW SKEW 계산 완료: {len(result):,} rows, "
        f"고유 종목 {result['permno'].nunique():,}개"
    )
    return result


def compute_weekly_vw_skew(
    daily_vw_skew: pd.DataFrame, agg_method: str = "mean"
) -> pd.DataFrame:
    """
    일별 VW SKEW → 주별 집계 (화요일 기준, 최소 2일).

    Returns
    -------
    DataFrame: permno, week_end_tue, skew_vw_weekly, n_obs
    """
    df = daily_vw_skew.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["week_end_tue"] = assign_week_end_tuesday(df["date"])

    weekly = (
        df.groupby(["permno", "week_end_tue"])["skew_vw"]
        .agg(skew_vw_weekly=agg_method, n_obs="count")
        .reset_index()
    )
    weekly = weekly[weekly["n_obs"] >= WEEKLY_SKEW_MIN_OBS].copy()

    logger.info(
        f"주별 VW SKEW 계산 완료: {len(weekly):,} rows, "
        f"고유 종목 {weekly['permno'].nunique():,}개"
    )
    return weekly


def compute_rnskew(
    vsurfd: pd.DataFrame,
    days: int = 30,
) -> pd.DataFrame:
    """
    RNSKEW (Risk-Neutral Skewness) 계산 — 논문 Table 6 비교용.
    vsurfd 보간 변동성 표면에서 근사 계산.

    사용 공식 (Dennis & Mayhew 2002 / BKM 2003 근사):
        RNSKEW = IV(delta=0.20 put) - IV(delta=0.50 call)
    여기서 delta=0.20 OTM put은 deep OTM 위험 프리미엄을 포착하고,
    delta=0.50은 ATM IV를 나타낸다.

    논문 Table 6 목적: SKEW는 유의, RNSKEW는 비유의 → 비교 검증.

    Parameters
    ----------
    vsurfd : load_vsurfd() 결과.
             필수 컬럼: permno, date, days, delta, impl_volatility
    days   : 사용할 만기 (기본: 30일)

    Returns
    -------
    DataFrame: permno, date, iv_otmp (delta=0.20), iv_atmc (delta=0.50), rnskew
    """
    sub = vsurfd[vsurfd["days"] == days].copy()

    iv_otmp = sub[sub["delta"] == 0.20][["permno", "date", "impl_volatility"]].rename(
        columns={"impl_volatility": "iv_otmp"}
    )
    iv_atmc = sub[sub["delta"] == 0.50][["permno", "date", "impl_volatility"]].rename(
        columns={"impl_volatility": "iv_atmc"}
    )

    merged = iv_otmp.merge(iv_atmc, on=["permno", "date"], how="inner")
    merged["rnskew"] = merged["iv_otmp"] - merged["iv_atmc"]

    result = merged[["permno", "date", "iv_otmp", "iv_atmc", "rnskew"]]
    logger.info(
        f"RNSKEW 계산 완료 (days={days}): {len(result):,} rows, "
        f"고유 종목 {result['permno'].nunique():,}개"
    )
    return result


def compute_weekly_rnskew(
    daily_rnskew: pd.DataFrame, agg_method: str = "mean"
) -> pd.DataFrame:
    """
    일별 RNSKEW → 주별 집계 (화요일 기준, 최소 2일).

    Returns
    -------
    DataFrame: permno, week_end_tue, rnskew_weekly, n_obs
    """
    df = daily_rnskew.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["week_end_tue"] = assign_week_end_tuesday(df["date"])

    weekly = (
        df.groupby(["permno", "week_end_tue"])["rnskew"]
        .agg(rnskew_weekly=agg_method, n_obs="count")
        .reset_index()
    )
    weekly = weekly[weekly["n_obs"] >= WEEKLY_SKEW_MIN_OBS].copy()

    logger.info(
        f"주별 RNSKEW 계산 완료: {len(weekly):,} rows, "
        f"고유 종목 {weekly['permno'].nunique():,}개"
    )
    return weekly


def step01_validate_inputs(raw_dir) -> None:
    """Step 01 입력 파일 존재 확인."""
    from pathlib import Path
    required = ["secid_permno_map.parquet", "dlret.parquet",
                "book_value.parquet", "ibes_consensus.parquet"]
    for f in required:
        if not (Path(raw_dir) / f).exists():
            logger.warning(f"[step01] 필수 파일 없음: {Path(raw_dir) / f}")


def step01_validate_outputs(output_dir) -> None:
    """Step 01 출력 파일 존재 확인."""
    from pathlib import Path
    report_path = Path(output_dir) / "phase1" / "step01_validation_report.txt"
    if not report_path.exists():
        raise FileNotFoundError(f"[step01] 리포트 미생성: {report_path}")
    logger.info("[step01] 출력 검증 완료.")


def step02_validate_inputs(loader, start_year: int) -> None:
    """Step 02 입력 검증 — 첫 연도 옵션 데이터 존재 확인."""
    sample = loader.load_options_with_prices(start_year, start_year)
    if sample.empty:
        raise ValueError(f"[step02] 첫 연도({start_year}) 옵션 데이터 없음.")


def step02_validate_outputs(paper_stats: dict) -> None:
    """Step 02 출력 검증 — Table 1 기준 대조 (1996-2005 서브샘플)."""
    logger.info("=== Step 02 Validation (Paper Period 1996-2005) ===")
    logger.info(f"SKEW mean: {paper_stats.get('skew_mean', float('nan')):.4f} (목표: 0.0640 ±0.020)")
    logger.info(f"SKEW median: {paper_stats.get('skew_median', float('nan')):.4f} (목표: 0.0476 ±0.020)")
    logger.info(f"SKEW > 0 ratio: {paper_stats.get('skew_positive_ratio', float('nan')):.4f} (목표: ≥ 0.90)")
    logger.info(f"Avg stocks/week: {paper_stats.get('avg_stocks_per_week', float('nan')):.0f} (목표: ~840)")
    if "vol_atmc_mean" in paper_stats:
        logger.info(f"VOL^ATMC mean: {paper_stats['vol_atmc_mean']:.4f} (목표: 0.4795 ±0.030)")
    if "vol_otmp_mean" in paper_stats:
        logger.info(f"VOL^OTMP mean: {paper_stats['vol_otmp_mean']:.4f} (목표: 0.5435 ±0.030)")
