"""
일별 SKEW 4종 기반 산출 — SKEW_base, SKEW_VW, VS_base, VS_VW.
plan.md 섹션 3.1 Enhanced Index 전략 기준.

SKEW_base : 논문 방식 (단일 옵션 선택, compute_daily_skew와 동일)
SKEW_VW   : Volume-Weighted 방식 + 유효 옵션 < 2개면 base fallback
VS_base   : SKEW_base / VIX_t  (새로운 기반 시계열, ZS_VS ≠ ZS/VIX)
VS_VW     : SKEW_VW  / VIX_t  (새로운 기반 시계열)

입력 DataFrame 전제:
  - load_options_with_prices() 결과: 논문 필터 6개 이미 적용됨
    (permno, date, cp_flag, moneyness, impl_volatility, volume, ...)
  - VIX DataFrame: [date, vix]
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from configs.params import OTM_PUT_LO, OTM_PUT_HI, ATM_CALL_LO, ATM_CALL_HI
from IVT.modules.weekly_skew import compute_daily_skew, compute_vw_skew

logger = logging.getLogger(__name__)

# VW 산출에 필요한 최소 유효 옵션 수 (volume > 0)
VW_MIN_OBS: int = 2


# ─────────────────────────────────────────────────────────────────────────────
# SKEW_VW (with fallback)
# ─────────────────────────────────────────────────────────────────────────────

def compute_skew_vw_with_fallback(
    opts_df: pd.DataFrame,
    base_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    SKEW_VW 산출 + 유효 옵션 수 부족 시 SKEW_base fallback.

    plan.md:
      "범위 내 유효 옵션이 2개 미만인 경우 방식 1과 동일하게 단일 옵션으로
       fallback 처리 후 플래그 표시"

    Parameters
    ----------
    opts_df  : load_options_with_prices() 결과 (전 필터 적용됨).
    base_df  : compute_daily_skew() 결과 [permno, date, iv_put, iv_call, skew].

    Returns
    -------
    DataFrame: permno, date, iv_put_vw, iv_call_vw, skew_vw, vw_fallback.
    """
    # ── 유효 옵션 수 카운트 (volume > 0) ────────────────────────────────────
    put_valid = opts_df[
        (opts_df["cp_flag"] == "P")
        & (opts_df["moneyness"] > OTM_PUT_LO)
        & (opts_df["moneyness"] < OTM_PUT_HI)
        & (opts_df["volume"] > 0)
    ].groupby(["permno", "date"]).size().rename("put_n")

    call_valid = opts_df[
        (opts_df["cp_flag"] == "C")
        & (opts_df["moneyness"] > ATM_CALL_LO)
        & (opts_df["moneyness"] < ATM_CALL_HI)
        & (opts_df["volume"] > 0)
    ].groupby(["permno", "date"]).size().rename("call_n")

    valid_counts = (
        pd.DataFrame({"put_n": put_valid, "call_n": call_valid})
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    valid_counts["enough"] = (
        (valid_counts["put_n"] >= VW_MIN_OBS)
        & (valid_counts["call_n"] >= VW_MIN_OBS)
    )

    # ── VW 산출 (volume > 0 조건 내장) ──────────────────────────────────────
    vw_raw = compute_vw_skew(opts_df)

    # ── base fallback 병합 ───────────────────────────────────────────────────
    # base_df 컬럼명을 vw 형식에 맞게 rename
    fallback = base_df[["permno", "date", "iv_put", "iv_call", "skew"]].rename(
        columns={"iv_put": "iv_put_vw", "iv_call": "iv_call_vw", "skew": "skew_vw"}
    )

    # stock-date 기준 병합
    merged = vw_raw.merge(valid_counts[["permno", "date", "enough"]], on=["permno", "date"], how="left")
    merged["enough"] = merged["enough"].fillna(False)

    # enough=False인 행에 base fallback 덮어쓰기
    needs_fallback = merged[~merged["enough"]][["permno", "date"]].merge(
        fallback, on=["permno", "date"], how="inner"
    )
    needs_fallback["vw_fallback"] = True

    full_vw = merged[merged["enough"]].copy()
    full_vw["vw_fallback"] = False

    # base_df에는 있지만 VW에 없는 행도 포함 (volume=0 전체)
    missing_in_vw = base_df.merge(
        vw_raw[["permno", "date"]], on=["permno", "date"], how="left", indicator=True
    ).query("_merge == 'left_only'").drop(columns="_merge")
    if not missing_in_vw.empty:
        missing_fb = missing_in_vw.merge(
            valid_counts[["permno", "date", "enough"]], on=["permno", "date"], how="left"
        )
        missing_fb["enough"] = missing_fb["enough"].fillna(False)
        missing_fb_only = missing_fb[~missing_fb["enough"]].copy()
        if not missing_fb_only.empty:
            missing_fb_only = missing_fb_only.rename(
                columns={"iv_put": "iv_put_vw", "iv_call": "iv_call_vw", "skew": "skew_vw"}
            )[["permno", "date", "iv_put_vw", "iv_call_vw", "skew_vw"]]
            missing_fb_only["vw_fallback"] = True
            needs_fallback = pd.concat([needs_fallback, missing_fb_only], ignore_index=True)

    result = pd.concat(
        [
            full_vw[["permno", "date", "iv_put_vw", "iv_call_vw", "skew_vw", "vw_fallback"]],
            needs_fallback[["permno", "date", "iv_put_vw", "iv_call_vw", "skew_vw", "vw_fallback"]],
        ],
        ignore_index=True,
    ).sort_values(["permno", "date"]).reset_index(drop=True)

    n_fb = int(result["vw_fallback"].sum())
    logger.info(
        f"SKEW_VW (with fallback) 완료: {len(result):,} rows, "
        f"fallback={n_fb} ({n_fb / max(len(result), 1) * 100:.1f}%)"
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# VS = SKEW / VIX  (새로운 기반 시계열)
# ─────────────────────────────────────────────────────────────────────────────

def compute_vs_raw(
    skew_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    skew_col: str = "skew_base",
    out_col: str = "vs_base",
) -> pd.DataFrame:
    """
    VS_{i,t} = SKEW_{i,t} / VIX_t  — VIX로 정규화한 새로운 기반 시계열.

    plan.md 주의사항: ZS_VS ≠ ZS/VIX.
    이 함수는 SKEW/VIX 원시값을 반환. ZS/RoC/Acc/Streak 파생은 signal_features.py에서.

    Parameters
    ----------
    skew_df  : [permno, date, <skew_col>].
    vix_df   : [date, vix].
    skew_col : 'skew_base' 또는 'skew_vw'.
    out_col  : 'vs_base' 또는 'vs_vw'.

    Returns
    -------
    DataFrame: permno, date, <out_col>.
    """
    sk = skew_df[["permno", "date", skew_col]].copy()
    sk["date"] = pd.to_datetime(sk["date"])

    vix = vix_df.copy()
    vix["date"] = pd.to_datetime(vix["date"])
    vix_series = vix.set_index("date")["vix"].replace(0, np.nan)

    result = sk.join(vix_series.rename("_vix"), on="date")
    result[out_col] = result[skew_col] / result["_vix"]
    result = result.drop(columns=["_vix", skew_col])

    n_nan = int(result[out_col].isna().sum())
    logger.info(
        f"{out_col} 산출 완료: {len(result):,} rows, NaN={n_nan} "
        f"(VIX 결측 또는 0)"
    )
    return result[["permno", "date", out_col]]


# ─────────────────────────────────────────────────────────────────────────────
# 4종 일괄 산출
# ─────────────────────────────────────────────────────────────────────────────

def build_all_skew_bases(
    opts_df: pd.DataFrame,
    vix_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    SKEW_base, SKEW_VW, VS_base, VS_VW 4종 일별 산출 및 병합.

    Parameters
    ----------
    opts_df : load_options_with_prices() 결과 (논문 필터 6개 적용 완료).
    vix_df  : [date, vix]. None이면 VS 계산 건너뜀.

    Returns
    -------
    DataFrame: permno, date,
               iv_put, iv_call, skew_base,
               iv_put_vw, iv_call_vw, skew_vw, vw_fallback,
               [vs_base, vs_vw]  (vix_df 있을 때)
    """
    # ── SKEW_base ─────────────────────────────────────────────────────────────
    base_df = compute_daily_skew(opts_df)
    if base_df.empty:
        logger.warning("SKEW_base 계산 결과 없음.")
        return pd.DataFrame()

    # column rename: 기존 'skew' → 'skew_base'
    base_df = base_df.rename(columns={"skew": "skew_base"})

    # ── SKEW_VW ───────────────────────────────────────────────────────────────
    vw_df = compute_skew_vw_with_fallback(opts_df, base_df.rename(columns={"skew_base": "skew"}))
    # Restore skew_base column name before merge
    base_df_for_merge = base_df  # already has skew_base

    merged = base_df_for_merge.merge(
        vw_df[["permno", "date", "iv_put_vw", "iv_call_vw", "skew_vw", "vw_fallback"]],
        on=["permno", "date"],
        how="left",
    )
    merged["vw_fallback"] = merged["vw_fallback"].fillna(True)  # VW 없으면 fallback

    # ── VS (VIX-scaled) ───────────────────────────────────────────────────────
    if vix_df is not None and not vix_df.empty:
        vs_base = compute_vs_raw(merged, vix_df, skew_col="skew_base", out_col="vs_base")
        merged = merged.merge(vs_base[["permno", "date", "vs_base"]], on=["permno", "date"], how="left")

        # vs_vw (skew_vw / VIX)
        vw_valid = merged[merged["skew_vw"].notna()][["permno", "date", "skew_vw"]].copy()
        if not vw_valid.empty:
            vs_vw = compute_vs_raw(vw_valid, vix_df, skew_col="skew_vw", out_col="vs_vw")
            merged = merged.merge(vs_vw[["permno", "date", "vs_vw"]], on=["permno", "date"], how="left")
        else:
            merged["vs_vw"] = np.nan
    else:
        logger.warning("VIX 데이터 없음 — VS 계산 건너뜀.")

    merged = merged.sort_values(["permno", "date"]).reset_index(drop=True)
    skew_cols = [c for c in merged.columns if c not in ("permno", "date")]
    logger.info(
        f"4종 SKEW 기반 산출 완료: {len(merged):,} rows, "
        f"{merged['permno'].nunique()} 종목, 컬럼={skew_cols}"
    )
    return merged
