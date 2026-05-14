"""
시그널 Feature 계산 — ZS, RoC, Acc, Streak, VS, PCR, IV-RV Spread.
plan.md 섹션 3.1 Enhanced Index 전략 기준.

4종 SKEW 기반 × 13 variant + PCR/IV-RV resid 4종 = 56개 시그널.
  SKEW_base  → prefix 'base'
  SKEW_VW    → prefix 'VW'
  VS_base    → prefix 'VSb'   (VS_base = SKEW_base / VIX, 새 기반 시계열)
  VS_VW      → prefix 'VSvw'  (VS_VW   = SKEW_VW  / VIX, 새 기반 시계열)

lookahead 없음 원칙: t일 종가까지만 확정된 데이터 사용.
반환: (permno, date) MultiIndex DataFrame. NaN 유지 (dropna 금지).

VS 주의사항 (plan.md):
  VS = SKEW/VIX 를 새로운 기반 시계열로 사용.
  ZS_VS(t) = (VS(t) - mean(VS, 252)) / std(VS, 252) — 이는 ZS_base/VIX 와 다름.
  ZS_VS ≠ ZS/VIX
"""
from __future__ import annotations

import gc
import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 공통 헬퍼
# ─────────────────────────────────────────────────────────────────────────────

def _make_multiindex(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [df["permno"].values, df["date"].values], names=["permno", "date"]
    )


def _prep(df: pd.DataFrame, skew_col: str) -> pd.DataFrame:
    """정렬 + date 타입 변환."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["permno", "date"])
    return out


def _append_aligned_columns(
    left: pd.DataFrame,
    right: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """
    right의 일부 컬럼을 left.index에 맞춰 한 컬럼씩 추가.

    pandas.DataFrame.join은 큰 float block 전체를 consolidate하면서 left의 모든
    컬럼을 다시 복사할 수 있다. signal panel처럼 wide/long인 DataFrame에서는
    새 컬럼 하나 크기만큼만 reindex해서 붙이는 편이 훨씬 안정적이다.
    """
    for col in columns:
        left[col] = right[col].reindex(left.index).to_numpy(copy=False)
    return left


# ─────────────────────────────────────────────────────────────────────────────
# Z-Score
# ─────────────────────────────────────────────────────────────────────────────

def compute_zs(
    df: pd.DataFrame,
    skew_col: str = "skew_base",
    prefix: str = "base",
    windows: list[int] | None = None,
    ewma: bool = True,
    ewma_span: int = 63,
) -> pd.DataFrame:
    """
    SKEW Z-Score (ZS) 계산.

    ZS_w = (SKEW_t − mean(SKEW_{t-w:t-1})) / std(SKEW_{t-w:t-1})
    EWMA: span=ewma_span (기본 63).

    Parameters
    ----------
    df       : [permno, date, <skew_col>]
    skew_col : 대상 SKEW 컬럼명
    prefix   : 출력 컬럼 접두사 (e.g. 'base' → 'ZS_base_63')
    windows  : rolling lookback 창 목록. 기본값 [63, 126, 252, 504].
    ewma     : True이면 EWMA Z-Score 추가.
    ewma_span: EWMA span.

    Returns
    -------
    (permno, date) MultiIndex DataFrame:
        ZS_{prefix}_63, ZS_{prefix}_126, ZS_{prefix}_252, ZS_{prefix}_504,
        ZS_{prefix}_EWMA  (ewma=True 시)
    """
    if windows is None:
        windows = [63, 126, 252, 504]

    df = _prep(df, skew_col)
    frames: list[pd.Series] = []

    for w in windows:
        col = f"ZS_{prefix}_{w}"
        mu = df.groupby("permno")[skew_col].transform(
            lambda x, _w=w: x.shift(1).rolling(window=_w, min_periods=max(1, _w // 2)).mean()
        )
        sigma = df.groupby("permno")[skew_col].transform(
            lambda x, _w=w: x.shift(1).rolling(window=_w, min_periods=max(1, _w // 2)).std()
        )
        frames.append(((df[skew_col] - mu) / sigma).rename(col))

    if ewma:
        col = f"ZS_{prefix}_EWMA"
        ewma_mu = df.groupby("permno")[skew_col].transform(
            lambda x: x.shift(1).ewm(span=ewma_span, adjust=False).mean()
        )
        ewma_std = df.groupby("permno")[skew_col].transform(
            lambda x: x.shift(1).ewm(span=ewma_span, adjust=False).std()
        )
        frames.append(((df[skew_col] - ewma_mu) / ewma_std).rename(col))

    out = pd.concat(frames, axis=1)
    out.index = _make_multiindex(df)
    logger.debug(f"ZS [{prefix}] 계산 완료: {len(out):,} rows, {list(out.columns)}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Rate of Change
# ─────────────────────────────────────────────────────────────────────────────

def compute_roc(
    df: pd.DataFrame,
    skew_col: str = "skew_base",
    prefix: str = "base",
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """
    SKEW 증가율 (RoC) = (SKEW_t − SKEW_{t-k}) / rolling_σ, rolling σ 정규화.

    std window = max(21, k×3).

    Returns
    -------
    (permno, date) MultiIndex DataFrame: RoC_{prefix}_{k}
    """
    if lags is None:
        lags = [1, 5, 10, 21]

    df = _prep(df, skew_col)
    frames: list[pd.Series] = []

    for k in lags:
        col = f"RoC_{prefix}_{k}"
        std_w = max(21, k * 3)
        raw = df.groupby("permno")[skew_col].transform(lambda x, _k=k: x - x.shift(_k))
        sigma = df.groupby("permno")[skew_col].transform(
            lambda x, _w=std_w: x.shift(1).rolling(_w, min_periods=max(1, _w // 2)).std()
        )
        frames.append((raw / sigma).rename(col))

    out = pd.concat(frames, axis=1)
    out.index = _make_multiindex(df)
    logger.debug(f"RoC [{prefix}] 완료: {list(out.columns)}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Acceleration
# ─────────────────────────────────────────────────────────────────────────────

def compute_acc(
    df: pd.DataFrame,
    skew_col: str = "skew_base",
    prefix: str = "base",
) -> pd.DataFrame:
    """
    SKEW 가속도 = RoC_{t,k=1} − RoC_{t-1,k=1}, rolling σ 정규화.

    Returns
    -------
    (permno, date) MultiIndex DataFrame: Acc_{prefix}_1
    """
    df = _prep(df, skew_col)

    # RoC_1 (정규화 전 raw diff)
    roc1 = df.groupby("permno")[skew_col].transform(lambda x: x - x.shift(1))
    # 가속도 raw
    acc_raw = roc1 - roc1.shift(1).groupby(df["permno"]).transform(lambda x: x)
    # groupby를 활용한 shift
    acc_raw = df.groupby("permno")[skew_col].transform(
        lambda x: (x - x.shift(1)) - (x.shift(1) - x.shift(2))
    )

    # rolling σ 정규화 (21d window)
    acc_sigma = df.groupby("permno")[skew_col].transform(
        lambda x: (x - x.shift(1)).shift(1).rolling(21, min_periods=5).std()
    )
    col = f"Acc_{prefix}_1"
    out = (acc_raw / acc_sigma).rename(col).to_frame()
    out.index = _make_multiindex(df)
    logger.debug(f"Acc [{prefix}] 완료")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Streak
# ─────────────────────────────────────────────────────────────────────────────

def _streak_count(series: pd.Series) -> pd.Series:
    """연속 상승/하락 일수. 상승은 양수, 하락은 음수, 보합은 0."""
    vals = series.values
    result = np.zeros(len(vals), dtype=float)
    result[0] = np.nan
    up_count = 0
    down_count = 0
    for i in range(1, len(vals)):
        if np.isnan(vals[i]) or np.isnan(vals[i - 1]):
            up_count = 0
            down_count = 0
            result[i] = np.nan
        elif vals[i] > vals[i - 1]:
            up_count += 1
            down_count = 0
            result[i] = float(up_count)
        elif vals[i] < vals[i - 1]:
            down_count += 1
            up_count = 0
            result[i] = -float(down_count)
        else:
            up_count = 0
            down_count = 0
            result[i] = 0.0
    return pd.Series(result, index=series.index)


def compute_streak(
    df: pd.DataFrame,
    skew_col: str = "skew_base",
    prefix: str = "base",
    ns: list[int] | None = None,
) -> pd.DataFrame:
    """
    SKEW 연속 상승/하락 일수 지표 (Streak).
    Streak_{N}: N일 이상 상승이면 양수, N일 이상 하락이면 음수, 아니면 0.
    SHORT 진입: Streak_N >= N.
    LONG 진입: Streak_N <= -N.

    Returns
    -------
    (permno, date) MultiIndex DataFrame:
        Streak_{prefix}_3, Streak_{prefix}_5, Streak_{prefix}_7
    """
    if ns is None:
        ns = [3, 5, 7]

    df = _prep(df, skew_col)
    raw_streak = df.groupby("permno")[skew_col].transform(_streak_count)

    frames: list[pd.Series] = []
    for n in ns:
        col = f"Streak_{prefix}_{n}"
        frames.append(raw_streak.where(raw_streak.abs() >= n, other=0.0).rename(col))

    out = pd.concat(frames, axis=1)
    out.index = _make_multiindex(df)
    logger.debug(f"Streak [{prefix}] 완료: ns={ns}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# VS 기반 시계열 (SKEW/VIX) — plan.md 주의: ZS_VS ≠ ZS/VIX
# ─────────────────────────────────────────────────────────────────────────────

def compute_vs_base_series(
    skew_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    skew_col: str = "skew_base",
    out_col: str = "vs_base",
) -> pd.DataFrame:
    """
    VS = SKEW / VIX_t — 새로운 기반 시계열.

    이 함수는 VS 원시값만 반환.
    ZS/RoC/Acc/Streak 파생은 이 VS를 skew_col로 넣어 compute_zs/roc/acc/streak 재호출.

    Returns
    -------
    DataFrame: permno, date, <out_col>
    """
    sk = skew_df[["permno", "date", skew_col]].copy()
    sk["date"] = pd.to_datetime(sk["date"])

    vix = vix_df.copy()
    vix["date"] = pd.to_datetime(vix["date"])
    vix_s = vix.set_index("date")["vix"].replace(0, np.nan)

    merged = sk.join(vix_s.rename("_vix"), on="date")
    merged[out_col] = merged[skew_col] / merged["_vix"]
    return merged[["permno", "date", out_col]].dropna(subset=[out_col]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Residualization (PCR, IV-RV Spread)
# ─────────────────────────────────────────────────────────────────────────────

def residualize_against_zs252(
    signal_df: pd.DataFrame,
    signal_col: str,
    zs_df: pd.DataFrame,
    zs_col: str = "ZS_base_252",
    window: int = 504,
) -> pd.DataFrame:
    """
    Walk-forward rolling OLS: signal ~ ZS_252 잔차 = residualized signal.

    plan.md 3.1:
      "Walk-forward rolling window(504거래일)로 signal ~ ZS_252 OLS 회귀 → 잔차를 feature로 사용"
      β 추정은 test 시점 이전 window 거래일만 사용 (lookahead 없음).
      초기 window 미만 구간은 결측 처리.

    Parameters
    ----------
    signal_df  : (permno, date) MultiIndex 또는 [permno, date, signal_col].
    signal_col : residualize 대상 컬럼명.
    zs_df      : (permno, date) MultiIndex 또는 [permno, date, zs_col].
    zs_col     : ZS_252 컬럼명 (예: 'ZS_base_252', 'ZS_VW_252').
    window     : rolling OLS window (거래일). 기본값 504.

    Returns
    -------
    (permno, date) MultiIndex DataFrame: {signal_col}_resid
    """
    # 정규화
    if isinstance(signal_df.index, pd.MultiIndex):
        sig = signal_df[[signal_col]].reset_index()
    else:
        sig = signal_df[["permno", "date", signal_col]].copy()

    if isinstance(zs_df.index, pd.MultiIndex):
        zs = zs_df[[zs_col]].reset_index()
    else:
        zs = zs_df[["permno", "date", zs_col]].copy()

    sig["date"] = pd.to_datetime(sig["date"])
    zs["date"] = pd.to_datetime(zs["date"])

    merged = sig.merge(zs, on=["permno", "date"], how="inner")
    merged = merged.sort_values(["permno", "date"])

    out_col = f"{signal_col}_resid"
    merged[out_col] = np.nan

    # 종목별 rolling walk-forward OLS
    for permno, grp in merged.groupby("permno"):
        idx = grp.index.tolist()
        y = grp[signal_col].values
        x = grp[zs_col].values
        resids = np.full(len(idx), np.nan)

        for i in range(window, len(idx)):
            # window개 과거 데이터 (엄격 lookahead 없음: [i-window:i])
            y_train = y[i - window : i]
            x_train = x[i - window : i]

            valid = ~(np.isnan(y_train) | np.isnan(x_train))
            if valid.sum() < window // 2:
                continue

            x_v = x_train[valid].reshape(-1, 1)
            y_v = y_train[valid]
            try:
                reg = LinearRegression(fit_intercept=True)
                reg.fit(x_v, y_v)
                # 현재 시점 잔차
                xi = x[i]
                yi = y[i]
                if not (np.isnan(xi) or np.isnan(yi)):
                    resids[i] = yi - (reg.intercept_ + reg.coef_[0] * xi)
            except Exception:
                pass

        # plan.md: "잔차 자체의 rolling σ (504거래일)로 나눈 값을 시그널로 사용"
        # → 절대 임계값 2.0 적용 가능하게 σ 정규화 (lookahead 없음: shift(1) 적용)
        resid_s = pd.Series(resids)
        roll_sig = resid_s.shift(1).rolling(window, min_periods=window // 2).std()
        normalized = np.where(
            (~np.isnan(resids)) & (roll_sig.values > 0),
            resids / roll_sig.values,
            np.nan,
        )

        for j, iloc_idx in enumerate(idx):
            merged.at[iloc_idx, out_col] = normalized[j]

    result = merged.set_index(["permno", "date"])[[out_col]]
    n_valid = int(result[out_col].notna().sum())
    logger.info(f"Residualization [{signal_col}→{out_col}]: {n_valid:,}개 유효 잔차 (σ 정규화됨)")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# PCR
# ─────────────────────────────────────────────────────────────────────────────

def compute_pcr(
    options_df: pd.DataFrame,
    zs_base_df: Optional[pd.DataFrame] = None,
    zs_vw_df: Optional[pd.DataFrame] = None,
    resid_window: int = 504,
) -> tuple[pd.DataFrame, dict]:
    """
    종목별 Put-Call Volume Ratio (PCR) + residualization.

    plan.md:
      PCR_resid_base : ZS_base_252 대비 잔차 (504거래일 rolling)
      PCR_resid_VW   : ZS_VW_252  대비 잔차 (504거래일 rolling)

    Parameters
    ----------
    options_df   : [permno, date, volume, cp_flag]
    zs_base_df   : compute_zs(prefix='base') 결과. ZS_base_252 컬럼 필요.
    zs_vw_df     : compute_zs(prefix='VW')   결과. ZS_VW_252  컬럼 필요.
    resid_window : rolling OLS window. 기본값 504.

    Returns
    -------
    (pcr_df, diagnostics)
    pcr_df       : (permno, date) MultiIndex — PCR_5d, PCR_21d,
                   PCR_resid_base [있으면], PCR_resid_VW [있으면]
    diagnostics  : dict — resid_base_n_valid, resid_vw_n_valid
    """
    if {"put_vol", "call_vol"}.issubset(options_df.columns):
        daily = options_df[["permno", "date", "put_vol", "call_vol"]].copy()
        daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.sort_values(["permno", "date"])
    else:
        df = options_df[["permno", "date", "cp_flag", "volume"]].copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["permno", "date"])

        # 일별 put/call 집계
        daily = df.groupby(["permno", "date", "cp_flag"])["volume"].sum().unstack(fill_value=0)
        daily.columns.name = None
        if "P" not in daily.columns or "C" not in daily.columns:
            logger.warning("cp_flag에 P 또는 C 없음. PCR 계산 불가.")
            empty = pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=["permno", "date"]))
            return empty, {}

        daily = daily.reset_index().rename(columns={"P": "put_vol", "C": "call_vol"})

    daily["pcr_raw"] = np.where(daily["call_vol"] > 0, daily["put_vol"] / daily["call_vol"], np.nan)

    # EWMA PCR
    daily["PCR_5d"] = daily.groupby("permno")["pcr_raw"].transform(
        lambda x: x.ewm(span=5, adjust=False).mean()
    )
    daily["PCR_21d"] = daily.groupby("permno")["pcr_raw"].transform(
        lambda x: x.ewm(span=21, adjust=False).mean()
    )

    out = daily.set_index(["permno", "date"])[["PCR_5d", "PCR_21d"]]
    diagnostics: dict = {}

    need_base = zs_base_df is not None and "ZS_base_252" in zs_base_df.columns
    need_vw = zs_vw_df is not None and "ZS_VW_252" in zs_vw_df.columns
    pcr_norm_df: pd.DataFrame | None = None
    if need_base or need_vw:
        shifted = daily.groupby("permno")["PCR_21d"].shift(1)
        roll = shifted.groupby(daily["permno"]).rolling(252, min_periods=63)
        daily["PCR_norm"] = (daily["PCR_21d"] - roll.mean().reset_index(level=0, drop=True)) / (
            roll.std().reset_index(level=0, drop=True)
        )
        pcr_norm_df = daily.set_index(["permno", "date"])[["PCR_norm"]]

    # ── Residualization (base) ─────────────────────────────────────────────
    if zs_base_df is not None:
        zs_col_b = "ZS_base_252"
        if zs_col_b in zs_base_df.columns and pcr_norm_df is not None:
            resid_b = residualize_against_zs252(
                pcr_norm_df, "PCR_norm", zs_base_df, zs_col=zs_col_b, window=resid_window
            )
            resid_b = resid_b.rename(columns={"PCR_norm_resid": "PCR_resid_base"})
            out = out.join(resid_b, how="left")
            diagnostics["resid_base_n_valid"] = int(resid_b["PCR_resid_base"].notna().sum())
        else:
            logger.warning(f"zs_base_df에 {zs_col_b} 없음. PCR_resid_base 건너뜀.")

    # ── Residualization (VW) ──────────────────────────────────────────────
    if zs_vw_df is not None:
        zs_col_v = "ZS_VW_252"
        if zs_col_v in zs_vw_df.columns and pcr_norm_df is not None:
            resid_v = residualize_against_zs252(
                pcr_norm_df, "PCR_norm", zs_vw_df, zs_col=zs_col_v, window=resid_window
            )
            resid_v = resid_v.rename(columns={"PCR_norm_resid": "PCR_resid_VW"})
            out = out.join(resid_v, how="left")
            diagnostics["resid_vw_n_valid"] = int(resid_v["PCR_resid_VW"].notna().sum())
        else:
            logger.warning(f"zs_vw_df에 {zs_col_v} 없음. PCR_resid_VW 건너뜀.")

    logger.info(f"PCR 계산 완료: {len(out):,} rows, columns={list(out.columns)}")
    return out, diagnostics


# ─────────────────────────────────────────────────────────────────────────────
# IV-RV Spread
# ─────────────────────────────────────────────────────────────────────────────

def compute_iv_rv_spread(
    skew_df: pd.DataFrame,
    crsp_df: pd.DataFrame,
    rv_window: int = 21,
    zs_base_df: Optional[pd.DataFrame] = None,
    zs_vw_df: Optional[pd.DataFrame] = None,
    resid_window: int = 504,
) -> pd.DataFrame:
    """
    IV-RV Spread = IV_ATM(call) − RV_{21d}.
    + residualization (PCR과 동일 절차).

    RV = std(log(P_t/P_{t-1}), rv_window 거래일) × √252 (연율화).
    lookahead 없음: shift(1) 적용.

    Returns
    -------
    (permno, date) MultiIndex DataFrame:
        IV_ATM, RV_21d, IV_RV_spread,
        [IVRVspread_resid_base, IVRVspread_resid_VW]
    """
    if "iv_call" not in skew_df.columns:
        raise ValueError("skew_df에 iv_call 컬럼 없음.")

    sk = skew_df[["permno", "date", "iv_call"]].rename(columns={"iv_call": "IV_ATM"}).copy()
    sk["date"] = pd.to_datetime(sk["date"])

    cr_cols = ["permno", "date"]
    if "ret" in crsp_df.columns:
        cr_cols.append("ret")
    elif "prc_abs" in crsp_df.columns:
        cr_cols.append("prc_abs")
    else:
        raise ValueError("crsp_df에 ret 또는 prc_abs 컬럼 필요.")

    cr = crsp_df[cr_cols].copy()
    cr["date"] = pd.to_datetime(cr["date"])
    cr = cr.sort_values(["permno", "date"])

    if "ret" in cr.columns:
        cr["log_ret"] = np.log1p(cr["ret"].fillna(0))
    elif "prc_abs" in cr.columns:
        cr["log_ret"] = cr.groupby("permno")["prc_abs"].transform(
            lambda x: np.log(x / x.shift(1))
        )
    else:
        raise ValueError("crsp_df에 ret 또는 prc_abs 컬럼 필요.")

    rv_col = f"RV_{rv_window}d"
    cr[rv_col] = cr.groupby("permno")["log_ret"].transform(
        lambda x: x.shift(1).rolling(rv_window, min_periods=rv_window // 2).std() * np.sqrt(252)
    )

    merged = sk.merge(cr[["permno", "date", rv_col]], on=["permno", "date"], how="inner")
    merged["IV_RV_spread"] = merged["IV_ATM"] - merged[rv_col]
    merged = merged.rename(columns={rv_col: "RV_21d"})

    out = merged.set_index(["permno", "date"])[["IV_ATM", "RV_21d", "IV_RV_spread"]]

    # ── Residualization (base) ─────────────────────────────────────────────
    if zs_base_df is not None and "ZS_base_252" in zs_base_df.columns:
        resid_b = residualize_against_zs252(
            out[["IV_RV_spread"]], "IV_RV_spread", zs_base_df,
            zs_col="ZS_base_252", window=resid_window
        )
        resid_b = resid_b.rename(columns={"IV_RV_spread_resid": "IVRVspread_resid_base"})
        out = out.join(resid_b, how="left")

    # ── Residualization (VW) ──────────────────────────────────────────────
    if zs_vw_df is not None and "ZS_VW_252" in zs_vw_df.columns:
        resid_v = residualize_against_zs252(
            out[["IV_RV_spread"]], "IV_RV_spread", zs_vw_df,
            zs_col="ZS_VW_252", window=resid_window
        )
        resid_v = resid_v.rename(columns={"IV_RV_spread_resid": "IVRVspread_resid_VW"})
        out = out.join(resid_v, how="left")

    logger.info(f"IV-RV Spread 계산 완료: {len(out):,} rows, columns={list(out.columns)}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 단일 SKEW 기반 → 전체 variant 산출
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_variants_for_base(
    df: pd.DataFrame,
    skew_col: str,
    prefix: str,
    windows: list[int] | None = None,
    lags: list[int] | None = None,
    ns: list[int] | None = None,
) -> pd.DataFrame:
    """
    하나의 SKEW 기반 컬럼에서 ZS/RoC/Acc/Streak 모두 산출.

    plan.md: 4종 기반 × 13 variant = 52개 핵심 시그널.
    (ZS×5, RoC×4, Acc×1, Streak×3 = 13)

    Parameters
    ----------
    df       : [permno, date, <skew_col>]
    skew_col : 기반 컬럼명 (e.g. 'skew_base', 'skew_vw', 'vs_base', 'vs_vw')
    prefix   : 출력 컬럼 접두사 (e.g. 'base', 'VW', 'VSb', 'VSvw')

    Returns
    -------
    (permno, date) MultiIndex DataFrame — 13 columns
    """
    if windows is None:
        windows = [63, 126, 252, 504]
    if lags is None:
        lags = [1, 5, 10, 21]
    if ns is None:
        ns = [3, 5, 7]

    # skew_col 컬럼이 있는지 확인
    if skew_col not in df.columns:
        logger.warning(f"'{skew_col}' 컬럼 없음. 건너뜀.")
        return pd.DataFrame()

    # 해당 컬럼만 추출 (NaN 행 유지)
    sub = df[["permno", "date", skew_col]].dropna(subset=[skew_col]).copy()
    if sub.empty:
        logger.warning(f"'{skew_col}' 유효 데이터 없음.")
        return pd.DataFrame()

    zs = compute_zs(sub, skew_col=skew_col, prefix=prefix, windows=windows, ewma=True)
    roc = compute_roc(sub, skew_col=skew_col, prefix=prefix, lags=lags)
    acc = compute_acc(sub, skew_col=skew_col, prefix=prefix)
    streak = compute_streak(sub, skew_col=skew_col, prefix=prefix, ns=ns)

    all_frames = [zs, roc, acc, streak]
    result = pd.concat(all_frames, axis=1)
    logger.info(f"[{prefix}] 전체 variant 산출 완료: {len(result.columns)}개 시그널")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 56개 시그널 전체 산출 (master function)
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_signals(
    all_bases_df: pd.DataFrame,
    vix_df: Optional[pd.DataFrame] = None,
    crsp_df: Optional[pd.DataFrame] = None,
    options_df: Optional[pd.DataFrame] = None,
    resid_window: int = 504,
    skip_pcr: bool = False,
    skip_iv_rv: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    plan.md 3.1 56개 시그널 전체 산출.

    ① SKEW_base 기반: ZS×5, RoC×4, Acc×1, Streak×3 = 13
    ② SKEW_VW  기반: ZS×5, RoC×4, Acc×1, Streak×3 = 13
    ③ VS_base  기반: ZS×5, RoC×4, Acc×1, Streak×3 = 13
    ④ VS_VW    기반: ZS×5, RoC×4, Acc×1, Streak×3 = 13
    ⑤ PCR_resid_base, PCR_resid_VW                  =  2
    ⑥ IVRVspread_resid_base, IVRVspread_resid_VW    =  2
    합계: 56개

    Parameters
    ----------
    all_bases_df : build_all_skew_bases() 결과.
                   컬럼: permno, date, skew_base, skew_vw, [vs_base, vs_vw]
    vix_df       : [date, vix]. vs_base/vs_vw가 이미 있으면 불필요.
    crsp_df      : CRSP 일별. IV-RV Spread 산출 시 필요.
    options_df   : 옵션 일별 [permno, date, cp_flag, volume]. PCR 산출 시 필요.
    resid_window : PCR/IVRV residualization rolling window.
    skip_pcr     : True이면 PCR 건너뜀.
    skip_iv_rv   : True이면 IV-RV Spread 건너뜀.

    Returns
    -------
    (signals_df, diagnostics)
    signals_df  : (permno, date) MultiIndex, 56열 이하.
    diagnostics : dict (PCR 상관계수 등)
    """
    from IVT.modules.daily_skew import compute_vs_raw as compute_vs_base_series  # local import

    df = all_bases_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # VS 기반이 없으면 vix_df로 계산
    if "vs_base" not in df.columns and vix_df is not None and "skew_base" in df.columns:
        vs_base = compute_vs_base_series(df, vix_df, skew_col="skew_base", out_col="vs_base")
        df = df.merge(vs_base[["permno", "date", "vs_base"]], on=["permno", "date"], how="left")
    if "vs_vw" not in df.columns and vix_df is not None and "skew_vw" in df.columns:
        vs_vw = compute_vs_base_series(df, vix_df, skew_col="skew_vw", out_col="vs_vw")
        df = df.merge(vs_vw[["permno", "date", "vs_vw"]], on=["permno", "date"], how="left")

    signals_df: pd.DataFrame | None = None

    def append_part(part: pd.DataFrame) -> None:
        nonlocal signals_df
        if part.empty:
            return
        if signals_df is None:
            signals_df = part
        else:
            _append_aligned_columns(signals_df, part, part.columns.tolist())

    # ① SKEW_base → prefix 'base'
    if "skew_base" in df.columns:
        p1 = compute_all_variants_for_base(df, "skew_base", "base")
        append_part(p1)
        del p1
        gc.collect()

    # ② SKEW_VW → prefix 'VW'
    if "skew_vw" in df.columns:
        p2 = compute_all_variants_for_base(df, "skew_vw", "VW")
        append_part(p2)
        del p2
        gc.collect()

    # ③ VS_base → prefix 'VSb'
    if "vs_base" in df.columns:
        p3 = compute_all_variants_for_base(df, "vs_base", "VSb")
        append_part(p3)
        del p3
        gc.collect()

    # ④ VS_VW → prefix 'VSvw'
    if "vs_vw" in df.columns:
        p4 = compute_all_variants_for_base(df, "vs_vw", "VSvw")
        append_part(p4)
        del p4
        gc.collect()

    if signals_df is None or signals_df.empty:
        logger.error("시그널 계산 결과 없음.")
        return pd.DataFrame(), {}

    # ZS_base_252, ZS_VW_252 추출 (residualization 기준)
    zs_base_df = signals_df[[c for c in signals_df.columns if "ZS_base_252" in c]].copy() if "ZS_base_252" in signals_df.columns else None
    zs_vw_df   = signals_df[[c for c in signals_df.columns if "ZS_VW_252" in c]].copy() if "ZS_VW_252" in signals_df.columns else None

    diagnostics: dict = {}

    # ⑤ PCR
    if not skip_pcr and options_df is not None:
        try:
            pcr_df, pcr_diag = compute_pcr(
                options_df,
                zs_base_df=zs_base_df,
                zs_vw_df=zs_vw_df,
                resid_window=resid_window,
            )
            if not pcr_df.empty:
                # PCR_resid_base, PCR_resid_VW 컬럼만 추출
                resid_cols = [c for c in pcr_df.columns if "_resid_" in c]
                if resid_cols:
                    signals_df = _append_aligned_columns(signals_df, pcr_df, resid_cols)
            diagnostics["pcr"] = pcr_diag
        except Exception as exc:
            logger.warning(f"PCR 계산 실패: {exc}")

    # ⑥ IV-RV Spread
    if not skip_iv_rv and crsp_df is not None and "iv_call" in df.columns:
        try:
            ivrv_df = compute_iv_rv_spread(
                df.rename(columns={"iv_call": "iv_call"}),  # already named correctly
                crsp_df,
                zs_base_df=zs_base_df,
                zs_vw_df=zs_vw_df,
                resid_window=resid_window,
            )
            resid_cols = [c for c in ivrv_df.columns if "_resid_" in c]
            if resid_cols:
                signals_df = _append_aligned_columns(signals_df, ivrv_df, resid_cols)
            diagnostics["iv_rv"] = {"n_rows": len(ivrv_df)}
        except Exception as exc:
            logger.warning(f"IV-RV Spread 계산 실패: {exc}")

    total_cols = len(signals_df.columns)
    logger.info(f"전체 시그널 산출 완료: {total_cols}개 시그널 (목표 56)")
    return signals_df, diagnostics
