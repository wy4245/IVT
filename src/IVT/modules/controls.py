"""
FM 통제변수 10개 계산 — 논문 Section III.A 및 Table 2 기준.
modules 계층.
"""
import pandas as pd
import numpy as np
import logging

from IVT.utils.date_utils import assign_week_end_tuesday

logger = logging.getLogger(__name__)


def compute_all_controls(
    crsp_daily: pd.DataFrame,
    options_with_prices: pd.DataFrame,
    book_value: pd.DataFrame,
    weekly_skew: pd.DataFrame,
) -> pd.DataFrame:
    """
    FM 통제변수 10개 계산.
    모두 week t-1 기준 과거 데이터.

    Parameters
    ----------
    crsp_daily : permno, date, prc_abs, ret, shrout, vol
    options_with_prices : permno, date, cp_flag, volume, open_interest, impl_volatility, moneyness
    book_value : gvkey, permno, datadate, ceq, (또는 book equity 관련 컬럼)
    weekly_skew : permno, week_end_tue, iv_call_weekly (VOL^ATMC)

    Returns
    -------
    DataFrame: permno, week_end_tue, LOGSIZE, BM, LRET, VOL_STOCK,
               TURNOVER, HSKEW, PCR, PVOL, VOLUME, OPEN
    """
    crsp = crsp_daily.copy()
    crsp["date"] = pd.to_datetime(crsp["date"])
    crsp["week_end_tue"] = assign_week_end_tuesday(crsp["date"])

    # 주별 기준 화요일 목록
    all_weeks = sorted(weekly_skew["week_end_tue"].unique())

    controls_list = []

    # 1. LOGSIZE — log(시가총액 in $B), 전월 말 기준
    logsize = _compute_logsize(crsp)

    # 2. BM — 장부가 / 시장가, 직전 회계연도 말 기준
    bm = _compute_bm(crsp, book_value)

    # 3. LRET — 과거 26주 복리 누적 (t-1 제외, t-2~t-27)
    lret = _compute_lret(crsp)

    # 4. VOL_STOCK — std(일별 ret, 과거 1개월) × √252
    vol_stock = _compute_vol_stock(crsp)

    # 5. TURNOVER — monthly volume / shares outstanding
    turnover = _compute_turnover(crsp)

    # 6. HSKEW — 과거 1개월 일별 수익률의 표본 왜도
    hskew = _compute_hskew(crsp)

    # 옵션 관련 통제변수 (7~10) — data_loader에서 이미 주별 사전집계된 상태
    opts = options_with_prices.copy()
    opts["week_end_tue"] = pd.to_datetime(opts["week_end_tue"])

    # 7. PCR — put/call volume ratio, 직전 1주
    pcr = _compute_pcr(opts)

    # 8. PVOL — VOL^ATMC - VOL^STOCK
    pvol = _compute_pvol(weekly_skew, vol_stock)

    # 9. VOLUME — log(총 옵션 거래량, 직전 1주 합)
    opt_volume = _compute_opt_volume(opts)

    # 10. OPEN — log(총 옵션 OI, 직전 1주 평균)
    opt_open = _compute_opt_open(opts)

    # 결합
    result = logsize
    for other in [bm, lret, vol_stock, turnover, hskew, pcr, pvol, opt_volume, opt_open]:
        if other is not None and not other.empty:
            result = result.merge(other, on=["permno", "week_end_tue"], how="outer")

    logger.info(f"통제변수 계산 완료: {len(result):,} rows")
    return result


def _compute_logsize(crsp: pd.DataFrame) -> pd.DataFrame:
    """LOGSIZE = log(prc_abs × shrout × 1000 / 1e9), t-1주 화요일 기준.

    논문: all controls at t-1 (전월 말 아님).
    각 주 t의 week_end_tue 기준, 전주(t-1)의 마지막 거래일 시가총액 사용.
    """
    # 주별 마지막 거래일의 시가총액
    weekly_mc = (
        crsp.sort_values("date")
        .groupby(["permno", "week_end_tue"])
        .last()
        .reset_index()
    )
    weekly_mc["mktcap"] = weekly_mc["prc_abs"] * weekly_mc["shrout"] * 1000
    weekly_mc["LOGSIZE"] = np.log(weekly_mc["mktcap"] / 1e9)
    weekly_mc["LOGSIZE"] = weekly_mc["LOGSIZE"].replace([np.inf, -np.inf], np.nan)

    # t-1주 값을 t주에 배정 (shift 1)
    result = weekly_mc[["permno", "week_end_tue", "LOGSIZE"]].sort_values(
        ["permno", "week_end_tue"]
    ).copy()
    result["LOGSIZE"] = result.groupby("permno")["LOGSIZE"].shift(1)

    return result.dropna(subset=["LOGSIZE"])


def _compute_bm(crsp: pd.DataFrame, book_value: pd.DataFrame) -> pd.DataFrame:
    """BM = 장부가 / 시장가, 직전 회계연도 말 기준 (최소 6개월 lag)."""
    if book_value.empty:
        return pd.DataFrame(columns=["permno", "week_end_tue", "BM"])

    bv = book_value.copy()
    # ceq = common equity (장부가)
    if "ceq" not in bv.columns:
        return pd.DataFrame(columns=["permno", "week_end_tue", "BM"])

    bv["datadate"] = pd.to_datetime(bv["datadate"])
    bv["book_eq"] = bv["ceq"]
    bv = bv[bv["book_eq"] > 0].copy()

    # 6개월 이후부터 사용 가능
    bv["avail_date"] = bv["datadate"] + pd.DateOffset(months=6)

    # permno 매핑 (gvkey → permno는 book_value에 이미 포함된 경우)
    if "permno" not in bv.columns:
        logger.warning("book_value에 permno 없음. BM 계산 건너뜀.")
        return pd.DataFrame(columns=["permno", "week_end_tue", "BM"])

    # 12월 말 시가총액
    crsp_dec = crsp[crsp["date"].dt.month == 12].copy()
    crsp_dec_end = (
        crsp_dec.sort_values("date")
        .groupby(["permno", crsp_dec["date"].dt.year])
        .last()
        .reset_index(drop=True)
    )
    crsp_dec_end["mktcap"] = crsp_dec_end["prc_abs"] * crsp_dec_end["shrout"] * 1000
    crsp_dec_end["year"] = crsp_dec_end["date"].dt.year

    # 매칭: 회계연도 말 연도 = 시가총액 연도
    bv["fiscal_year"] = bv["datadate"].dt.year
    bm_data = bv.merge(
        crsp_dec_end[["permno", "year", "mktcap"]].rename(columns={"year": "fiscal_year"}),
        on=["permno", "fiscal_year"],
        how="inner",
    )
    bm_data["BM"] = bm_data["book_eq"] / (bm_data["mktcap"] / 1e6)  # ceq는 백만달러 단위

    # 주별 데이터에 매핑: avail_date 이후 ~ 다음 avail_date 이전
    bm_data = bm_data.sort_values(["permno", "avail_date"])
    bm_slim = bm_data[["permno", "avail_date", "BM"]].copy()

    # 각 주에 대해 가장 최근의 사용 가능한 BM 매핑
    weeks = crsp[["permno", "week_end_tue"]].drop_duplicates()
    result = pd.merge_asof(
        weeks.sort_values("week_end_tue"),
        bm_slim.rename(columns={"avail_date": "week_end_tue"}).sort_values("week_end_tue"),
        on="week_end_tue",
        by="permno",
        direction="backward",
    )
    return result[["permno", "week_end_tue", "BM"]].dropna(subset=["BM"])


def _compute_lret(crsp: pd.DataFrame) -> pd.DataFrame:
    """
    LRET = 과거 26주 복리 누적 (t-1 제외, t-2~t-27).
    벡터화: log-return + shift(2) + rolling(26).sum() → expm1.
    """
    # 주별 수익률 계산
    weekly_ret = (
        crsp.groupby(["permno", "week_end_tue"])["ret"]
        .apply(lambda r: np.prod(1 + r.fillna(0)) - 1)
        .rename("ret_weekly")
        .reset_index()
        .sort_values(["permno", "week_end_tue"])
    )

    # log(1+r) 변환
    weekly_ret["log1r"] = np.log1p(weekly_ret["ret_weekly"])

    # shift(2): t-1 제외, t-2부터 시작
    # rolling(26): t-2 ~ t-27 = 26주 윈도우
    # min_periods=13: 최소 절반 이상 필요
    weekly_ret["LRET_log"] = (
        weekly_ret.groupby("permno")["log1r"]
        .transform(lambda x: x.shift(2).rolling(26, min_periods=13).sum())
    )
    weekly_ret["LRET"] = np.expm1(weekly_ret["LRET_log"])

    result = weekly_ret[["permno", "week_end_tue", "LRET"]].dropna(subset=["LRET"])
    return result


def _compute_vol_stock(crsp: pd.DataFrame) -> pd.DataFrame:
    """VOL_STOCK = std(일별 ret, 과거 1개월) × √252."""
    crsp_sorted = crsp.sort_values(["permno", "date"]).reset_index(drop=True)
    # 과거 21 거래일 기준
    crsp_sorted["daily_vol"] = (
        crsp_sorted.groupby("permno")["ret"]
        .transform(lambda x: x.rolling(window=21, min_periods=10).std())
    )
    vol = crsp_sorted[["permno", "date", "daily_vol"]].copy()
    vol["VOL_STOCK"] = vol["daily_vol"] * np.sqrt(252)
    vol["week_end_tue"] = assign_week_end_tuesday(vol["date"])

    # 주별 마지막 값
    result = (
        vol.sort_values("date")
        .groupby(["permno", "week_end_tue"])
        .last()
        .reset_index()
    )
    return result[["permno", "week_end_tue", "VOL_STOCK"]].dropna(subset=["VOL_STOCK"])


def _compute_turnover(crsp: pd.DataFrame) -> pd.DataFrame:
    """TURNOVER = monthly volume / shares outstanding."""
    crsp_m = crsp.copy()
    crsp_m["ym"] = crsp_m["date"].dt.to_period("M")
    monthly = crsp_m.groupby(["permno", "ym"]).agg(
        total_vol=("vol", "sum"),
        avg_shrout=("shrout", "mean"),
    ).reset_index()
    monthly["TURNOVER"] = monthly["total_vol"] / (monthly["avg_shrout"] * 1000)
    monthly["TURNOVER"] = monthly["TURNOVER"].replace([np.inf, -np.inf], np.nan)

    # 전월 값을 다음 달에 사용
    monthly["next_month"] = monthly["ym"] + 1

    # 주별 매핑
    weeks = crsp[["permno", "week_end_tue"]].drop_duplicates()
    weeks["ym"] = weeks["week_end_tue"].dt.to_period("M")
    result = weeks.merge(
        monthly[["permno", "next_month", "TURNOVER"]].rename(columns={"next_month": "ym"}),
        on=["permno", "ym"],
        how="inner",
    )
    return result[["permno", "week_end_tue", "TURNOVER"]].dropna(subset=["TURNOVER"])


def _compute_hskew(crsp: pd.DataFrame) -> pd.DataFrame:
    """HSKEW = 과거 1개월 일별 수익률의 표본 왜도."""
    crsp_sorted = crsp.sort_values(["permno", "date"]).reset_index(drop=True)
    # 과거 21 거래일 기준 — transform으로 index 자동 정렬 (중복 date index 문제 회피)
    crsp_sorted["HSKEW"] = (
        crsp_sorted.groupby("permno")["ret"]
        .transform(lambda x: x.rolling(window=21, min_periods=10).skew())
    )
    hskew = crsp_sorted[["permno", "date", "HSKEW"]].copy()
    hskew["week_end_tue"] = assign_week_end_tuesday(hskew["date"])

    result = (
        hskew.sort_values("date")
        .groupby(["permno", "week_end_tue"])
        .last()
        .reset_index()
    )
    return result[["permno", "week_end_tue", "HSKEW"]].dropna(subset=["HSKEW"])


def _compute_pcr(opts: pd.DataFrame) -> pd.DataFrame:
    """PCR = sum(put vol) / sum(call vol), 직전 1주.
    opts는 data_loader에서 사전집계된 (permno, week_end_tue, put_vol, call_vol, ...) DataFrame."""
    pcr = opts[["permno", "week_end_tue", "put_vol", "call_vol"]].copy()
    pcr["PCR"] = pcr["put_vol"] / pcr["call_vol"]
    pcr["PCR"] = pcr["PCR"].replace([np.inf, -np.inf], np.nan)
    pcr = pcr.sort_values(["permno", "week_end_tue"])
    pcr["PCR"] = pcr.groupby("permno")["PCR"].shift(1)
    return pcr[["permno", "week_end_tue", "PCR"]].dropna(subset=["PCR"])


def _compute_pvol(
    weekly_skew: pd.DataFrame,
    vol_stock: pd.DataFrame,
) -> pd.DataFrame:
    """PVOL = VOL^ATMC - VOL^STOCK."""
    if "iv_call_weekly" not in weekly_skew.columns:
        return pd.DataFrame(columns=["permno", "week_end_tue", "PVOL"])

    merged = weekly_skew[["permno", "week_end_tue", "iv_call_weekly"]].merge(
        vol_stock[["permno", "week_end_tue", "VOL_STOCK"]],
        on=["permno", "week_end_tue"],
        how="inner",
    )
    merged["PVOL"] = merged["iv_call_weekly"] - merged["VOL_STOCK"]
    return merged[["permno", "week_end_tue", "PVOL"]]


def _compute_opt_volume(opts: pd.DataFrame) -> pd.DataFrame:
    """VOLUME = log(총 옵션 거래량, 직전 1주 합).
    opts는 data_loader에서 사전집계된 DataFrame (total_opt_vol 컬럼 포함)."""
    vol = opts[["permno", "week_end_tue", "total_opt_vol"]].copy()
    vol = vol.sort_values(["permno", "week_end_tue"])
    vol["total_opt_vol"] = vol.groupby("permno")["total_opt_vol"].shift(1)
    vol["VOLUME"] = np.log(vol["total_opt_vol"].clip(lower=1))
    vol["VOLUME"] = vol["VOLUME"].replace([np.inf, -np.inf], np.nan)
    return vol[["permno", "week_end_tue", "VOLUME"]].dropna(subset=["VOLUME"])


def _compute_opt_open(opts: pd.DataFrame) -> pd.DataFrame:
    """OPEN = log(총 옵션 OI, 직전 1주 평균).
    opts는 data_loader에서 사전집계된 DataFrame (avg_oi 컬럼 포함)."""
    oi = opts[["permno", "week_end_tue", "avg_oi"]].copy()
    oi = oi.sort_values(["permno", "week_end_tue"])
    oi["avg_oi"] = oi.groupby("permno")["avg_oi"].shift(1)
    oi["OPEN"] = np.log(oi["avg_oi"].clip(lower=1))
    oi["OPEN"] = oi["OPEN"].replace([np.inf, -np.inf], np.nan)
    return oi[["permno", "week_end_tue", "OPEN"]].dropna(subset=["OPEN"])


def step03_validate_inputs(cache_dir) -> None:
    """Step 03 입력 검증 — Step 2 결과 존재 확인."""
    from pathlib import Path
    skew_path = Path(cache_dir) / "skew" / "weekly_skew_all.parquet"
    if not skew_path.exists():
        raise FileNotFoundError(f"[step03] Step 2 결과 없음: {skew_path}")


def step03_validate_outputs(stats_df) -> None:
    """Step 03 출력 검증 — 통제변수 결측률 확인."""
    control_vars = [
        "LOGSIZE", "BM", "LRET", "VOL_STOCK", "TURNOVER",
        "HSKEW", "PCR", "PVOL", "VOLUME", "OPEN",
    ]
    for var in control_vars:
        if var in stats_df.index:
            miss = stats_df.loc[var, "missing_rate"]
            if miss > 0.50:
                logger.warning(f"[step03] {var} 결측률 높음: {miss:.2%}")
    logger.info("[step03] 출력 검증 완료.")


def step07_compute_earnings_surprise(ibes) -> "pd.DataFrame":
    """
    UE 및 SUE 계산.

    UE  = actual - meanest (Unexpected Earnings, dollars)
    SUE = UE / stdev       (Standardized Unexpected Earnings)
    """
    import pandas as pd
    import numpy as np

    df = ibes.copy()
    df["UE"] = df["actual"] - df["meanest"]
    df["SUE"] = df["UE"] / df["stdev"]
    df["SUE"] = df["SUE"].replace([np.inf, -np.inf], np.nan)

    if "anndats" in df.columns:
        df["ann_date"] = pd.to_datetime(df["anndats"])
    elif "fpedats" in df.columns:
        df["ann_date"] = pd.to_datetime(df["fpedats"]) + pd.Timedelta(days=45)
        logger.warning("[step07] anndats 없음 -> fpedats + 45일로 추정")
    elif "statpers" in df.columns:
        df["ann_date"] = pd.to_datetime(df["statpers"])
        logger.warning("[step07] anndats/fpedats 없음 -> statpers 사용")
    else:
        logger.error("[step07] 어닝 발표일 컬럼 없음 (anndats/fpedats/statpers)")
        return pd.DataFrame()

    n_before = len(df)
    df = df.dropna(subset=["UE", "ann_date"])
    logger.info(f"[step07] 어닝 서프라이즈: {n_before:,} -> {len(df):,} rows")
    return df


def step07_map_ibes_to_permno(ibes, loader) -> "pd.DataFrame":
    """
    IBES ticker -> CRSP permno 매핑.
    IBES에 permno가 있으면 그대로 사용.
    없으면 ibes_crsp_link.parquet 또는 cusip 기반 매핑 시도.
    """
    import pandas as pd
    from configs.paths import RAW_DIR

    if "permno" in ibes.columns:
        n_mapped = ibes["permno"].notna().sum()
        logger.info(f"[step07] IBES permno 존재: {n_mapped:,}/{len(ibes):,}")
        return ibes[ibes["permno"].notna()].copy()

    iclink_path = RAW_DIR / "ibes_crsp_link.parquet"
    if iclink_path.exists():
        iclink = pd.read_parquet(iclink_path)
        if "ticker" in ibes.columns and "ticker" in iclink.columns:
            ibes = ibes.merge(
                iclink[["ticker", "permno"]].drop_duplicates(),
                on="ticker", how="inner",
            )
            logger.info(f"[step07] IBES-CRSP 링크 매핑 완료: {len(ibes):,}")
            return ibes

    if "cusip" in ibes.columns:
        mapping = loader.load_secid_permno_map()
        if "cusip" in mapping.columns:
            ibes = ibes.merge(
                mapping[["cusip", "permno"]].drop_duplicates(),
                on="cusip", how="inner",
            )
            logger.info(f"[step07] cusip 매핑 완료: {len(ibes):,}")
            return ibes

    logger.warning(
        "[step07] IBES -> permno 매핑 불가. "
        "WRDS에서 ibes_crsp_link.parquet (iclink) 수집 필요.\n"
        "SQL: SELECT ticker, permno FROM wrdsapps.ibcrsphist WHERE score <= 2"
    )
    return pd.DataFrame()


def step07_save_empty_results(output_dir, cache_dir, step_name: str) -> None:
    """데이터 부족 시 빈 결과 저장."""
    import pandas as pd
    from pathlib import Path

    out = Path(output_dir) / "phase1" / "weekly"
    cache = Path(cache_dir) / "scripts"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    for period in ("paper", "full"):
        pd.DataFrame().to_csv(out / f"step07_{period}_panel_a_earnings.csv", index=False)
        pd.DataFrame().to_csv(out / f"step07_{period}_panel_b_fm.csv", index=False)
    pd.DataFrame([{"status": "skipped", "reason": "ibes_data_missing"}]).to_parquet(
        cache / f"{step_name}.parquet", index=False
    )
    logger.info("[step07] 빈 결과 파일 저장 완료")


def step08_compute_weekly_delta(loader, start_year: int, end_year: int) -> "pd.DataFrame":
    """
    OTM put 옵션의 주별 평균 절대 delta 계산.
    DELTA = avg(|delta|) of OTM puts (moneyness in (OTM_PUT_LO, OTM_PUT_HI)).
    """
    import pandas as pd
    import numpy as np
    from configs.params import OTM_PUT_LO, OTM_PUT_HI
    from IVT.utils.date_utils import assign_week_end_tuesday

    logger.info("[step08] OTM put delta 계산 중...")

    try:
        opts = loader.load_options_with_prices(start_year, end_year)
    except Exception as e:
        logger.warning(f"[step08] 옵션 데이터 로드 실패: {e}")
        return pd.DataFrame(columns=["permno", "week_end_tue", "DELTA"])

    if opts.empty:
        return pd.DataFrame(columns=["permno", "week_end_tue", "DELTA"])

    otm_puts = opts[
        (opts["cp_flag"] == "P")
        & (opts["moneyness"] > OTM_PUT_LO)
        & (opts["moneyness"] < OTM_PUT_HI)
    ].copy()

    if otm_puts.empty or "delta" not in otm_puts.columns:
        logger.warning("[step08] OTM put delta 데이터 없음")
        return pd.DataFrame(columns=["permno", "week_end_tue", "DELTA"])

    otm_puts["abs_delta"] = otm_puts["delta"].abs()
    otm_puts["week_end_tue"] = assign_week_end_tuesday(otm_puts["date"])

    weekly_delta = (
        otm_puts.groupby(["permno", "week_end_tue"])["abs_delta"]
        .mean()
        .rename("DELTA")
        .reset_index()
    )
    logger.info(f"[step08] 주별 DELTA: {len(weekly_delta):,} rows, "
                f"{weekly_delta['permno'].nunique()} permnos")
    return weekly_delta
