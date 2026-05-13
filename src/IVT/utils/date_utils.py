"""
날짜 유틸리티 — 화요일/수요일 주 식별, 거래일 판별.
순수 함수만 제공. 외부 의존 없음.
"""
from datetime import timedelta
import pandas as pd
import numpy as np


def assign_week_end_tuesday(dates: pd.Series) -> pd.Series:
    """
    각 날짜를 해당 주의 '마지막 화요일'에 배정.
    규칙: 수(2)~월(0) → 다음 화요일, 화(1) → 당일.
    즉, 화요일~화요일 단위의 주를 구성하며, 화요일이 주의 마지막 날.
    """
    weekday = dates.dt.weekday  # 0=Mon, 1=Tue, ..., 6=Sun
    # (1 - weekday) % 7 : Mon(0)->1, Tue(1)->0, Wed(2)->6, Thu(3)->5, ...
    delta = (1 - weekday) % 7
    # 화요일은 delta=0 (당일), 수~월은 다음 화요일
    return dates + pd.to_timedelta(delta, unit="D")


def get_next_wednesday(tuesday_date, trading_days_set=None):
    """
    화요일 다음 수요일 반환.
    수요일이 비거래일이면 그 다음 거래일로 fallback.
    """
    wed = tuesday_date + timedelta(days=1)
    if trading_days_set is None:
        return wed
    # 비거래일이면 다음 거래일 탐색
    while wed not in trading_days_set:
        wed += timedelta(days=1)
        if (wed - tuesday_date).days > 7:
            return None
    return wed


def compute_weekly_return_windows(
    trading_days: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    수요일 종가 ~ 수요일 종가 수익률 윈도우 생성.
    비거래일 수요일은 다음 거래일로 fallback.

    Returns
    -------
    DataFrame with columns: [week_end_tue, ret_start_date, ret_end_date]
        week_end_tue: 해당 주의 마지막 화요일
        ret_start_date: 수익률 시작일 (수요일 or fallback)
        ret_end_date: 수익률 종료일 (다음 수요일 or fallback)
    """
    td_set = set(trading_days)
    td_series = pd.Series(trading_days).sort_values().reset_index(drop=True)

    # 모든 수요일 (또는 fallback) 찾기
    wednesdays = []
    for d in trading_days:
        if d.weekday() == 2:  # Wednesday
            wednesdays.append(d)

    # 비거래일 수요일은 이미 trading_days에 없으므로,
    # 실제 거래일 중 수요일 또는 수요일이 없는 주의 목요일을 찾기
    all_dates = pd.Series(sorted(trading_days))
    all_dates_weekday = all_dates.dt.weekday

    # 수요일이거나, 수요일이 비거래일인 주의 첫 거래일 (목요일 이후)을 찾기
    # 간단한 접근: 각 주의 수요일 이후 첫 거래일을 return boundary로 사용
    weeks = assign_week_end_tuesday(all_dates)
    unique_tuesdays = sorted(weeks.unique())

    records = []
    for i in range(len(unique_tuesdays) - 1):
        tue = unique_tuesdays[i]
        next_tue = unique_tuesdays[i + 1]

        # 이번 주 수요일: tue + 1일
        wed_target = pd.Timestamp(tue) + timedelta(days=1)
        start = _find_closest_trading_day(wed_target, td_set, forward=True)

        # 다음 주 수요일: next_tue + 1일
        next_wed_target = pd.Timestamp(next_tue) + timedelta(days=1)
        end = _find_closest_trading_day(next_wed_target, td_set, forward=True)

        if start is not None and end is not None and start < end:
            records.append({
                "week_end_tue": pd.Timestamp(tue),
                "ret_start_date": start,
                "ret_end_date": end,
            })

    return pd.DataFrame(records)


def _find_closest_trading_day(target, trading_days_set, forward=True, max_shift=5):
    """target 날짜에서 가장 가까운 거래일 찾기."""
    for i in range(max_shift + 1):
        d = target + timedelta(days=i if forward else -i)
        if d in trading_days_set:
            return d
    return None


def get_previous_trading_day(target, trading_days_set, max_shift=5):
    """target 직전 거래일 반환."""
    return _find_closest_trading_day(target, trading_days_set, forward=False, max_shift=max_shift)


def build_weekly_ret_from_daily(
    crsp_daily: pd.DataFrame,
    week_windows: pd.DataFrame,
) -> pd.DataFrame:
    """
    수요일~수요일 구간 CRSP ret 복리 합산으로 주별 수익률 계산.
    merge_asof로 각 일별 관측치를 해당 return window에 일괄 매핑 후 1회 groupby.

    Parameters
    ----------
    crsp_daily : DataFrame with columns [permno, date, ret]
    week_windows : DataFrame with columns [week_end_tue, ret_start_date, ret_end_date]

    Returns
    -------
    DataFrame with columns [permno, week_end_tue, ret_weekly]
    """
    if week_windows.empty or crsp_daily.empty:
        return pd.DataFrame(columns=["permno", "week_end_tue", "ret_weekly"])

    # 1. 각 일별 관측치를 해당 return window에 매핑
    #    return window: (ret_start_date, ret_end_date] 구간
    #    merge_asof: 각 date에 대해 ret_start_date <= date인 최신 window 매핑
    df = crsp_daily[["permno", "date", "ret"]].copy()
    df = df.sort_values("date")

    windows = week_windows[["week_end_tue", "ret_start_date", "ret_end_date"]].copy()
    windows = windows.sort_values("ret_start_date")

    # merge_asof: date >= ret_start_date인 가장 가까운 window 매핑
    df = pd.merge_asof(
        df,
        windows,
        left_on="date",
        right_on="ret_start_date",
        direction="backward",
    )

    # 구간 필터: date > ret_start_date AND date <= ret_end_date
    df = df[
        (df["date"] > df["ret_start_date"])
        & (df["date"] <= df["ret_end_date"])
    ].copy()

    if df.empty:
        return pd.DataFrame(columns=["permno", "week_end_tue", "ret_weekly"])

    # 2. groupby 복리 합산 (log-return 방식으로 벡터화)
    df["ret"] = df["ret"].fillna(0)
    df["log1r"] = np.log1p(df["ret"])

    weekly = (
        df.groupby(["permno", "week_end_tue"])["log1r"]
        .sum()
        .rename("ret_weekly")
        .reset_index()
    )
    weekly["ret_weekly"] = np.expm1(weekly["ret_weekly"])

    return weekly
