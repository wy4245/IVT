"""
포트폴리오 구성 / 수익률 계산 — 논문 Section III.B.
modules 계층.
"""
import pandas as pd
import numpy as np
import logging

from configs.params import N_QUINTILES
from IVT.utils.stat_utils import ff3_alpha, newey_west_t

logger = logging.getLogger(__name__)


def build_weekly_portfolio(
    weekly_skew: pd.DataFrame,
    weekly_ret: pd.DataFrame,
    mktcap: pd.DataFrame,
    n_quantiles: int = N_QUINTILES,
) -> pd.DataFrame:
    """
    논문 가치가중 포트폴리오 구성.

    Parameters
    ----------
    weekly_skew : permno, week_end_tue, skew_weekly
    weekly_ret : permno, week_end_tue, ret_weekly
                 (수요일~수요일 수익률, 1일 skip 반영)
    mktcap : permno, date, mktcap (화요일 기준 시가총액)

    Returns
    -------
    DataFrame: week_end_tue, quintile, ret_vw, ret_ew, n_stocks
    """
    df = weekly_skew[["permno", "week_end_tue", "skew_weekly"]].copy()

    # quintile 분류
    df["quintile"] = df.groupby("week_end_tue")["skew_weekly"].transform(
        lambda x: pd.qcut(x, n_quantiles, labels=list(range(1, n_quantiles + 1)),
                          duplicates="drop")
    )
    df["quintile"] = df["quintile"].astype(float).astype("Int64")
    df = df.dropna(subset=["quintile"])

    # 시가총액 매핑 (화요일 기준)
    # mktcap에서 화요일에 가장 가까운 날짜 사용
    if "date" in mktcap.columns:
        from IVT.utils.date_utils import assign_week_end_tuesday
        mc = mktcap.copy()
        mc["week_end_tue"] = assign_week_end_tuesday(mc["date"])
        # 해당 주의 마지막 거래일 시가총액
        mc = mc.sort_values("date").groupby(["permno", "week_end_tue"]).last().reset_index()
        mc = mc[["permno", "week_end_tue", "mktcap"]]
    else:
        mc = mktcap[["permno", "week_end_tue", "mktcap"]].copy()

    df = df.merge(mc, on=["permno", "week_end_tue"], how="left")

    # 시가총액 결측 / 0 종목 제외
    df = df[(df["mktcap"].notna()) & (df["mktcap"] > 0)].copy()

    # 수익률 조인:
    # weekly_ret(week_end_tue=T)는 이미 Wed_T close → Wed_{T+1} close 수익률.
    # SKEW(week_end_tue=T)는 화~화 주 T의 SKEW.
    # 논문 1일 skip: 화요일 신호 → 수요일 종가 진입 = weekly_ret(T).
    # 따라서 같은 week_end_tue로 직접 join (추가 shift 불필요).
    df = df.merge(
        weekly_ret,
        on=["permno", "week_end_tue"],
        how="inner",
    )

    # 가치가중 수익률 계산
    df["weight"] = df["mktcap"] / df.groupby(
        ["week_end_tue", "quintile"]
    )["mktcap"].transform("sum")

    # 분위별 집계
    portfolio = df.groupby(["week_end_tue", "quintile"]).agg(
        ret_vw=("ret_weekly", lambda x: np.average(x, weights=df.loc[x.index, "weight"])),
        ret_ew=("ret_weekly", "mean"),
        n_stocks=("permno", "nunique"),
    ).reset_index()

    logger.info(
        f"포트폴리오 구성 완료: {len(portfolio):,} rows, "
        f"{portfolio['week_end_tue'].nunique()} weeks"
    )
    return portfolio


def compute_long_short(
    portfolio: pd.DataFrame,
    long_q: int = 1,
    short_q: int = 5,
    ret_col: str = "ret_vw",
) -> pd.DataFrame:
    """
    Long Q1 / Short Q5 수익률 시계열.

    Returns
    -------
    DataFrame: week_end_tue, ret_long, ret_short, ret_ls
    """
    long = portfolio[portfolio["quintile"] == long_q][["week_end_tue", ret_col]].rename(
        columns={ret_col: "ret_long"}
    )
    short = portfolio[portfolio["quintile"] == short_q][["week_end_tue", ret_col]].rename(
        columns={ret_col: "ret_short"}
    )
    ls = long.merge(short, on="week_end_tue", how="inner")
    ls["ret_ls"] = ls["ret_long"] - ls["ret_short"]
    return ls


def compute_portfolio_alpha(
    portfolio: pd.DataFrame,
    ff_weekly: pd.DataFrame,
    nw_lag: int = 0,
    ret_col: str = "ret_vw",
) -> pd.DataFrame:
    """
    각 분위 + Long-Short의 FF3 alpha 추정.

    Returns
    -------
    DataFrame: quintile, alpha, alpha_t, alpha_annualized, beta_mkt, ...
    """
    results = []

    for q in sorted(portfolio["quintile"].unique()):
        q_data = portfolio[portfolio["quintile"] == q].set_index("week_end_tue")[ret_col]
        alpha_result = ff3_alpha(
            q_data,
            ff_weekly["rf"],
            ff_weekly["mkt_rf"],
            ff_weekly["smb"],
            ff_weekly["hml"],
            nw_lag=nw_lag,
        )
        alpha_result["quintile"] = f"Q{int(q)}"
        alpha_result["alpha_annual"] = alpha_result["alpha"] * 52
        results.append(alpha_result)

    # Long-Short
    ls = compute_long_short(portfolio, ret_col=ret_col)
    ls_series = ls.set_index("week_end_tue")["ret_ls"]
    ls_alpha = ff3_alpha(
        ls_series,
        ff_weekly["rf"],
        ff_weekly["mkt_rf"],
        ff_weekly["smb"],
        ff_weekly["hml"],
        nw_lag=nw_lag,
    )
    ls_alpha["quintile"] = "Q1-Q5"
    ls_alpha["alpha_annual"] = ls_alpha["alpha"] * 52
    results.append(ls_alpha)

    return pd.DataFrame(results)


def compute_portfolio_excess_ret(
    portfolio: pd.DataFrame,
    ff_weekly: pd.DataFrame,
    ret_col: str = "ret_vw",
) -> pd.DataFrame:
    """
    각 분위의 주별 초과수익 통계.
    """
    results = []
    for q in sorted(portfolio["quintile"].unique()):
        q_data = portfolio[portfolio["quintile"] == q].set_index("week_end_tue")[ret_col]
        idx = q_data.index.intersection(ff_weekly.index)
        excess = q_data.loc[idx] - ff_weekly.loc[idx, "rf"]
        stats = newey_west_t(excess, lag=0)
        stats["quintile"] = f"Q{int(q)}"
        results.append(stats)

    # Long-Short
    ls = compute_long_short(portfolio, ret_col=ret_col)
    ls_series = ls.set_index("week_end_tue")["ret_ls"]
    ls_stats = newey_west_t(ls_series, lag=0)
    ls_stats["quintile"] = "Q1-Q5"
    results.append(ls_stats)

    return pd.DataFrame(results)


def compute_holding_period_returns(
    weekly_skew: pd.DataFrame,
    weekly_ret: pd.DataFrame,
    mktcap: pd.DataFrame,
    n_weeks: int = 4,
    n_quantiles: int = N_QUINTILES,
) -> pd.DataFrame:
    """
    n주 보유기간 수익률 (겹침 허용).
    Step 6 Panel B용.
    벡터화: 누적 log-return 차분 방식.
    """
    df = weekly_skew[["permno", "week_end_tue", "skew_weekly"]].copy()
    df["quintile"] = df.groupby("week_end_tue")["skew_weekly"].transform(
        lambda x: pd.qcut(x, n_quantiles, labels=list(range(1, n_quantiles + 1)),
                          duplicates="drop")
    )
    df["quintile"] = df["quintile"].astype(float).astype("Int64")
    df = df.dropna(subset=["quintile"])

    # 시가총액 매핑
    if "date" in mktcap.columns:
        from IVT.utils.date_utils import assign_week_end_tuesday
        mc = mktcap.copy()
        mc["week_end_tue"] = assign_week_end_tuesday(mc["date"])
        mc = mc.sort_values("date").groupby(["permno", "week_end_tue"]).last().reset_index()
        mc = mc[["permno", "week_end_tue", "mktcap"]]
    else:
        mc = mktcap

    df = df.merge(mc, on=["permno", "week_end_tue"], how="left")
    df = df[(df["mktcap"].notna()) & (df["mktcap"] > 0)].copy()

    # n주 누적 수익률: 누적 log-return 차분 방식 (벡터화)
    # weekly_ret(week_end_tue=T)는 Wed_T → Wed_{T+1} 수익률.
    # 신호 week T의 n주 보유수익률 = ret(T) * ... * ret(T+n-1)
    # = expm1(cumlog(T+n-1) - cumlog(T-1))
    ret = weekly_ret[["permno", "week_end_tue", "ret_weekly"]].copy()
    ret = ret.sort_values(["permno", "week_end_tue"])
    ret["log1r"] = np.log1p(ret["ret_weekly"])
    ret["cumlog"] = ret.groupby("permno")["log1r"].cumsum()

    ret["cumlog_prev"] = ret.groupby("permno")["cumlog"].shift(1)
    ret["cumlog_end"] = ret.groupby("permno")["cumlog"].shift(-(n_weeks - 1))
    ret["cum_ret"] = np.expm1(ret["cumlog_end"] - ret["cumlog_prev"])

    # n주 뒤 데이터가 없는 행은 NaN → 제거
    fwd_ret = ret[["permno", "week_end_tue", "cum_ret"]].dropna(subset=["cum_ret"])

    # SKEW 분위 + 시가총액 + n주 forward return 합치기
    df = df.merge(fwd_ret, on=["permno", "week_end_tue"], how="inner")

    if df.empty:
        return pd.DataFrame()

    # 가치가중 집계
    df["weight"] = df["mktcap"] / df.groupby(
        ["week_end_tue", "quintile"]
    )["mktcap"].transform("sum")

    portfolio = df.groupby(["week_end_tue", "quintile"]).apply(
        lambda g: pd.Series({
            "ret_vw": np.average(g["cum_ret"], weights=g["weight"]),
            "ret_ew": g["cum_ret"].mean(),
            "n_stocks": g["permno"].nunique(),
        })
    ).reset_index()

    return portfolio


def step05_apply_delisting_returns(
    crsp_daily: pd.DataFrame,
    dlret: pd.DataFrame,
) -> pd.DataFrame:
    """
    상장폐지 수익률(dlret) 반영.

    규칙:
    - dlret 존재 시: adjusted_ret = (1+ret)*(1+dlret) - 1
    - dlret 없으나 dlstcd 500번대: dlret = -0.30 (부도)
    - dlret 없으나 dlstcd 200번대: dlret = 0    (합병)
    - 기타: dlret = 0
    - ret이 null이고 dlret 존재 시: ret = dlret
    """
    if dlret.empty:
        logger.warning("[step05] dlret 데이터 없음 — 조정 없이 반환")
        return crsp_daily

    dl = dlret.copy()
    if "dlstdt" in dl.columns:
        dl = dl.rename(columns={"dlstdt": "date"})
    dl["date"] = pd.to_datetime(dl["date"])

    if "dlstcd" in dl.columns and "dlret" in dl.columns:
        mask_500 = dl["dlret"].isna() & dl["dlstcd"].between(500, 599)
        mask_200 = dl["dlret"].isna() & dl["dlstcd"].between(200, 299)
        mask_other = dl["dlret"].isna() & ~mask_500 & ~mask_200
        dl.loc[mask_500, "dlret"] = -0.30
        dl.loc[mask_200, "dlret"] = 0.0
        dl.loc[mask_other, "dlret"] = 0.0

    dl_slim = dl[["permno", "date", "dlret"]].rename(columns={"dlret": "_dlret"})
    merged = crsp_daily.merge(dl_slim, on=["permno", "date"], how="left")

    has_both = merged["ret"].notna() & merged["_dlret"].notna()
    merged.loc[has_both, "ret"] = (
        (1 + merged.loc[has_both, "ret"]) * (1 + merged.loc[has_both, "_dlret"]) - 1
    )
    ret_null = merged["ret"].isna() & merged["_dlret"].notna()
    merged.loc[ret_null, "ret"] = merged.loc[ret_null, "_dlret"]
    merged = merged.drop(columns=["_dlret"])

    n_adjusted = has_both.sum() + ret_null.sum()
    logger.info(f"[step05] dlret 조정 적용: {n_adjusted:,} rows")
    return merged


def step05_validate_paper_results(excess: pd.DataFrame, alpha: pd.DataFrame) -> None:
    """Table 3, Panel A 검증 목표 대비 비교."""
    logger.info("\n=== Validation vs Table 3 Panel A ===")

    q1_row = excess[excess["quintile"] == "Q1"]
    if not q1_row.empty:
        logger.info(f"  Q1 excess ret: {q1_row['mean'].values[0]*10000:.1f} bp/week (목표: 24bp)")

    q5_row = excess[excess["quintile"] == "Q5"]
    if not q5_row.empty:
        logger.info(f"  Q5 excess ret: {q5_row['mean'].values[0]*10000:.1f} bp/week (목표: 8bp)")

    ls_excess = excess[excess["quintile"] == "Q1-Q5"]
    if not ls_excess.empty:
        logger.info(f"  Q1-Q5 excess ret: {ls_excess['mean'].values[0]*10000:.1f} bp/week (목표: 16bp)")

    ls_alpha = alpha[alpha["quintile"] == "Q1-Q5"]
    if not ls_alpha.empty:
        a_bp = ls_alpha["alpha"].values[0] * 10000
        a_t = ls_alpha["alpha_t"].values[0]
        a_ann = ls_alpha["alpha_annual"].values[0] * 100
        logger.info(f"  FF3 Alpha Q1-Q5: {a_bp:.1f} bp/week (목표: 21bp ±10bp)")
        logger.info(f"  FF3 Alpha t-stat: {a_t:.2f} (목표: 2.93)")
        logger.info(f"  Annualized Alpha: {a_ann:.2f}% (목표: 10.90%)")


def step05_survivorship_diagnosis(
    weekly_skew: pd.DataFrame,
    dlret: pd.DataFrame,
    portfolio: pd.DataFrame,
    output_dir,
) -> pd.DataFrame:
    """
    생존 편향 진단: 분위별 상장폐지 건수 및 주별 종목 수 추이.
    """
    from pathlib import Path
    out = Path(output_dir) / "phase1" / "weekly"
    out.mkdir(parents=True, exist_ok=True)

    skew_with_q = weekly_skew[["permno", "week_end_tue", "skew_weekly"]].copy()
    skew_with_q["quintile"] = skew_with_q.groupby("week_end_tue")["skew_weekly"].transform(
        lambda x: pd.qcut(x, 5, labels=[1, 2, 3, 4, 5], duplicates="drop")
    )
    skew_with_q["quintile"] = skew_with_q["quintile"].astype(float).astype("Int64")
    skew_with_q = skew_with_q.dropna(subset=["quintile"])

    if dlret.empty or "dlstcd" not in dlret.columns:
        logger.warning("[step05] dlret 데이터 부족 — 생존 편향 진단 건너뜀")
        empty = pd.DataFrame({"note": ["dlret data insufficient"]})
        empty.to_csv(out / "step05_survivorship.csv", index=False)
        return empty

    dl = dlret.copy()
    if "dlstdt" in dl.columns:
        dl["date"] = pd.to_datetime(dl["dlstdt"])
    else:
        dl["date"] = pd.to_datetime(dl["date"])

    delisted_permnos = set(dl["permno"].unique())
    delist_by_q = (
        skew_with_q[skew_with_q["permno"].isin(delisted_permnos)]
        .groupby("quintile")["permno"].nunique().rename("n_delisted").reset_index()
    )
    total_by_q = (
        skew_with_q.groupby("quintile")["permno"].nunique().rename("n_total").reset_index()
    )
    summary = total_by_q.merge(delist_by_q, on="quintile", how="left")
    summary["n_delisted"] = summary["n_delisted"].fillna(0).astype(int)
    summary["delist_pct"] = summary["n_delisted"] / summary["n_total"]

    logger.info(f"\n=== Survivorship Bias Diagnosis ===\n{summary.to_string()}")

    port_counts = portfolio.groupby(
        [portfolio["week_end_tue"].dt.year.rename("year"), "quintile"]
    )["n_stocks"].mean().reset_index()
    port_counts.columns = ["year", "quintile", "avg_n_stocks"]

    summary.to_csv(out / "step05_survivorship.csv", index=False)
    port_counts.to_csv(out / "step05_survivorship_counts.csv", index=False)
    logger.info("[step05] 생존 편향 진단 저장 완료")
    return summary


def step07_quintile_earnings_analysis(
    weekly_skew: pd.DataFrame,
    earnings: pd.DataFrame,
    n_weeks: int,
    n_quantiles: int = N_QUINTILES,
) -> pd.DataFrame:
    """
    SKEW 분위별 n주 이내 어닝 서프라이즈 비교.

    1. 매주 SKEW 기준 분위 배정
    2. n주 이내 어닝 발표 매핑
    3. 분위별 평균 UE, SUE 계산
    """
    from IVT.utils.date_utils import assign_week_end_tuesday
    from IVT.utils.stat_utils import newey_west_t
    from scipy import stats as sp_stats

    skew = weekly_skew[["permno", "week_end_tue", "skew_weekly"]].copy()
    skew["quintile"] = skew.groupby("week_end_tue")["skew_weekly"].transform(
        lambda x: pd.qcut(x, n_quantiles, labels=list(range(1, n_quantiles + 1)),
                          duplicates="drop")
    )
    skew["quintile"] = skew["quintile"].astype(float).astype("Int64")
    skew = skew.dropna(subset=["quintile"])

    n_days = n_weeks * 7
    earn = earnings[["permno", "ann_date", "UE", "SUE"]].copy()
    earn["ann_date"] = pd.to_datetime(earn["ann_date"])
    earn["week_end_tue"] = assign_week_end_tuesday(earn["ann_date"])

    # 연도별로 분할 merge — permno 기준 전체 교차결합 시 수억 행 발생으로 OOM
    # 각 연도의 SKEW에 대해, 해당 연도부터 n_days 이내 어닝만 join
    chunks = []
    for yr in sorted(skew["week_end_tue"].dt.year.unique()):
        skew_yr = skew[skew["week_end_tue"].dt.year == yr]
        yr_start = pd.Timestamp(year=yr, month=1, day=1)
        yr_end   = pd.Timestamp(year=yr, month=12, day=31) + pd.Timedelta(days=n_days)
        earn_yr  = earn[(earn["ann_date"] >= yr_start) & (earn["ann_date"] <= yr_end)]
        if skew_yr.empty or earn_yr.empty:
            continue
        m = skew_yr.merge(earn_yr, on="permno", how="inner", suffixes=("_skew", "_earn"))
        m["days_diff"] = (m["ann_date"] - m["week_end_tue_skew"]).dt.days
        m = m[(m["days_diff"] > 0) & (m["days_diff"] <= n_days)]
        if not m.empty:
            chunks.append(m)

    if not chunks:
        return pd.DataFrame()

    merged = pd.concat(chunks, ignore_index=True)

    merged = merged.sort_values("days_diff").drop_duplicates(
        subset=["permno", "ann_date"], keep="first"
    )

    results = []
    for q in sorted(merged["quintile"].unique()):
        q_data = merged[merged["quintile"] == q]
        ue_stats = newey_west_t(q_data["UE"], lag=0)
        sue_stats = newey_west_t(q_data["SUE"].dropna(), lag=0)
        results.append({
            "quintile": f"Q{int(q)}",
            "UE_mean": ue_stats["mean"],
            "UE_t": ue_stats["t_stat"],
            "SUE_mean": sue_stats["mean"],
            "SUE_t": sue_stats["t_stat"],
            "n_obs": ue_stats["n"],
        })

    if len(results) >= 2:
        q1 = merged[merged["quintile"] == 1]
        q5 = merged[merged["quintile"] == n_quantiles]
        if len(q1) > 0 and len(q5) > 0:
            ue_diff = q1["UE"].mean() - q5["UE"].mean()
            sue_diff = q1["SUE"].dropna().mean() - q5["SUE"].dropna().mean()
            ue_t = sp_stats.ttest_ind(q1["UE"].dropna(), q5["UE"].dropna())[0] if len(q1) >= 2 and len(q5) >= 2 else float("nan")
            sue_q1, sue_q5 = q1["SUE"].dropna(), q5["SUE"].dropna()
            sue_t = sp_stats.ttest_ind(sue_q1, sue_q5)[0] if len(sue_q1) > 1 and len(sue_q5) > 1 else float("nan")
            results.append({
                "quintile": "Q1-Q5",
                "UE_mean": ue_diff,
                "UE_t": ue_t,
                "SUE_mean": sue_diff,
                "SUE_t": sue_t,
                "n_obs": len(q1) + len(q5),
            })

    return pd.DataFrame(results)
