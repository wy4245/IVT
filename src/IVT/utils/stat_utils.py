"""
통계 유틸리티 — Newey-West t-stat, 왜도, 윈저화 등.
순수 함수만 제공. 외부 의존 없음.
"""
import numpy as np
import pandas as pd
from scipy import stats as sp_stats


def newey_west_t(series: pd.Series, lag: int = 0) -> dict:
    """
    시계열 평균의 t-통계량 (Newey-West 또는 i.i.d.).

    Parameters
    ----------
    series : 시계열 데이터
    lag : NW lag. 0이면 i.i.d. 가정 (단순 t-test).

    Returns
    -------
    dict: mean, t_stat, se, n
    """
    s = series.dropna()
    n = len(s)
    if n < 2:
        return {"mean": np.nan, "t_stat": np.nan, "se": np.nan, "n": n}

    mean = s.mean()

    if lag == 0:
        se = s.std(ddof=1) / np.sqrt(n)
    else:
        # Newey-West HAC variance
        demeaned = s.values - mean
        gamma_0 = np.mean(demeaned ** 2)
        nw_var = gamma_0
        for j in range(1, lag + 1):
            if j >= n:
                break
            gamma_j = np.mean(demeaned[j:] * demeaned[:-j])
            weight = 1 - j / (lag + 1)  # Bartlett kernel
            nw_var += 2 * weight * gamma_j
        se = np.sqrt(nw_var / n)

    t_stat = mean / se if se > 0 else np.nan
    return {"mean": mean, "t_stat": t_stat, "se": se, "n": n}


def sample_skewness(series: pd.Series) -> float:
    """표본 왜도 (3차 중심 적률 기반). pandas .skew()와 동일."""
    return series.skew()


def winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """양쪽 윈저화."""
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lo, hi)


def fm_regression_single(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list,
) -> pd.Series:
    """
    단일 시점 단면 OLS 회귀.

    Returns
    -------
    coefficients (including intercept) as pd.Series
    """
    import statsmodels.api as sm

    valid = df[[y_col] + x_cols].dropna()
    if len(valid) < len(x_cols) + 2:
        return pd.Series(dtype=float)

    X = sm.add_constant(valid[x_cols])
    y = valid[y_col]
    try:
        result = sm.OLS(y, X).fit()
        return result.params
    except Exception:
        return pd.Series(dtype=float)


def fm_second_stage(coefs_df: pd.DataFrame, nw_lag: int = 0) -> pd.DataFrame:
    """
    Fama-MacBeth 2단계: 계수 시계열의 평균 및 t-통계량.

    Parameters
    ----------
    coefs_df : 각 행이 1시점의 회귀 계수인 DataFrame
    nw_lag : NW lag (0 = i.i.d.)

    Returns
    -------
    DataFrame with columns: mean, t_stat, se, n
    """
    results = {}
    for col in coefs_df.columns:
        results[col] = newey_west_t(coefs_df[col], lag=nw_lag)
    return pd.DataFrame(results).T


def ff3_alpha(
    portfolio_ret: pd.Series,
    rf: pd.Series,
    mkt_rf: pd.Series,
    smb: pd.Series,
    hml: pd.Series,
    nw_lag: int = 0,
) -> dict:
    """
    FF3 alpha 추정.

    Returns
    -------
    dict: alpha, alpha_t, beta_mkt, beta_smb, beta_hml, r2, n
    """
    import statsmodels.api as sm

    # 공통 인덱스
    idx = portfolio_ret.dropna().index
    idx = idx.intersection(rf.dropna().index)
    idx = idx.intersection(mkt_rf.dropna().index)
    idx = idx.intersection(smb.dropna().index)
    idx = idx.intersection(hml.dropna().index)

    if len(idx) < 10:
        return {"alpha": np.nan, "alpha_t": np.nan, "r2": np.nan, "n": len(idx)}

    y = portfolio_ret.loc[idx] - rf.loc[idx]
    X = pd.DataFrame({
        "MKT_RF": mkt_rf.loc[idx],
        "SMB": smb.loc[idx],
        "HML": hml.loc[idx],
    })
    X = sm.add_constant(X)

    model = sm.OLS(y, X).fit(
        cov_type="HAC" if nw_lag > 0 else "nonrobust",
        cov_kwds={"maxlags": nw_lag} if nw_lag > 0 else {},
    )

    return {
        "alpha": model.params["const"],
        "alpha_t": model.tvalues["const"],
        "beta_mkt": model.params["MKT_RF"],
        "beta_smb": model.params["SMB"],
        "beta_hml": model.params["HML"],
        "r2": model.rsquared,
        "n": len(idx),
    }
