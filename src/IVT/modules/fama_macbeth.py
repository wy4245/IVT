"""
Fama-MacBeth 회귀 (2단계 + Newey-West) — 논문 Eq. (2).
modules 계층.
"""
import pandas as pd
import numpy as np
import logging

from IVT.utils.stat_utils import fm_regression_single, fm_second_stage, newey_west_t
from configs.params import NW_LAG_DEFAULT

logger = logging.getLogger(__name__)


CONTROL_COLS = [
    "LOGSIZE", "BM", "LRET", "VOL_STOCK", "TURNOVER",
    "HSKEW", "PCR", "PVOL", "VOLUME", "OPEN",
]


def run_fama_macbeth(
    panel: pd.DataFrame,
    y_col: str = "ret_weekly",
    signal_col: str = "skew_weekly",
    control_cols: list = None,
    nw_lag: int = NW_LAG_DEFAULT,
    time_col: str = "week_end_tue",
) -> dict:
    """
    Fama-MacBeth 2단계 회귀.

    1단계: 매주 t 단면 OLS → 계수 추정
    2단계: 계수 시계열의 평균 및 t-통계량

    Parameters
    ----------
    panel : 패널 데이터 (permno, week_end_tue, ret_weekly, skew_weekly, controls)
    y_col : 종속변수
    signal_col : SKEW 신호 변수
    control_cols : 통제변수 리스트 (None이면 SKEW만)
    nw_lag : Newey-West lag (0 = i.i.d.)

    Returns
    -------
    dict: {
        'summary': DataFrame (변수별 mean, t_stat, se, n),
        'coefs': DataFrame (주별 계수 시계열),
        'avg_r2': float (평균 R²),
        'n_weeks': int,
        'n_avg_firms': float,
    }
    """
    if control_cols is None:
        x_cols = [signal_col]
    else:
        x_cols = [signal_col] + [c for c in control_cols if c in panel.columns]

    # 주별 단면 OLS
    weeks = sorted(panel[time_col].unique())
    coefs_list = []
    r2_list = []
    n_firms_list = []

    for week in weeks:
        cross = panel[panel[time_col] == week].copy()
        valid = cross[[y_col] + x_cols].dropna()
        if len(valid) < len(x_cols) + 2:
            continue

        import statsmodels.api as sm
        X = sm.add_constant(valid[x_cols])
        y = valid[y_col]
        try:
            result = sm.OLS(y, X).fit()
            coefs = result.params.copy()
            coefs.name = week
            coefs_list.append(coefs)
            r2_list.append(result.rsquared)
            n_firms_list.append(len(valid))
        except Exception:
            continue

    if not coefs_list:
        logger.warning("FM 회귀: 유효한 주 없음")
        return {"summary": pd.DataFrame(), "coefs": pd.DataFrame(),
                "avg_r2": np.nan, "n_weeks": 0, "n_avg_firms": 0}

    coefs_df = pd.DataFrame(coefs_list)
    coefs_df.index.name = time_col

    # 2단계: 계수 시계열 t-검정
    summary = fm_second_stage(coefs_df, nw_lag=nw_lag)

    avg_r2 = np.mean(r2_list)
    n_avg_firms = np.mean(n_firms_list)

    logger.info(
        f"FM 회귀 완료: {len(coefs_list)}주, 평균 {n_avg_firms:.0f} 종목/주, "
        f"Avg R² = {avg_r2:.4f}"
    )

    return {
        "summary": summary,
        "coefs": coefs_df,
        "avg_r2": avg_r2,
        "n_weeks": len(coefs_list),
        "n_avg_firms": n_avg_firms,
    }


def run_fama_macbeth_with_interaction(
    panel: pd.DataFrame,
    y_col: str = "ret_weekly",
    signal_col: str = "skew_weekly",
    interact_col: str = "TURNOVER",
    control_cols: list = None,
    nw_lag: int = NW_LAG_DEFAULT,
    time_col: str = "week_end_tue",
) -> dict:
    """
    상호작용항 포함 FM 회귀 — 논문 Eq. (3).
    RET = b0 + (b1 + c1*INTERACT)*SKEW + b2'CONTROLS + ε

    상호작용항: SKEW × INTERACT_COL
    """
    df = panel.copy()
    interact_name = f"{signal_col}_x_{interact_col}"
    df[interact_name] = df[signal_col] * df[interact_col]

    if control_cols is None:
        x_cols = [signal_col, interact_col, interact_name]
    else:
        x_cols = [signal_col, interact_col, interact_name] + [
            c for c in control_cols if c in df.columns and c != interact_col
        ]

    return run_fama_macbeth(
        df, y_col=y_col, signal_col=signal_col,
        control_cols=x_cols[1:],  # signal_col은 이미 첫 번째
        nw_lag=nw_lag, time_col=time_col,
    )


def step04_validate_inputs(cache_dir) -> None:
    """Step 04 입력 검증 — Step 2, 3 결과 존재 확인."""
    from pathlib import Path
    skew_path = Path(cache_dir) / "skew" / "weekly_skew_all.parquet"
    ctrl_path = Path(cache_dir) / "controls" / "controls_all.parquet"
    for p in [skew_path, ctrl_path]:
        if not p.exists():
            raise FileNotFoundError(f"[step04] 필요 파일 없음: {p}")


def step04_validate_outputs(results: dict) -> None:
    """Step 04 출력 검증 — Table 2 Panel A 기준 대조."""
    if "paper" not in results:
        logger.warning("[step04] Paper 기간 결과 없음.")
        return
    paper = results["paper"]
    for reg_name, targets in [
        ("reg1", {"coef": -0.0061, "t": -2.50}),
        ("reg2", {"coef": -0.0089, "t": -3.86}),
    ]:
        reg = paper.get(reg_name, {})
        summary = reg.get("summary", None)
        if summary is not None and not summary.empty and "skew_weekly" in summary.index:
            coef = summary.loc["skew_weekly", "mean"]
            tstat = summary.loc["skew_weekly", "t_stat"]
            logger.info(
                f"[step04] {reg_name}: SKEW coef={coef:.4f} (목표 {targets['coef']:.4f}), "
                f"t={tstat:.2f} (목표 {targets['t']:.2f})"
            )


def step06_compute_n_week_forward_return(
    weekly_ret: "pd.DataFrame",
    n_weeks: int,
) -> "pd.DataFrame":
    """
    각 (permno, week_end_tue)에 대해 n주 보유기간 복리 누적 수익률 계산.
    벡터화: 누적 log-return 차분 방식.

    weekly_ret(week_end_tue=T)는 Wed_T → Wed_{T+1} 수익률이므로,
    신호 week T의 n주 보유수익률 = weekly_ret(T) * ... * weekly_ret(T+n-1)

    Returns
    -------
    DataFrame: permno, week_end_tue, fwd_ret_{n}w
    """
    import numpy as np

    fwd_col = f"fwd_ret_{n_weeks}w"
    ret = weekly_ret[["permno", "week_end_tue", "ret_weekly"]].copy()
    ret = ret.sort_values(["permno", "week_end_tue"])

    ret["log1r"] = np.log1p(ret["ret_weekly"])
    ret["cumlog"] = ret.groupby("permno")["log1r"].cumsum()
    ret["cumlog_prev"] = ret.groupby("permno")["cumlog"].shift(1)
    ret["cumlog_end"] = ret.groupby("permno")["cumlog"].shift(-(n_weeks - 1))
    ret[fwd_col] = np.expm1(ret["cumlog_end"] - ret["cumlog_prev"])

    return ret[["permno", "week_end_tue", fwd_col]].dropna(subset=[fwd_col])


def step08_build_regression_panel(
    weekly_skew: "pd.DataFrame",
    controls: "pd.DataFrame",
    weekly_ret: "pd.DataFrame",
    weekly_delta: "pd.DataFrame" = None,
) -> "pd.DataFrame":
    """
    Step 08 FM 회귀용 패널 구축.
    SKEW(week T) + controls(week T) + ret(week T) 합산.
    weekly_ret(week_end_tue=T)는 이미 Wed_T → Wed_{T+1} 수익률이므로 직접 join.
    """
    panel = weekly_skew[["permno", "week_end_tue", "skew_weekly"]].merge(
        controls, on=["permno", "week_end_tue"], how="inner"
    )
    panel = panel.merge(
        weekly_ret[["permno", "week_end_tue", "ret_weekly"]],
        on=["permno", "week_end_tue"], how="inner",
    )
    if weekly_delta is not None and not weekly_delta.empty:
        panel = panel.merge(weekly_delta, on=["permno", "week_end_tue"], how="left")
    return panel
