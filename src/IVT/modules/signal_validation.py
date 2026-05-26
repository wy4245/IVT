"""
개별 시그널 단독 백테스트 + 통과/제외 판정.
plan.md 섹션 3.1 — 개별 시그널 검증 (앙상블 진행 전 필수 관문).

진단 기준:
  - net excess return > 0% (참고용)
  - t-stat, hit_rate, max drawdown은 ranking/해석용 보조 지표
  - step10 결과로 feature를 선별하지 않고 56개 전부 step11에 투입
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from configs.paths import OUTPUT_DIR

logger = logging.getLogger(__name__)

VALIDATION_DIR = OUTPUT_DIR / "phase3" / "signal_validation"

# ── 통과 기준 상수 ────────────────────────────────────────────────────────────
# plan.md: "핵심 통과 조건은 net excess return > 0% (2010년~) 단 하나"
# 나머지 지표(t-stat, hit_rate, max_dd)는 진단/참고용 — 앙상블 투입 기준 아님
# plan.md: "56개 전부 step11 앙상블 feature로 투입 (step10 결과로 선별하지 않음)"
PASS_NET_EXCESS: float = 0.0            # net excess return > 0% (참고용 pass 플래그 기준)
COST_BPS_NET_TEST: float = 10.0         # net 검증 기준 (10bp)
PASS_T_STAT: float = 1.65               # 참고용 t-stat 기준 (앙상블 투입 기준 아님)
PASS_HIT_RATE: float = 0.50             # 참고용 hit rate 기준
PASS_MAX_DD: float = -0.10              # 참고용 max drawdown 기준


DEFAULT_THRESHOLD_GRID: tuple[float, ...] = tuple(round(x, 1) for x in np.arange(2.1, 3.01, 0.1))


def _infer_abs_thresholds(signal_col: str) -> tuple[float, float]:
    """plan.md의 시그널 계열별 절대 진입 임계값."""
    if signal_col.startswith("Acc_"):
        return 1.5, -1.5
    if signal_col.startswith("Streak_"):
        try:
            n = float(signal_col.rsplit("_", 1)[-1])
            return n, -n
        except ValueError:
            return 3.0, -3.0
    return 2.0, -2.0


def _thresholds_for_signal(signal_col: str, abs_threshold: float | None = None) -> tuple[float, float]:
    if abs_threshold is not None:
        return float(abs_threshold), -float(abs_threshold)
    return _infer_abs_thresholds(signal_col)


def run_signal_backtest(
    signal_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    signal_col: str,
    sp500_ret: pd.Series | None = None,
    entry_pctile: float = 0.95,
    max_hold_weeks: int = 4,
    cost_bps: float = 10.0,
    abs_threshold: float | None = None,
) -> dict:
    """
    단일 시그널 단독 rule-based 백테스트 (bearish underweight).

    Parameters
    ----------
    signal_df : (permno, date) MultiIndex 또는 [permno, date, signal_col] 컬럼 DataFrame.
                date는 pd.Timestamp (화요일 또는 신호 생성일).
    returns_df : [permno, date, weekly_ret] 컬럼 DataFrame.
                 date = 수익률 귀속 주 시작일(화요일 기준).
    signal_col : signal_df에서 신호로 사용할 컬럼명.
    sp500_ret : (선택) pd.Series, index=date, values=S&P500 주별 수익률.
                None이면 초과수익률 계산을 건너뜀 (excess_return_ann=nan).
    entry_pctile : Deprecated. plan.md 기준 절대 임계값을 사용하므로 무시됨.
    max_hold_weeks : 최대 보유 주 수. 기본값 4.
    cost_bps : 편도 거래비용 (bp). 기본값 10bp.

    Returns
    -------
    dict:
        gross_excess_return_ann : float (연율화, gross)
        net_excess_return_ann   : float (cost_bps 기준 net)
        t_stat                  : float (Newey-West 유사 t-stat)
        hit_rate                : float (주별 방향 예측 적중률)
        max_drawdown_vs_bench   : float (벤치마크 대비 최대 누적 드로우다운)
        pass                    : bool  (모든 기준 동시 통과 여부)
        n_weeks                 : int   (관측 주 수)
        n_trades                : int   (총 진입 횟수)
        bearish_hit_rate        : float (bearish 방향별 hit rate)
        bullish_hit_rate        : float (bullish 방향별 hit rate, bearish 반대)
    """
    # ── 입력 정규화 ────────────────────────────────────────────────────────────
    if isinstance(signal_df.index, pd.MultiIndex) and signal_df.index.names == ["permno", "date"]:
        sig = signal_df[[signal_col]].reset_index()
    else:
        sig = signal_df[["permno", "date", signal_col]].copy()

    sig["date"] = pd.to_datetime(sig["date"])
    ret = returns_df[["permno", "date", "weekly_ret"]].copy()
    ret["date"] = pd.to_datetime(ret["date"])

    # ── 시그널 임계치 계산 (plan.md: 절대 임계값, cross-sectional fill 금지) ──
    hi_threshold, lo_threshold = _thresholds_for_signal(signal_col, abs_threshold)
    sig["is_short_entry"] = sig[signal_col] > hi_threshold
    sig["is_long_entry"] = sig[signal_col] < lo_threshold

    # ── 종목별 진입/청산 시뮬레이션 ──────────────────────────────────────────
    # 포지션 추적: {permno → hold_weeks_remaining}
    all_dates = sorted(sig["date"].unique())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    # 날짜-종목 피벗 (시그널)
    sig_pivot = sig.pivot_table(
        index="date", columns="permno", values=signal_col, aggfunc="last"
    )
    short_entry_pivot = sig.pivot_table(
        index="date", columns="permno", values="is_short_entry", aggfunc="last"
    ).fillna(False)
    long_entry_pivot = sig.pivot_table(
        index="date", columns="permno", values="is_long_entry", aggfunc="last"
    ).fillna(False)

    # 수익률 피벗
    ret_pivot = ret.pivot_table(
        index="date", columns="permno", values="weekly_ret", aggfunc="last"
    )

    # 공통 날짜/종목 정렬
    common_dates = sorted(set(sig_pivot.index) & set(ret_pivot.index))
    common_permnos = sorted(set(sig_pivot.columns) & set(ret_pivot.columns))
    if not common_dates or not common_permnos:
        logger.warning(f"[{signal_col}] 공통 날짜/종목 없음. 백테스트 건너뜀.")
        return _empty_backtest_result()

    sig_pivot = sig_pivot.reindex(index=common_dates, columns=common_permnos)
    short_entry_pivot = short_entry_pivot.reindex(index=common_dates, columns=common_permnos).fillna(False)
    long_entry_pivot = long_entry_pivot.reindex(index=common_dates, columns=common_permnos).fillna(False)
    ret_pivot = ret_pivot.reindex(index=common_dates, columns=common_permnos)

    # ── 주별 전략 수익률 계산 ─────────────────────────────────────────────────
    weekly_strategy_rets: list[float] = []
    weekly_costs: list[float] = []
    weekly_bench_rets: list[float] = []
    n_trades = 0

    # 이진 포지션 상태: direction별 hold_weeks matrix (dates × permnos)
    short_hold_weeks = pd.DataFrame(
        0, index=common_dates, columns=common_permnos, dtype=int
    )
    long_hold_weeks = pd.DataFrame(
        0, index=common_dates, columns=common_permnos, dtype=int
    )

    for i, d in enumerate(common_dates):
        if i == 0:
            continue

        prev_d = common_dates[i - 1]

        # 전기 포지션 가져오기
        prev_short_hold = short_hold_weeks.loc[prev_d].copy()
        prev_long_hold = long_hold_weeks.loc[prev_d].copy()

        # 청산 판정: 0선 crossing or max_hold_weeks 도달
        prev_signal = sig_pivot.loc[prev_d]
        short_exit = (prev_signal <= 0) | (prev_short_hold >= max_hold_weeks)
        long_exit = (prev_signal >= 0) | (prev_long_hold >= max_hold_weeks)

        updated_short = prev_short_hold.copy()
        updated_long = prev_long_hold.copy()
        updated_short[short_exit] = 0
        updated_long[long_exit] = 0

        no_existing = (updated_short == 0) & (updated_long == 0)
        new_short_entries = short_entry_pivot.loc[prev_d] & no_existing
        new_long_entries = long_entry_pivot.loc[prev_d] & no_existing & ~new_short_entries
        n_trades += int(new_short_entries.sum() + new_long_entries.sum())

        updated_short[new_short_entries] = 1
        updated_long[new_long_entries] = 1
        updated_short[(updated_short > 0) & ~new_short_entries] += 1
        updated_long[(updated_long > 0) & ~new_long_entries] += 1

        short_hold_weeks.loc[d] = updated_short.clip(lower=0)
        long_hold_weeks.loc[d] = updated_long.clip(lower=0)

        # 주별 수익률 계산 (equal-weight active positions)
        curr_ret = ret_pivot.loc[d]
        if sp500_ret is not None and d in sp500_ret.index:
            bench_ret = float(sp500_ret.loc[d])
        else:
            bench_ret = 0.0

        valid_ret = curr_ret.notna()
        short_mask = (updated_short > 0) & valid_ret
        long_mask = (updated_long > 0) & valid_ret
        n_short = int(short_mask.sum())
        n_long = int(long_mask.sum())

        if n_short > 0:
            short_ret = float(curr_ret[short_mask].mean())
            if n_long > 0:
                long_ret = float(curr_ret[long_mask].mean())
                active_ret = long_ret - short_ret
                active_slots = n_short + n_long
            else:
                # SHORT-only long-only overlay: 매도 대금은 benchmark-like book에 환수.
                active_ret = bench_ret - short_ret
                active_slots = n_short
        else:
            # LONG 후보만 있는 경우는 short proceeds가 없어 self-financing이 아님.
            active_ret = 0.0
            active_slots = 0

        n_new = int(new_short_entries.sum() + new_long_entries.sum())
        cost = (
            n_new * (cost_bps / 10000.0) * 2 / max(active_slots, 1)
            if active_slots > 0 else 0.0
        )

        weekly_strategy_rets.append(float(active_ret - cost))
        weekly_costs.append(float(cost))
        weekly_bench_rets.append(bench_ret)

    # ── 성과 계산 ─────────────────────────────────────────────────────────────
    if len(weekly_strategy_rets) < 4:
        logger.warning(f"[{signal_col}] 수익률 관측치 부족 ({len(weekly_strategy_rets)}주).")
        return _empty_backtest_result()

    strat_arr = np.array(weekly_strategy_rets)
    cost_arr = np.array(weekly_costs)
    bench_arr = np.array(weekly_bench_rets)
    # strat_arr 자체가 benchmark 대비 active excess return이다.
    excess_arr = strat_arr

    # gross: cost=0 기준 재계산
    gross_excess = excess_arr + cost_arr
    gross_excess_ann = float(gross_excess.mean() * 52)
    net_excess_ann = float(excess_arr.mean() * 52)

    # t-stat (단순 t, NW 근사 — 단순화된 구현)
    n_obs = len(excess_arr)
    excess_std = excess_arr.std(ddof=1)
    t_stat = float((excess_arr.mean() / (excess_std / np.sqrt(n_obs)))
                   if excess_std > 0 else np.nan)

    # Hit rate (주별 초과수익 > 0 비율)
    hit_rate = float((excess_arr > 0).mean())

    # direction별 상세 hit rate는 단독 진단의 단순화된 overlay에서는 별도 분리하지 않음.
    bearish_hit = np.nan
    bullish_hit = np.nan

    # Max drawdown vs benchmark
    cum_excess = np.cumsum(excess_arr)
    peak = np.maximum.accumulate(cum_excess)
    drawdown = cum_excess - peak
    max_dd = float(drawdown.min())

    # 참고용 pass 플래그 (plan.md: net > 0% 기준 하나만 — 앙상블 투입 기준 아님)
    passed = net_excess_ann > PASS_NET_EXCESS

    result = {
        "gross_excess_return_ann": gross_excess_ann,
        "net_excess_return_ann":   net_excess_ann,
        "t_stat":                  t_stat,
        "hit_rate":                hit_rate,
        "max_drawdown_vs_bench":   max_dd,
        "pass":                    passed,
        "n_weeks":                 n_obs,
        "n_trades":                n_trades,
        "threshold":               hi_threshold,
        "bearish_hit_rate":        bearish_hit,
        "bullish_hit_rate":        bullish_hit,
    }

    status = "PASS" if passed else "FAIL"
    logger.info(
        f"[{signal_col}] {status} | "
        f"gross={gross_excess_ann*100:.2f}% net={net_excess_ann*100:.2f}% "
        f"t={t_stat:.2f} hit={hit_rate:.2%} maxDD={max_dd:.2%}"
    )
    return result


def run_signal_backtest_series(
    signal_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    signal_col: str,
    sp500_ret: pd.Series | None = None,
    max_hold_weeks: int = 4,
    cost_bps: float = 10.0,
    abs_threshold: float | None = None,
) -> pd.DataFrame:
    """
    단일 시그널 전략의 주별 return/trade series를 반환한다.

    step10.5 연도별 리포트용 helper. run_signal_backtest와 같은 절대 threshold,
    equal-weight active overlay 규칙을 사용한다.
    """
    if isinstance(signal_df.index, pd.MultiIndex) and signal_df.index.names == ["permno", "date"]:
        sig = signal_df[[signal_col]].reset_index()
    else:
        sig = signal_df[["permno", "date", signal_col]].copy()

    sig["date"] = pd.to_datetime(sig["date"])
    ret = returns_df[["permno", "date", "weekly_ret"]].copy()
    ret["date"] = pd.to_datetime(ret["date"])

    hi_threshold, lo_threshold = _thresholds_for_signal(signal_col, abs_threshold)
    sig["is_short_entry"] = sig[signal_col] > hi_threshold
    sig["is_long_entry"] = sig[signal_col] < lo_threshold

    sig_pivot = sig.pivot_table(
        index="date", columns="permno", values=signal_col, aggfunc="last"
    )
    short_entry_pivot = sig.pivot_table(
        index="date", columns="permno", values="is_short_entry", aggfunc="last"
    ).fillna(False)
    long_entry_pivot = sig.pivot_table(
        index="date", columns="permno", values="is_long_entry", aggfunc="last"
    ).fillna(False)
    ret_pivot = ret.pivot_table(
        index="date", columns="permno", values="weekly_ret", aggfunc="last"
    )

    common_dates = sorted(set(sig_pivot.index) & set(ret_pivot.index))
    common_permnos = sorted(set(sig_pivot.columns) & set(ret_pivot.columns))
    if not common_dates or not common_permnos:
        return pd.DataFrame()

    sig_pivot = sig_pivot.reindex(index=common_dates, columns=common_permnos)
    short_entry_pivot = short_entry_pivot.reindex(index=common_dates, columns=common_permnos).fillna(False)
    long_entry_pivot = long_entry_pivot.reindex(index=common_dates, columns=common_permnos).fillna(False)
    ret_pivot = ret_pivot.reindex(index=common_dates, columns=common_permnos)

    short_hold_weeks = pd.DataFrame(0, index=common_dates, columns=common_permnos, dtype=int)
    long_hold_weeks = pd.DataFrame(0, index=common_dates, columns=common_permnos, dtype=int)

    rows: list[dict] = []
    for i, d in enumerate(common_dates):
        if i == 0:
            continue

        prev_d = common_dates[i - 1]
        prev_short_hold = short_hold_weeks.loc[prev_d].copy()
        prev_long_hold = long_hold_weeks.loc[prev_d].copy()
        prev_signal = sig_pivot.loc[prev_d]

        short_exit = (prev_signal <= 0) | (prev_short_hold >= max_hold_weeks)
        long_exit = (prev_signal >= 0) | (prev_long_hold >= max_hold_weeks)

        updated_short = prev_short_hold.copy()
        updated_long = prev_long_hold.copy()
        updated_short[short_exit] = 0
        updated_long[long_exit] = 0

        no_existing = (updated_short == 0) & (updated_long == 0)
        new_short_entries = short_entry_pivot.loc[prev_d] & no_existing
        new_long_entries = long_entry_pivot.loc[prev_d] & no_existing & ~new_short_entries

        updated_short[new_short_entries] = 1
        updated_long[new_long_entries] = 1
        updated_short[(updated_short > 0) & ~new_short_entries] += 1
        updated_long[(updated_long > 0) & ~new_long_entries] += 1

        short_hold_weeks.loc[d] = updated_short.clip(lower=0)
        long_hold_weeks.loc[d] = updated_long.clip(lower=0)

        curr_ret = ret_pivot.loc[d]
        bench_ret = float(sp500_ret.loc[d]) if sp500_ret is not None and d in sp500_ret.index else 0.0

        valid_ret = curr_ret.notna()
        short_mask = (updated_short > 0) & valid_ret
        long_mask = (updated_long > 0) & valid_ret
        n_short = int(short_mask.sum())
        n_long = int(long_mask.sum())
        n_new_short = int(new_short_entries.sum())
        n_new_long = int(new_long_entries.sum())

        if n_short > 0:
            short_ret = float(curr_ret[short_mask].mean())
            if n_long > 0:
                long_ret = float(curr_ret[long_mask].mean())
                gross_excess_ret = long_ret - short_ret
                active_slots = n_short + n_long
            else:
                long_ret = np.nan
                gross_excess_ret = bench_ret - short_ret
                active_slots = n_short
        else:
            short_ret = np.nan
            long_ret = np.nan
            gross_excess_ret = 0.0
            active_slots = 0

        n_new_entries = n_new_short + n_new_long
        cost = (
            n_new_entries * (cost_bps / 10000.0) * 2 / max(active_slots, 1)
            if active_slots > 0 else 0.0
        )
        net_excess_ret = gross_excess_ret - cost

        rows.append({
            "date": pd.Timestamp(d),
            "signal_col": signal_col,
            "threshold": hi_threshold,
            "gross_excess_ret": float(gross_excess_ret),
            "net_excess_ret": float(net_excess_ret),
            "cost_ret": float(cost),
            "sp500_ret": bench_ret,
            "short_ret": short_ret,
            "long_ret": long_ret,
            "n_short": n_short,
            "n_long": n_long,
            "active_slots": active_slots,
            "n_new_short_entries": n_new_short,
            "n_new_long_entries": n_new_long,
            "n_entry_trades": n_new_entries,
            "turnover_proxy": float(n_new_entries / max(active_slots, 1)) if active_slots > 0 else 0.0,
        })

    return pd.DataFrame(rows)


def _empty_backtest_result() -> dict:
    """데이터 부족 시 반환할 빈 결과."""
    return {
        "gross_excess_return_ann": np.nan,
        "net_excess_return_ann":   np.nan,
        "t_stat":                  np.nan,
        "hit_rate":                np.nan,
        "max_drawdown_vs_bench":   np.nan,
        "pass":                    False,
        "n_weeks":                 0,
        "n_trades":                0,
        "threshold":               np.nan,
        "bearish_hit_rate":        np.nan,
        "bullish_hit_rate":        np.nan,
    }


def run_threshold_grid_for_signal(
    signal_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    signal_col: str,
    sp500_ret: pd.Series | None = None,
    thresholds: list[float] | tuple[float, ...] = DEFAULT_THRESHOLD_GRID,
    max_hold_weeks: int = 4,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """단일 시그널을 threshold grid(기본 2.1~3.0)로 평가한다."""
    rows: list[dict] = []
    for th in thresholds:
        result = run_signal_backtest(
            signal_df=signal_df,
            returns_df=returns_df,
            signal_col=signal_col,
            sp500_ret=sp500_ret,
            max_hold_weeks=max_hold_weeks,
            cost_bps=cost_bps,
            abs_threshold=float(th),
        )
        rows.append({"signal_col": signal_col, "threshold": float(th), **result})
    return pd.DataFrame(rows)


def select_features_from_threshold_grid(
    grid_df: pd.DataFrame,
    top_k: int = 15,
    min_trades: int = 100,
    max_drawdown_floor: float | None = None,
) -> pd.DataFrame:
    """
    threshold grid 결과에서 비용 후 성과가 좋은 feature를 고른다.

    한 threshold 한 점만 좋은 feature보다 인접 threshold 안정성을 반영하기 위해
    threshold별 net 성과의 양수 개수와 표준편차를 같이 기록한다.
    """
    if grid_df.empty:
        return pd.DataFrame()

    df = grid_df.copy()
    for col in ["net_excess_return_ann", "gross_excess_return_ann", "n_trades"]:
        if col not in df.columns:
            df[col] = np.nan

    candidates = df[
        (df["net_excess_return_ann"] > 0)
        & (df["gross_excess_return_ann"] > 0)
        & (df["n_trades"].fillna(0) >= min_trades)
    ].copy()
    if max_drawdown_floor is not None and "max_drawdown_vs_bench" in candidates.columns:
        candidates = candidates[candidates["max_drawdown_vs_bench"] >= max_drawdown_floor]

    if candidates.empty:
        return pd.DataFrame(columns=[
            "signal_col", "best_threshold", "best_net_excess_return_ann",
            "best_gross_excess_return_ann", "t_stat", "hit_rate",
            "max_drawdown_vs_bench", "n_trades", "threshold_stability",
            "selected", "selection_reason",
        ])

    idx = candidates.groupby("signal_col")["net_excess_return_ann"].idxmax()
    best = candidates.loc[idx].copy()

    stability = df.groupby("signal_col").agg(
        n_positive_thresholds=("net_excess_return_ann", lambda x: int((x > 0).sum())),
        net_std=("net_excess_return_ann", "std"),
        net_mean=("net_excess_return_ann", "mean"),
    ).reset_index()
    best = best.merge(stability, on="signal_col", how="left")
    best["threshold_stability"] = (
        best["n_positive_thresholds"].fillna(0).astype(int).astype(str)
        + "_positive/std="
        + best["net_std"].fillna(0.0).map(lambda x: f"{x:.4f}")
    )
    best["selected"] = True
    best["selection_reason"] = "positive net/gross in threshold grid"

    best = best.sort_values(
        ["net_excess_return_ann", "n_positive_thresholds", "t_stat"],
        ascending=[False, False, False],
    ).head(top_k)

    rename = {
        "threshold": "best_threshold",
        "net_excess_return_ann": "best_net_excess_return_ann",
        "gross_excess_return_ann": "best_gross_excess_return_ann",
    }
    cols = [
        "signal_col", "threshold", "net_excess_return_ann",
        "gross_excess_return_ann", "t_stat", "hit_rate",
        "max_drawdown_vs_bench", "n_trades", "threshold_stability",
        "selected", "selection_reason",
    ]
    return best[[c for c in cols if c in best.columns]].rename(columns=rename).reset_index(drop=True)


def validate_all_signals(
    signals_dict: dict[str, pd.DataFrame],
    returns_df: pd.DataFrame,
    sp500_ret: pd.Series | None = None,
    entry_pctile: float = 0.95,
    max_hold_weeks: int = 4,
    cost_bps: float = 10.0,
    pcr_diagnostics: dict | None = None,
    save_csv: bool = True,
) -> pd.DataFrame:
    """
    모든 시그널 개별 백테스트 + 통과/제외 판정.

    Parameters
    ----------
    signals_dict : {'ZS_252': df, 'RoC_5': df, ...}
                   각 df는 (permno, date) MultiIndex 또는 [permno, date, signal_col].
                   signal_col 이름 = dict 키.
    returns_df : [permno, date, weekly_ret].
    sp500_ret : S&P 500 주별 수익률 (pd.Series, index=date).
    entry_pctile : Deprecated. plan.md 기준 절대 임계값을 사용하므로 무시됨.
    max_hold_weeks : 최대 보유 주 수.
    cost_bps : 편도 거래비용 (bp).
    pcr_diagnostics : compute_pcr()에서 반환된 diagnostics dict.
                      PCR 시그널의 앙상블 제외 사유 반영.
    save_csv : True이면 결과를 data/result/phase3/signal_validation/ 에 저장.

    Returns
    -------
    DataFrame: signal_col, gross_excess_return_ann, net_excess_return_ann,
               t_stat, hit_rate, max_drawdown_vs_bench, pass,
               include_in_ensemble, exclude_reason, ...
    """
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    for signal_col, sig_df in signals_dict.items():
        logger.info(f"시그널 백테스트: {signal_col}")

        # signal_col이 df에 없으면 첫 번째 non-index 컬럼 사용
        if isinstance(sig_df.index, pd.MultiIndex) and sig_df.index.names == ["permno", "date"]:
            if signal_col not in sig_df.columns:
                available = [c for c in sig_df.columns]
                if not available:
                    logger.warning(f"[{signal_col}] 컬럼 없음 — 건너뜀.")
                    continue
                effective_col = available[0]
                sig_df = sig_df.rename(columns={effective_col: signal_col})
        else:
            if "permno" not in sig_df.columns or "date" not in sig_df.columns:
                logger.warning(f"[{signal_col}] permno/date 컬럼 없음 — 건너뜀.")
                continue
            if signal_col not in sig_df.columns:
                numeric_cols = sig_df.select_dtypes(include=np.number).columns.tolist()
                if not numeric_cols:
                    logger.warning(f"[{signal_col}] 숫자형 컬럼 없음 — 건너뜀.")
                    continue
                effective_col = numeric_cols[0]
                sig_df = sig_df.copy()
                sig_df[signal_col] = sig_df[effective_col]

        result = run_signal_backtest(
            signal_df=sig_df,
            returns_df=returns_df,
            signal_col=signal_col,
            sp500_ret=sp500_ret,
            entry_pctile=entry_pctile,
            max_hold_weeks=max_hold_weeks,
            cost_bps=cost_bps,
        )

        row = {"signal_col": signal_col, **result}

        # plan.md: 56개 전부 앙상블 feature로 투입 (step10 결과로 선별하지 않음)
        # include_in_ensemble = True 항상 — pass 플래그는 참고용(net > 0% 기준)
        include_in_ensemble = True
        exclude_reason = "" if result["pass"] else _build_fail_reason(result)

        # PCR 다중공선성 진단 로그 (제외하지 않음 — diagnostics 목적만)
        if signal_col.startswith("PCR") and pcr_diagnostics is not None:
            if pcr_diagnostics.get("exclude_from_ensemble", False):
                pcr_reason = pcr_diagnostics.get("reason", "PCR 다중공선성 참고")
                exclude_reason = (exclude_reason + " | PCR진단: " + pcr_reason).strip(" | ")

        row["include_in_ensemble"] = include_in_ensemble
        row["exclude_reason"] = exclude_reason

        rows.append(row)

        # 시그널별 단독 결과 저장
        if save_csv:
            sig_result_path = VALIDATION_DIR / f"{signal_col}_backtest.csv"
            pd.DataFrame([row]).to_csv(sig_result_path, index=False)
            logger.info(f"  저장: {sig_result_path}")

    if not rows:
        logger.warning("유효한 시그널 결과 없음.")
        return pd.DataFrame()

    summary_df = pd.DataFrame(rows)

    if save_csv:
        summary_path = VALIDATION_DIR / "summary.csv"
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"시그널 검증 요약 저장: {summary_path}")

        # plan.md: 56개 전부 앙상블 투입 — pass는 진단용
        pass_list = summary_df[summary_df["pass"]]["signal_col"].tolist()
        fail_list  = summary_df[~summary_df["pass"]]["signal_col"].tolist()
        logger.info(f"앙상블 투입: 전체 {len(summary_df)}개 (include_in_ensemble=True 항상)")
        logger.info(f"  [진단] net>0% 통과: {len(pass_list)}개, 미통과: {len(fail_list)}개")

    return summary_df


def _build_fail_reason(result: dict) -> str:
    """참고용 pass 미통과 사유 문자열 생성 (plan.md: net > 0% 기준만)."""
    net = result.get("net_excess_return_ann", np.nan)
    if np.isnan(net):
        return "데이터 부족"
    if net <= PASS_NET_EXCESS:
        # 참고용 추가 진단 정보
        extra = []
        t = result.get("t_stat", np.nan)
        if not np.isnan(t) and t <= PASS_T_STAT:
            extra.append(f"t={t:.2f}")
        hit = result.get("hit_rate", np.nan)
        if not np.isnan(hit) and hit <= PASS_HIT_RATE:
            extra.append(f"hit={hit:.2%}")
        dd = result.get("max_drawdown_vs_bench", np.nan)
        if not np.isnan(dd) and dd <= PASS_MAX_DD:
            extra.append(f"maxDD={dd:.2%}")
        diag = f" [{'; '.join(extra)}]" if extra else ""
        return f"net_excess={net*100:.2f}%<=0%{diag}"
    return ""
