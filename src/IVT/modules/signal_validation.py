"""
개별 시그널 단독 백테스트 + 통과/제외 판정.
plan.md 섹션 3.1 — 개별 시그널 검증 (앙상블 진행 전 필수 관문).

통과 기준:
  - gross excess return > 0% AND 10bp net > 0%
  - t-stat > 1.65 (단측)
  - hit_rate > 50%
  - max_drawdown_vs_bench > -10%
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


def run_signal_backtest(
    signal_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    signal_col: str,
    sp500_ret: pd.Series | None = None,
    entry_pctile: float = 0.95,
    max_hold_weeks: int = 4,
    cost_bps: float = 10.0,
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
    entry_pctile : cross-sectional 상위 분위 임계치. 기본값 0.95 (상위 5%).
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

    # ── 시그널 임계치 계산 (cross-sectional) ─────────────────────────────────
    sig["threshold"] = sig.groupby("date")[signal_col].transform(
        lambda x: x.quantile(entry_pctile)
    )
    sig["is_entry"] = sig[signal_col] >= sig["threshold"]

    # ── 종목별 진입/청산 시뮬레이션 ──────────────────────────────────────────
    # 포지션 추적: {permno → hold_weeks_remaining}
    all_dates = sorted(sig["date"].unique())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    # 날짜-종목 피벗 (시그널)
    sig_pivot = sig.pivot_table(
        index="date", columns="permno", values=signal_col, aggfunc="last"
    )
    entry_pivot = sig.pivot_table(
        index="date", columns="permno", values="is_entry", aggfunc="last"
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
    entry_pivot = entry_pivot.reindex(index=common_dates, columns=common_permnos).fillna(False)
    ret_pivot = ret_pivot.reindex(index=common_dates, columns=common_permnos)

    # ── 주별 전략 수익률 계산 ─────────────────────────────────────────────────
    weekly_strategy_rets: list[float] = []
    weekly_bench_rets: list[float] = []
    n_trades = 0

    # 이진 포지션 상태: hold_weeks matrix (dates × permnos)
    hold_weeks = pd.DataFrame(
        0, index=common_dates, columns=common_permnos, dtype=int
    )

    for i, d in enumerate(common_dates):
        if i == 0:
            continue

        prev_d = common_dates[i - 1]

        # 전기 포지션 가져오기
        prev_hold = hold_weeks.loc[prev_d].copy()

        # 청산 판정: signal 소멸 (signal_col < 0, exit_threshold=0) or max_hold_weeks 도달
        prev_signal = sig_pivot.loc[prev_d]
        signal_exit = prev_signal < 0
        time_exit = prev_hold >= max_hold_weeks

        closed = prev_hold.where(~(signal_exit | time_exit), other=0)
        # 실제로 열린 것만 hold 유지
        current_hold = closed.where(closed > 0, other=0)

        # 신규 진입: 이번 기에 entry 조건 & 현재 포지션 없음
        new_entries = entry_pivot.loc[prev_d] & (current_hold == 0)
        n_trades += int(new_entries.sum())
        current_hold[new_entries] = 1

        # hold_weeks 갱신
        hold_weeks.loc[d] = current_hold.where(current_hold > 0, other=0).astype(int)
        hold_weeks.loc[d] = hold_weeks.loc[d].clip(lower=0) + (current_hold > 0).astype(int) - (current_hold > 0).astype(int)
        # 올바른 hold 증가: 이미 열린 포지션 +1, 새 진입 = 1
        opened_mask = current_hold > 0
        updated_hold = prev_hold.copy()
        updated_hold[signal_exit | time_exit] = 0
        updated_hold[new_entries] = 1
        updated_hold[opened_mask & ~new_entries] = updated_hold[opened_mask & ~new_entries] + 1
        updated_hold = updated_hold.clip(lower=0)
        hold_weeks.loc[d] = updated_hold

        # 이번 기 포지션: bearish (underweight) = -1 (signal 보유 시)
        position = (updated_hold > 0).astype(float) * (-1.0)

        # 주별 수익률 계산 (equal-weight active positions)
        curr_ret = ret_pivot.loc[d]
        n_active = (position != 0).sum()
        if n_active > 0:
            strat_ret = (position * curr_ret).sum() / n_active
            # 거래비용: 신규 진입 종목에만 적용 (round-trip → 진입 시 편도, 청산 시 편도)
            n_new = int(new_entries.sum())
            cost = n_new * (cost_bps / 10000.0) * 2 / max(n_active, 1)  # 편도×2 = round-trip
        else:
            strat_ret = 0.0
            cost = 0.0

        weekly_strategy_rets.append(float(strat_ret - cost))

        # 벤치마크 수익률
        if sp500_ret is not None and d in sp500_ret.index:
            weekly_bench_rets.append(float(sp500_ret.loc[d]))
        else:
            weekly_bench_rets.append(0.0)

    # ── 성과 계산 ─────────────────────────────────────────────────────────────
    if len(weekly_strategy_rets) < 4:
        logger.warning(f"[{signal_col}] 수익률 관측치 부족 ({len(weekly_strategy_rets)}주).")
        return _empty_backtest_result()

    strat_arr = np.array(weekly_strategy_rets)
    bench_arr = np.array(weekly_bench_rets)
    excess_arr = strat_arr - bench_arr

    # gross: cost=0 기준 재계산
    gross_strat = np.array([s + (cost_bps / 10000.0 * 2 * n_trades / max(len(strat_arr), 1))
                             for s in strat_arr])  # 근사 복원
    gross_excess = excess_arr + (cost_bps / 10000.0 * 2 * n_trades / max(len(strat_arr), 1))
    gross_excess_ann = float(gross_excess.mean() * 52)
    net_excess_ann = float(excess_arr.mean() * 52)

    # t-stat (단순 t, NW 근사 — 단순화된 구현)
    n_obs = len(excess_arr)
    excess_std = excess_arr.std(ddof=1)
    t_stat = float((excess_arr.mean() / (excess_std / np.sqrt(n_obs)))
                   if excess_std > 0 else np.nan)

    # Hit rate (주별 초과수익 > 0 비율)
    hit_rate = float((excess_arr > 0).mean())

    # bearish/bullish 분리 hit rate (bearish = strat < 0 → 벤치 하락 시 이익)
    bearish_win = (strat_arr < 0) & (bench_arr < strat_arr)
    bullish_win = (strat_arr > 0) & (bench_arr < strat_arr)
    bearish_hit = float(bearish_win[strat_arr != 0].mean()) if (strat_arr != 0).any() else np.nan
    bullish_hit = float(bullish_win[strat_arr != 0].mean()) if (strat_arr != 0).any() else np.nan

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
        "bearish_hit_rate":        np.nan,
        "bullish_hit_rate":        np.nan,
    }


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
    entry_pctile : 상위 분위 임계치.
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
