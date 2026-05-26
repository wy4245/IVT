"""
Enhanced Index 포트폴리오 — proceeds_pool 기반 active overlay.
plan.md 섹션 3.1 Enhanced Index 전략 기준 (포지션 조정 로직 pseudocode 충실 반영).

핵심 원칙:
  - S&P 500 인덱스를 기본 포지션으로 유지
  - SHORT 시그널 → 보유 포지션을 0%로 축소 (2% cap 적용)
  - LONG 시그널  → proceeds_pool 재원으로 overweight (2% cap)
  - LONG+SHORT two-sided overlay가 기본값, bearish-only는 ablation 전용
  - cross-sectional fill 없음. 절대 임계값 통과 종목만 tilt
  - 잔여 proceeds는 별도 ETF가 아니라 비-tilted 구성종목에 prorata 환수
  - 5거래일 Time-based Exit, Signal Exit + reentry_block
  - VIX 리스크 오버라이드 (Hard stop: VIX > 60, Soft reduce: 40 < VIX ≤ 60)
  - 2% per-stock active weight cap
    (index_weight ≤ 2% → 0%까지 전량 매도,
     index_weight > 2% → (index_weight - 2%)까지만 매도)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from configs.paths import OUTPUT_DIR

logger = logging.getLogger(__name__)

# ── 전역 상수 ─────────────────────────────────────────────────────────────────
MAX_ACTIVE_WEIGHT: float = 0.02   # per-stock active weight 상한 (±2%)
VIX_SOFT_LO: float = 40.0        # soft reduce 하한
VIX_HARD_STOP: float = 60.0      # hard stop
MARKET_IMPACT_ETA: float = 0.1   # Almgren-Chriss η


# ── 포지션 상태 ───────────────────────────────────────────────────────────────

@dataclass
class TiltState:
    """단일 종목의 active tilt 상태."""
    permno: int
    direction: str          # 'short' 또는 'long'
    active_weight: float    # 음수(short) 또는 양수(long)
    entry_date: pd.Timestamp
    days_held: int = 0


def _build_self_financing_weights(
    tilts: dict[int, TiltState],
    sp_today: pd.Series,
) -> tuple[dict[int, float], float, float]:
    """
    현재 alpha tilt를 net active weight 0으로 맞춘 일별 active weight를 만든다.

    SHORT proceeds가 LONG cap에 막혀 남으면 비-tilted S&P 500 구성종목에
    인덱스 비중 prorata로 환수한다. 반대로 기존 SHORT가 먼저 청산되어
    LONG active만 남는 예외 상황은 long-only/self-financing 제약을 위해
    양수 active를 비례 축소한다.
    """
    active = {
        perm: tilt.active_weight
        for perm, tilt in tilts.items()
        if perm in sp_today.index
    }
    net = float(sum(active.values()))
    residual_ratio = 0.0
    dilution_ratio = 0.0

    if net < -1e-12:
        residual = -net
        short_proceeds = -sum(w for w in active.values() if w < 0)
        untilted = sp_today.drop(index=[p for p in active if p in sp_today.index], errors="ignore")
        denom = float(untilted.sum())
        if denom > 0:
            for perm, idx_w in untilted.items():
                active[int(perm)] = active.get(int(perm), 0.0) + residual * float(idx_w) / denom
        residual_ratio = residual / short_proceeds if short_proceeds > 0 else 0.0
    elif net > 1e-12:
        pos_sum = sum(w for w in active.values() if w > 0)
        if pos_sum > 0:
            scale = max((pos_sum - net) / pos_sum, 0.0)
            for perm, aw in list(active.items()):
                if aw > 0:
                    active[perm] = aw * scale
            dilution_ratio = 1.0 - scale

    return active, residual_ratio, dilution_ratio


# ─────────────────────────────────────────────────────────────────────────────
# 슬리피지 계산
# ─────────────────────────────────────────────────────────────────────────────

def _corwin_schultz_spread(high: pd.Series, low: pd.Series) -> pd.Series:
    """Corwin & Schultz (2012) high-low bid-ask spread estimator."""
    ln_hl = np.log((high / low.replace(0, np.nan)).clip(lower=1e-8))
    beta = ln_hl ** 2 + ln_hl.shift(1) ** 2
    gamma = (np.log((high.rolling(2).max() / low.rolling(2).min()).clip(lower=1e-8))) ** 2

    denom = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)
    spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return spread.clip(lower=0.0)


def compute_slippage(
    trades_df: pd.DataFrame,
    crsp_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    실현 슬리피지 3성분 계산.

    plan.md:
      Overnight gap = (open_{t+1} - close_t) / close_t
      Bid-ask       = Corwin-Schultz × 0.5
      Market impact = η × (order_size / ADV) × σ

    openprc 결측 처리 (plan.md 팀원B):
      결측 시 prc(종가)로 대체 + open_imputed=True 플래그
      open_imputed=True 이면 overnight_gap = 0 강제.

    Parameters
    ----------
    trades_df : [permno, date, direction, active_weight]
                date = 시그널 발생일 (t), direction='long'|'short'.
    crsp_df   : [permno, date, prc_abs, openprc, vol, high[opt], low[opt]]

    Returns
    -------
    DataFrame: permno, trade_date, direction, overnight_gap,
               bid_ask_spread, market_impact, total_slippage,
               weighted_slippage, open_imputed.
    """
    trades = trades_df.copy()
    trades["date"] = pd.to_datetime(trades["date"])

    crsp = crsp_df.copy()
    crsp["date"] = pd.to_datetime(crsp["date"])
    crsp = crsp.sort_values(["permno", "date"])

    # 21거래일 ADV 및 σ
    crsp["adv_21d"] = crsp.groupby("permno").apply(
        lambda g: (g["prc_abs"] * g["vol"]).shift(1).rolling(21, min_periods=5).mean(),
        include_groups=False,
    ).reset_index(level=0, drop=True)

    crsp["sigma_21d"] = crsp.groupby("permno")["prc_abs"].transform(
        lambda x: x.pct_change().shift(1).rolling(21, min_periods=5).std()
    )

    # Corwin-Schultz spread (high/low 있으면)
    if "high" in crsp.columns and "low" in crsp.columns:
        crsp["cs_spread"] = crsp.groupby("permno").apply(
            lambda g: _corwin_schultz_spread(g["high"], g["low"]),
            include_groups=False,
        ).reset_index(level=0, drop=True)
    else:
        crsp["cs_spread"] = np.nan

    # t+1 open 매핑: permno별 date 기준 다음 거래일의 open
    crsp_next = crsp[["permno", "date", "prc_abs", "openprc"]].copy()
    crsp_next["trade_date"] = crsp_next.groupby("permno")["date"].shift(1)
    crsp_next = crsp_next.dropna(subset=["trade_date"]).rename(
        columns={"date": "_exec_date", "prc_abs": "next_prc", "openprc": "next_open_raw"}
    )

    # t일 종가 정보 merge
    trades = trades.merge(
        crsp[["permno", "date", "prc_abs", "adv_21d", "sigma_21d", "cs_spread"]],
        on=["permno", "date"], how="left",
    ).rename(columns={"date": "trade_date", "prc_abs": "prev_close"})

    trades = trades.merge(
        crsp_next[["permno", "trade_date", "next_prc", "next_open_raw"]],
        on=["permno", "trade_date"], how="left",
    )

    # openprc 결측 처리
    trades["open_imputed"] = trades["next_open_raw"].isna()
    trades["next_open"] = trades["next_open_raw"].fillna(trades["next_prc"])

    # Overnight gap (open_imputed=True → 0 강제)
    gap_raw = (trades["next_open"] - trades["prev_close"]) / trades["prev_close"].replace(0, np.nan)
    trades["overnight_gap"] = np.where(trades["open_imputed"] | trades["prev_close"].isna(), 0.0, gap_raw)
    trades["overnight_gap"] = np.where(
        trades["direction"] == "short", -trades["overnight_gap"], trades["overnight_gap"]
    )

    # Bid-ask
    trades["bid_ask_spread"] = trades["cs_spread"].fillna(0.0) * 0.5

    # Market impact (1단위 active weight 기준)
    aw = trades.get("active_weight", pd.Series(MAX_ACTIVE_WEIGHT, index=trades.index)).abs()
    trades["market_impact"] = (
        MARKET_IMPACT_ETA
        * (aw / trades["adv_21d"].replace(0, np.nan))
        * trades["sigma_21d"].fillna(0.0)
    ).fillna(0.0)

    trades["total_slippage"] = (
        trades["overnight_gap"].fillna(0.0)
        + trades["bid_ask_spread"].fillna(0.0)
        + trades["market_impact"].fillna(0.0)
    )
    trades["weighted_slippage"] = trades["total_slippage"] * aw

    return trades[[
        "permno", "trade_date", "direction", "active_weight",
        "overnight_gap", "bid_ask_spread", "market_impact",
        "total_slippage", "weighted_slippage", "open_imputed",
    ]].copy()


# ─────────────────────────────────────────────────────────────────────────────
# Enhanced Index 백테스트 (plan.md pseudocode 충실 반영)
# ─────────────────────────────────────────────────────────────────────────────

def run_enhanced_backtest(
    composite_score_df: pd.DataFrame,
    sp500_weights_df: pd.DataFrame,
    crsp_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    max_hold_days: int = 5,
    abs_hi_threshold: float = 2.0,
    abs_lo_threshold: float = -2.0,
    entry_pctile: float = 0.95,
    signal_exit_alpha: float = 0.25,
    cost_bps_list: list[float] | None = None,
    bullish: bool = True,
    eval_start: str = "2010-01-01",
    entry_frequency: str = "daily",
    rebalance_weekday: int = 0,
    size_mode: str = "equal",
    score_size_cap: float = 4.0,
) -> dict:
    """
    Enhanced Index 백테스트 (plan.md 3.1 pseudocode 기반).

    1단계: 절대 임계값(abs_hi/lo_threshold)으로 SHORT / LONG 후보 선별.
    2단계: SHORT proceeds_pool을 LONG 후보에 균등 배분(2% cap).
    3단계: 잔여 proceeds는 비-tilted 구성종목에 prorata 환수.

    Parameters
    ----------
    composite_score_df : [permno, date, score] (일별 composite SKEW score).
    sp500_weights_df   : [date, permno, weight] (point-in-time S&P500 가중치).
    crsp_df            : CRSP 일별 [permno, date, ret, prc_abs, openprc, vol, ...].
    vix_df             : [date, vix].
    max_hold_days      : Time-based Exit 기준 거래일 수. 기본값 5 (1주).
    abs_hi_threshold   : 절대 SHORT 진입 임계값 (기본 +2.0, ZS 기준).
    abs_lo_threshold   : 절대 LONG  진입 임계값 (기본 -2.0, ZS 기준).
    entry_pctile       : Deprecated. 과거 cross-sectional fill 인자이며 현재 사용하지 않음.
    signal_exit_alpha  : Signal Exit 임계값 배율. 0.0=비활성, 0.25=25%, 0.5=50%.
                         fill 종목에는 적용 안 함 (Time-based Exit만 적용).
    cost_bps_list      : 거래비용 시나리오 (bp). 기본값 [0, 5, 10, 20].
    bullish            : True이면 LONG overweight 활성. False이면 bearish-only ablation.
    eval_start         : 평가 구간 시작일 (기본 '2010-01-01').
    entry_frequency    : 신규 진입 주기. 'daily' 또는 'weekly'.
    rebalance_weekday  : weekly 진입 요일. Monday=0.
    size_mode          : 'equal'이면 기존 cap 방식, 'score_strength'이면 threshold 초과 강도 비례.
    score_size_cap     : score_strength가 100% cap에 도달하는 절대 score.

    Returns
    -------
    dict:
        daily_returns       : pd.DataFrame [date, gross_active_ret, sp500_ret, excess_ret]
        active_positions    : pd.DataFrame [date, permno, direction, active_weight, days_held]
        trades              : pd.DataFrame (거래 내역)
        slippage_breakdown  : pd.DataFrame
        performance         : pd.DataFrame (cost_bps별 성과)
    """
    if cost_bps_list is None:
        cost_bps_list = [0.0, 5.0, 10.0, 20.0]
    if entry_frequency not in {"daily", "weekly"}:
        raise ValueError("entry_frequency must be 'daily' or 'weekly'")
    if size_mode not in {"equal", "score_strength"}:
        raise ValueError("size_mode must be 'equal' or 'score_strength'")

    def _score_scale(score: float, threshold: float, direction: str) -> float:
        if size_mode == "equal":
            return 1.0

        if direction == "short":
            excess = score - threshold
            denom = max(score_size_cap - threshold, 1e-12)
        else:
            excess = abs(score) - abs(threshold)
            denom = max(score_size_cap - abs(threshold), 1e-12)
        return float(np.clip(excess / denom, 0.0, 1.0))

    # ── 입력 정규화 ───────────────────────────────────────────────────────────
    score_df = composite_score_df.copy()
    score_df["date"] = pd.to_datetime(score_df["date"])
    score_col = "score" if "score" in score_df.columns else [
        c for c in score_df.columns if c not in ("permno", "date")
    ][0]
    score_df = score_df.rename(columns={score_col: "score"})

    weights_df = sp500_weights_df.copy()
    weights_df["date"] = pd.to_datetime(weights_df["date"])

    crsp = crsp_df.copy()
    crsp["date"] = pd.to_datetime(crsp["date"])
    crsp = crsp.sort_values(["permno", "date"])

    vix = vix_df.copy()
    vix["date"] = pd.to_datetime(vix["date"])
    vix_s = vix.set_index("date")["vix"]

    all_dates = sorted(score_df["date"].unique())

    # ── 피벗 ─────────────────────────────────────────────────────────────────
    score_pivot = score_df.pivot_table(index="date", columns="permno", values="score", aggfunc="last")
    ret_pivot = crsp.pivot_table(index="date", columns="permno", values="ret", aggfunc="last")
    open_pivot = crsp.pivot_table(index="date", columns="permno", values="openprc", aggfunc="last")
    prc_pivot  = crsp.pivot_table(index="date", columns="permno", values="prc_abs", aggfunc="last")

    # ── 상태 변수 ─────────────────────────────────────────────────────────────
    # {permno: TiltState}
    tilts: dict[int, TiltState] = {}
    # Signal Exit 후 재진입 차단: {permno → 'short'|'long'}
    reentry_block: dict[int, str] = {}
    hard_stop_lock = False

    trades_list: list[dict] = []
    daily_ret_list: list[dict] = []
    pos_snapshot_list: list[dict] = []

    for i, t in enumerate(all_dates):
        if i == 0:
            continue

        # ── VIX/시장 급락 리스크 오버라이드 ──────────────────────────────────
        vix_t = float(vix_s.get(t, np.nan))
        hard_stop = not np.isnan(vix_t) and vix_t > VIX_HARD_STOP
        soft_reduce = not np.isnan(vix_t) and VIX_SOFT_LO < vix_t <= VIX_HARD_STOP

        # ── S&P 500 구성 종목 (point-in-time) ────────────────────────────────
        sp_today = weights_df[weights_df["date"] == t].set_index("permno")["weight"]
        sp_prev  = weights_df[weights_df["date"] == all_dates[i - 1]].set_index("permno")["weight"]
        delisted_permnos = set(sp_prev.index) - set(sp_today.index)

        # ── 시그널 (t-1일 기준, lookahead 없음) ─────────────────────────────
        prev_t = all_dates[i - 1]
        if prev_t in score_pivot.index:
            prev_scores = score_pivot.loc[prev_t].dropna()
        else:
            prev_scores = pd.Series(dtype=float)

        if prev_t in ret_pivot.index and not sp_prev.empty:
            prev_ret = ret_pivot.loc[prev_t]
            market_ret_prev = sum(
                float(sp_prev.get(perm, 0.0)) * float(prev_ret.get(perm, np.nan))
                for perm in sp_prev.index
                if not np.isnan(float(prev_ret.get(perm, np.nan)))
            )
            hard_stop = hard_stop or market_ret_prev < -0.05
            soft_reduce = soft_reduce or (-0.05 <= market_ret_prev < -0.03)
        else:
            market_ret_prev = np.nan

        if hard_stop:
            hard_stop_lock = True
        entry_blocked_by_risk = hard_stop or soft_reduce or hard_stop_lock

        # ── reentry_block 해제: Signal Exit 후 0선 crossing 확인 ─────────────
        for perm in list(reentry_block.keys()):
            block_direction = reentry_block[perm]
            score_now = float(prev_scores.get(perm, np.nan))
            if block_direction == "short" and not np.isnan(score_now) and score_now <= 0.0:
                del reentry_block[perm]
            elif block_direction == "long" and not np.isnan(score_now) and score_now >= 0.0:
                del reentry_block[perm]

        # ── 0단계: 기존 tilt 청산 조건 ───────────────────────────────────────
        proceeds_pool = 0.0
        new_tilts: dict[int, TiltState] = {}

        for perm, tilt in tilts.items():
            # 편출 강제 청산
            if perm in delisted_permnos:
                trades_list.append({
                    "date": t, "permno": perm,
                    "direction": "close", "reason": "sp500_delist",
                    "active_weight": 0.0,
                })
                continue

            # Hard stop 강제 청산
            if hard_stop:
                trades_list.append({
                    "date": t, "permno": perm,
                    "direction": "close", "reason": "vix_hard_stop",
                    "active_weight": 0.0,
                })
                continue

            # Time-based Exit (5거래일 경과)
            if tilt.days_held >= max_hold_days:
                trades_list.append({
                    "date": t, "permno": perm,
                    "direction": "close", "reason": "time_exit",
                    "active_weight": 0.0,
                })
                continue

            score_now = float(prev_scores.get(perm, np.nan))
            if signal_exit_alpha > 0.0 and not np.isnan(score_now):
                # SHORT: 시그널이 abs_hi_threshold × α 아래로 반전
                if tilt.direction == "short" and score_now < abs_hi_threshold * signal_exit_alpha:
                    trades_list.append({
                        "date": t, "permno": perm,
                        "direction": "close", "reason": "signal_exit",
                        "active_weight": 0.0,
                    })
                    reentry_block[perm] = "short"
                    continue
                # LONG: 시그널이 abs_lo_threshold × α 위로 반전
                elif tilt.direction == "long" and score_now > abs_lo_threshold * signal_exit_alpha:
                    trades_list.append({
                        "date": t, "permno": perm,
                        "direction": "close", "reason": "signal_exit",
                        "active_weight": 0.0,
                    })
                    reentry_block[perm] = "long"
                    continue

            # 포지션 유지 (days_held +1)
            tilt.days_held += 1
            new_tilts[perm] = tilt

        # ── 1단계: 절대 임계값으로 SHORT / LONG 후보 선별 ─────────────────────
        entry_allowed_by_schedule = (
            entry_frequency == "daily"
            or int(pd.Timestamp(t).weekday()) == int(rebalance_weekday)
        )
        if not entry_blocked_by_risk and entry_allowed_by_schedule:
            exclude_set = set(new_tilts) | set(reentry_block)

            short_final = []
            short_scales = {}
            for perm in prev_scores.index:
                score_val = float(prev_scores.get(perm, np.nan))
                if (
                    score_val > abs_hi_threshold
                    and perm in sp_today.index
                    and perm not in exclude_set
                ):
                    scale = _score_scale(score_val, abs_hi_threshold, "short")
                    if scale > 0:
                        short_final.append(perm)
                        short_scales[perm] = scale

            long_scales = {}
            long_final = (
                [
                    perm for perm in prev_scores.index
                    if float(prev_scores.get(perm, np.nan)) < abs_lo_threshold
                    and perm in sp_today.index
                    and perm not in exclude_set
                    and perm not in set(short_final)
                    and _score_scale(float(prev_scores.get(perm, np.nan)), abs_lo_threshold, "long") > 0
                ]
                if bullish else []
            )
            if bullish and long_final:
                long_scales = {
                    perm: _score_scale(float(prev_scores.get(perm, np.nan)), abs_lo_threshold, "long")
                    for perm in long_final
                }

            # ── 3단계: SHORT 포지션 실행 ────────────────────────────────────────
            entry_proceeds_pool = 0.0
            for perm in short_final:
                idx_w = float(sp_today.get(perm, 0.0))
                sell_amount = min(idx_w, MAX_ACTIVE_WEIGHT) * float(short_scales.get(perm, 1.0))
                if sell_amount <= 0:
                    continue

                entry_proceeds_pool += sell_amount
                tilt = TiltState(
                    permno=perm,
                    direction="short",
                    active_weight=-sell_amount,
                    entry_date=t,
                    days_held=1,
                )
                new_tilts[perm] = tilt
                trades_list.append({
                    "date": t, "permno": perm,
                    "direction": "short", "reason": "entry",
                    "active_weight": -sell_amount,
                    "is_fill": False,
                })

            # ── 3단계: LONG 포지션 실행 ─────────────────────────────────────────
            if long_final and entry_proceeds_pool > 0:
                if size_mode == "score_strength":
                    denom = sum(long_scales.values())
                else:
                    denom = float(len(long_final))
                actual_spend = 0.0

                for perm in long_final:
                    raw_alloc = (
                        entry_proceeds_pool * float(long_scales.get(perm, 1.0)) / denom
                        if denom > 0 else 0.0
                    )
                    alloc = min(raw_alloc, MAX_ACTIVE_WEIGHT)
                    if alloc <= 0:
                        continue
                    tilt = TiltState(
                        permno=perm,
                        direction="long",
                        active_weight=alloc,
                        entry_date=t,
                        days_held=1,
                    )
                    new_tilts[perm] = tilt
                    actual_spend += alloc
                    trades_list.append({
                        "date": t, "permno": perm,
                        "direction": "long", "reason": "entry",
                        "active_weight": alloc,
                        "is_fill": False,
                        "raw_alloc": raw_alloc,
                    })

                residual = entry_proceeds_pool - actual_spend
                if residual > 0:
                    trades_list.append({
                        "date": t, "permno": -1,
                        "direction": "prorata_residual", "reason": "residual_proceeds",
                        "active_weight": residual,
                        "is_fill": False,
                    })

            elif entry_proceeds_pool > 0:
                trades_list.append({
                    "date": t, "permno": -1,
                    "direction": "prorata_residual",
                    "reason": "bearish_only_residual" if not bullish else "no_long_candidates",
                    "active_weight": entry_proceeds_pool,
                    "is_fill": False,
                })

        tilts = new_tilts
        active_weights, residual_ratio, dilution_ratio = _build_self_financing_weights(tilts, sp_today)

        # ── 일별 active return 계산 ────────────────────────────────────────────
        if t in ret_pivot.index:
            curr_ret = ret_pivot.loc[t]
        else:
            curr_ret = pd.Series(dtype=float)

        active_ret = 0.0
        for perm, active_weight in active_weights.items():
            r = float(curr_ret.get(perm, np.nan))
            if np.isnan(r):
                continue
            active_ret += active_weight * r

        # S&P 500 수익률 (value-weighted benchmark)
        sp_rets = {
            perm: float(curr_ret.get(perm, np.nan))
            for perm in sp_today.index
        }
        bench_ret = sum(
            sp_today.get(perm, 0.0) * r
            for perm, r in sp_rets.items()
            if not np.isnan(r)
        )

        excess_ret = active_ret  # 기본 포지션은 인덱스이므로 active_ret이 초과수익

        if t >= pd.Timestamp(eval_start):
            daily_ret_list.append({
                "date": t,
                "gross_active_ret": active_ret,
                "sp500_ret": bench_ret,
                "excess_ret": excess_ret,
                "active_weight_sum": float(sum(active_weights.values())),
                "residual_proceeds_ratio": residual_ratio,
                "long_dilution_ratio": dilution_ratio,
                "vix": vix_t,
                "market_ret_prev": market_ret_prev,
            })

        # ── 포지션 스냅샷 ─────────────────────────────────────────────────────
        for perm, active_weight in active_weights.items():
            tilt = tilts.get(perm)
            pos_snapshot_list.append({
                "date": t, "permno": perm,
                "direction": tilt.direction if tilt is not None else "prorata_residual",
                "active_weight": active_weight,
                "days_held": tilt.days_held if tilt is not None else 0,
            })

        if hard_stop_lock and not hard_stop and not np.isnan(vix_t) and vix_t <= VIX_SOFT_LO:
            hard_stop_lock = False

    # ── 결과 조립 ─────────────────────────────────────────────────────────────
    daily_ret_df = pd.DataFrame(daily_ret_list)
    if not daily_ret_df.empty:
        daily_ret_df["date"] = pd.to_datetime(daily_ret_df["date"])

    trades_df = pd.DataFrame(trades_list)
    if not trades_df.empty:
        trades_df["date"] = pd.to_datetime(trades_df["date"])

    pos_df = pd.DataFrame(pos_snapshot_list)
    if not pos_df.empty:
        pos_df["date"] = pd.to_datetime(pos_df["date"])

    # ── 슬리피지 계산 ─────────────────────────────────────────────────────────
    slippage_df = pd.DataFrame()
    entry_trades = trades_df[trades_df["direction"].isin(["short", "long"])].copy() if not trades_df.empty else pd.DataFrame()
    if not entry_trades.empty:
        try:
            slippage_df = compute_slippage(entry_trades, crsp_df)
        except Exception as exc:
            logger.warning(f"슬리피지 계산 실패: {exc}")

    # ── 거래비용 시나리오별 성과 ──────────────────────────────────────────────
    perf_rows: list[dict] = []
    if not daily_ret_df.empty:
        eval_start_ts = pd.Timestamp(eval_start)
        eval_end_ts = daily_ret_df["date"].max()
        eval_entry_trades = entry_trades.copy()
        if not eval_entry_trades.empty:
            eval_entry_trades = eval_entry_trades[
                (eval_entry_trades["date"] >= eval_start_ts)
                & (eval_entry_trades["date"] <= eval_end_ts)
            ].copy()
        eval_slippage_df = slippage_df.copy()
        if not eval_slippage_df.empty and "trade_date" in eval_slippage_df.columns:
            eval_slippage_df = eval_slippage_df[
                (eval_slippage_df["trade_date"] >= eval_start_ts)
                & (eval_slippage_df["trade_date"] <= eval_end_ts)
            ].copy()

        n_days = len(daily_ret_df)
        n_entry = len(eval_entry_trades) if not eval_entry_trades.empty else 0
        entry_notional = (
            float(eval_entry_trades["active_weight"].abs().sum())
            if not eval_entry_trades.empty and "active_weight" in eval_entry_trades.columns
            else 0.0
        )
        gross_arr = daily_ret_df["gross_active_ret"].values
        slippage_by_date = (
            eval_slippage_df.groupby("trade_date")["weighted_slippage"].sum()
            if not eval_slippage_df.empty and "weighted_slippage" in eval_slippage_df.columns
            else pd.Series(dtype=float)
        )
        slippage_arr = (
            daily_ret_df["date"].map(slippage_by_date).fillna(0.0).to_numpy()
            if not daily_ret_df.empty else np.array([])
        )

        for cost_bp in cost_bps_list:
            # round-trip 비용: 실제 active notional 기준 편도 비용 × 2를 일별 평균 배분
            daily_cost = (cost_bp / 10_000.0) * 2.0 * entry_notional / max(n_days, 1)
            net_arr = gross_arr - slippage_arr - daily_cost

            ann = 252
            gross_mean_ann = float(gross_arr.mean() * ann)
            net_mean_ann   = float(net_arr.mean() * ann)
            gross_excess   = gross_mean_ann
            net_excess     = net_mean_ann
            te_ann         = float(gross_arr.std(ddof=1) * np.sqrt(ann))
            ir             = float(gross_excess / te_ann) if te_ann > 0 else np.nan

            # 최대 active drawdown (net 기준)
            cum = np.cumsum(net_arr)
            peak = np.maximum.accumulate(cum)
            max_dd = float((cum - peak).min())

            # 연간 turnover (편도 거래금액 합계 / AUM 근사)
            turnover_ann = float(entry_notional * 252 / max(n_days, 1))

            perf_rows.append({
                "cost_bps":                  cost_bp,
                "gross_excess_return_ann":   gross_excess,
                "net_excess_return_ann":     net_excess,
                "information_ratio":         ir,
                "tracking_error_ann":        te_ann,
                "max_active_drawdown":       max_dd,
                "annual_1way_turnover":      turnover_ann,
                "n_days":                    n_days,
                "n_entry_trades":            n_entry,
                "entry_notional":            entry_notional,
                "avg_daily_slippage":        float(slippage_arr.mean()) if len(slippage_arr) else 0.0,
                "avg_residual_proceeds_ratio": float(daily_ret_df["residual_proceeds_ratio"].mean()),
                "avg_long_dilution_ratio":     float(daily_ret_df["long_dilution_ratio"].mean()),
                "max_abs_active_weight_sum":   float(daily_ret_df["active_weight_sum"].abs().max()),
            })

    perf_df = pd.DataFrame(perf_rows)

    # 성과 요약 로그
    if not perf_df.empty:
        r10 = perf_df[perf_df["cost_bps"] == 10.0]
        if not r10.empty:
            r = r10.iloc[0]
            logger.info(
                f"[Enhanced Backtest] Realistic 10bp | "
                f"gross_excess={r['gross_excess_return_ann']*100:.2f}% "
                f"net_excess={r['net_excess_return_ann']*100:.2f}% "
                f"IR={r['information_ratio']:.2f} TE={r['tracking_error_ann']*100:.2f}% "
                f"maxDD={r['max_active_drawdown']*100:.2f}%"
            )

    return {
        "daily_returns":      daily_ret_df,
        "active_positions":   pos_df,
        "trades":             trades_df,
        "slippage_breakdown": slippage_df,
        "performance":        perf_df,
    }


# ─────────────────────────────────────────────────────────────────────────────
# FF3/FF5 Alpha 계산
# ─────────────────────────────────────────────────────────────────────────────

def compute_ff_alpha(
    daily_ret_df: pd.DataFrame,
    ff_df: pd.DataFrame,
    model: str = "FF3",
) -> dict:
    """
    FF3/FF5 alpha 계산 (일별 active return 기준).

    Parameters
    ----------
    daily_ret_df : run_enhanced_backtest() 반환값['daily_returns'].
                   컬럼: date, gross_active_ret, sp500_ret, excess_ret.
    ff_df        : Fama-French factor daily returns.
                   컬럼: date, mktrf, smb, hml [, rmw, cma].
    model        : 'FF3' 또는 'FF5'.

    Returns
    -------
    dict: alpha_ann, t_stat, r_squared, betas.
    """
    from sklearn.linear_model import LinearRegression
    from scipy import stats

    merged = daily_ret_df.merge(ff_df, on="date", how="inner")
    if merged.empty:
        return {"alpha_ann": np.nan, "t_stat": np.nan, "r_squared": np.nan, "betas": {}}

    y = merged["excess_ret"].values
    factors = ["mktrf", "smb", "hml"]
    if model == "FF5":
        factors += ["rmw", "cma"]

    X = merged[factors].values
    valid = ~(np.isnan(y) | np.any(np.isnan(X), axis=1))
    if valid.sum() < 30:
        return {"alpha_ann": np.nan, "t_stat": np.nan, "r_squared": np.nan, "betas": {}}

    y_v = y[valid]
    X_v = X[valid]
    n, k = len(y_v), X_v.shape[1]

    # OLS with intercept
    X_full = np.column_stack([np.ones(n), X_v])
    try:
        betas = np.linalg.lstsq(X_full, y_v, rcond=None)[0]
    except Exception:
        return {"alpha_ann": np.nan, "t_stat": np.nan, "r_squared": np.nan, "betas": {}}

    alpha_daily = betas[0]
    resid = y_v - X_full @ betas
    sse = float((resid ** 2).sum())
    sst = float(((y_v - y_v.mean()) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else np.nan

    # t-stat for alpha (NW 사전 계산 생략, simple OLS SE)
    s2 = sse / (n - k - 1)
    var_betas = s2 * np.linalg.pinv(X_full.T @ X_full)
    se_alpha = float(np.sqrt(var_betas[0, 0]))
    t_stat = float(alpha_daily / se_alpha) if se_alpha > 0 else np.nan

    return {
        "alpha_ann":  float(alpha_daily * 252),
        "t_stat":     t_stat,
        "r_squared":  r2,
        "betas":      dict(zip(factors, betas[1:])),
    }
