"""
Step 13 — 성과 분석 리포트.
============================
plan.md 3.1 성과 측정 지표 전체 계산 및 시각화.

지표:
  - Annualized Excess Return (gross/net) vs S&P500
  - FF3/FF5 alpha (일별 active return 기준)
  - Information Ratio, Tracking Error
  - Max Active Drawdown vs Benchmark
  - Annual 1-way Turnover
  - Alpha Decay 곡선 (진입 후 k거래일별 excess return)
  - VIX 국면별(저/중/고) 성과 분해
  - residual/proceeds 환수 비율, LONG alloc 희석률
  - Overnight gap imputation 비율 (연도별)

출력:
  data/result/phase3/report/performance_summary.csv
  data/result/phase3/report/ff_alpha.csv
  data/result/phase3/report/alpha_decay.csv
  data/result/phase3/report/vix_regime.csv
  data/result/phase3/report/open_imputed_by_year.csv

실행:
  uv run python scripts/step13_performance_report.py
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

import logging

import numpy as np
import pandas as pd

from configs.paths import CACHE_DIR, OUTPUT_DIR, RAW_DIR

STEP_NAME = "step13_performance_report"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

BACKTEST_DIR = OUTPUT_DIR / "phase3" / "backtest"
REPORT_DIR   = OUTPUT_DIR / "phase3" / "report"

# VIX 국면 경계 (plan.md 3.1)
VIX_LOW_HI  = 20.0   # 저변동성: VIX < 20
VIX_MID_HI  = 40.0   # 중변동성: 20 ≤ VIX < 40
# 고변동성: VIX ≥ 40


# ─────────────────────────────────────────────────────────────────────────────
# 로드
# ─────────────────────────────────────────────────────────────────────────────

def _load(name: str) -> pd.DataFrame:
    p = BACKTEST_DIR / f"{name}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{name}.parquet 없음. step12 먼저 실행.")
    df = pd.read_parquet(p)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_vix() -> pd.DataFrame:
    for p in [CACHE_DIR / "vix.parquet", RAW_DIR / "vix.parquet"]:
        if p.exists():
            df = pd.read_parquet(p)
            df["date"] = pd.to_datetime(df["date"])
            rename = {c: "vix" for c in df.columns if c.lower() in ("close", "vix", "vixcls")}
            df = df.rename(columns=rename)
            if "vix" not in df.columns:
                df.columns = ["date", "vix"]
            return df[["date", "vix"]]
    return pd.DataFrame(columns=["date", "vix"])


def load_ff_factors() -> pd.DataFrame:
    """FF3/FF5 일별 팩터 로드."""
    for p in [
        CACHE_DIR / "factors" / "ff3_daily.parquet",
        CACHE_DIR / "ff_factors_daily.parquet",
        OUTPUT_DIR / "ff_factors_daily.parquet",
        _ROOT / "data" / "raw" / "ff_factors_daily.parquet",
        _ROOT / "data" / "raw" / "factors" / "ff3_daily.parquet",
    ]:
        if p.exists():
            df = pd.read_parquet(p)
            if "date" not in df.columns:
                df = df.reset_index()
            df["date"] = pd.to_datetime(df["date"])
            df = df.rename(columns={
                "mkt_rf": "mktrf",
                "Mkt-RF": "mktrf",
                "SMB": "smb",
                "HML": "hml",
                "RF": "rf",
                "RMW": "rmw",
                "CMA": "cma",
            })
            for col in ["mktrf", "smb", "hml", "rf", "rmw", "cma"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            logger.info(f"FF factors: {p}")
            return df
    logger.warning("FF factors 없음 — FF alpha 건너뜀.")
    return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# 성과 지표
# ─────────────────────────────────────────────────────────────────────────────

def compute_performance_summary(
    daily_ret_df: pd.DataFrame,
    perf_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Annualized Excess Return, IR, TE, Max Active Drawdown, Turnover.
    """
    if daily_ret_df.empty or perf_df.empty:
        return pd.DataFrame()

    rows = []
    for _, row in perf_df.iterrows():
        rows.append({
            "cost_bps":                  row["cost_bps"],
            "gross_excess_return_ann":   row["gross_excess_return_ann"],
            "net_excess_return_ann":     row["net_excess_return_ann"],
            "information_ratio":         row["information_ratio"],
            "tracking_error_ann":        row["tracking_error_ann"],
            "max_active_drawdown":       row["max_active_drawdown"],
            "annual_1way_turnover":      row.get("annual_1way_turnover", np.nan),
            "avg_residual_proceeds_ratio": row.get("avg_residual_proceeds_ratio", np.nan),
            "avg_long_dilution_ratio":     row.get("avg_long_dilution_ratio", np.nan),
            "max_abs_active_weight_sum":   row.get("max_abs_active_weight_sum", np.nan),
            "n_days":                    row["n_days"],
            "n_entry_trades":            row["n_entry_trades"],
        })
    return pd.DataFrame(rows)


def compute_ff_alpha(
    daily_ret_df: pd.DataFrame,
    ff_df: pd.DataFrame,
    model: str = "FF3",
) -> dict:
    """FF3/FF5 alpha (일별 active return ~ Fama-French factors OLS)."""
    from IVT.modules.enhanced_portfolio import compute_ff_alpha as _ff_alpha
    return _ff_alpha(daily_ret_df, ff_df, model=model)


# ─────────────────────────────────────────────────────────────────────────────
# Alpha Decay 곡선
# ─────────────────────────────────────────────────────────────────────────────

def compute_alpha_decay(
    trades_df: pd.DataFrame,
    crsp_df: pd.DataFrame,
    max_k: int = 10,
) -> pd.DataFrame:
    """
    진입(SHORT) 후 k거래일별 누적 excess return.

    plan.md: "alpha decay 곡선: 진입 후 k거래일별 excess return 측정 (5거래일 기준 사후 검증)"

    Returns
    -------
    DataFrame: k (거래일), avg_cumret, t_stat
    """
    entry_trades = trades_df[
        (trades_df["direction"] == "short") & (trades_df["reason"] == "entry")
    ].copy()

    if entry_trades.empty or crsp_df is None:
        return pd.DataFrame(columns=["k", "avg_cumret", "t_stat"])

    crsp = crsp_df.copy()
    crsp["date"] = pd.to_datetime(crsp["date"])
    crsp = crsp.sort_values(["permno", "date"])

    ret_pivot = crsp.pivot_table(index="date", columns="permno", values="ret", aggfunc="last")
    all_dates = sorted(ret_pivot.index.tolist())
    date_idx = {d: i for i, d in enumerate(all_dates)}

    cumret_by_k: dict[int, list[float]] = {k: [] for k in range(1, max_k + 1)}

    for _, row in entry_trades.iterrows():
        entry_date = pd.Timestamp(row["date"])
        perm = int(row["permno"])
        entry_i = date_idx.get(entry_date)
        if entry_i is None:
            continue

        cum = 0.0
        for k in range(1, max_k + 1):
            next_i = entry_i + k
            if next_i >= len(all_dates):
                break
            next_d = all_dates[next_i]
            r = float(ret_pivot.at[next_d, perm]) if perm in ret_pivot.columns else np.nan
            if not np.isnan(r):
                cum += r
            cumret_by_k[k].append(-cum)  # short 방향: 주가 하락 시 이익

    rows = []
    for k, vals in cumret_by_k.items():
        if len(vals) < 10:
            continue
        arr = np.array(vals)
        mean = arr.mean()
        se = arr.std(ddof=1) / np.sqrt(len(arr))
        t_stat = mean / se if se > 0 else np.nan
        rows.append({"k": k, "avg_cumret": mean, "t_stat": t_stat, "n": len(arr)})

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# VIX 국면별 성과 분해
# ─────────────────────────────────────────────────────────────────────────────

def compute_vix_regime_perf(
    daily_ret_df: pd.DataFrame,
    vix_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    VIX 국면별(저/중/고) 성과 분해.

    저: VIX < 20, 중: 20 ≤ VIX < 40, 고: VIX ≥ 40.
    """
    if daily_ret_df.empty or vix_df.empty:
        return pd.DataFrame()

    merged = daily_ret_df.merge(vix_df, on="date", how="left")
    merged["regime"] = pd.cut(
        merged["vix"],
        bins=[-np.inf, VIX_LOW_HI, VIX_MID_HI, np.inf],
        labels=["low_vix", "mid_vix", "high_vix"],
    )

    rows = []
    for regime, grp in merged.groupby("regime", observed=True):
        if grp.empty:
            continue
        excess = grp["gross_active_ret"].values
        ann = 252
        rows.append({
            "regime":              regime,
            "n_days":              len(grp),
            "avg_vix":             grp["vix"].mean(),
            "gross_excess_ann":    float(excess.mean() * ann),
            "te_ann":              float(excess.std(ddof=1) * np.sqrt(ann)),
            "ir":                  float(excess.mean() / max(excess.std(ddof=1), 1e-9) * np.sqrt(ann)),
            "hit_rate":            float((excess > 0).mean()),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# openprc 결측 비율 (연도별)
# ─────────────────────────────────────────────────────────────────────────────

def compute_open_imputed_by_year(slippage_df: pd.DataFrame) -> pd.DataFrame:
    """연도별 openprc 결측(imputed) 비율."""
    if slippage_df.empty or "open_imputed" not in slippage_df.columns:
        return pd.DataFrame()

    sl = slippage_df.copy()
    sl["year"] = sl["trade_date"].dt.year
    result = (
        sl.groupby("year")
        .agg(
            n_trades=("open_imputed", "count"),
            n_imputed=("open_imputed", "sum"),
        )
        .reset_index()
    )
    result["imputed_ratio"] = result["n_imputed"] / result["n_trades"]
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 데이터 로드 ───────────────────────────────────────────────────────
    daily_ret_df = _load("daily_returns")
    perf_df      = _load("performance")
    trades_df    = _load("trades")
    slippage_df  = _load("slippage")

    vix_df  = load_vix()
    ff_df   = load_ff_factors()

    from IVT.models.data_loader import LocalDataLoader
    from configs.periods import START_YEAR, END_YEAR
    loader  = LocalDataLoader()
    crsp_df = loader.load_crsp_daily(START_YEAR, END_YEAR)

    logger.info(f"데이터 로드 완료: {len(daily_ret_df):,} 날짜, {len(trades_df):,} 거래")

    # ── 1. 성과 요약 ──────────────────────────────────────────────────────
    perf_summary = compute_performance_summary(daily_ret_df, perf_df)
    perf_summary.to_csv(REPORT_DIR / "performance_summary.csv", index=False)
    logger.info("1. performance_summary.csv 저장")

    if not perf_summary.empty:
        r10 = perf_summary[perf_summary["cost_bps"] == 10.0]
        if not r10.empty:
            r = r10.iloc[0]
            logger.info(
                f"   [Realistic 10bp] gross_excess={r['gross_excess_return_ann']*100:.2f}% "
                f"net_excess={r['net_excess_return_ann']*100:.2f}% "
                f"IR={r['information_ratio']:.2f} "
                f"TE={r['tracking_error_ann']*100:.2f}% "
                f"maxDD={r['max_active_drawdown']*100:.2f}%"
            )
            residual_ratio = r.get("avg_residual_proceeds_ratio", np.nan)
            dilution_ratio = r.get("avg_long_dilution_ratio", np.nan)
            if not np.isnan(residual_ratio) and residual_ratio > 0.30:
                logger.warning(
                    f"   residual/proceeds 평균 {residual_ratio:.1%} > 30% "
                    "→ 시그널 비대칭 과다 가능성"
                )
            if not np.isnan(dilution_ratio) and dilution_ratio > 0.30:
                logger.warning(
                    f"   LONG alloc 희석 평균 {dilution_ratio:.1%} > 30% "
                    "→ LONG 자금 부족 가능성"
                )

    # ── 2. FF3/FF5 Alpha ─────────────────────────────────────────────────
    ff_rows = []
    if not ff_df.empty and not daily_ret_df.empty:
        models = ["FF3"]
        if {"rmw", "cma"}.issubset(ff_df.columns):
            models.append("FF5")
        else:
            logger.info("FF5 factors(rmw,cma) 없음 — FF5 alpha는 건너뜀.")
        for model in models:
            try:
                res = compute_ff_alpha(daily_ret_df, ff_df, model=model)
                res["model"] = model
                ff_rows.append(res)
                logger.info(
                    f"   [{model}] alpha={res.get('alpha_ann', np.nan)*100:.2f}%/yr "
                    f"t={res.get('t_stat', np.nan):.2f}"
                )
            except Exception as exc:
                logger.warning(f"{model} alpha 실패: {exc}")
    else:
        logger.warning("FF factors 없음 — FF alpha 건너뜀.")

    if ff_rows:
        pd.DataFrame(ff_rows).to_csv(REPORT_DIR / "ff_alpha.csv", index=False)
        logger.info("2. ff_alpha.csv 저장")

    # ── 3. Alpha Decay ────────────────────────────────────────────────────
    alpha_decay_df = compute_alpha_decay(trades_df, crsp_df, max_k=10)
    if not alpha_decay_df.empty:
        alpha_decay_df.to_csv(REPORT_DIR / "alpha_decay.csv", index=False)
        logger.info("3. alpha_decay.csv 저장")
        # 5거래일 기준 검증
        k5 = alpha_decay_df[alpha_decay_df["k"] == 5]
        if not k5.empty:
            r = k5.iloc[0]
            logger.info(
                f"   Alpha decay k=5: avg_cumret={r['avg_cumret']*100:.2f}% "
                f"t={r['t_stat']:.2f}"
            )

    # ── 4. VIX 국면별 성과 ────────────────────────────────────────────────
    vix_regime_df = compute_vix_regime_perf(daily_ret_df, vix_df)
    if not vix_regime_df.empty:
        vix_regime_df.to_csv(REPORT_DIR / "vix_regime.csv", index=False)
        logger.info("4. vix_regime.csv 저장")
        for _, row in vix_regime_df.iterrows():
            logger.info(
                f"   [{row['regime']:10s}] n={int(row['n_days'])} "
                f"avg_vix={row['avg_vix']:.1f} "
                f"gross_excess={row['gross_excess_ann']*100:.2f}% "
                f"IR={row['ir']:.2f}"
            )

    # ── 5. openprc 결측 비율 ─────────────────────────────────────────────
    imputed_df = compute_open_imputed_by_year(slippage_df)
    if not imputed_df.empty:
        imputed_df.to_csv(REPORT_DIR / "open_imputed_by_year.csv", index=False)
        logger.info("5. open_imputed_by_year.csv 저장")
        high_imputed = imputed_df[imputed_df["imputed_ratio"] > 0.30]
        if not high_imputed.empty:
            logger.warning(
                f"   openprc 결측 > 30% 연도: {high_imputed['year'].tolist()} "
                f"→ overnight gap 추정치 신뢰 구간 경고 (plan.md 규칙)"
            )

    # ── 최종 체크리스트 ───────────────────────────────────────────────────
    r10_net = perf_summary[perf_summary["cost_bps"] == 10.0]["net_excess_return_ann"].values
    if len(r10_net) > 0:
        passed = bool(r10_net[0] > 0.0)
        logger.info(f"\n{'='*50}")
        logger.info(f"핵심 통과 기준 (net excess > 0%, 10bp, 2010~): {'PASS' if passed else 'FAIL'}")
        logger.info(f"{'='*50}\n")

    logger.info(f"[{STEP_NAME}] 완료. 결과: {REPORT_DIR}")


if __name__ == "__main__":
    main()
