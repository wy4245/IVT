"""
Step 11 — Walk-Forward Elastic Net + LightGBM 학습.
=====================================================
앙상블 통과 시그널(step10)을 feature로 Walk-Forward 방식으로 학습,
일별 composite SKEW score를 산출하여 step12 백테스트에 제공.

Walk-forward 원칙:
  - 훈련 창: 252거래일 (1년) 이상
  - 갱신 주기: 21거래일 (월별 재학습)
  - 훈련 목표: 향후 5거래일(1주) 초과수익 (SKEW 신호 alpha 소진 기간)
  - lookahead 없음: t일 시그널 → t+1~t+5 수익률

모델:
  Elastic Net (sklearn): 선형 + L1/L2 정규화
  LightGBM              : GBDT (비선형 상호작용 포착)
  앙상블 score          : 0.5 × ElasticNet + 0.5 × LightGBM (동일가중)

출력:
  CACHE_DIR/signals/composite_score.parquet  (permno, date, score)

실행:
  uv run python scripts/step11_train_ml_model.py --start 1996 --end 2024
  uv run python scripts/step11_train_ml_model.py --start 1996 --end 2024 --lgbm-only
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

import argparse
import logging
import warnings

import numpy as np
import pandas as pd

from configs.paths import CACHE_DIR, OUTPUT_DIR, REFERENCE_DIR
from configs.periods import START_YEAR, END_YEAR

STEP_NAME = "step11_train_ml_model"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description="Step 11: Walk-Forward ML 학습")
parser.add_argument("--start",       type=int, default=START_YEAR)
parser.add_argument("--end",         type=int, default=END_YEAR)
parser.add_argument("--train-window", type=int, default=252, help="훈련 창 (거래일). 기본 252.")
parser.add_argument("--refit-freq",   type=int, default=21,  help="재학습 주기 (거래일). 기본 21.")
parser.add_argument("--hold-days",    type=int, default=5,   help="예측 대상 보유기간 (거래일). 기본 5.")
parser.add_argument("--score-z-window", type=int, default=252,
                    help="raw ML score를 종목별 rolling z-score로 바꾸는 과거 창. 0이면 비활성.")
parser.add_argument("--lgbm-only",   action="store_true", help="LightGBM만 사용 (Elastic Net 건너뜀)")
parser.add_argument("--en-only",     action="store_true", help="Elastic Net만 사용 (LightGBM 건너뜀)")
parser.add_argument("--feature-mode", choices=["all", "selected-weighted"], default="all",
                    help="all=기존 56개 feature ML, selected-weighted=plan_enhanced weighted composite")
parser.add_argument("--selected-features", type=str, default="",
                    help="selected_features.csv/parquet 경로. 기본은 phase3/signal_validation/selected_features")
parser.add_argument("--top-k", type=int, default=10,
                    help="selected-weighted에서 사용할 상위 feature 개수")
parser.add_argument("--weighted-model", choices=["ridge", "elasticnet"], default="ridge",
                    help="selected-weighted 가중치 학습 모델")
parser.add_argument("--output-name", type=str, default="",
                    help="저장할 score parquet 이름(확장자 제외). 미지정 시 mode별 기본값")
args = parser.parse_args()
start_year: int   = args.start
end_year: int     = args.end
TRAIN_WINDOW: int = args.train_window
REFIT_FREQ: int   = args.refit_freq
HOLD_DAYS: int    = args.hold_days
SCORE_Z_WINDOW: int = args.score_z_window
FEATURE_MODE: str = args.feature_mode
TOP_K: int = args.top_k
WEIGHTED_MODEL: str = args.weighted_model


# ─────────────────────────────────────────────────────────────────────────────
# 유틸
# ─────────────────────────────────────────────────────────────────────────────

def _check_lgbm() -> bool:
    try:
        import lightgbm  # noqa
        return True
    except ImportError:
        logger.warning("lightgbm 미설치 — LightGBM 건너뜀. `pip install lightgbm`")
        return False


def _check_sklearn() -> bool:
    try:
        import sklearn  # noqa
        return True
    except ImportError:
        logger.warning("scikit-learn 미설치 — ElasticNet 건너뜀.")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# 목표변수: 향후 hold_days 수익률 (bearish 방향 역전)
# ─────────────────────────────────────────────────────────────────────────────

def _forward_compound_return(ret: pd.Series, hold_days: int) -> pd.Series:
    """t+1부터 t+hold_days까지의 forward compound return."""
    future = 1.0 + ret.shift(-1)
    return (
        future.iloc[::-1]
        .rolling(hold_days, min_periods=1)
        .apply(np.prod, raw=True)
        .iloc[::-1]
        - 1.0
    )


def load_sp500_return() -> pd.DataFrame:
    """S&P500 daily return benchmark loaded from data_fetch outputs."""
    candidates = [
        CACHE_DIR / "sp500_return.parquet",
        _ROOT / "raw" / "sp500_return.parquet",
        REFERENCE_DIR / "sp500_return.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
            if "date" not in df.columns:
                df = df.reset_index()
            df["date"] = pd.to_datetime(df["date"])
            ret_col = next(
                (c for c in df.columns if c.lower() in ("sp500_ret", "ret", "return", "sprtrn")),
                None,
            )
            if ret_col is None:
                raise ValueError(f"S&P500 return column not found in {path}")
            out = df[["date", ret_col]].rename(columns={ret_col: "sp500_ret"}).copy()
            out["sp500_ret"] = pd.to_numeric(out["sp500_ret"], errors="coerce")
            out = out.dropna(subset=["date", "sp500_ret"]).sort_values("date")
            logger.info(f"S&P500 benchmark return loaded: {path} ({len(out):,} rows)")
            return out
    logger.warning("S&P500 return benchmark not found. Target will use raw forward returns.")
    return pd.DataFrame(columns=["date", "sp500_ret"])


def build_target(
    crsp_df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    hold_days: int = 5,
) -> pd.DataFrame:
    """
    종목별 향후 hold_days 누적 초과수익률 (lookahead — 훈련 시에만 사용).

    y_{i,t} = compound(ret_{i,t+1:t+hold_days})
              - compound(S&P500_{t+1:t+hold_days})
    SKEW가 높으면 음의 초과수익 → SHORT 신호이므로 목표변수는 forward excess return.

    Returns
    -------
    DataFrame: permno, date, fwd_ret.
    """
    cr = crsp_df[["permno", "date", "ret"]].copy()
    cr["date"] = pd.to_datetime(cr["date"])
    cr = cr.sort_values(["permno", "date"])

    cr["fwd_raw_ret"] = cr.groupby("permno")["ret"].transform(
        lambda x: _forward_compound_return(x, hold_days)
    )

    if benchmark_df is None or benchmark_df.empty:
        cr["fwd_ret"] = cr["fwd_raw_ret"]
        return cr[["permno", "date", "fwd_ret"]].dropna()

    bm = benchmark_df.copy()
    bm["date"] = pd.to_datetime(bm["date"])
    bm = bm.sort_values("date")
    bm["fwd_sp500_ret"] = _forward_compound_return(bm["sp500_ret"], hold_days)

    cr = cr.merge(bm[["date", "fwd_sp500_ret"]], on="date", how="left")
    cr["fwd_ret"] = cr["fwd_raw_ret"] - cr["fwd_sp500_ret"]
    return cr[["permno", "date", "fwd_ret"]].dropna()


# ─────────────────────────────────────────────────────────────────────────────
# Walk-Forward 학습
# ─────────────────────────────────────────────────────────────────────────────

def walk_forward_train(
    signals_df: pd.DataFrame,
    target_df: pd.DataFrame,
    train_window: int,
    refit_freq: int,
    embargo_days: int,
    use_en: bool = True,
    use_lgbm: bool = True,
) -> pd.DataFrame:
    """
    Walk-Forward 방식으로 매 refit_freq마다 재학습 후 다음 기간 score 예측.

    Parameters
    ----------
    signals_df : (permno, date) MultiIndex — feature columns.
    target_df  : [permno, date, fwd_ret].
    train_window : 훈련 창 (거래일).
    refit_freq   : 재학습 주기 (거래일).
    embargo_days : forward target 누수 방지를 위한 test 직전 제외 거래일 수.
    use_en, use_lgbm : 모델 사용 여부.

    Returns
    -------
    DataFrame: permno, date, score  (composite score, 높을수록 bearish)
    """
    from sklearn.linear_model import ElasticNetCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    has_lgbm = _check_lgbm() and use_lgbm
    has_en   = _check_sklearn() and use_en

    if not has_lgbm and not has_en:
        logger.error("사용 가능한 모델 없음.")
        return pd.DataFrame(columns=["permno", "date", "score"])

    # ── 데이터 준비 ────────────────────────────────────────────────────────
    # signals_df: (permno, date) MultiIndex → reset
    sig = signals_df.reset_index()
    sig["date"] = pd.to_datetime(sig["date"])

    feat_cols = [c for c in sig.columns if c not in ("permno", "date")]

    tgt = target_df.copy()
    tgt["date"] = pd.to_datetime(tgt["date"])

    merged = sig.merge(tgt, on=["permno", "date"], how="inner")
    merged = merged.sort_values(["date", "permno"]).reset_index(drop=True)

    all_dates = sorted(merged["date"].unique())
    if len(all_dates) <= train_window:
        logger.warning(f"날짜 수({len(all_dates)}) <= train_window({train_window}). 학습 불가.")
        return pd.DataFrame(columns=["permno", "date", "score"])

    score_rows: list[dict] = []

    en_model = None
    lgbm_model = None

    for i in range(train_window, len(all_dates)):
        test_date = all_dates[i]

        # 재학습 주기 확인
        refit_now = (i - train_window) % refit_freq == 0

        if refit_now:
            train_end = max(0, i - embargo_days)
            train_start = max(0, train_end - train_window)
            train_dates = all_dates[train_start:train_end]
            train_data = merged[merged["date"].isin(train_dates)].copy()

            X_tr = train_data[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
            y_tr = train_data["fwd_ret"].values

            valid_mask = ~np.isnan(y_tr)
            X_tr_v = X_tr[valid_mask]
            y_tr_v = y_tr[valid_mask]

            if len(y_tr_v) < 50:
                logger.debug(f"[{test_date}] 훈련 샘플 부족 ({len(y_tr_v)}). 이전 모델 사용.")
            else:
                # Elastic Net
                if has_en:
                    try:
                        en_model = Pipeline([
                            ("scaler", StandardScaler()),
                            ("en", ElasticNetCV(
                                l1_ratio=[0.1, 0.5, 0.7, 0.9, 1.0],
                                cv=5, max_iter=2000, n_jobs=1,
                            )),
                        ])
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            en_model.fit(X_tr_v, y_tr_v)
                    except Exception as exc:
                        logger.debug(f"ElasticNet 실패: {exc}")
                        en_model = None

                # LightGBM
                if has_lgbm:
                    import lightgbm as lgb
                    try:
                        lgbm_model = lgb.LGBMRegressor(
                            n_estimators=200, learning_rate=0.05,
                            num_leaves=31, min_child_samples=20,
                            subsample=0.8, colsample_bytree=0.8,
                            n_jobs=1, verbose=-1,
                        )
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            lgbm_model.fit(X_tr_v, y_tr_v)
                    except Exception as exc:
                        logger.debug(f"LightGBM 실패: {exc}")
                        lgbm_model = None

        # 현재 날짜 예측
        test_data = merged[merged["date"] == test_date].copy()
        if test_data.empty:
            continue

        X_te = test_data[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values

        en_pred = en_model.predict(X_te) if en_model is not None else np.zeros(len(X_te))
        lgbm_pred = lgbm_model.predict(X_te) if lgbm_model is not None else np.zeros(len(X_te))

        # 앙상블: 사용 모델에 따라 동일가중 평균
        n_models = int(en_model is not None) + int(lgbm_model is not None)
        if n_models == 0:
            composite = np.zeros(len(X_te))
        elif n_models == 1:
            composite = en_pred if en_model is not None else lgbm_pred
        else:
            composite = 0.5 * en_pred + 0.5 * lgbm_pred

        # composite score: 높을수록 forward return 낮음 예측 → bearish
        # score = -예측 forward return (SKEW 높은 종목 = 음의 수익 예측 → score 높음)
        composite_score = -composite

        for j, (_, row) in enumerate(test_data.iterrows()):
            score_rows.append({
                "permno": int(row["permno"]),
                "date":   test_date,
                "raw_score":  float(composite_score[j]),
            })

        if i % 63 == 0:
            logger.info(
                f"[{test_date.date()}] 예측 완료: {len(test_data)} 종목 "
                f"(en={'Y' if en_model else 'N'}, lgbm={'Y' if lgbm_model else 'N'})"
            )

    score_df = pd.DataFrame(score_rows)
    logger.info(f"Walk-Forward 완료: {len(score_df):,} rows, {len(score_df['date'].unique())} 날짜")
    return score_df


def _default_selected_features_path() -> Path:
    base = OUTPUT_DIR / "phase3" / "signal_validation"
    stable_parquet_path = base / "selected_features_stable.parquet"
    stable_csv_path = base / "selected_features_stable.csv"
    parquet_path = base / "selected_features.parquet"
    csv_path = base / "selected_features.csv"
    legacy_path = base / "threshold_optimization_top3.csv"
    if stable_parquet_path.exists():
        return stable_parquet_path
    if stable_csv_path.exists():
        return stable_csv_path
    if parquet_path.exists():
        return parquet_path
    if csv_path.exists():
        return csv_path
    return legacy_path


def load_selected_features(path_str: str, top_k: int) -> pd.DataFrame:
    path = Path(path_str) if path_str else _default_selected_features_path()
    if not path.exists():
        raise FileNotFoundError(
            f"selected feature 파일 없음: {path}\n"
            "먼저 step10 threshold grid를 실행하세요:\n"
            "  uv run python scripts/step10_compute_signals.py"
        )
    selected = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if selected.empty:
        raise ValueError(f"selected feature 파일이 비어 있음: {path}")
    legacy_rename = {
        "threshold": "best_threshold",
        "net_excess_return_ann": "best_net_excess_return_ann",
        "gross_excess_return_ann": "best_gross_excess_return_ann",
    }
    selected = selected.rename(columns={k: v for k, v in legacy_rename.items() if k in selected.columns})
    required = {"signal_col", "best_threshold"}
    missing = required - set(selected.columns)
    if missing:
        raise ValueError(f"selected feature 파일 필수 컬럼 누락: {sorted(missing)}")

    sort_cols = [c for c in ["best_net_excess_return_ann", "n_trades"] if c in selected.columns]
    if sort_cols:
        selected = selected.sort_values(sort_cols, ascending=[False] * len(sort_cols))
    if "stability_score" in selected.columns:
        selected = selected.sort_values(
            ["stability_score", "median_annual_net", "positive_year_ratio"],
            ascending=[False, False, False],
        )
    selected = selected.drop_duplicates("signal_col", keep="first")
    selected = selected.head(top_k).copy()
    selected["best_threshold"] = pd.to_numeric(selected["best_threshold"], errors="coerce")
    selected = selected.dropna(subset=["signal_col", "best_threshold"])
    logger.info(f"selected features 로드: {path} ({len(selected)}개)")
    return selected


def build_threshold_aware_features(
    signals_df: pd.DataFrame,
    selected_features: pd.DataFrame,
) -> pd.DataFrame:
    """선별 feature와 best threshold로 weighted ML 입력 feature를 만든다."""
    if not isinstance(signals_df.index, pd.MultiIndex):
        raise ValueError("signals_df는 (permno, date) MultiIndex여야 합니다.")

    out = pd.DataFrame(index=signals_df.index)
    used: list[str] = []
    for _, row in selected_features.iterrows():
        col = str(row["signal_col"])
        if col not in signals_df.columns:
            logger.warning(f"selected feature가 signals_df에 없음: {col}")
            continue
        threshold = float(row["best_threshold"])
        if threshold <= 0:
            logger.warning(f"threshold가 0 이하라 건너뜀: {col}={threshold}")
            continue

        x = pd.to_numeric(signals_df[col], errors="coerce")
        safe_col = col.replace("-", "_").replace(" ", "_")
        short_strength = (x - threshold).clip(lower=0)
        long_strength = (-x - threshold).clip(lower=0)

        out[f"{safe_col}__scaled"] = x / threshold
        out[f"{safe_col}__signed_extreme"] = short_strength - long_strength
        out[f"{safe_col}__abs_excess"] = (x.abs() - threshold).clip(lower=0)
        used.append(col)

    if out.empty:
        raise ValueError("threshold-aware feature 생성 결과가 비어 있음.")

    logger.info(
        f"threshold-aware features 생성: 원본 {len(used)}개 -> ML feature {len(out.columns)}개"
    )
    return out


def walk_forward_train_selected_weighted(
    features_df: pd.DataFrame,
    target_df: pd.DataFrame,
    train_window: int,
    refit_freq: int,
    embargo_days: int,
    model_type: str = "ridge",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """선별 feature 기반 Ridge/ElasticNet weighted composite score를 산출한다."""
    from sklearn.linear_model import ElasticNetCV, RidgeCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    sig = features_df.reset_index()
    sig["date"] = pd.to_datetime(sig["date"])
    feat_cols = [c for c in sig.columns if c not in ("permno", "date")]

    tgt = target_df.copy()
    tgt["date"] = pd.to_datetime(tgt["date"])
    merged = sig.merge(tgt, on=["permno", "date"], how="inner")
    merged = merged.sort_values(["date", "permno"]).reset_index(drop=True)

    all_dates = sorted(merged["date"].unique())
    if len(all_dates) <= train_window:
        logger.warning(f"날짜 수({len(all_dates)}) <= train_window({train_window}). 학습 불가.")
        return pd.DataFrame(columns=["permno", "date", "raw_score"]), pd.DataFrame()

    score_rows: list[dict] = []
    weight_rows: list[dict] = []
    model = None

    for i in range(train_window, len(all_dates)):
        test_date = all_dates[i]
        refit_now = (i - train_window) % refit_freq == 0

        if refit_now:
            train_end = max(0, i - embargo_days)
            train_start = max(0, train_end - train_window)
            train_dates = all_dates[train_start:train_end]
            train_data = merged[merged["date"].isin(train_dates)].copy()

            X_tr = train_data[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
            y_tr = train_data["fwd_ret"].values
            valid = ~np.isnan(y_tr)
            X_tr_v = X_tr[valid]
            y_tr_v = y_tr[valid]

            if len(y_tr_v) < 50:
                logger.debug(f"[{test_date}] 훈련 샘플 부족 ({len(y_tr_v)}). 이전 모델 사용.")
            else:
                if model_type == "elasticnet":
                    estimator = ElasticNetCV(
                        l1_ratio=[0.1, 0.5, 0.7, 0.9, 1.0],
                        cv=5,
                        max_iter=2000,
                        n_jobs=1,
                    )
                else:
                    estimator = RidgeCV(alphas=np.logspace(-4, 4, 25), cv=5)

                model = Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", estimator),
                ])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_tr_v, y_tr_v)

                fitted = model.named_steps["model"]
                coefs = getattr(fitted, "coef_", np.full(len(feat_cols), np.nan))
                for feat, coef in zip(feat_cols, coefs):
                    weight_rows.append({
                        "date": test_date,
                        "feature": feat,
                        "weight": float(coef),
                        "model_type": model_type,
                    })

        test_data = merged[merged["date"] == test_date].copy()
        if test_data.empty:
            continue

        X_te = test_data[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
        pred = model.predict(X_te) if model is not None else np.zeros(len(X_te))
        composite_score = -pred

        for j, (_, row) in enumerate(test_data.iterrows()):
            score_rows.append({
                "permno": int(row["permno"]),
                "date": test_date,
                "raw_score": float(composite_score[j]),
            })

        if i % 63 == 0:
            logger.info(
                f"[{test_date.date()}] selected-weighted 예측 완료: "
                f"{len(test_data)} 종목 (model={model_type})"
            )

    score_df = pd.DataFrame(score_rows)
    weights_df = pd.DataFrame(weight_rows)
    logger.info(
        f"Selected weighted Walk-Forward 완료: {len(score_df):,} rows, "
        f"{score_df['date'].nunique() if not score_df.empty else 0} 날짜"
    )
    return score_df, weights_df


def standardize_score_by_permno(score_df: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    raw_score를 종목별 과거 rolling z-score로 변환한다.
    t시점 score 표준화에는 t 이전 raw_score만 사용한다.
    """
    out = score_df.copy()
    if window <= 0:
        out["score"] = out["raw_score"]
        return out

    out = out.sort_values(["permno", "date"]).reset_index(drop=True)
    grouped = out.groupby("permno")["raw_score"]
    mu = grouped.transform(lambda x: x.shift(1).rolling(window, min_periods=max(21, window // 4)).mean())
    sigma = grouped.transform(lambda x: x.shift(1).rolling(window, min_periods=max(21, window // 4)).std())
    out["score"] = np.where(sigma > 0, (out["raw_score"] - mu) / sigma, np.nan)
    before = len(out)
    out = out.dropna(subset=["score"]).reset_index(drop=True)
    logger.info(
        f"ML score 표준화 완료: rolling_z_window={window}, "
        f"{len(out):,}/{before:,} rows 유지"
    )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    out_dir = OUTPUT_DIR / "phase3" / "ml_model"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 시그널 로드 ────────────────────────────────────────────────────────
    # plan.md: 56개 전부 앙상블 feature로 투입 → all_signals.parquet 사용
    # validated_signals.parquet도 all signals와 동일하지만 all_signals를 우선
    all_sig_path   = CACHE_DIR / "signals" / "all_signals.parquet"
    validated_path = CACHE_DIR / "signals" / "validated_signals.parquet"

    if all_sig_path.exists():
        sig_path = all_sig_path
        if FEATURE_MODE == "selected-weighted":
            logger.info(f"전체 시그널 파일 로드 후 selected feature만 사용: {sig_path}")
        else:
            logger.info(f"전체 시그널 사용 (plan.md: 56개 전부 앙상블 투입): {sig_path}")
    elif validated_path.exists():
        sig_path = validated_path
        logger.info(f"validated_signals 사용 (all_signals 없음): {sig_path}")
    else:
        raise FileNotFoundError(
            "시그널 파일 없음. step10 먼저 실행:\n"
            "  uv run python scripts/step10_compute_signals.py"
        )

    signals_raw = pd.read_parquet(sig_path)
    signals_raw["date"] = pd.to_datetime(signals_raw["date"])

    # (permno, date) MultiIndex 복원
    if "permno" in signals_raw.columns and "date" in signals_raw.columns:
        signals_df = signals_raw.set_index(["permno", "date"])
    else:
        signals_df = signals_raw

    feat_cols = [c for c in signals_df.columns]
    logger.info(f"시그널 {len(feat_cols)}개 feature 사용 가능")

    # ── CRSP 로드 (목표변수) ──────────────────────────────────────────────
    from IVT.models.data_loader import LocalDataLoader
    loader = LocalDataLoader()
    crsp_df = loader.load_crsp_daily(start_year, end_year)
    benchmark_df = load_sp500_return()
    target_df = build_target(crsp_df, benchmark_df=benchmark_df, hold_days=HOLD_DAYS)
    logger.info(f"목표변수: {len(target_df):,} rows (fwd_{HOLD_DAYS}d excess return)")

    # ── Walk-Forward 학습 ─────────────────────────────────────────────────
    use_en   = not args.lgbm_only
    use_lgbm = not args.en_only
    weights_df = pd.DataFrame()
    selected_df = pd.DataFrame()

    if FEATURE_MODE == "selected-weighted":
        selected_df = load_selected_features(args.selected_features, TOP_K)
        selected_cols = [c for c in selected_df["signal_col"].tolist() if c in signals_df.columns]
        if not selected_cols:
            raise ValueError("signals_df에 존재하는 selected feature가 없습니다.")
        engineered_df = build_threshold_aware_features(signals_df, selected_df)
        score_df, weights_df = walk_forward_train_selected_weighted(
            features_df=engineered_df,
            target_df=target_df,
            train_window=TRAIN_WINDOW,
            refit_freq=REFIT_FREQ,
            embargo_days=HOLD_DAYS,
            model_type=WEIGHTED_MODEL,
        )
        use_en = WEIGHTED_MODEL == "elasticnet"
        use_lgbm = False
    else:
        score_df = walk_forward_train(
            signals_df=signals_df,
            target_df=target_df,
            train_window=TRAIN_WINDOW,
            refit_freq=REFIT_FREQ,
            embargo_days=HOLD_DAYS,
            use_en=use_en,
            use_lgbm=use_lgbm,
        )

    if score_df.empty:
        logger.error("Composite score 산출 실패.")
        return

    score_df = standardize_score_by_permno(score_df, SCORE_Z_WINDOW)
    if score_df.empty:
        logger.error("표준화 후 Composite score 산출 실패.")
        return
    score_df = score_df[["permno", "date", "score", "raw_score"]]

    # ── 저장 ─────────────────────────────────────────────────────────────
    output_name = args.output_name
    if not output_name:
        output_name = "composite_score_selected_weighted" if FEATURE_MODE == "selected-weighted" else "composite_score"
    output_name = Path(output_name).stem

    score_dir = CACHE_DIR / "signals"
    score_dir.mkdir(parents=True, exist_ok=True)
    score_path = CACHE_DIR / "signals" / f"{output_name}.parquet"
    tmp_path   = CACHE_DIR / "signals" / f"{output_name}.tmp.parquet"
    score_df.to_parquet(tmp_path, index=False)
    tmp_path.replace(score_path)
    logger.info(f"Composite score 저장: {score_path}")

    if FEATURE_MODE == "selected-weighted":
        compat_path = CACHE_DIR / "signals" / "composite_score.parquet"
        compat_tmp = CACHE_DIR / "signals" / "composite_score.tmp.parquet"
        score_df.to_parquet(compat_tmp, index=False)
        compat_tmp.replace(compat_path)
        logger.info(f"step12 호환 score 저장: {compat_path}")

        selected_out = out_dir / "selected_features_used.csv"
        selected_df.to_csv(selected_out, index=False)
        if not weights_df.empty:
            weights_path = out_dir / "selected_weighted_feature_weights.csv"
            weights_df.to_csv(weights_path, index=False)
            logger.info(f"feature weights 저장: {weights_path}")

    # 통계
    stats = {
        "n_rows":        len(score_df),
        "n_permnos":     score_df["permno"].nunique(),
        "n_dates":       score_df["date"].nunique(),
        "score_mean":    score_df["score"].mean(),
        "score_std":     score_df["score"].std(),
        "raw_score_mean": score_df["raw_score"].mean(),
        "raw_score_std":  score_df["raw_score"].std(),
        "train_window":  TRAIN_WINDOW,
        "refit_freq":    REFIT_FREQ,
        "hold_days":     HOLD_DAYS,
        "embargo_days":  HOLD_DAYS,
        "score_z_window": SCORE_Z_WINDOW,
        "feature_mode":   FEATURE_MODE,
        "top_k":          TOP_K if FEATURE_MODE == "selected-weighted" else np.nan,
        "weighted_model": WEIGHTED_MODEL if FEATURE_MODE == "selected-weighted" else "",
        "output_name":    output_name,
        "use_en":        use_en,
        "use_lgbm":      use_lgbm,
    }
    pd.DataFrame([stats]).to_csv(out_dir / f"{STEP_NAME}_stats.csv", index=False)

    # 캐시
    scripts_cache = CACHE_DIR / "scripts"
    scripts_cache.mkdir(parents=True, exist_ok=True)
    score_df.to_parquet(scripts_cache / f"{STEP_NAME}.parquet", index=False)
    if FEATURE_MODE == "selected-weighted":
        score_df.to_parquet(scripts_cache / f"{STEP_NAME}_selected_weighted.parquet", index=False)

    logger.info(
        f"[{STEP_NAME}] 완료 | "
        f"{len(score_df):,} rows, "
        f"score mean={stats['score_mean']:.4f}, std={stats['score_std']:.4f}"
    )


if __name__ == "__main__":
    main()
