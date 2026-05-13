"""
Phase 2 Step: RNSKEW 비교 분석 — 논문 Table 6 재현
- Bakshi, Kapadia, Madan (2003) 방식 RNSKEW 계산 (vsurfd 기반 근사)
- SKEW vs RNSKEW vs HSKEW 동시 FM 회귀
- 논문 결과: SKEW만 유의, RNSKEW는 유의하지 않음

RNSKEW 근사:
  RNSKEW = IV(delta=0.20 put, 30일) - IV(delta=0.50 call, 30일)
  이 방식은 보간된 변동성 표면(vsurfd)에서 표준화된 위험중립 비대칭을 포착.

입력:
    raw/vsurfd_{year}.parquet (via load_vsurfd)
    cache/skew/weekly_skew_all.parquet
    cache/controls/controls_all.parquet
    CRSP daily (via DataLoader)
출력:
    cache/skew/weekly_rnskew_all.parquet
    output/phase2/rnskew_fm_{period}.csv        ← Table 6 재현
    output/phase2/rnskew_vs_skew_{period}.csv   ← SKEW vs RNSKEW vs HSKEW
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import argparse
import logging

import pandas as pd

from configs.paths import CACHE_DIR, OUTPUT_DIR
from configs.params import NW_LAG_DEFAULT
from configs.periods import START_YEAR, END_YEAR, PAPER_START, PAPER_END
from IVT.models.data_loader import LocalDataLoader
from IVT.modules.weekly_skew import compute_rnskew, compute_weekly_rnskew
from IVT.modules.fama_macbeth import run_fama_macbeth, CONTROL_COLS
from IVT.utils.date_utils import compute_weekly_return_windows, build_weekly_ret_from_daily

# ── config ────────────────────────────────────────────────────────
STEP_NAME = "step_phase2_rnskew"
RNSKEW_DAYS = 30  # 30일 만기 기준

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
args = parser.parse_args()
start_year, end_year = args.start, args.end

# ── init ──────────────────────────────────────────────────────────
skew_path = CACHE_DIR / "skew" / "weekly_skew_all.parquet"
if not skew_path.exists():
    raise FileNotFoundError(f"Weekly SKEW 파일 없음: {skew_path}  (step02 먼저 실행)")

loader = LocalDataLoader()
skew_dir = CACHE_DIR / "skew"
out_dir  = OUTPUT_DIR / "phase2"
out_dir.mkdir(parents=True, exist_ok=True)

# ── fetch: vsurfd 로드 + RNSKEW 계산 ─────────────────────────────
try:
    vsurfd = loader.load_vsurfd(
        start_year, end_year,
        delta_values=[0.20, 0.50],
        days_values=[RNSKEW_DAYS, 60],
    )
    logger.info(f"vsurfd 로드 완료: {len(vsurfd):,} rows")
except Exception as e:
    logger.error(
        f"vsurfd 로드 실패: {e}\n"
        "vsurfd_{year}.parquet 파일이 $RAW_DIR에 있는지 확인하세요.\n"
        "Phase 0에서 vsurfd 수집: optionm.vsurfd{{YYYY}}, delta IN (0.20, 0.50), days IN (30,60,91)"
    )
    sys.exit(1)

if vsurfd.empty:
    logger.error("vsurfd 데이터 비어 있음 — RNSKEW 계산 불가")
    sys.exit(1)

daily_rnskew = compute_rnskew(vsurfd, days=RNSKEW_DAYS)
weekly_rnskew = compute_weekly_rnskew(daily_rnskew)

tmp = skew_dir / "weekly_rnskew_all.parquet.tmp"
weekly_rnskew.to_parquet(tmp, index=False)
tmp.replace(skew_dir / "weekly_rnskew_all.parquet")
logger.info(f"weekly_rnskew_all.parquet 저장 완료: {len(weekly_rnskew):,} rows")

# ── fetch: SKEW, 수익률, controls ─────────────────────────────────
weekly_skew = pd.read_parquet(skew_path)
weekly_skew["week_end_tue"] = pd.to_datetime(weekly_skew["week_end_tue"])

trading_days   = pd.DatetimeIndex(sorted(loader.load_trading_days(start_year, end_year)))
windows        = compute_weekly_return_windows(trading_days)
crsp_daily_ret = loader.load_crsp_for_weekly_ret(start_year, end_year)
weekly_ret     = build_weekly_ret_from_daily(crsp_daily_ret, windows)

ctrl_path = CACHE_DIR / "controls" / "controls_all.parquet"
if ctrl_path.exists():
    controls = pd.read_parquet(ctrl_path)
    controls["week_end_tue"] = pd.to_datetime(controls["week_end_tue"])
else:
    controls = None
    logger.warning("Controls 파일 없음 — HSKEW 통제변수 제외")

# ── main: 패널 구축 (SKEW + RNSKEW + 수익률 + controls) ───────────
weekly_rnskew["week_end_tue"] = pd.to_datetime(weekly_rnskew["week_end_tue"])

panel = (
    weekly_skew[["permno", "week_end_tue", "skew_weekly"]]
    .merge(
        weekly_rnskew[["permno", "week_end_tue", "rnskew_weekly"]],
        on=["permno", "week_end_tue"], how="inner",
    )
    .merge(
        weekly_ret[["permno", "week_end_tue", "ret_weekly"]],
        on=["permno", "week_end_tue"], how="inner",
    )
)
if controls is not None:
    panel = panel.merge(controls, on=["permno", "week_end_tue"], how="left")

logger.info(f"RNSKEW 비교 패널: {len(panel):,} rows")

for period_name, yr_start, yr_end in [
    ("paper", PAPER_START, PAPER_END),
    ("full",  start_year,  end_year),
]:
    sub = panel[
        (panel["week_end_tue"].dt.year >= yr_start)
        & (panel["week_end_tue"].dt.year <= yr_end)
    ].copy()
    if sub.empty:
        logger.warning(f"{period_name}: 데이터 없음")
        continue

    logger.info(f"\n{'='*60}\nPeriod: {period_name} ({yr_start}-{yr_end})\n{'='*60}")

    avail_ctrl = [c for c in CONTROL_COLS if c in sub.columns]
    fm_rows = []

    # ── Reg 1: SKEW + controls ────────────────────────────────────
    reg_skew = run_fama_macbeth(sub, y_col="ret_weekly", signal_col="skew_weekly",
                                control_cols=avail_ctrl, nw_lag=NW_LAG_DEFAULT)
    if not reg_skew["summary"].empty:
        for var in ["skew_weekly"] + avail_ctrl[:3]:
            if var in reg_skew["summary"].index:
                r = reg_skew["summary"].loc[var]
                fm_rows.append({
                    "regression": "SKEW_only",
                    "variable": var, "coef": r["mean"], "t_stat": r["t_stat"],
                })
        skew_r = reg_skew["summary"].loc["skew_weekly"] if "skew_weekly" in reg_skew["summary"].index else None
        if skew_r is not None:
            logger.info(f"  SKEW+controls: SKEW coef={skew_r['mean']:.4f}, t={skew_r['t_stat']:.2f}")

    # ── Reg 2: RNSKEW + controls ──────────────────────────────────
    reg_rn = run_fama_macbeth(sub, y_col="ret_weekly", signal_col="rnskew_weekly",
                              control_cols=avail_ctrl, nw_lag=NW_LAG_DEFAULT)
    if not reg_rn["summary"].empty and "rnskew_weekly" in reg_rn["summary"].index:
        rn_r = reg_rn["summary"].loc["rnskew_weekly"]
        fm_rows.append({
            "regression": "RNSKEW_only",
            "variable": "rnskew_weekly", "coef": rn_r["mean"], "t_stat": rn_r["t_stat"],
        })
        logger.info(f"  RNSKEW+controls: RNSKEW coef={rn_r['mean']:.4f}, t={rn_r['t_stat']:.2f}")

    # ── Reg 3: SKEW + RNSKEW + controls (동시 포함) ───────────────
    sub_ctrl_ext = avail_ctrl + ["rnskew_weekly"]
    reg_both = run_fama_macbeth(sub, y_col="ret_weekly", signal_col="skew_weekly",
                                control_cols=sub_ctrl_ext, nw_lag=NW_LAG_DEFAULT)
    if not reg_both["summary"].empty:
        for var in ["skew_weekly", "rnskew_weekly"]:
            if var in reg_both["summary"].index:
                r = reg_both["summary"].loc[var]
                fm_rows.append({
                    "regression": "SKEW_RNSKEW_joint",
                    "variable": var, "coef": r["mean"], "t_stat": r["t_stat"],
                })
        s_r = reg_both["summary"].loc["skew_weekly"] if "skew_weekly" in reg_both["summary"].index else None
        rn_r = reg_both["summary"].loc["rnskew_weekly"] if "rnskew_weekly" in reg_both["summary"].index else None
        if s_r is not None and rn_r is not None:
            logger.info(
                f"  Joint: SKEW coef={s_r['mean']:.4f} (t={s_r['t_stat']:.2f}), "
                f"RNSKEW coef={rn_r['mean']:.4f} (t={rn_r['t_stat']:.2f})"
            )

    if period_name == "paper" and fm_rows:
        logger.info("\n=== Validation vs Table 6 ===")
        logger.info("  논문 결과: SKEW만 유의, RNSKEW는 유의하지 않음")
        for r in fm_rows:
            if r["regression"] == "SKEW_RNSKEW_joint":
                logger.info(
                    f"  Joint {r['variable']}: coef={r['coef']:.4f}, t={r['t_stat']:.2f}"
                    + (" (유의)" if abs(r["t_stat"]) > 1.96 else " (비유의)")
                )

    if fm_rows:
        pd.DataFrame(fm_rows).to_csv(out_dir / f"rnskew_fm_{period_name}.csv", index=False)
        logger.info(f"[Phase2] RNSKEW FM 저장: {out_dir / f'rnskew_fm_{period_name}.csv'}")

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
pd.DataFrame([{
    "n_rnskew_rows": len(weekly_rnskew),
    "n_panel_rows": len(panel),
    "permnos": panel["permno"].nunique(),
}]).to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet", index=False)
logger.info(f"캐시 저장: {CACHE_DIR / 'scripts' / STEP_NAME}.parquet")
