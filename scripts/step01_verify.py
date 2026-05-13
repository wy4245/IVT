"""
Step 01 - Data Verification
- 재현 대상: Phase 0 data completeness / quality
- 입력: raw/*.parquet (options, crsp_daily, secid_permno_map, dlret, book_value, ibes_consensus)
- 출력: output/phase1/step01_validation_report.txt, cache/scripts/step01_verify.parquet
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import argparse
import logging
import traceback

import numpy as np
import pandas as pd

from configs.paths import CACHE_DIR, OUTPUT_DIR, RAW_DIR
from configs.params import PRICE_MIN
from configs.periods import START_YEAR, END_YEAR
from IVT.models.data_loader import LocalDataLoader
from IVT.modules.weekly_skew import (
    compute_daily_skew,
    compute_weekly_skew,
    step01_validate_inputs,
    step01_validate_outputs,
)

# ── config ────────────────────────────────────────────────────────
STEP_NAME = "step01_verify"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=START_YEAR)
parser.add_argument("--end",   type=int, default=END_YEAR)
args = parser.parse_args()
start_year, end_year = args.start, args.end

# ── init ──────────────────────────────────────────────────────────
step01_validate_inputs(RAW_DIR)
loader = LocalDataLoader()
report_lines = []

# ── fetch + main ─────────────────────────────────────────────────
report_lines.append("=== Phase 0 Data Verification ===\n")

missing = []
for y in range(start_year, end_year + 1):
    for prefix in ["options", "crsp_daily"]:
        p = RAW_DIR / f"{prefix}_{y}.parquet"
        if not p.exists():
            missing.append(str(p))
for fname in ["secid_permno_map.parquet", "dlret.parquet",
              "book_value.parquet", "ibes_consensus.parquet"]:
    if not (RAW_DIR / fname).exists():
        missing.append(fname)

report_lines.append(f"Missing files: {len(missing)}")
for m in missing:
    report_lines.append(f"  - {m}")

report_lines.append(f"\n=== 연도별 품질 검사 ({start_year}-{end_year}) ===")

mapping       = loader.load_secid_permno_map()
mapped_secids = mapping["secid"].nunique() if "secid" in mapping.columns else 0
all_weekly_skew = []

for y in range(start_year, end_year + 1):
    try:
        opts_y = loader.load_options_with_prices(y, y)
        if opts_y.empty:
            report_lines.append(f"  {y}: 옵션 데이터 없음")
            continue

        n_permnos   = opts_y["permno"].nunique()
        prc5_ratio  = (opts_y["prc_abs"] > PRICE_MIN).mean() if "prc_abs" in opts_y.columns else float("nan")

        daily_skew_y  = compute_daily_skew(opts_y)
        daily_count   = daily_skew_y.groupby("date")["permno"].nunique().mean() if not daily_skew_y.empty else 0

        weekly_skew_y = compute_weekly_skew(daily_skew_y)
        weekly_count  = weekly_skew_y.groupby("week_end_tue")["permno"].nunique().mean() if not weekly_skew_y.empty else 0
        all_weekly_skew.append(weekly_skew_y)

        raw_y          = loader.load_options_raw(y, y)
        total_secids_y = raw_y["secid"].nunique() if not raw_y.empty else 0
        coverage_y     = min(1.0, mapped_secids / total_secids_y) if total_secids_y > 0 else 0

        crsp_y         = loader.load_crsp_daily(y, y)
        ret_missing_y  = crsp_y["ret"].isna().mean() if not crsp_y.empty else float("nan")

        moneyness_info = ""
        if "moneyness" in opts_y.columns:
            med     = opts_y["moneyness"].median()
            outlier = ((opts_y["moneyness"] < 0.5) | (opts_y["moneyness"] > 2.0)).mean()
            moneyness_info = f", moneyness_med={med:.3f}, outlier={outlier:.3f}"

        report_lines.append(
            f"  {y}: {n_permnos} permnos, prc5={prc5_ratio:.3f}, "
            f"daily_skew={daily_count:.0f}, weekly_skew={weekly_count:.0f}, "
            f"coverage={coverage_y:.3f}, ret_missing={ret_missing_y:.3f}{moneyness_info}"
        )
    except Exception as ey:
        report_lines.append(f"  {y}: 오류 ({ey})")

try:
    report_lines.append(f"\n=== 전체 기간 집계 ({start_year}-{end_year}) ===")

    try:
        dlret = loader.load_dlret()
        report_lines.append(f"dlret records: {len(dlret):,}")
        if "dlstcd" in dlret.columns:
            report_lines.append("dlstcd distribution:")
            for code_range, label in [
                (range(200, 300), "200s (merger)"),
                (range(500, 600), "500s (bankruptcy)"),
            ]:
                count = dlret["dlstcd"].isin(code_range).sum()
                report_lines.append(f"  {label}: {count}")
    except Exception as e:
        report_lines.append(f"dlret load error: {e}")

    if "secid" in mapping.columns and "permno" in mapping.columns:
        dup_count = mapping.duplicated(subset=["secid", "permno"]).sum()
        report_lines.append(f"secid-permno duplicate rows: {dup_count}")

    if all_weekly_skew:
        weekly_all   = pd.concat(all_weekly_skew, ignore_index=True)
        weeks        = sorted(weekly_all["week_end_tue"].unique())
        prev_permnos = set()
        entries, exits = [], []
        for w in weeks:
            cur = set(weekly_all.loc[weekly_all["week_end_tue"] == w, "permno"])
            if prev_permnos:
                entries.append(len(cur - prev_permnos))
                exits.append(len(prev_permnos - cur))
            prev_permnos = cur
        if entries:
            report_lines.append(f"Weekly new entries (avg): {np.mean(entries):.1f}")
            report_lines.append(f"Weekly exits (avg): {np.mean(exits):.1f}")

except Exception as e:
    report_lines.append(f"\n집계 통계 오류: {e}")
    report_lines.append(traceback.format_exc())

(OUTPUT_DIR / "phase1").mkdir(parents=True, exist_ok=True)
report_text = "\n".join(report_lines)
(OUTPUT_DIR / "phase1" / "step01_validation_report.txt").write_text(report_text, encoding="utf-8")
logger.info(f"Validation report saved: {OUTPUT_DIR / 'phase1' / 'step01_validation_report.txt'}")
logger.info(report_text)

(CACHE_DIR / "scripts").mkdir(parents=True, exist_ok=True)
pd.DataFrame({"report": [report_text]}).to_parquet(CACHE_DIR / "scripts" / f"{STEP_NAME}.parquet")

step01_validate_outputs(OUTPUT_DIR)
