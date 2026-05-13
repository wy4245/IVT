"""
Step 09 — 일별 SKEW 4종 기반 산출 (Enhanced Index 전략용).
============================================================
SKEW_base, SKEW_VW, VS_base, VS_VW 4종을 일괄 산출하여 저장.

입력:
  RAW_DIR/options_{year}.parquet + crsp_daily_{year}.parquet (LocalDataLoader 경유)
  RAW_DIR/vix.parquet 또는 CACHE_DIR/vix.parquet

출력:
  CACHE_DIR/skew/daily_skew_4bases_{year}.parquet  (연도별)
  CACHE_DIR/skew/daily_skew_4bases_all.parquet     (전체 병합)

실행:
  uv run python scripts/step09_build_daily_skew.py --start 1996 --end 2024
  uv run python scripts/step09_build_daily_skew.py --start 2010 --end 2024 --no-vix
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

import argparse
import logging

import pandas as pd

from configs.paths import CACHE_DIR, OUTPUT_DIR, RAW_DIR
from configs.periods import START_YEAR, END_YEAR
from IVT.models.data_loader import LocalDataLoader
from IVT.modules.daily_skew import build_all_skew_bases

STEP_NAME = "step09_build_daily_skew"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description="Step 09: 4종 SKEW 기반 산출")
parser.add_argument("--start",  type=int, default=START_YEAR)
parser.add_argument("--end",    type=int, default=END_YEAR)
parser.add_argument("--no-vix", action="store_true", help="VS 계산 건너뜀")
args = parser.parse_args()
start_year: int  = args.start
end_year: int    = args.end
use_vix: bool    = not args.no_vix


def load_vix() -> pd.DataFrame:
    for p in [CACHE_DIR / "vix.parquet", RAW_DIR / "vix.parquet"]:
        if p.exists():
            df = pd.read_parquet(p)
            df["date"] = pd.to_datetime(df["date"])
            rename = {c: "vix" for c in df.columns if c.lower() in ("close", "vix", "vixcls")}
            df = df.rename(columns=rename)
            if "vix" not in df.columns:
                df.columns = ["date", "vix"]
            logger.info(f"VIX 로드: {len(df):,} rows ({p})")
            return df[["date", "vix"]]
    logger.warning("VIX 파일 없음 — VS 계산 불가.")
    return pd.DataFrame(columns=["date", "vix"])


def build_4bases_all_years(
    loader: LocalDataLoader,
    vix_df: pd.DataFrame | None,
    start_year: int,
    end_year: int,
    skew_dir: Path,
) -> pd.DataFrame:
    all_frames: list[pd.DataFrame] = []

    for y in range(start_year, end_year + 1):
        logger.info(f"[{y}] 처리 중...")
        out_path = skew_dir / f"daily_skew_4bases_{y}.parquet"

        try:
            opts_y = loader.load_options_with_prices(y, y)
            if opts_y.empty:
                logger.warning(f"[{y}] 옵션 데이터 없음 — 건너뜀.")
                continue

            bases_y = build_all_skew_bases(opts_y, vix_df=vix_df if use_vix else None)
            if bases_y.empty:
                logger.warning(f"[{y}] SKEW 계산 결과 없음 — 건너뜀.")
                continue

            # atomic write
            tmp = skew_dir / f"daily_skew_4bases_{y}.parquet.tmp"
            bases_y.to_parquet(tmp, index=False)
            tmp.replace(out_path)

            cols = [c for c in bases_y.columns if c not in ("permno", "date")]
            logger.info(
                f"  [{y}] {len(bases_y):,} rows, "
                f"{bases_y['permno'].nunique()} 종목, "
                f"bases={cols}"
            )
            all_frames.append(bases_y)

        except Exception as exc:
            logger.warning(f"[{y}] 오류: {exc}")
            continue

    if not all_frames:
        raise RuntimeError(f"[{STEP_NAME}] 유효한 데이터 없음 ({start_year}-{end_year}).")

    return pd.concat(all_frames, ignore_index=True)


def save_stats(df: pd.DataFrame, out_dir: Path) -> None:
    stats = {
        "n_rows":      len(df),
        "n_permnos":   df["permno"].nunique(),
        "n_dates":     df["date"].nunique(),
    }
    for col in ["skew_base", "skew_vw", "vs_base", "vs_vw"]:
        if col in df.columns:
            stats[f"{col}_mean"]    = df[col].mean()
            stats[f"{col}_notnull"] = df[col].notna().sum()

    pd.DataFrame([stats]).to_csv(out_dir / f"{STEP_NAME}_stats.csv", index=False)
    logger.info(f"통계 저장: {out_dir / f'{STEP_NAME}_stats.csv'}")
    logger.info(
        f"전체 {start_year}-{end_year}: "
        f"{stats['n_rows']:,} rows, {stats['n_permnos']} 종목"
    )


def main() -> None:
    skew_dir = CACHE_DIR / "skew"
    skew_dir.mkdir(parents=True, exist_ok=True)

    out_dir = OUTPUT_DIR / "phase3" / "daily_skew"
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = LocalDataLoader()
    vix_df = load_vix() if use_vix else None

    all_df = build_4bases_all_years(loader, vix_df, start_year, end_year, skew_dir)

    # 전체 parquet 저장
    all_path = skew_dir / "daily_skew_4bases_all.parquet"
    tmp_all  = skew_dir / "daily_skew_4bases_all.parquet.tmp"
    all_df.to_parquet(tmp_all, index=False)
    tmp_all.replace(all_path)
    logger.info(f"전체 저장: {all_path}")

    # step10 진입점 캐시
    cache_dir = CACHE_DIR / "scripts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_df.to_parquet(cache_dir / f"{STEP_NAME}.parquet", index=False)

    save_stats(all_df, out_dir)
    logger.info(f"[{STEP_NAME}] 완료.")


if __name__ == "__main__":
    main()
