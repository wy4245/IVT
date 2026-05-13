"""
Unified data fetch pipeline.

Run the whole file:
  python scripts/data_fetch.py

Run selected sections:
  python scripts/data_fetch.py --only vix reference validate

In VS Code Python Interactive, run the bootstrap cell first, then run any
individual # %% section with Shift+Enter.
"""

# %% [0] Bootstrap / Config
from __future__ import annotations

import argparse
import io
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from configs.paths import RAW_DIR, CACHE_DIR, PROJECT_DIR
from configs.periods import START_YEAR, END_YEAR
from IVT.models.ff_loader import download_ff3_daily, compute_weekly_ff3
from IVT.models.wrds_fetcher import WRDSFetcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("data_fetch")

parser = argparse.ArgumentParser(description="Unified IVT data fetch pipeline")
parser.add_argument("--start-year", type=int, default=START_YEAR)
parser.add_argument("--end-year", type=int, default=END_YEAR)
parser.add_argument("--username", type=str, default=None)
parser.add_argument("--force", action="store_true")
parser.add_argument("--skip-ibes", action="store_true")
parser.add_argument(
    "--only",
    nargs="+",
    choices=[
        "inventory", "secid_permno", "options", "volume_oi", "vsurfd", "crsp",
        "dlret", "book_value", "ibes", "reference", "sp500", "ticker_list",
        "vix", "ff3", "validate",
    ],
    help="Run only selected sections. Omit to run every section.",
)
parser.add_argument(
    "--force-corrupt-refetch",
    action="store_true",
    help="When validation detects corrupt parquet, delete it before refetching.",
)
args, _unknown = parser.parse_known_args()

START = args.start_year
END = args.end_year
WRDS_USERNAME = args.username or os.environ.get("WRDS_USERNAME")
FORCE = args.force
SKIP_IBES = args.skip_ibes
FORCE_CORRUPT_REFETCH = args.force_corrupt_refetch
SECTION_FILTER = set(args.only) if args.only else None
REFERENCE_DIR = PROJECT_DIR / "data" / "reference"


def should_run(*names: str) -> bool:
    return SECTION_FILTER is None or any(name in SECTION_FILTER for name in names)


def make_fetcher() -> WRDSFetcher:
    return WRDSFetcher(raw_dir=RAW_DIR, wrds_username=WRDS_USERNAME)


def run_wrds(label: str, fn):
    fetcher = make_fetcher()
    try:
        logger.info("[%s] start", label)
        result = fn(fetcher)
        logger.info("[%s] done", label)
        return result
    finally:
        fetcher.close()


def parquet_readable(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    try:
        pq.ParquetFile(path).metadata
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def expected_raw_files(start_year: int, end_year: int) -> list[Path]:
    files: list[Path] = []
    for prefix in ["options", "option_volume_oi", "vsurfd", "crsp_daily"]:
        files.extend(RAW_DIR / f"{prefix}_{year}.parquet" for year in range(start_year, end_year + 1))
    files.extend(
        RAW_DIR / name
        for name in [
            "secid_permno_map.parquet",
            "dlret.parquet",
            "book_value.parquet",
            "ibes_consensus.parquet",
            "ibes_crsp_link.parquet",
            "sp500_membership.parquet",
            "sp500_return.parquet",
            "ticker_list.parquet",
        ]
    )
    return files


def expected_reference_files() -> list[Path]:
    return [
        REFERENCE_DIR / "sp500_list.csv",
        REFERENCE_DIR / "sp500_return.csv",
        REFERENCE_DIR / "ticker_list.xlsx",
    ]


def detect_corrupt_parquets(paths: list[Path]) -> list[tuple[Path, str]]:
    bad: list[tuple[Path, str]] = []
    for path in paths:
        if path.suffix != ".parquet" or not path.exists():
            continue
        ok, msg = parquet_readable(path)
        if not ok:
            bad.append((path, msg))
    return bad


def remove_corrupt_files(paths: list[Path]) -> None:
    resolved_raw = RAW_DIR.resolve()
    resolved_cache = CACHE_DIR.resolve()
    for path in paths:
        resolved = path.resolve()
        if resolved_raw not in resolved.parents and resolved_cache not in resolved.parents:
            raise RuntimeError(f"Refusing to remove file outside data roots: {path}")
        logger.warning("Removing corrupt parquet before refetch: %s", path)
        path.unlink()


logger.info("Data fetch config: %s-%s raw=%s cache=%s force=%s", START, END, RAW_DIR, CACHE_DIR, FORCE)


# %% [1] Inventory / Integrity Check
def run_inventory() -> dict[str, object]:
    raw_files = expected_raw_files(START, END)
    ref_files = expected_reference_files()
    cache_files = [CACHE_DIR / "vix.parquet", CACHE_DIR / "factors" / "ff3_daily.parquet"]

    missing = [p for p in raw_files + ref_files + cache_files if not p.exists()]
    corrupt = detect_corrupt_parquets(raw_files + cache_files)

    logger.info("Inventory: expected=%d missing=%d corrupt=%d", len(raw_files) + len(ref_files) + len(cache_files), len(missing), len(corrupt))
    for path in missing[:50]:
        logger.warning("Missing: %s", path)
    if len(missing) > 50:
        logger.warning("Missing list truncated: %d more", len(missing) - 50)
    for path, msg in corrupt:
        logger.warning("Corrupt: %s (%s)", path, msg)

    if corrupt and FORCE_CORRUPT_REFETCH:
        remove_corrupt_files([path for path, _msg in corrupt])

    return {"missing": missing, "corrupt": corrupt}


if should_run("inventory"):
    INVENTORY = run_inventory()


# %% [2] WRDS: OptionMetrics-CRSP secid-permno map
if should_run("secid_permno"):
    run_wrds("secid_permno", lambda f: f.fetch_secid_permno_map(force=FORCE))


# %% [3] WRDS: OptionMetrics options
if should_run("options"):
    run_wrds("options", lambda f: f.fetch_options_years(START, END, force=FORCE))


# %% [4] WRDS: OptionMetrics volume / OI
if should_run("volume_oi"):
    run_wrds("volume_oi", lambda f: f.fetch_option_volume_oi_years(START, END, force=FORCE))


# %% [5] WRDS: OptionMetrics vsurfd
if should_run("vsurfd"):
    run_wrds("vsurfd", lambda f: f.fetch_vsurfd_years(START, END, force=FORCE))


# %% [6] WRDS: CRSP daily stock data
if should_run("crsp"):
    def _fetch_crsp(fetcher: WRDSFetcher):
        try:
            permnos = fetcher.get_universe_permnos()
            logger.info("Universe permnos: %d", len(permnos))
        except FileNotFoundError:
            logger.warning("secid_permno_map missing; fetching all CRSP dsf rows")
            permnos = None
        return fetcher.fetch_crsp_daily_years(START, END, permnos=permnos, force=FORCE)

    run_wrds("crsp", _fetch_crsp)


# %% [7] WRDS: CRSP delisting returns
if should_run("dlret"):
    run_wrds("dlret", lambda f: f.fetch_dlret(force=FORCE))


# %% [8] WRDS: Compustat book value
if should_run("book_value"):
    run_wrds("book_value", lambda f: f.fetch_book_value(start_year=START, force=FORCE))


# %% [9] WRDS: IBES consensus and IBES-CRSP link
if should_run("ibes") and not SKIP_IBES:
    def _fetch_ibes(fetcher: WRDSFetcher):
        fetcher.fetch_ibes_consensus(start_year=START, force=FORCE)
        return fetcher.fetch_ibes_crsp_link(force=FORCE)

    run_wrds("ibes", _fetch_ibes)


# %% [10] WRDS: S&P500 PIT membership, benchmark returns, and ticker identifiers
if should_run("reference", "sp500", "ticker_list"):
    def _fetch_reference(fetcher: WRDSFetcher):
        outputs = []
        if should_run("reference", "sp500"):
            outputs.append(fetcher.fetch_sp500_membership(force=FORCE))
            outputs.append(fetcher.fetch_sp500_returns(start_year=START, end_year=END, force=FORCE))
        if should_run("reference", "ticker_list"):
            outputs.append(fetcher.fetch_ticker_list(force=FORCE))
        return outputs

    run_wrds("reference", _fetch_reference)


# %% [11] FRED: VIX
def fetch_vix(start_year: int = START, end_year: int = END, force: bool = FORCE) -> Path:
    out = CACHE_DIR / "vix.parquet"
    if out.exists() and not force:
        logger.info("VIX: skip (exists)")
        return out

    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id=VIXCLS&observation_start={start_year}-01-01&observation_end={end_year}-12-31"
    )
    logger.info("VIX: downloading FRED VIXCLS %s-%s", start_year, end_year)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = ["date", "vix"]
    df["date"] = pd.to_datetime(df["date"])
    df["vix"] = pd.to_numeric(df["vix"], errors="coerce")
    df = df.dropna(subset=["vix"]).sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError("VIX download produced an empty DataFrame")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    logger.info("VIX: saved %s rows=%d range=%s~%s", out, len(df), df["date"].min().date(), df["date"].max().date())
    return out


if should_run("vix"):
    fetch_vix()


# %% [12] Ken French: FF3 factors
if should_run("ff3"):
    logger.info("FF3: downloading/loading daily factors")
    ff3_daily = download_ff3_daily(force=FORCE)
    ff3_weekly = compute_weekly_ff3(daily_ff3=ff3_daily, force=FORCE)
    logger.info("FF3: daily=%d weekly=%d", len(ff3_daily), len(ff3_weekly))


# %% [13] Final Validation
def run_final_validation() -> pd.DataFrame:
    records = []
    all_files = expected_raw_files(START, END) + expected_reference_files() + [
        CACHE_DIR / "vix.parquet",
        CACHE_DIR / "factors" / "ff3_daily.parquet",
    ]

    for path in all_files:
        rec = {"path": str(path), "exists": path.exists(), "readable": False, "rows": None, "min_date": None, "max_date": None, "error": None}
        if not path.exists():
            rec["error"] = "missing"
            records.append(rec)
            continue
        try:
            if path.suffix == ".parquet":
                pf = pq.ParquetFile(path)
                rec["readable"] = True
                rec["rows"] = pf.metadata.num_rows
                if rec["rows"] == 0:
                    rec["error"] = "empty parquet"
                cols = set(pf.schema_arrow.names)
                date_col = next((c for c in ["date", "start", "ending", "namedt", "nameendt"] if c in cols), None)
                if date_col is not None:
                    try:
                        import duckdb

                        sql_path = str(path).replace("\\", "/")
                        mn, mx = duckdb.connect().execute(
                            f"SELECT MIN({date_col}), MAX({date_col}) FROM read_parquet('{sql_path}')"
                        ).fetchone()
                        rec["min_date"] = mn
                        rec["max_date"] = mx
                    except Exception as exc:
                        rec["error"] = f"date_range_failed: {type(exc).__name__}: {exc}"
                records.append(rec)
                continue
            elif path.suffix == ".csv":
                df = pd.read_csv(path)
            elif path.suffix == ".xlsx":
                df = pd.read_excel(path)
            else:
                df = pd.DataFrame()
            rec["readable"] = True
            rec["rows"] = len(df)
            date_cols = [c for c in df.columns if c.lower() in ("date", "start", "ending", "namedt", "nameendt")]
            if date_cols:
                date = pd.to_datetime(df[date_cols[0]], errors="coerce")
                rec["min_date"] = date.min()
                rec["max_date"] = date.max()
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        records.append(rec)

    report = pd.DataFrame(records)
    out_dir = PROJECT_DIR / "data" / "result" / "fetch"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "data_fetch_validation.csv"
    report.to_csv(out, index=False)

    bad = report[(~report["exists"]) | (~report["readable"]) | (report["rows"] == 0)]
    logger.info("Validation saved: %s", out)
    logger.info("Validation: files=%d bad=%d", len(report), len(bad))
    if not bad.empty:
        logger.warning("Validation failures:\n%s", bad[["path", "error"]].to_string(index=False))
    return report


if should_run("validate"):
    VALIDATION_REPORT = run_final_validation()
