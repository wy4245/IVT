"""
Ken French 라이브러리에서 FF3/FF5 팩터 다운로드.
models 계층: 외부 리소스 접근 전용.
"""
from pathlib import Path
import pandas as pd
import numpy as np

from configs.paths import CACHE_DIR


FACTOR_CACHE = CACHE_DIR / "factors"
FF3_DAILY_FILE = FACTOR_CACHE / "ff3_daily.parquet"
FF3_WEEKLY_FILE = FACTOR_CACHE / "ff3_weekly.parquet"


def download_ff3_daily(force: bool = False) -> pd.DataFrame:
    """
    Ken French 라이브러리에서 FF3 일별 팩터 다운로드.
    캐시가 존재하면 로드, 없으면 다운로드 후 저장.
    """
    if FF3_DAILY_FILE.exists() and not force:
        return pd.read_parquet(FF3_DAILY_FILE)

    try:
        import pandas_datareader.data as web
        ff3 = web.DataReader(
            "F-F_Research_Data_Factors_daily", "famafrench", start="1996-01-01"
        )
        df = ff3[0]  # 첫 번째 테이블
    except Exception:
        # pandas_datareader 없으면 직접 다운로드
        url = (
            "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
            "ftp/F-F_Research_Data_Factors_daily_CSV.zip"
        )
        import io, zipfile, requests
        resp = requests.get(url, timeout=60)
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            csv_name = [n for n in z.namelist() if n.endswith(".CSV") or n.endswith(".csv")][0]
            with z.open(csv_name) as f:
                lines = f.read().decode("utf-8").splitlines()

        # 헤더 찾기
        start_idx = None
        for i, line in enumerate(lines):
            if line.strip().startswith("Mkt-RF"):
                start_idx = i
                break
            parts = line.strip().split(",")
            if len(parts) >= 4 and parts[0].strip().isdigit():
                if start_idx is None:
                    start_idx = i
                    break

        if start_idx is None:
            # 첫 번째 숫자로 시작하는 줄 찾기
            for i, line in enumerate(lines):
                parts = line.strip().split(",")
                if len(parts) >= 4 and len(parts[0].strip()) == 8:
                    start_idx = i
                    break

        data_lines = []
        for line in lines[start_idx:]:
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            date_str = parts[0].strip()
            if not date_str.isdigit() or len(date_str) != 8:
                continue
            try:
                vals = [float(x.strip()) for x in parts[1:5]]
                data_lines.append([date_str] + vals)
            except ValueError:
                continue

        df = pd.DataFrame(data_lines, columns=["date", "Mkt-RF", "SMB", "HML", "RF"])
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
        df = df.set_index("date")
        # 퍼센트 → 소수
        for col in ["Mkt-RF", "SMB", "HML", "RF"]:
            df[col] = df[col] / 100.0

    # 표준 컬럼명
    df = df.rename(columns={"Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml", "RF": "rf"})
    if "rf" not in df.columns and "RF" in df.columns:
        df = df.rename(columns={"RF": "rf"})
    df.index.name = "date"

    FACTOR_CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FF3_DAILY_FILE)
    return df


def compute_weekly_ff3(
    daily_ff3: pd.DataFrame = None,
    week_windows: pd.DataFrame = None,
    force: bool = False,
) -> pd.DataFrame:
    """
    FF3 일별 팩터를 주별로 복리 합산.

    week_windows가 제공되면 포트폴리오 수익률과 동일한 수~수 윈도우 사용.
    제공되지 않으면 assign_week_end_tuesday 기반 화~화 합산 (fallback).

    Parameters
    ----------
    week_windows : compute_weekly_return_windows() 결과.
                   columns: week_end_tue, ret_start_date, ret_end_date

    Returns
    -------
    DataFrame indexed by week_end_tue, columns: mkt_rf, smb, hml, rf
    """
    if daily_ff3 is None:
        daily_ff3 = download_ff3_daily()

    factor_cols = ["mkt_rf", "smb", "hml", "rf"]

    # week_windows 제공 시: 포트폴리오와 동일한 수~수 구간으로 합산
    if week_windows is not None:
        df = daily_ff3.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df = df.reset_index()
        df = df.sort_values("date")

        windows = week_windows[["week_end_tue", "ret_start_date", "ret_end_date"]].copy()
        windows = windows.sort_values("ret_start_date")

        # merge_asof: 각 일별 팩터를 해당 윈도우에 매핑
        df = pd.merge_asof(
            df, windows,
            left_on="date", right_on="ret_start_date",
            direction="backward",
        )
        # 포트폴리오 수익률과 동일 구간: (ret_start_date, ret_end_date]
        df = df[
            (df["date"] > df["ret_start_date"])
            & (df["date"] <= df["ret_end_date"])
        ].copy()

        if df.empty:
            return pd.DataFrame(columns=factor_cols)

        # 복리 합산
        parts = []
        for col in factor_cols:
            df[f"_log_{col}"] = np.log1p(df[col])
            w = df.groupby("week_end_tue")[f"_log_{col}"].sum()
            w = np.expm1(w).rename(col)
            parts.append(w)

        weekly = pd.concat(parts, axis=1)
        weekly.index.name = "week_end_tue"
        return weekly

    # fallback: 캐시 또는 화~화 합산
    if FF3_WEEKLY_FILE.exists() and not force:
        if FF3_DAILY_FILE.exists():
            daily_mtime = FF3_DAILY_FILE.stat().st_mtime
            weekly_mtime = FF3_WEEKLY_FILE.stat().st_mtime
            if weekly_mtime >= daily_mtime:
                return pd.read_parquet(FF3_WEEKLY_FILE)
        else:
            return pd.read_parquet(FF3_WEEKLY_FILE)

    from IVT.utils.date_utils import assign_week_end_tuesday

    df = daily_ff3.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df = df.reset_index()
    df["week_end_tue"] = assign_week_end_tuesday(df["date"])

    weekly = df.groupby("week_end_tue")[factor_cols].apply(
        lambda g: pd.Series({
            col: np.prod(1 + g[col].values) - 1 for col in factor_cols
        })
    ).reset_index()

    weekly = weekly.set_index("week_end_tue")
    FACTOR_CACHE.mkdir(parents=True, exist_ok=True)
    weekly.to_parquet(FF3_WEEKLY_FILE)
    return weekly


def load_ff3(freq: str = "W", week_windows: pd.DataFrame = None) -> pd.DataFrame:
    """
    FF3 팩터 로드. freq='W' (주별) 또는 'D' (일별).
    week_windows 제공 시 포트폴리오와 동일한 수~수 윈도우로 합산.
    """
    if freq == "D":
        return download_ff3_daily()
    else:
        return compute_weekly_ff3(week_windows=week_windows)
