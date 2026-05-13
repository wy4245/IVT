"""
DuckDB 기반 로컬 parquet 쿼리 — 외장 SSD 데이터 접근 계층.
models 계층: 외부 리소스 접근 전용.
"""
from pathlib import Path
import logging
import duckdb
import numpy as np
import pandas as pd

from configs.paths import RAW_DIR, CACHE_DIR, PROJECT_DIR
from configs.params import (
    MONEYNESS_LO, MONEYNESS_HI,
    PRICE_MIN, IV_MIN, IV_MAX,
    DTM_MIN, DTM_MAX, MID_PRICE_MIN,
)

logger = logging.getLogger(__name__)


class DataLoadError(Exception):
    """외장 SSD 접근 또는 DuckDB I/O 관련 에러."""
    pass


class LocalDataLoader:
    """DuckDB 기반 외장 SSD parquet 쿼리."""

    def __init__(self, raw_dir=None, cache_dir=None, memory_limit: str = "6GB"):
        self.raw = Path(raw_dir or RAW_DIR)
        self.cache = Path(cache_dir or CACHE_DIR)
        self._validate_connection()
        self.con = duckdb.connect()
        self.con.execute(f"SET memory_limit='{memory_limit}'")

    def _validate_connection(self):
        """외장 SSD 연결 및 데이터 무결성 최소 검증."""
        if not self.raw.exists():
            raise DataLoadError(
                f"외장 SSD 미연결 또는 경로 오류: {self.raw}\n"
                f"IVT_RAW_DIR 환경변수가 올바른 외장 SSD를 가리키는지 확인하세요."
            )
        sentinel = self.raw / "secid_permno_map.parquet"
        if not sentinel.exists():
            raise DataLoadError(
                f"데이터 디렉토리에 핵심 파일 누락: {sentinel}"
            )

    def _check_ssd(self):
        """public 메서드 진입 시 SSD 재검증."""
        if not self.raw.exists():
            raise DataLoadError(
                f"외장 SSD 연결 끊김: {self.raw}\n"
                "케이블 연결 및 드라이브 문자를 확인하세요."
            )

    def _query(self, sql: str) -> pd.DataFrame:
        """DuckDB 쿼리 실행 + I/O 에러 래핑."""
        try:
            return self.con.execute(sql).fetchdf()
        except (OSError, IOError) as e:
            raise DataLoadError(
                f"DuckDB I/O 에러 — 외장 SSD 연결 확인 필요.\n원본: {e}"
            ) from e

    def _parquet_path(self, prefix: str, year: int = None) -> str:
        """parquet 파일 경로 (DuckDB SQL용, 슬래시 변환)."""
        if year is not None:
            p = self.raw / f"{prefix}_{year}.parquet"
        else:
            p = self.raw / f"{prefix}.parquet"
        return str(p).replace("\\", "/")

    def _multi_year_parquet(self, prefix: str, start_year: int, end_year: int) -> str:
        """다년도 parquet glob 또는 UNION용 리스트."""
        paths = []
        for y in range(start_year, end_year + 1):
            p = self.raw / f"{prefix}_{y}.parquet"
            if p.exists():
                paths.append(f"'{str(p).replace(chr(92), '/')}'")
        if not paths:
            raise DataLoadError(f"{prefix} parquet 파일 없음 ({start_year}-{end_year})")
        return f"read_parquet([{', '.join(paths)}])"

    # ── 핵심 메서드 ──────────────────────────────────────

    def load_secid_permno_map(self) -> pd.DataFrame:
        """secid → permno PIT 매핑 로드."""
        self._check_ssd()
        path = self._parquet_path("secid_permno_map")
        sql = f"SELECT * FROM read_parquet('{path}')"
        df = self._query(sql)
        for col in ["effect_date", "nameendt"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        return df

    def load_options_raw(self, start_year: int, end_year: int) -> pd.DataFrame:
        """
        옵션 원시 데이터 로드 (Phase 0에서 이미 IV/mid-price/OI/DTM 필터 적용됨).
        """
        self._check_ssd()
        src = self._multi_year_parquet("options", start_year, end_year)
        sql = f"""
            SELECT secid, date, exdate, cp_flag, strike_price,
                   best_bid, best_offer, volume, open_interest,
                   impl_volatility, delta
            FROM {src}
        """
        df = self._query(sql)
        df["date"] = pd.to_datetime(df["date"])
        df["exdate"] = pd.to_datetime(df["exdate"])
        return df

    def load_crsp_daily(self, start_year: int, end_year: int,
                        permno_list: list = None) -> pd.DataFrame:
        """
        CRSP 일별 데이터 로드.
        columns: permno, date, prc, prc_abs, ret, shrout, vol, openprc
        """
        self._check_ssd()
        src = self._multi_year_parquet("crsp_daily", start_year, end_year)
        where = ""
        if permno_list is not None and len(permno_list) > 0:
            permnos = ", ".join(str(p) for p in permno_list)
            where = f"WHERE permno IN ({permnos})"
        sql = f"""
            SELECT permno, date, prc,
                   CASE WHEN prc IS NOT NULL THEN ABS(prc) ELSE NULL END AS prc_abs,
                   ret, shrout, vol, openprc
            FROM {src}
            {where}
        """
        df = self._query(sql)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def load_options_with_prices(
        self,
        start_year: int,
        end_year: int,
        moneyness_lo: float = MONEYNESS_LO,
        moneyness_hi: float = MONEYNESS_HI,
    ) -> pd.DataFrame:
        """
        옵션 + CRSP 가격 조인 + moneyness 필터 — 전 과정 DuckDB SQL 내에서 처리.
        중간 pandas 물질화 없음 → OOM 방지.

        Returns
        -------
        DataFrame: permno, date, cp_flag, strike_price, impl_volatility,
                   moneyness, prc_abs, shrout, delta, volume, open_interest, ...
        """
        self._check_ssd()
        logger.info(f"옵션+가격 로드: {start_year}-{end_year}")

        # 1. secid-permno 매핑 (작은 테이블 — DuckDB에 등록)
        mapping = self.load_secid_permno_map()
        self.con.register("_secid_permno_map", mapping)

        opts_src = self._multi_year_parquet("options", start_year, end_year)
        crsp_src = self._multi_year_parquet("crsp_daily", start_year, end_year)

        has_pit = "effect_date" in mapping.columns and "nameendt" in mapping.columns
        pit_filter = (
            "AND CAST(o.date AS DATE) >= CAST(m.effect_date AS DATE)"
            " AND CAST(o.date AS DATE) <= CAST(m.nameendt AS DATE)"
            if has_pit else ""
        )

        sql = f"""
        WITH opts_mapped AS (
            SELECT
                o.secid, o.date, o.exdate, o.cp_flag, o.strike_price,
                o.best_bid, o.best_offer, o.volume, o.open_interest,
                o.impl_volatility, o.delta,
                m.permno
            FROM {opts_src} AS o
            INNER JOIN _secid_permno_map AS m ON o.secid = m.secid
            {pit_filter}
        ),
        secid_vol AS (
            SELECT permno, date, secid, SUM(volume) AS total_vol
            FROM opts_mapped
            GROUP BY permno, date, secid
        ),
        best_secid AS (
            SELECT permno, date, secid
            FROM secid_vol
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY permno, date ORDER BY total_vol DESC
            ) = 1
        ),
        opts_best AS (
            SELECT om.*
            FROM opts_mapped AS om
            INNER JOIN best_secid AS bs
                ON om.permno = bs.permno
               AND om.date   = bs.date
               AND om.secid  = bs.secid
        ),
        crsp_data AS (
            SELECT
                permno, date,
                ABS(prc)       AS prc_abs,
                shrout,
                vol            AS stock_volume,
                ret
            FROM {crsp_src}
            WHERE prc IS NOT NULL
        ),
        joined AS (
            SELECT
                ob.*,
                c.prc_abs,
                c.shrout,
                c.stock_volume,
                c.ret,
                ob.strike_price / 1000.0 / c.prc_abs AS moneyness
            FROM opts_best AS ob
            INNER JOIN crsp_data AS c
                ON ob.permno = c.permno AND ob.date = c.date
            WHERE c.prc_abs      > {PRICE_MIN}
              AND c.stock_volume > 0
              AND ob.strike_price / 1000.0 / c.prc_abs >= {moneyness_lo}
              AND ob.strike_price / 1000.0 / c.prc_abs <= {moneyness_hi}
        )
        SELECT * FROM joined
        """

        df = self._query(sql)
        if df.empty:
            logger.warning("옵션+가격 로드: 결과 없음")
            return df

        df["date"] = pd.to_datetime(df["date"])
        if "exdate" in df.columns:
            df["exdate"] = pd.to_datetime(df["exdate"])

        logger.info(f"옵션+가격 로드 완료: {len(df):,} rows")
        return df

    def load_trading_days(self, start_year: int = 1996, end_year: int = 2025) -> set:
        """CRSP 기준 거래일 집합 반환."""
        self._check_ssd()
        src = self._multi_year_parquet("crsp_daily", start_year, end_year)
        sql = f"SELECT DISTINCT date FROM {src} ORDER BY date"
        df = self._query(sql)
        df["date"] = pd.to_datetime(df["date"])
        return set(df["date"].tolist())

    def load_dlret(self) -> pd.DataFrame:
        """상장폐지 수익률 (dlret, dlstcd 포함)."""
        self._check_ssd()
        path = self._parquet_path("dlret")
        sql = f"SELECT * FROM read_parquet('{path}')"
        df = self._query(sql)
        for col in ["dlstdt"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        return df

    def load_book_value(self) -> pd.DataFrame:
        """Compustat funda (BM용)."""
        self._check_ssd()
        path = self._parquet_path("book_value")
        sql = f"SELECT * FROM read_parquet('{path}')"
        df = self._query(sql)
        if "datadate" in df.columns:
            df["datadate"] = pd.to_datetime(df["datadate"])
        return df

    def load_ibes(self) -> pd.DataFrame:
        """IBES EPS 컨센서스."""
        self._check_ssd()
        path = self._parquet_path("ibes_consensus")
        sql = f"SELECT * FROM read_parquet('{path}')"
        df = self._query(sql)
        for col in ["statpers", "fpedats"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        return df

    def load_ff_factors(self, freq: str = "W", week_windows: pd.DataFrame = None) -> pd.DataFrame:
        """FF3 팩터. freq='W' (주별) 또는 'D' (일별).
        week_windows 제공 시 포트폴리오와 동일한 수~수 윈도우로 합산."""
        from IVT.models.ff_loader import load_ff3
        return load_ff3(freq, week_windows=week_windows)

    def load_options_for_controls(
        self,
        start_year: int,
        end_year: int,
    ) -> pd.DataFrame:
        """
        통제변수(PCR, VOLUME, OPEN) 계산용 옵션 데이터 — DuckDB에서 주별 사전집계.
        456M 행을 pandas로 올리는 대신 DuckDB에서 week_end_tue 계산 후 집계.

        Returns: permno, week_end_tue, put_vol, call_vol, total_opt_vol, avg_oi
        """
        self._check_ssd()
        logger.info(f"옵션(통제변수용) 로드: {start_year}-{end_year}")

        mapping = self.load_secid_permno_map()
        self.con.register("_secid_permno_map", mapping)

        opts_src = self._multi_year_parquet("options", start_year, end_year)

        has_pit = "effect_date" in mapping.columns and "nameendt" in mapping.columns
        pit_filter = (
            "AND CAST(o.date AS DATE) >= CAST(m.effect_date AS DATE)"
            " AND CAST(o.date AS DATE) <= CAST(m.nameendt AS DATE)"
            if has_pit else ""
        )

        # week_end_tue: 각 날짜를 해당 주 화요일로 배정
        # Python weekday: 0=Mon,1=Tue,...,6=Sun
        # DuckDB dayofweek: 0=Sun,1=Mon,...,6=Sat → python_wd = (dow+6)%7
        # delta = (1 - python_wd + 7) % 7
        sql = f"""
        SELECT
            m.permno,
            CAST(o.date AS DATE)
                + CAST((1 - (dayofweek(CAST(o.date AS DATE)) + 6) % 7 + 7) % 7 AS INTEGER)
                AS week_end_tue,
            SUM(CASE WHEN o.cp_flag = 'P' THEN o.volume ELSE 0 END) AS put_vol,
            SUM(CASE WHEN o.cp_flag = 'C' THEN o.volume ELSE 0 END) AS call_vol,
            SUM(o.volume)          AS total_opt_vol,
            AVG(o.open_interest)   AS avg_oi
        FROM {opts_src} AS o
        INNER JOIN _secid_permno_map AS m ON o.secid = m.secid
        {pit_filter}
        WHERE o.open_interest > 0
        GROUP BY m.permno, week_end_tue
        """

        df = self._query(sql)
        df["week_end_tue"] = pd.to_datetime(df["week_end_tue"])
        logger.info(f"옵션(통제변수용) 로드 완료: {len(df):,} rows")
        return df

    def load_crsp_for_weekly_ret(
        self, start_year: int, end_year: int
    ) -> pd.DataFrame:
        """주별 수익률 계산용 CRSP 일별 데이터 (permno, date, ret)."""
        self._check_ssd()
        src = self._multi_year_parquet("crsp_daily", start_year, end_year)
        sql = f"""
            SELECT permno, date, ret
            FROM {src}
            WHERE ret IS NOT NULL
        """
        df = self._query(sql)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def load_crsp_mktcap(
        self, start_year: int, end_year: int
    ) -> pd.DataFrame:
        """시가총액 데이터 (permno, date, mktcap)."""
        self._check_ssd()
        src = self._multi_year_parquet("crsp_daily", start_year, end_year)
        sql = f"""
            SELECT permno, date,
                   ABS(prc) AS prc_abs,
                   shrout,
                   ABS(prc) * shrout * 1000 AS mktcap
            FROM {src}
            WHERE prc IS NOT NULL AND shrout IS NOT NULL AND shrout > 0
        """
        df = self._query(sql)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def load_vsurfd(
        self,
        start_year: int,
        end_year: int,
        delta_values: list = None,
        days_values: list = None,
    ) -> pd.DataFrame:
        """
        보간된 변동성 표면 (vsurfd) 로드 — Phase 2 RNSKEW 계산용.

        Parameters
        ----------
        delta_values : 로드할 delta 목록 (기본: [0.20, 0.50])
        days_values  : 로드할 만기(일) 목록 (기본: [30, 60, 91])

        Returns
        -------
        DataFrame: secid, date, days, delta, impl_volatility, permno
        """
        self._check_ssd()
        if delta_values is None:
            delta_values = [0.20, 0.50]
        if days_values is None:
            days_values = [30, 60, 91]

        delta_list = ", ".join(str(d) for d in delta_values)
        days_list  = ", ".join(str(d) for d in days_values)

        src = self._multi_year_parquet("vsurfd", start_year, end_year)

        # secid-permno 매핑
        mapping = self.load_secid_permno_map()
        self.con.register("_secid_permno_map", mapping)

        has_pit = "effect_date" in mapping.columns and "nameendt" in mapping.columns
        pit_filter = (
            "AND CAST(v.date AS DATE) >= CAST(m.effect_date AS DATE)"
            " AND CAST(v.date AS DATE) <= CAST(m.nameendt AS DATE)"
            if has_pit else ""
        )

        sql = f"""
            SELECT
                v.secid, v.date, v.days, v.delta, v.impl_volatility,
                m.permno
            FROM {src} AS v
            INNER JOIN _secid_permno_map AS m ON v.secid = m.secid
            {pit_filter}
            WHERE v.delta IN ({delta_list})
              AND v.days IN ({days_list})
              AND v.impl_volatility IS NOT NULL
        """
        df = self._query(sql)
        df["date"] = pd.to_datetime(df["date"])
        logger.info(f"vsurfd 로드 완료: {len(df):,} rows")
        return df

    def load_sp500_pit(self, start_year: int, end_year: int) -> pd.DataFrame:
        """
        S&P 500 구성종목 PIT 시가총액 가중치 반환.

        sp500_list.csv (permno, start, ending) + crsp_daily parquet를 DuckDB로 조인.
        PIT 조건: start <= date <= ending

        Returns
        -------
        DataFrame: date, permno, weight  (날짜별 시가총액 가중치, 합=1)
        """
        self._check_ssd()
        csv_path = PROJECT_DIR / "data" / "reference" / "sp500_list.csv"
        if not csv_path.exists():
            raise DataLoadError(f"sp500_list.csv 없음: {csv_path}")

        csv_str = str(csv_path).replace("\\", "/")
        crsp_src = self._multi_year_parquet("crsp_daily", start_year, end_year)

        sql = f"""
        WITH sp500 AS (
            SELECT
                CAST(permno AS INTEGER) AS permno,
                CAST(start   AS DATE)   AS start_dt,
                CAST(ending  AS DATE)   AS end_dt
            FROM read_csv_auto('{csv_str}')
        ),
        crsp AS (
            SELECT
                CAST(permno AS INTEGER) AS permno,
                CAST(date   AS DATE)    AS date,
                ABS(prc)                AS prc_abs,
                shrout
            FROM {crsp_src}
            WHERE prc IS NOT NULL AND shrout IS NOT NULL AND shrout > 0
        ),
        members AS (
            SELECT
                c.date,
                c.permno,
                c.prc_abs * c.shrout AS mktcap
            FROM crsp c
            INNER JOIN sp500 s
                ON c.permno = s.permno
               AND c.date  >= s.start_dt
               AND c.date  <= s.end_dt
        ),
        totals AS (
            SELECT date, SUM(mktcap) AS total_mktcap
            FROM members
            GROUP BY date
        )
        SELECT
            m.date,
            m.permno,
            m.mktcap / t.total_mktcap AS weight
        FROM members m
        INNER JOIN totals t ON m.date = t.date
        WHERE t.total_mktcap > 0
        ORDER BY m.date, m.permno
        """

        df = self._query(sql)
        df["date"] = pd.to_datetime(df["date"])
        logger.info(f"S&P500 PIT 가중치 로드 완료: {len(df):,} rows")
        return df

    def load_options_for_controls_daily(
        self, start_year: int, end_year: int
    ) -> pd.DataFrame:
        """
        PCR/VOLUME/OPEN 통제변수용 일별 옵션 집계 (--freq D 전용).
        반환 컬럼: permno, date, put_vol, call_vol, total_opt_vol, avg_oi
        """
        self._check_ssd()
        logger.info(f"옵션(일별 통제변수용) 로드: {start_year}-{end_year}")

        mapping = self.load_secid_permno_map()
        self.con.register("_secid_permno_map", mapping)

        opts_src = self._multi_year_parquet("options", start_year, end_year)

        has_pit = "effect_date" in mapping.columns and "nameendt" in mapping.columns
        pit_filter = (
            "AND CAST(o.date AS DATE) >= CAST(m.effect_date AS DATE)"
            " AND CAST(o.date AS DATE) <= CAST(m.nameendt AS DATE)"
            if has_pit else ""
        )

        sql = f"""
            SELECT
                m.permno,
                CAST(o.date AS DATE) AS date,
                SUM(CASE WHEN o.cp_flag = 'P' THEN o.volume ELSE 0 END) AS put_vol,
                SUM(CASE WHEN o.cp_flag = 'C' THEN o.volume ELSE 0 END) AS call_vol,
                SUM(o.volume)          AS total_opt_vol,
                AVG(o.open_interest)   AS avg_oi
            FROM {opts_src} AS o
            INNER JOIN _secid_permno_map AS m ON o.secid = m.secid
            {pit_filter}
            WHERE o.open_interest > 0
            GROUP BY m.permno, date
        """
        df = self._query(sql)
        df["date"] = pd.to_datetime(df["date"])
        logger.info(f"옵션(일별 통제변수용) 로드 완료: {len(df):,} rows")
        return df
