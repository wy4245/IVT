"""
models/wrds_fetcher.py
======================
Phase 0 전용 — WRDS 원시 데이터 일괄 수집 후 $RAW_DIR 저장.
이 모듈만 WRDS 접속 사용. 완료 후 모든 분석은 raw/*.parquet만 사용.

수집 파일:
  secid_permno_map.parquet          ← secid↔permno PIT 매핑
  options_{year}.parquet            ← OptionMetrics opprcd (필터 적용)
  option_volume_oi_{year}.parquet   ← put/call volume, OI 집계
  vsurfd_{year}.parquet             ← OptionMetrics 보간 변동성 표면 (Phase 2 RNSKEW용)
  crsp_daily_{year}.parquet         ← CRSP dsf (prc_abs 포함)
  dlret.parquet                     ← CRSP 상장폐지 수익률
  book_value.parquet                ← Compustat funda 장부가
  ibes_consensus.parquet            ← IBES EPS 컨센서스
  ibes_crsp_link.parquet            ← IBES ticker↔CRSP permno 링크
  sp500_membership.parquet          ← S&P 500 PIT 구성종목
  sp500_return.parquet              ← S&P 500 벤치마크 수익률
  ticker_list.parquet               ← secid/permno/ticker 식별자 매핑
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd

from configs.paths import RAW_DIR, CACHE_DIR, PROJECT_DIR

logger = logging.getLogger(__name__)

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


class WRDSFetcher:
    """
    Phase 0 전용 WRDS 데이터 수집기.

    Parameters
    ----------
    raw_dir : Path-like, optional
        parquet 저장 디렉토리. 기본값: configs.paths.RAW_DIR
    wrds_username : str, optional
        WRDS 사용자명. None이면 환경변수 WRDS_USERNAME 또는 대화형 로그인.
    """

    def __init__(
        self,
        raw_dir: Optional[Path] = None,
        wrds_username: Optional[str] = None,
    ):
        self.raw = Path(raw_dir or RAW_DIR)
        self.raw.mkdir(parents=True, exist_ok=True)
        self._username = wrds_username or os.environ.get("WRDS_USERNAME")
        self._conn = None

    @property
    def conn(self):
        if self._conn is None:
            try:
                import wrds
            except ImportError:
                raise ImportError("wrds 패키지 미설치. pip install wrds 실행 필요.")
            logger.info("[Phase0] WRDS 연결 중...")
            try:
                if self._username:
                    self._conn = wrds.Connection(wrds_username=self._username)
                else:
                    self._conn = wrds.Connection()
            except Exception:
                self._conn = None
                raise
            logger.info("[Phase0] WRDS 연결 완료")
        return self._conn

    def close(self):
        if self._conn is not None:
            self._conn.close()
            self._conn = None
            logger.info("[Phase0] WRDS 연결 종료")

    # ------------------------------------------------------------------
    # 내부 헬퍼
    # ------------------------------------------------------------------

    def _tmp(self, out: Path) -> Path:
        """임시 파일 경로 반환."""
        return out.with_name(out.name + ".tmp")

    def _check_tmp(self, out: Path) -> None:
        """이전 실행 중단으로 남은 .tmp 파일 감지 시 삭제."""
        tmp = self._tmp(out)
        if tmp.exists():
            logger.warning(f"[Phase0] 불완전 파일 감지 — 삭제 후 재수집: {tmp.name}")
            tmp.unlink()

    def _save(self, df: pd.DataFrame, out: Path) -> None:
        """DataFrame을 tmp → rename(atomic) 방식으로 저장."""
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._tmp(out)
        df.to_parquet(tmp, index=False)
        tmp.replace(out)

    def _save_csv(self, df: pd.DataFrame, out: Path) -> None:
        """CSV를 tmp → rename 방식으로 저장."""
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._tmp(out)
        df.to_csv(tmp, index=False)
        tmp.replace(out)

    def _save_excel(self, df: pd.DataFrame, out: Path) -> None:
        """Excel 파일을 tmp → rename 방식으로 저장."""
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp" + out.suffix)
        df.to_excel(tmp, index=False)
        tmp.replace(out)

    def _raw_sql_first(self, label: str, sql_candidates: list[str]) -> pd.DataFrame:
        """
        WRDS 스키마/구독 차이를 흡수하기 위해 후보 SQL을 순차 시도.
        모든 후보가 실패하면 마지막 예외와 함께 RuntimeError를 발생시킨다.
        """
        errors: list[str] = []
        for sql in sql_candidates:
            try:
                df = self.conn.raw_sql(sql)
                logger.info(f"[Phase0] {label}: SQL 후보 성공")
                return df
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                logger.warning(f"[Phase0] {label}: SQL 후보 실패 — {exc}")
        raise RuntimeError(f"{label} 수집 SQL 후보가 모두 실패했습니다.\n" + "\n".join(errors[-3:]))

    # ------------------------------------------------------------------
    # 1. secid ↔ permno PIT 매핑
    # ------------------------------------------------------------------

    def fetch_secid_permno_map(self, force: bool = False) -> Path:
        """
        OptionMetrics secid ↔ CRSP permno PIT 매핑.
        effect_date, nameendt 보존 → data_loader 조인 조건에서 사용.

        저장: raw/secid_permno_map.parquet
        """
        out = self.raw / "secid_permno_map.parquet"
        self._check_tmp(out)
        if not force and out.exists():
            logger.info(f"[Phase0] secid_permno_map: skip (exists)")
            return out

        logger.info("[Phase0] secid_permno_map: 수집 시작")
        sql = """
            SELECT
                s.secid,
                m.permno,
                m.namedt   AS effect_date,
                m.nameendt
            FROM optionm.secnmd s
            JOIN crsp.msenames m
              ON SUBSTR(s.cusip, 1, 8) = SUBSTR(m.ncusip, 1, 8)
            WHERE m.nameendt >= '1990-01-01'
              AND s.cusip IS NOT NULL
              AND m.ncusip IS NOT NULL
        """
        df = self.conn.raw_sql(sql)
        df.columns = df.columns.str.lower()
        df["effect_date"] = pd.to_datetime(df["effect_date"])
        df["nameendt"] = pd.to_datetime(df["nameendt"])
        # CRSP는 현재 활성 레코드의 nameendt를 DB 마지막 갱신일로 고정.
        # 연도가 바뀌어도 매핑이 끊기지 않도록 max nameendt를 2099-12-31로 확장.
        max_date = df["nameendt"].max()
        df.loc[df["nameendt"] == max_date, "nameendt"] = pd.Timestamp("2099-12-31")
        df = df.drop_duplicates()
        self._save(df, out)
        logger.info(f"[Phase0] secid_permno_map: 완료 — {len(df):,}행 → {out.name}")
        return out

    # ------------------------------------------------------------------
    # 2. OptionMetrics opprcd 연도별 (월별 분할 + 진행률)
    # ------------------------------------------------------------------

    def fetch_options_year(self, year: int, force: bool = False) -> Path:
        """
        optionm.opprcd{year} — 만기·유동성·IV 필터 적용.
        논문 Appendix: DTM 10~60, OI>0, mid>0.125, IV 3~200%.
        월별 12개 쿼리로 분할하여 진행률 출력.

        저장: raw/options_{year}.parquet
        """
        out = self.raw / f"options_{year}.parquet"
        self._check_tmp(out)
        if not force and out.exists():
            logger.info(f"[Phase0] options_{year}: skip (exists)")
            return out

        logger.info(f"[Phase0] options_{year}: 수집 시작")
        chunks = []
        total_rows = 0

        for month in range(1, 13):
            # 월 범위를 날짜 조건으로 표현 (PostgreSQL 호환)
            date_lo = f"{year}-{month:02d}-01"
            if month < 12:
                date_hi = f"{year}-{month + 1:02d}-01"
                date_cond = f"date >= '{date_lo}' AND date < '{date_hi}'"
            else:
                date_cond = f"date >= '{date_lo}' AND date <= '{year}-12-31'"

            sql = f"""
                SELECT
                    secid, date, exdate, cp_flag, strike_price,
                    best_bid, best_offer, volume, open_interest,
                    impl_volatility, delta, gamma, vega
                FROM optionm.opprcd{year}
                WHERE {date_cond}
                  AND (exdate - date) BETWEEN 10 AND 60
                  AND open_interest > 0
                  AND (best_bid + best_offer) / 2.0 > 0.125
                  AND impl_volatility IS NOT NULL
                  AND impl_volatility BETWEEN 0.03 AND 2.00
                  AND cp_flag IN ('C', 'P')
            """
            df_m = self.conn.raw_sql(sql)
            df_m.columns = df_m.columns.str.lower()
            df_m["date"] = pd.to_datetime(df_m["date"])
            df_m["exdate"] = pd.to_datetime(df_m["exdate"])
            chunks.append(df_m)
            total_rows += len(df_m)

            pct = round(month / 12 * 100)
            logger.info(
                f"[Phase0] options_{year}: {_MONTHS[month - 1]} 완료 "
                f"{month}/12 ({pct}%) — {len(df_m):,}행"
            )

        df = pd.concat(chunks, ignore_index=True)
        self._save(df, out)
        logger.info(f"[Phase0] options_{year}: 완료 — 총 {total_rows:,}행 → {out.name}")
        return out

    def fetch_options_years(
        self, start_year: int, end_year: int, force: bool = False
    ) -> list[Path]:
        return [
            self.fetch_options_year(y, force=force)
            for y in range(start_year, end_year + 1)
        ]

    # ------------------------------------------------------------------
    # 3. opprcd 집계 — 통제변수용 put/call volume, OI
    # ------------------------------------------------------------------

    def fetch_option_volume_oi_year(self, year: int, force: bool = False) -> Path:
        """
        secid별 일별 put/call volume, OI 집계.
        통제변수 PCR, VOLUME, OPEN 계산용.

        저장: raw/option_volume_oi_{year}.parquet
        """
        out = self.raw / f"option_volume_oi_{year}.parquet"
        self._check_tmp(out)
        if not force and out.exists():
            logger.info(f"[Phase0] option_volume_oi_{year}: skip (exists)")
            return out

        logger.info(f"[Phase0] option_volume_oi_{year}: 수집 시작")
        sql = f"""
            SELECT
                secid, date,
                SUM(CASE WHEN cp_flag = 'P' THEN volume        ELSE 0 END) AS put_volume,
                SUM(CASE WHEN cp_flag = 'C' THEN volume        ELSE 0 END) AS call_volume,
                SUM(CASE WHEN cp_flag = 'P' THEN open_interest ELSE 0 END) AS put_oi,
                SUM(CASE WHEN cp_flag = 'C' THEN open_interest ELSE 0 END) AS call_oi,
                SUM(volume)        AS total_volume,
                SUM(open_interest) AS total_oi
            FROM optionm.opprcd{year}
            WHERE cp_flag IN ('C', 'P')
            GROUP BY secid, date
        """
        df = self.conn.raw_sql(sql)
        df.columns = df.columns.str.lower()
        df["date"] = pd.to_datetime(df["date"])
        self._save(df, out)
        logger.info(f"[Phase0] option_volume_oi_{year}: 완료 — {len(df):,}행 → {out.name}")
        return out

    def fetch_option_volume_oi_years(
        self, start_year: int, end_year: int, force: bool = False
    ) -> list[Path]:
        return [
            self.fetch_option_volume_oi_year(y, force=force)
            for y in range(start_year, end_year + 1)
        ]

    # ------------------------------------------------------------------
    # 4. OptionMetrics vsurfd — 보간 변동성 표면 (Phase 2 RNSKEW용)
    # ------------------------------------------------------------------

    def fetch_vsurfd_year(
        self,
        year: int,
        delta_values: list = None,
        days_values: list = None,
        force: bool = False,
    ) -> Path:
        """
        optionm.vsurfd{year} — 보간된 변동성 표면.
        Phase 2 RNSKEW 계산용: delta IN (0.20, 0.50), days IN (30, 60, 91).

        delta_values : 수집할 delta 값 목록 (기본: [0.20, 0.50])
        days_values  : 수집할 만기(일) 목록  (기본: [30, 60, 91])

        저장: raw/vsurfd_{year}.parquet
        """
        if delta_values is None:
            delta_values = [0.20, 0.50]
        if days_values is None:
            days_values = [30, 60, 91]

        out = self.raw / f"vsurfd_{year}.parquet"
        self._check_tmp(out)
        if not force and out.exists():
            logger.info(f"[Phase0] vsurfd_{year}: skip (exists)")
            return out

        delta_sql = ", ".join(str(d) for d in delta_values)
        days_sql  = ", ".join(str(d) for d in days_values)

        logger.info(f"[Phase0] vsurfd_{year}: 수집 시작  delta=({delta_sql})  days=({days_sql})")
        chunks = []
        total_rows = 0

        for month in range(1, 13):
            date_lo = f"{year}-{month:02d}-01"
            if month < 12:
                date_hi = f"{year}-{month + 1:02d}-01"
                date_cond = f"date >= '{date_lo}' AND date < '{date_hi}'"
            else:
                date_cond = f"date >= '{date_lo}' AND date <= '{year}-12-31'"

            sql = f"""
                SELECT secid, date, days, delta, impl_volatility
                FROM optionm.vsurfd{year}
                WHERE {date_cond}
                  AND delta IN ({delta_sql})
                  AND days  IN ({days_sql})
                  AND impl_volatility IS NOT NULL
                  AND impl_volatility BETWEEN 0.03 AND 2.00
            """
            df_m = self.conn.raw_sql(sql)
            df_m.columns = df_m.columns.str.lower()
            df_m["date"] = pd.to_datetime(df_m["date"])
            chunks.append(df_m)
            total_rows += len(df_m)

            pct = round(month / 12 * 100)
            logger.info(
                f"[Phase0] vsurfd_{year}: {_MONTHS[month - 1]} 완료 "
                f"{month}/12 ({pct}%) — {len(df_m):,}행"
            )

        df = pd.concat(chunks, ignore_index=True)
        self._save(df, out)
        logger.info(f"[Phase0] vsurfd_{year}: 완료 — 총 {total_rows:,}행 → {out.name}")
        return out

    def fetch_vsurfd_years(
        self,
        start_year: int,
        end_year: int,
        delta_values: list = None,
        days_values: list = None,
        force: bool = False,
    ) -> list[Path]:
        return [
            self.fetch_vsurfd_year(y, delta_values=delta_values, days_values=days_values, force=force)
            for y in range(start_year, end_year + 1)
        ]

    # ------------------------------------------------------------------
    # 5. 전체 permno 유니버스 확보
    # ------------------------------------------------------------------

    def get_universe_permnos(self) -> list[int]:
        """저장된 secid_permno_map에서 전체 permno 목록 반환."""
        map_file = self.raw / "secid_permno_map.parquet"
        if not map_file.exists():
            raise FileNotFoundError(
                "secid_permno_map.parquet 없음. fetch_secid_permno_map() 먼저 실행 필요."
            )
        df = pd.read_parquet(map_file, columns=["permno"])
        return sorted(df["permno"].dropna().astype(int).unique().tolist())

    # ------------------------------------------------------------------
    # 5. CRSP dsf 연도별
    # ------------------------------------------------------------------

    _PERMNO_CHUNK = 5_000  # PostgreSQL 바인드 파라미터 한계 방지용 청크 크기

    def fetch_crsp_daily_year(
        self,
        year: int,
        permnos: Optional[list[int]] = None,
        force: bool = False,
    ) -> Path:
        """
        CRSP 일별 가격 데이터.
        prc_abs = ABS(prc) — moneyness 계산 분모 전용.
        permnos가 많을 경우 _PERMNO_CHUNK 단위로 분할 쿼리.

        저장: raw/crsp_daily_{year}.parquet
        """
        out = self.raw / f"crsp_daily_{year}.parquet"
        self._check_tmp(out)
        if not force and out.exists():
            logger.info(f"[Phase0] crsp_daily_{year}: skip (exists)")
            return out

        logger.info(f"[Phase0] crsp_daily_{year}: 수집 시작")

        def _base_sql(permno_filter: str) -> str:
            return f"""
                SELECT
                    permno,
                    date,
                    prc,
                    ABS(prc)                                    AS prc_abs,
                    CASE WHEN cfacpr > 0
                         THEN ABS(prc) / cfacpr
                         ELSE ABS(prc) END                      AS adjprc,
                    openprc,
                    cfacpr,
                    shrout,
                    vol,
                    ret
                FROM crsp.dsf
                WHERE EXTRACT(YEAR FROM date) = {year}
                  {permno_filter}
            """

        if not permnos:
            df = self.conn.raw_sql(_base_sql(""))
        else:
            chunks = []
            n = len(permnos)
            for i in range(0, n, self._PERMNO_CHUNK):
                chunk = permnos[i : i + self._PERMNO_CHUNK]
                plist = ",".join(map(str, chunk))
                df_c = self.conn.raw_sql(_base_sql(f"AND permno IN ({plist})"))
                chunks.append(df_c)
                pct = min(i + self._PERMNO_CHUNK, n)
                logger.info(
                    f"[Phase0] crsp_daily_{year}: permno {pct:,}/{n:,} 완료"
                )
            df = pd.concat(chunks, ignore_index=True)

        df.columns = df.columns.str.lower()
        df["date"] = pd.to_datetime(df["date"])
        self._save(df, out)
        logger.info(f"[Phase0] crsp_daily_{year}: 완료 — {len(df):,}행 → {out.name}")
        return out

    def fetch_crsp_daily_years(
        self,
        start_year: int,
        end_year: int,
        permnos: Optional[list[int]] = None,
        force: bool = False,
    ) -> list[Path]:
        return [
            self.fetch_crsp_daily_year(y, permnos=permnos, force=force)
            for y in range(start_year, end_year + 1)
        ]

    # ------------------------------------------------------------------
    # 6. CRSP dlret — 상장폐지 수익률
    # ------------------------------------------------------------------

    def fetch_dlret(self, force: bool = False) -> Path:
        """
        CRSP 상장폐지(delisting) 수익률.

        저장: raw/dlret.parquet
        """
        out = self.raw / "dlret.parquet"
        self._check_tmp(out)
        if not force and out.exists():
            logger.info("[Phase0] dlret: skip (exists)")
            return out

        logger.info("[Phase0] dlret: 수집 시작")
        sql = """
            SELECT permno, dlstdt, dlret, dlstcd
            FROM crsp.dsedelist
        """
        df = self.conn.raw_sql(sql)
        df.columns = df.columns.str.lower()
        df["dlstdt"] = pd.to_datetime(df["dlstdt"])
        self._save(df, out)
        logger.info(f"[Phase0] dlret: 완료 — {len(df):,}행 → {out.name}")
        return out

    # ------------------------------------------------------------------
    # 7. Compustat 장부가 (BM 통제변수용)
    # ------------------------------------------------------------------

    def fetch_book_value(self, start_year: int = 1994, force: bool = False) -> Path:
        """
        Compustat funda 장부가치 (BM 통제변수용).
        CCM 구독 없이 comp.company.cusip ↔ crsp.msenames.ncusip 8자리 매칭으로 permno 연결.

        저장: raw/book_value.parquet
        """
        out = self.raw / "book_value.parquet"
        self._check_tmp(out)
        if not force and out.exists():
            logger.info("[Phase0] book_value: skip (exists)")
            return out

        logger.info("[Phase0] book_value: 수집 시작")
        sql = f"""
            SELECT
                a.gvkey,
                a.datadate,
                a.fyear,
                a.ceq        AS book_equity,
                a.at         AS total_assets,
                m.permno
            FROM comp.funda a
            JOIN crsp.msenames m
              ON SUBSTR(a.cusip, 1, 8) = SUBSTR(m.ncusip, 1, 8)
             AND a.datadate BETWEEN m.namedt AND COALESCE(m.nameendt, CURRENT_DATE)
            WHERE a.indfmt  = 'INDL'
              AND a.datafmt = 'STD'
              AND a.popsrc  = 'D'
              AND a.consol  = 'C'
              AND a.fyear  >= {start_year - 2}
              AND a.ceq > 0
              AND a.cusip IS NOT NULL
              AND m.ncusip IS NOT NULL
        """
        df = self.conn.raw_sql(sql)
        df.columns = df.columns.str.lower()
        df["datadate"] = pd.to_datetime(df["datadate"])
        df = df.drop_duplicates(subset=["gvkey", "datadate", "permno"])
        self._save(df, out)
        logger.info(f"[Phase0] book_value: 완료 — {len(df):,}행 → {out.name}")
        return out

    # ------------------------------------------------------------------
    # 8. IBES EPS 컨센서스 (step07 어닝 분석용)
    # ------------------------------------------------------------------

    def fetch_ibes_consensus(self, start_year: int = 1994, force: bool = False) -> Path:
        """
        IBES EPS 컨센서스 — 어닝 서프라이즈 측정용 (step07).

        저장: raw/ibes_consensus.parquet
        """
        out = self.raw / "ibes_consensus.parquet"
        self._check_tmp(out)
        if not force and out.exists():
            logger.info("[Phase0] ibes_consensus: skip (exists)")
            return out

        logger.info("[Phase0] ibes_consensus: 수집 시작")
        sql = f"""
            SELECT
                ticker, statpers, fpedats, fiscalp,
                meanest, medest, stdev, numest,
                actual
            FROM ibes.statsum_epsus
            WHERE fiscalp = 'QTR'
              AND statpers >= '{start_year - 2}-01-01'
              AND fpi = '6'
        """
        df = self.conn.raw_sql(sql)
        df.columns = df.columns.str.lower()
        for col in ["statpers", "fpedats"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        self._save(df, out)
        logger.info(f"[Phase0] ibes_consensus: 완료 — {len(df):,}행 → {out.name}")
        return out

    # ------------------------------------------------------------------
    # 9. IBES-CRSP 링크 테이블 (step07 매핑용)
    # ------------------------------------------------------------------

    def fetch_ibes_crsp_link(self, force: bool = False) -> Path:
        """
        IBES ticker -> CRSP permno 매핑 테이블.
        wrdsapps.ibcrsphist에서 score <= 2 조건으로 수집.

        저장: raw/ibes_crsp_link.parquet
        """
        out = self.raw / "ibes_crsp_link.parquet"
        self._check_tmp(out)
        if not force and out.exists():
            logger.info("[Phase0] ibes_crsp_link: skip (exists)")
            return out

        logger.info("[Phase0] ibes_crsp_link: 수집 시작")
        sql = "SELECT ticker, permno, score, sdate, edate FROM wrdsapps.ibcrsphist WHERE score <= 2"
        df = self.conn.raw_sql(sql)
        df.columns = df.columns.str.lower()
        for col in ["sdate", "edate"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        self._save(df, out)
        logger.info(f"[Phase0] ibes_crsp_link: 완료 — {len(df):,}행 → {out.name}")
        return out

    # ------------------------------------------------------------------
    # 10. Reference 원천 데이터 — 백테스트 유니버스/벤치마크용
    # ------------------------------------------------------------------

    @property
    def reference_dir(self) -> Path:
        return PROJECT_DIR / "data" / "reference"

    def fetch_sp500_membership(self, force: bool = False) -> Path:
        """
        S&P 500 PIT 구성종목.

        저장:
          raw/sp500_membership.parquet
          data/reference/sp500_list.csv  (기존 loader 호환: permno,start,ending)
        """
        out = self.raw / "sp500_membership.parquet"
        csv_out = self.reference_dir / "sp500_list.csv"
        self._check_tmp(out)
        if not force and out.exists() and csv_out.exists():
            logger.info("[Phase0] sp500_membership: skip (exists)")
            return out

        logger.info("[Phase0] sp500_membership: 수집 시작")
        sql_candidates = [
            """
                SELECT permno, start, ending
                FROM crsp.dsp500list
            """,
            """
                SELECT permno, start, ending
                FROM crsp.msp500list
            """,
            """
                SELECT permno, namedt AS start, nameendt AS ending
                FROM crsp.dsp500list
            """,
        ]
        df = self._raw_sql_first("sp500_membership", sql_candidates)
        df.columns = df.columns.str.lower()
        rename = {}
        if "namedt" in df.columns:
            rename["namedt"] = "start"
        if "nameendt" in df.columns:
            rename["nameendt"] = "ending"
        df = df.rename(columns=rename)
        required = {"permno", "start", "ending"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"sp500_membership 필수 컬럼 누락: {sorted(missing)}")
        df = df[["permno", "start", "ending"]].copy()
        df["permno"] = pd.to_numeric(df["permno"], errors="coerce").astype("Int64")
        df["start"] = pd.to_datetime(df["start"])
        df["ending"] = pd.to_datetime(df["ending"]).fillna(pd.Timestamp("2099-12-31"))
        max_ending = df["ending"].max()
        if pd.notna(max_ending):
            df.loc[df["ending"] == max_ending, "ending"] = pd.Timestamp("2099-12-31")
        df = df.dropna(subset=["permno", "start"]).drop_duplicates()
        df = df.sort_values(["permno", "start", "ending"]).reset_index(drop=True)

        self._save(df, out)
        csv_df = df.copy()
        csv_df["start"] = csv_df["start"].dt.strftime("%Y-%m-%d")
        csv_df["ending"] = csv_df["ending"].dt.strftime("%Y-%m-%d")
        self._save_csv(csv_df, csv_out)
        logger.info(f"[Phase0] sp500_membership: 완료 — {len(df):,}행")
        return out

    def fetch_sp500_returns(
        self,
        start_year: int = 1996,
        end_year: int = 2025,
        force: bool = False,
    ) -> Path:
        """
        S&P 500 벤치마크 수익률.

        우선 CRSP index 테이블의 sprtrn을 사용하고, 불가하면
        sp500_membership + crsp_daily parquet로 PIT 시가총액 가중 수익률을 계산한다.

        저장:
          raw/sp500_return.parquet
          data/reference/sp500_return.csv
          data/raw/sp500_return.parquet
        """
        out = self.raw / "sp500_return.parquet"
        csv_out = self.reference_dir / "sp500_return.csv"
        cache_out = CACHE_DIR / "sp500_return.parquet"
        self._check_tmp(out)
        if not force and out.exists() and csv_out.exists() and cache_out.exists():
            logger.info("[Phase0] sp500_return: skip (exists)")
            return out

        start_date = f"{start_year}-01-01"
        end_date = f"{end_year}-12-31"
        logger.info("[Phase0] sp500_return: 수집 시작")
        sql_candidates = [
            f"""
                SELECT date, sprtrn AS sp500_ret
                FROM crsp.dsi
                WHERE date BETWEEN '{start_date}' AND '{end_date}'
                  AND sprtrn IS NOT NULL
            """,
            f"""
                SELECT date, sprtrn AS sp500_ret
                FROM crsp.msi
                WHERE date BETWEEN '{start_date}' AND '{end_date}'
                  AND sprtrn IS NOT NULL
            """,
        ]

        try:
            df = self._raw_sql_first("sp500_return", sql_candidates)
            df.columns = df.columns.str.lower()
            df["date"] = pd.to_datetime(df["date"])
            df["sp500_ret"] = pd.to_numeric(df["sp500_ret"], errors="coerce")
            df = df.dropna(subset=["date", "sp500_ret"])
            source = "crsp_index"

            requested_end = pd.Timestamp(end_date)
            index_max = df["date"].max() if not df.empty else pd.NaT
            if pd.notna(index_max) and index_max < requested_end:
                logger.warning(
                    "[Phase0] sp500_return: CRSP index max date %s < requested %s. "
                    "PIT membership fallback으로 남은 기간 보완.",
                    index_max.date(),
                    requested_end.date(),
                )
                tail_start = index_max.year
                tail = self._compute_sp500_returns_from_membership(tail_start, end_year)
                if not tail.empty:
                    tail = tail[tail["date"] > index_max].copy()
                    if not tail.empty:
                        df = pd.concat([df, tail], ignore_index=True)
                        source = "crsp_index+pit_membership_tail"
                    else:
                        logger.warning("[Phase0] sp500_return: PIT fallback tail 결과가 비어 있음.")
                else:
                    logger.warning("[Phase0] sp500_return: PIT fallback 계산 결과가 비어 있음.")
        except Exception as exc:
            logger.warning(f"[Phase0] sp500_return: index 테이블 실패, PIT 계산으로 대체 — {exc}")
            df = self._compute_sp500_returns_from_membership(start_year, end_year)
            source = "pit_membership"

        if df.empty:
            raise ValueError("sp500_return 결과가 비어 있습니다.")
        df = df[["date", "sp500_ret"]].sort_values("date").drop_duplicates("date")
        df["source"] = source

        self._save(df, out)
        self._save(df, cache_out)
        csv_df = df.copy()
        csv_df["date"] = csv_df["date"].dt.strftime("%Y-%m-%d")
        self._save_csv(csv_df, csv_out)
        logger.info(
            f"[Phase0] sp500_return: 완료 — {len(df):,}행 "
            f"({df['date'].min().date()}~{df['date'].max().date()}, source={source})"
        )
        return out

    def _compute_sp500_returns_from_membership(self, start_year: int, end_year: int) -> pd.DataFrame:
        membership_path = self.raw / "sp500_membership.parquet"
        if not membership_path.exists():
            self.fetch_sp500_membership(force=False)
        members = pd.read_parquet(membership_path)
        members["start"] = pd.to_datetime(members["start"])
        members["ending"] = pd.to_datetime(members["ending"])
        max_ending = members["ending"].max()
        if pd.notna(max_ending):
            members.loc[members["ending"] == max_ending, "ending"] = pd.Timestamp("2099-12-31")

        frames = []
        for year in range(start_year, end_year + 1):
            p = self.raw / f"crsp_daily_{year}.parquet"
            if not p.exists():
                raise FileNotFoundError(f"sp500_return PIT 계산에 필요한 파일 없음: {p}")
            crsp = pd.read_parquet(p, columns=["permno", "date", "prc", "shrout", "ret"])
            if crsp.empty:
                logger.warning(f"[Phase0] sp500_return PIT 계산: {p.name} row가 0개 — 건너뜀")
                continue
            crsp["date"] = pd.to_datetime(crsp["date"])
            crsp["mktcap"] = crsp["prc"].abs() * crsp["shrout"]
            merged = crsp.merge(members, on="permno", how="inner")
            merged = merged[(merged["date"] >= merged["start"]) & (merged["date"] <= merged["ending"])]
            merged = merged.dropna(subset=["ret", "mktcap"])
            if merged.empty:
                continue
            merged["lag_mktcap"] = merged.groupby("permno")["mktcap"].shift(1)
            merged["weight_base"] = merged["lag_mktcap"].fillna(merged["mktcap"])
            by_date = merged.groupby("date", as_index=False).apply(
                lambda g: pd.Series({
                    "sp500_ret": (g["ret"] * g["weight_base"]).sum() / g["weight_base"].sum()
                    if g["weight_base"].sum() > 0 else pd.NA
                })
            )
            frames.append(by_date)
        if not frames:
            return pd.DataFrame(columns=["date", "sp500_ret"])
        return pd.concat(frames, ignore_index=True).dropna(subset=["sp500_ret"])

    def fetch_ticker_list(self, force: bool = False) -> Path:
        """
        secid/permno/ticker/cusip 식별자 PIT 매핑.

        저장:
          raw/ticker_list.parquet
          data/reference/ticker_list.xlsx
        """
        out = self.raw / "ticker_list.parquet"
        xlsx_out = self.reference_dir / "ticker_list.xlsx"
        self._check_tmp(out)
        if not force and out.exists() and xlsx_out.exists():
            logger.info("[Phase0] ticker_list: skip (exists)")
            return out

        logger.info("[Phase0] ticker_list: 수집 시작")
        sql_candidates = [
            """
                SELECT
                    s.secid,
                    s.ticker,
                    s.cusip,
                    m.permno,
                    m.ticker AS crsp_ticker,
                    m.comnam,
                    m.ncusip,
                    m.namedt,
                    m.nameendt
                FROM optionm.secnmd s
                JOIN crsp.msenames m
                  ON SUBSTR(s.cusip, 1, 8) = SUBSTR(m.ncusip, 1, 8)
                WHERE s.cusip IS NOT NULL
                  AND m.ncusip IS NOT NULL
            """,
            """
                SELECT
                    NULL::integer AS secid,
                    ticker,
                    cusip,
                    permno,
                    ticker AS crsp_ticker,
                    comnam,
                    ncusip,
                    namedt,
                    nameendt
                FROM crsp.msenames
                WHERE ncusip IS NOT NULL
            """,
        ]
        df = self._raw_sql_first("ticker_list", sql_candidates)
        df.columns = df.columns.str.lower()
        for col in ["namedt", "nameendt"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        sort_cols = [c for c in ["permno", "secid", "namedt"] if c in df.columns]
        df = df.drop_duplicates().sort_values(sort_cols).reset_index(drop=True)

        self._save(df, out)
        self._save_excel(df, xlsx_out)
        logger.info(f"[Phase0] ticker_list: 완료 — {len(df):,}행")
        return out

    def fetch_reference_data(
        self,
        start_year: int = 1996,
        end_year: int = 2025,
        force: bool = False,
    ) -> list[Path]:
        """백테스트/검증에 필요한 reference 산출물을 WRDS에서 생성."""
        return [
            self.fetch_sp500_membership(force=force),
            self.fetch_sp500_returns(start_year=start_year, end_year=end_year, force=force),
            self.fetch_ticker_list(force=force),
        ]

    # ------------------------------------------------------------------
    # Phase 0 전체 실행
    # ------------------------------------------------------------------

    def run_phase0(
        self,
        start_year: int = 1996,
        end_year: int = 2025,
        force: bool = False,
        skip_ibes: bool = False,
    ) -> None:
        """
        Phase 0 전체 수집 순서:
        1. secid_permno_map
        2. options_{year}         (월별 분할, 진행률 출력)
        3. option_volume_oi_{year}
        4. vsurfd_{year}          (delta=0.20/0.50, days=30/60/91 — Phase 2 RNSKEW용)
        5. crsp_daily_{year}
        6. dlret
        7. book_value
        8. ibes_consensus
        9. ibes_crsp_link
        10. reference data (S&P500 PIT, benchmark returns, ticker list)

        완료 후 WRDS 접속 불필요.
        """
        logger.info(f"[Phase0] 수집 시작 ({start_year}~{end_year}) → {self.raw}")

        self.fetch_secid_permno_map(force=force)
        self.fetch_options_years(start_year, end_year, force=force)
        self.fetch_option_volume_oi_years(start_year, end_year, force=force)
        self.fetch_vsurfd_years(start_year, end_year, force=force)

        try:
            permnos = self.get_universe_permnos()
            logger.info(f"[Phase0] 유니버스 permno: {len(permnos):,}개")
        except FileNotFoundError:
            logger.warning("[Phase0] secid_permno_map 없음 — CRSP 전체 유니버스 수집")
            permnos = None

        self.fetch_crsp_daily_years(start_year, end_year, permnos=permnos, force=force)
        self.fetch_dlret(force=force)
        self.fetch_book_value(start_year=start_year, force=force)

        if not skip_ibes:
            self.fetch_ibes_consensus(start_year=start_year, force=force)
            self.fetch_ibes_crsp_link(force=force)

        self.fetch_reference_data(start_year=start_year, end_year=end_year, force=force)

        logger.info(f"[Phase0] 전체 완료 → {self.raw}")
        self.close()


# ── Legacy 진입점 함수 (scripts/data_fetch.py는 WRDSFetcher를 직접 사용) ─────

def step00_run_full_fetch(
    start_year: int,
    end_year: int,
    username: str = None,
    force: bool = False,
    skip_ibes: bool = False,
) -> None:
    """Step 00: 전체 WRDS 원시 데이터 수집 (Phase 0 전체 실행)."""
    fetcher = WRDSFetcher(raw_dir=RAW_DIR, wrds_username=username)
    try:
        fetcher.run_phase0(
            start_year=start_year,
            end_year=end_year,
            force=force,
            skip_ibes=skip_ibes,
        )
    except KeyboardInterrupt:
        logger.warning("[Phase0] 사용자 중단 — 이미 저장된 파일은 유지됩니다.")
        fetcher.close()
    except Exception as e:
        logger.error(f"[Phase0] 오류: {e}", exc_info=True)
        fetcher.close()
        raise


def step00_run_partial_fetch(
    only: list,
    start_year: int,
    end_year: int,
    username: str = None,
    force: bool = False,
    skip_ibes: bool = False,
) -> None:
    """Step 00: 선택 항목만 WRDS 수집 (--only 옵션 사용 시)."""
    fetcher = WRDSFetcher(raw_dir=RAW_DIR, wrds_username=username)
    try:
        if "secid_permno" in only:
            fetcher.fetch_secid_permno_map(force=force)

        if "options" in only:
            fetcher.fetch_options_years(start_year, end_year, force=force)

        if "volume_oi" in only:
            fetcher.fetch_option_volume_oi_years(start_year, end_year, force=force)

        if "vsurfd" in only:
            fetcher.fetch_vsurfd_years(start_year, end_year, force=force)

        if "crsp" in only:
            try:
                permnos = fetcher.get_universe_permnos()
                logger.info(f"[Phase0] 유니버스 permno: {len(permnos):,}개")
            except FileNotFoundError:
                logger.warning("[Phase0] secid_permno_map 없음 — CRSP 전체 유니버스 수집")
                permnos = None
            fetcher.fetch_crsp_daily_years(start_year, end_year, permnos=permnos, force=force)

        if "dlret" in only:
            fetcher.fetch_dlret(force=force)

        if "book_value" in only:
            fetcher.fetch_book_value(start_year=start_year, force=force)

        if "ibes" in only and not skip_ibes:
            fetcher.fetch_ibes_consensus(start_year=start_year, force=force)
            fetcher.fetch_ibes_crsp_link(force=force)

        if "ibes_link" in only:
            fetcher.fetch_ibes_crsp_link(force=force)

        if "reference" in only or "sp500" in only:
            fetcher.fetch_sp500_membership(force=force)
            fetcher.fetch_sp500_returns(start_year=start_year, end_year=end_year, force=force)

        if "reference" in only or "ticker_list" in only:
            fetcher.fetch_ticker_list(force=force)

        logger.info("[Phase0] 부분 수집 완료.")
        fetcher.close()
    except KeyboardInterrupt:
        logger.warning("[Phase0] 사용자 중단 — 이미 저장된 파일은 유지됩니다.")
        fetcher.close()
    except Exception as e:
        logger.error(f"[Phase0] 오류: {e}", exc_info=True)
        fetcher.close()
        raise
