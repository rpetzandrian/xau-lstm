"""Bab 3.2 — Pengambilan data makro mentah dari FRED (DXY, FFR, CPI) dan riwayat
rilis CPI dari ALFRED. Tanpa forward-fill; penyelarasan ke H1 di macro_features.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

INDEX_NAME = "Date"


class FredClient(Protocol):
    """Bagian dari `fredapi.Fred` yang dipakai modul ini — bisa diganti tiruan di test."""

    def get_series(self, series_id: str, observation_start=None, observation_end=None): ...

    def get_series_all_releases(self, series_id: str, realtime_start=None): ...


# ---------------------------------------------------------------------------
# Helper murni (tanpa I/O — ini yang di-unit-test)
# ---------------------------------------------------------------------------


def combine_series(raw: Mapping[str, pd.Series], columns: Mapping[str, str]) -> pd.DataFrame:
    """Gabungkan beberapa seri FRED menjadi satu DataFrame (outer join per tanggal)."""
    missing = [sid for sid in columns if sid not in raw]
    if missing:
        raise ValueError(f"Seri FRED tidak ada di hasil unduhan: {missing}")

    frame = pd.DataFrame(
        {columns[sid]: pd.to_numeric(raw[sid], errors="coerce") for sid in columns}
    )
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).rename(INDEX_NAME)
    return frame.dropna(how="all").sort_index()


# ---------------------------------------------------------------------------
# I/O: unduh, baca, tulis
# ---------------------------------------------------------------------------


def make_client(api_key: str | None) -> FredClient:
    """Buat klien `fredapi.Fred`; gagal lebih awal dengan pesan jelas bila key kosong."""
    if not api_key:
        raise ValueError(
            "FRED_API_KEY kosong. Isi di .env (gratis dari "
            "https://fredaccount.stlouisfed.org/apikeys)."
        )
    from fredapi import Fred

    return Fred(api_key=api_key)


def fetch_macro_series(
    series: Mapping[str, str],
    start: str | pd.Timestamp,
    client: FredClient,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Unduh observasi tiap seri FRED dan gabungkan menjadi satu DataFrame mentah."""
    raw = {}
    for sid in series:
        logger.info(
            "Mengunduh FRED %s | %s -> %s",
            sid,
            pd.Timestamp(start).date(),
            "terbaru" if end is None else pd.Timestamp(end).date(),
        )
        s = client.get_series(sid, observation_start=start, observation_end=end)
        if s is None or s.dropna().empty:
            raise ValueError(f"FRED tidak mengembalikan observasi untuk {sid} sejak {start}.")
        raw[sid] = s

    df = combine_series(raw, series)
    logger.info("Terunduh %d tanggal | %s -> %s", len(df), df.index[0].date(), df.index[-1].date())
    return df


def fetch_release_history(
    series_id: str,
    start: str | pd.Timestamp,
    client: FredClient,
) -> pd.DataFrame:
    """Riwayat vintage ALFRED: nilai tiap periode sejak tanggal diketahui.

    realtime_start <= start dipotong oleh FRED, bukan tanggal rilis asli.
    """
    logger.info("Mengunduh vintage ALFRED %s sejak %s", series_id, pd.Timestamp(start).date())
    raw = client.get_series_all_releases(series_id, realtime_start=start)
    if raw is None or raw.empty:
        raise ValueError(f"ALFRED tidak mengembalikan vintage untuk {series_id} sejak {start}.")

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw["date"]),
            "realtime_start": pd.to_datetime(raw["realtime_start"]),
            "value": pd.to_numeric(raw["value"], errors="coerce"),
        }
    )
    df = df.sort_values(["realtime_start", "date"]).reset_index(drop=True)
    logger.info(
        "Terunduh %d baris vintage | %d tanggal rilis",
        len(df),
        df["realtime_start"].nunique(),
    )
    return df


def save_release_history(df: pd.DataFrame, path: Path | str) -> None:
    """Tulis riwayat vintage ke CSV (menimpa file lama)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Disimpan %d baris vintage ke %s", len(df), path)


def load_release_history(path: Path | str) -> pd.DataFrame:
    """Baca CSV riwayat vintage hasil `save_release_history()`."""
    return pd.read_csv(path, parse_dates=["date", "realtime_start"])


def load_macro_data(path: Path | str) -> pd.DataFrame:
    """Baca CSV makro mentah; kembalikan DataFrame kosong bila file belum ada."""
    path = Path(path)
    if not path.exists():
        logger.info("Belum ada file di %s — dianggap dataset kosong.", path)
        return pd.DataFrame()
    return pd.read_csv(path, index_col=INDEX_NAME, parse_dates=[INDEX_NAME])


def save_macro_data(df: pd.DataFrame, path: Path | str) -> None:
    """Tulis DataFrame makro mentah ke CSV (menimpa file lama)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.index.name = INDEX_NAME
    df.to_csv(path)
    logger.info("Disimpan %d tanggal x %d seri ke %s", len(df), df.shape[1], path)
