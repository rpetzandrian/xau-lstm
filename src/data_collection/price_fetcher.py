"""Bab 3.2 — Pengambilan OHLCV emas (GC=F) per jam dari Yahoo Finance.

update_price_data() hanya menambah bar baru (riwayat lama tidak ditimpa) karena
Yahoo hanya melayani data H1 ±730 hari terakhir. Bar terakhir yang belum tutup
dibuang.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from src.utils.logger import get_logger

logger = get_logger(__name__)

INDEX_NAME = "Datetime"
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# Interval yang tunduk pada batas historis intraday Yahoo Finance.
INTRADAY_INTERVALS = frozenset({"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"})

# Batas Yahoo "730 hari", dikurangi 1 hari supaya permintaan di tepi tetap dilayani.
INTRADAY_MAX_DAYS = 729


# ---------------------------------------------------------------------------
# Helper murni (tanpa I/O — ini yang di-unit-test)
# ---------------------------------------------------------------------------


def is_intraday(interval: str) -> bool:
    """True bila interval tunduk pada batas historis intraday Yahoo."""
    return interval in INTRADAY_INTERVALS


# "1mo" tidak didukung karena panjang bulan tidak tetap.
INTERVAL_SUFFIXES = {
    "m": pd.Timedelta(minutes=1),
    "h": pd.Timedelta(hours=1),
    "d": pd.Timedelta(days=1),
    "wk": pd.Timedelta(weeks=1),
}


def interval_to_timedelta(interval: str) -> pd.Timedelta:
    """Ubah string interval gaya yfinance ("1h", "15m", "1d") jadi Timedelta."""
    for suffix, unit in INTERVAL_SUFFIXES.items():
        amount = interval.removesuffix(suffix)
        if amount != interval and amount.isdigit():
            return int(amount) * unit
    raise ValueError(f"Interval tidak dikenali: {interval!r}")


def earliest_available_start(interval: str, now: pd.Timestamp | None = None) -> pd.Timestamp | None:
    """Tanggal paling tua yang masih dilayani Yahoo untuk interval ini (None bila harian)."""
    if not is_intraday(interval):
        return None
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    return (now - pd.Timedelta(days=INTRADAY_MAX_DAYS)).normalize()


def clamp_start(
    start: str | pd.Timestamp,
    interval: str,
    now: pd.Timestamp | None = None,
) -> tuple[pd.Timestamp, bool]:
    """Geser start ke dalam jendela historis Yahoo; kembalikan (start, terpotong)."""
    requested = pd.Timestamp(start)
    if requested.tzinfo is None:
        requested = requested.tz_localize("UTC")
    else:
        requested = requested.tz_convert("UTC")

    floor = earliest_available_start(interval, now=now)
    if floor is None or requested >= floor:
        return requested, False
    return floor, True


def normalize_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    """Rapikan hasil yfinance: kolom OHLCV, index UTC, tanpa duplikat."""
    df = raw.copy()

    if isinstance(df.columns, pd.MultiIndex):
        # yfinance mengembalikan (field, ticker); ambil level field saja.
        df.columns = df.columns.get_level_values(0)
    df.columns = pd.Index([str(c) for c in df.columns])
    df = df.loc[:, ~df.columns.duplicated()]

    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom OHLCV tidak lengkap dari yfinance: kurang {missing}")
    df = df[OHLCV_COLUMNS]

    index = pd.DatetimeIndex(pd.to_datetime(df.index))
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    df.index = index.rename(INDEX_NAME)

    df[["Open", "High", "Low", "Close"]] = df[["Open", "High", "Low", "Close"]].astype("float64")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0).astype("int64")

    return df[~df.index.duplicated(keep="last")].sort_index()


def drop_incomplete_bars(
    df: pd.DataFrame,
    interval: str,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Buang bar yang periodenya belum selesai saat pengambilan."""
    if df.empty:
        return df
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    cutoff = now - interval_to_timedelta(interval)
    kept = df[df.index <= cutoff]

    dropped = len(df) - len(kept)
    if dropped:
        logger.info("Membuang %d bar yang belum tutup (batas final: %s)", dropped, cutoff)
    return kept


def merge_price_data(
    existing: pd.DataFrame,
    new: pd.DataFrame,
    prefer: str = "existing",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Gabungkan data lama & baru per timestamp; default data lama menang saat bentrok."""
    if prefer not in {"existing", "new"}:
        raise ValueError("prefer harus 'existing' atau 'new'")

    if existing is None or existing.empty:
        return new.sort_index(), {"overlap": 0, "overlap_changed": 0, "added": len(new)}
    if new is None or new.empty:
        return existing.sort_index(), {"overlap": 0, "overlap_changed": 0, "added": 0}

    overlap_idx = existing.index.intersection(new.index)
    changed = 0
    if len(overlap_idx):
        lhs = existing.loc[overlap_idx, OHLCV_COLUMNS]
        rhs = new.loc[overlap_idx, OHLCV_COLUMNS]
        changed = int((~lhs.eq(rhs)).any(axis=1).sum())

    # Yang ditaruh belakangan menang, karena duplikat dibuang dengan keep="last".
    ordered = [new, existing] if prefer == "existing" else [existing, new]
    combined = pd.concat(ordered)
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    combined.index.name = INDEX_NAME

    stats = {
        "overlap": len(overlap_idx),
        "overlap_changed": changed,
        "added": len(combined) - len(existing),
    }
    return combined, stats


# ---------------------------------------------------------------------------
# I/O: unduh, baca, tulis
# ---------------------------------------------------------------------------


def fetch_price_data(
    ticker: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp | None = None,
    interval: str = "1h",
    drop_unclosed: bool = True,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Unduh OHLCV satu rentang; start digeser otomatis bila di luar jendela Yahoo."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    effective_start, truncated = clamp_start(start, interval, now=now)

    if truncated:
        logger.warning(
            "data terpotong: %s hanya melayani interval %s sampai %s ke belakang, "
            "sedangkan start yang diminta %s. Start digeser ke %s — sesuaikan "
            "START_DATE di config.py, atau pakai update_price_data() supaya "
            "riwayat lama yang sudah tersimpan tidak hilang.",
            ticker,
            interval,
            pd.Timestamp(effective_start).date(),
            pd.Timestamp(start).date() if not isinstance(start, str) else start,
            effective_start.date(),
        )

    logger.info(
        "Mengunduh %s | %s -> %s | interval=%s",
        ticker,
        effective_start.date(),
        "sekarang" if end is None else pd.Timestamp(end).date(),
        interval,
    )

    raw = yf.download(
        tickers=ticker,
        start=effective_start.date(),
        end=None if end is None else pd.Timestamp(end).date(),
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    if raw is None or raw.empty:
        raise ValueError(
            f"yfinance tidak mengembalikan data untuk {ticker} "
            f"({effective_start.date()} -> {end or 'sekarang'}, interval={interval}). "
            "Cek koneksi internet, ejaan simbol, atau batas historis interval tersebut."
        )

    df = normalize_ohlcv(raw)
    if drop_unclosed:
        df = drop_incomplete_bars(df, interval, now=now)

    if df.empty:
        raise ValueError("Semua bar terbuang setelah normalisasi — rentang terlalu sempit?")

    logger.info("Terunduh %d bar | %s -> %s", len(df), df.index[0], df.index[-1])
    return df


def load_price_data(path: Path | str) -> pd.DataFrame:
    """Baca CSV OHLCV; kembalikan DataFrame kosong bila file belum ada."""
    path = Path(path)
    if not path.exists():
        logger.info("Belum ada file di %s — dianggap dataset kosong.", path)
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    df = pd.read_csv(path, index_col=INDEX_NAME, parse_dates=[INDEX_NAME])
    df = normalize_ohlcv(df)
    logger.info("Dibaca %d bar dari %s | %s -> %s", len(df), path, df.index[0], df.index[-1])
    return df


def save_price_data(df: pd.DataFrame, path: Path | str) -> None:
    """Tulis DataFrame OHLCV ke CSV dengan format yang sama seperti file lama."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.index.name = INDEX_NAME
    df.to_csv(path)
    logger.info("Disimpan %d bar ke %s", len(df), path)


def update_price_data(
    path: Path | str,
    ticker: str,
    start: str | pd.Timestamp,
    interval: str = "1h",
    end: str | pd.Timestamp | None = None,
    prefer: str = "existing",
    save: bool = True,
    now: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Lanjutkan dataset yang ada sampai bar tertutup terakhir, lalu tulis balik."""
    path = Path(path)
    now = pd.Timestamp.now(tz="UTC") if now is None else now

    existing = load_price_data(path)
    n_before = len(existing)

    if existing.empty:
        fetch_start = start
        logger.info("Mode unduh penuh (belum ada data sebelumnya).")
    else:
        last = existing.index[-1]
        fetch_start = last.normalize()  # mulai dari awal hari bar terakhir
        logger.info("Mode inkremental: bar terakhir %s, lanjut dari %s", last, fetch_start.date())

        floor = earliest_available_start(interval, now=now)
        if floor is not None and existing.index[0] < floor:
            logger.warning(
                "data terpotong: riwayat tersimpan mulai %s, sedangkan Yahoo kini hanya "
                "melayani interval %s sampai %s. Bagian sebelum tanggal itu TIDAK bisa "
                "diunduh ulang — jaga file %s dan jangan menimpanya dengan unduh penuh.",
                existing.index[0].date(),
                interval,
                floor.date(),
                path.name,
            )

    fresh = fetch_price_data(ticker, fetch_start, end=end, interval=interval, now=now)
    combined, merge_stats = merge_price_data(existing, fresh, prefer=prefer)

    stats = {
        "sebelum": n_before,
        "diunduh": len(fresh),
        "ditambahkan": merge_stats["added"],
        "overlap": merge_stats["overlap"],
        "overlap_berbeda": merge_stats["overlap_changed"],
        "sesudah": len(combined),
        "mulai": combined.index[0],
        "sampai": combined.index[-1],
    }

    logger.info(
        "Update: %d -> %d bar (+%d baru, %d overlap, %d di antaranya berbeda nilai)",
        stats["sebelum"],
        stats["sesudah"],
        stats["ditambahkan"],
        stats["overlap"],
        stats["overlap_berbeda"],
    )
    if merge_stats["overlap_changed"]:
        logger.warning(
            "%d bar overlap punya nilai berbeda dari data lama. Dengan prefer='%s', "
            "yang dipakai adalah versi %s.",
            merge_stats["overlap_changed"],
            prefer,
            "lama" if prefer == "existing" else "baru",
        )

    if save:
        save_price_data(combined, path)

    return combined, stats
