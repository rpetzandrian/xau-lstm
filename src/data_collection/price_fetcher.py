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
# Helper murni (tanpa I/O)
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
    # Cocokkan akhiran satuannya (m/h/d/wk), lalu kalikan dengan angka di depannya.
    for suffix, unit in INTERVAL_SUFFIXES.items():
        amount = interval.removesuffix(suffix)
        if amount != interval and amount.isdigit():
            return int(amount) * unit
    raise ValueError(f"Interval tidak dikenali: {interval!r}")


def earliest_available_start(interval: str, now: pd.Timestamp | None = None) -> pd.Timestamp | None:
    """Tanggal paling tua yang masih dilayani Yahoo untuk interval ini (None bila harian)."""
    # Data harian tidak punya batas historis.
    if not is_intraday(interval):
        return None
    # Hitung mundur 729 hari dari sekarang, dibulatkan ke awal hari.
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    return (now - pd.Timedelta(days=INTRADAY_MAX_DAYS)).normalize()


def clamp_start(
    start: str | pd.Timestamp,
    interval: str,
    now: pd.Timestamp | None = None,
) -> tuple[pd.Timestamp, bool]:
    """Geser start ke dalam jendela historis Yahoo; kembalikan (start, terpotong)."""
    # Samakan tanggal mulai ke zona UTC.
    requested = pd.Timestamp(start)
    if requested.tzinfo is None:
        requested = requested.tz_localize("UTC")
    else:
        requested = requested.tz_convert("UTC")

    # Bila masih dalam jangkauan Yahoo, pakai apa adanya; bila terlalu tua, geser ke batasnya.
    floor = earliest_available_start(interval, now=now)
    if floor is None or requested >= floor:
        return requested, False
    return floor, True


def normalize_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    """Rapikan hasil yfinance: kolom OHLCV, index UTC, tanpa duplikat."""
    df = raw.copy()

    # Ratakan kolom bertingkat dan buang kolom ganda.
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance mengembalikan (field, ticker); ambil level field saja.
        df.columns = df.columns.get_level_values(0)
    df.columns = pd.Index([str(c) for c in df.columns])
    df = df.loc[:, ~df.columns.duplicated()]

    # Pastikan kolom OHLCV lengkap, lalu ambil kolom itu saja.
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom OHLCV tidak lengkap dari yfinance: kurang {missing}")
    df = df[OHLCV_COLUMNS]

    # Samakan index waktu ke UTC.
    index = pd.DatetimeIndex(pd.to_datetime(df.index))
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    df.index = index.rename(INDEX_NAME)

    # Samakan tipe data: harga desimal, volume bilangan bulat (kosong = 0).
    df[["Open", "High", "Low", "Close"]] = df[["Open", "High", "Low", "Close"]].astype("float64")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0).astype("int64")

    # Buang timestamp ganda (ambil yang terakhir) dan urutkan menurut waktu.
    return df[~df.index.duplicated(keep="last")].sort_index()


def drop_incomplete_bars(
    df: pd.DataFrame,
    interval: str,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Buang bar yang periodenya belum selesai saat pengambilan."""
    if df.empty:
        return df
    # Bar dianggap selesai bila waktu mulainya sudah lewat satu interval penuh dari sekarang.
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    cutoff = now - interval_to_timedelta(interval)
    kept = df[df.index <= cutoff]

    # Catat jumlah bar yang dibuang.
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

    # Bila salah satu sisi kosong, hasilnya cukup data di sisi yang lain.
    if existing is None or existing.empty:
        return new.sort_index(), {"overlap": 0, "overlap_changed": 0, "added": len(new)}
    if new is None or new.empty:
        return existing.sort_index(), {"overlap": 0, "overlap_changed": 0, "added": 0}

    # Hitung bar yang ada di kedua data, dan berapa yang nilainya berbeda.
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

    # Ringkasan penggabungan untuk log.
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
    # Tentukan tanggal mulai yang masih dilayani Yahoo.
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    effective_start, truncated = clamp_start(start, interval, now=now)

    # Beri peringatan bila tanggal mulai terpaksa digeser.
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

    # Unduh dari Yahoo Finance dengan harga asli (tanpa penyesuaian).
    raw = yf.download(
        tickers=ticker,
        start=effective_start.date(),
        end=None if end is None else pd.Timestamp(end).date(),
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    # Hasil kosong = koneksi, simbol, atau rentang tanggal bermasalah.
    if raw is None or raw.empty:
        raise ValueError(
            f"yfinance tidak mengembalikan data untuk {ticker} "
            f"({effective_start.date()} -> {end or 'sekarang'}, interval={interval}). "
            "Cek koneksi internet, ejaan simbol, atau batas historis interval tersebut."
        )

    # Rapikan formatnya, lalu buang bar terakhir yang belum tutup.
    df = normalize_ohlcv(raw)
    if drop_unclosed:
        df = drop_incomplete_bars(df, interval, now=now)

    if df.empty:
        raise ValueError("Semua bar terbuang setelah normalisasi — rentang terlalu sempit?")

    logger.info("Terunduh %d bar | %s -> %s", len(df), df.index[0], df.index[-1])
    return df


def load_price_data(path: Path | str) -> pd.DataFrame:
    """Baca CSV OHLCV; kembalikan DataFrame kosong bila file belum ada."""
    # File belum ada = dataset kosong (unduhan pertama).
    path = Path(path)
    if not path.exists():
        logger.info("Belum ada file di %s — dianggap dataset kosong.", path)
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    # Baca CSV dan rapikan dengan aturan yang sama seperti hasil unduhan.
    df = pd.read_csv(path, index_col=INDEX_NAME, parse_dates=[INDEX_NAME])
    df = normalize_ohlcv(df)
    logger.info("Dibaca %d bar dari %s | %s -> %s", len(df), path, df.index[0], df.index[-1])
    return df


def save_price_data(df: pd.DataFrame, path: Path | str) -> None:
    """Tulis DataFrame OHLCV ke CSV dengan format yang sama seperti file lama."""
    # Buat foldernya bila belum ada, lalu tulis CSV.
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

    # Baca data yang sudah tersimpan.
    existing = load_price_data(path)
    n_before = len(existing)

    # Belum ada data: unduh penuh dari START_DATE.
    if existing.empty:
        fetch_start = start
        logger.info("Mode unduh penuh (belum ada data sebelumnya).")
    else:
        # Sudah ada data: lanjutkan dari hari bar terakhir saja.
        last = existing.index[-1]
        fetch_start = last.normalize()  # mulai dari awal hari bar terakhir
        logger.info("Mode inkremental: bar terakhir %s, lanjut dari %s", last, fetch_start.date())

        # Ingatkan bila sebagian riwayat sudah tidak bisa diunduh ulang dari Yahoo.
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

    # Unduh bar baru, lalu gabungkan dengan data lama.
    fresh = fetch_price_data(ticker, fetch_start, end=end, interval=interval, now=now)
    combined, merge_stats = merge_price_data(existing, fresh, prefer=prefer)

    # Ringkasan untuk ditampilkan di terminal.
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
    # Beri tahu bila Yahoo mengirim nilai yang berbeda untuk bar yang sudah tersimpan.
    if merge_stats["overlap_changed"]:
        logger.warning(
            "%d bar overlap punya nilai berbeda dari data lama. Dengan prefer='%s', "
            "yang dipakai adalah versi %s.",
            merge_stats["overlap_changed"],
            prefer,
            "lama" if prefer == "existing" else "baru",
        )

    # Tulis kembali ke file yang sama.
    if save:
        save_price_data(combined, path)

    return combined, stats
