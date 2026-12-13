from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

INDEX_NAME = "datetime"
PRICE_COLUMNS = ["open", "high", "low", "close"]
FILLED_FLAG = "is_filled"


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Nama kolom & index jadi huruf kecil (`Close` -> `close`, `Datetime` -> `datetime`)."""
    # Salin dulu supaya data asli tidak berubah.
    out = df.copy()
    out.columns = pd.Index([str(c).lower() for c in out.columns])
    out.index.name = INDEX_NAME
    return out


def snap_to_grid(df: pd.DataFrame, freq: str = "1h") -> tuple[pd.DataFrame, int]:
    """Geser bar di luar grid (mis. 13:30) ke slot berikutnya (ceil, tanpa lookahead).

    Bila bertabrakan dengan bar on-grid, bar on-grid dipertahankan.
    """
    # Cari bar yang waktunya tidak tepat di jam bulat.
    index = pd.DatetimeIndex(df.index)
    off_grid = index != index.floor(freq)
    n_off = int(off_grid.sum())
    if not n_off:
        return df, 0

    # Geser bar tersebut ke jam bulat berikutnya.
    out = df.copy()
    out.index = index.where(~off_grid, index.ceil(freq))

    # Urutkan supaya bar on-grid menang saat duplikat dibuang (keep="first").
    order = np.lexsort((off_grid, out.index.asi8))
    out = out.iloc[order]
    out = out[~out.index.duplicated(keep="first")]
    return out, n_off


def expected_open_slots(
    start: pd.Timestamp,
    end: pd.Timestamp,
    freq: str,
    market_tz: str,
    daily_close_hour: int,
    daily_reopen_hour: int,
) -> pd.DatetimeIndex:
    """Slot grid yang menurut jadwal reguler pasar buka (jam lokal bursa, DST ikut)."""
    # Buat semua slot per jam dari awal sampai akhir data, lalu ubah ke jam New York.
    grid = pd.date_range(start, end, freq=freq)
    local = grid.tz_convert(market_tz)
    hour, dow = local.hour, local.dayofweek  # Senin=0 ... Minggu=6

    # Jeda harian: pukul 17.00-18.00 waktu New York.
    daily_break = (hour >= daily_close_hour) & (hour < daily_reopen_hour)
    # Akhir pekan: Jumat setelah tutup, Sabtu penuh, dan Minggu sebelum buka.
    weekend = (
        ((dow == 4) & (hour >= daily_close_hour))
        | (dow == 5)
        | ((dow == 6) & (hour < daily_reopen_hour))
    )
    # Sisakan slot saat pasar seharusnya buka.
    return grid[~(daily_break | weekend)]


def forward_fill_missing(
    df: pd.DataFrame,
    freq: str,
    market_tz: str,
    daily_close_hour: int,
    daily_reopen_hour: int,
    max_gap_bars: int,
) -> tuple[pd.DataFrame, dict]:
    """Isi bar yang hilang di jam pasar buka dengan Close terakhir.

    Tidak diisi: lubang yang menempel ke jadwal tutup (early close karena libur)
    dan lubang lebih panjang dari max_gap_bars. Bar isian ditandai is_filled.
    """
    # Cegah pengisian dua kali dan pastikan kolom harga lengkap.
    if FILLED_FLAG in df.columns:
        raise ValueError(f"Kolom {FILLED_FLAG!r} sudah ada — data sudah pernah diisi?")
    missing_cols = [c for c in PRICE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom harga tidak lengkap: kurang {missing_cols}")

    # Susun daftar slot yang seharusnya ada menurut jadwal pasar.
    index = pd.DatetimeIndex(df.index)
    expected = expected_open_slots(
        index[0], index[-1], freq, market_tz, daily_close_hour, daily_reopen_hour
    )

    # Batas sesi = dua slot buka berurutan yang dipisah jadwal tutup.
    closes_after = np.r_[(expected[1:] - expected[:-1]) > pd.Timedelta(freq), True]
    session_id = np.cumsum(np.r_[False, closes_after[:-1]])

    # Slot yang seharusnya ada tetapi tidak muncul di data = bar hilang.
    is_missing = ~expected.isin(index)
    missing = expected[is_missing]
    slots = pd.DataFrame(
        {
            # Slot hilang dengan jumlah bar-ada-sebelumnya yang sama = satu lubang.
            "lubang": index.searchsorted(missing),
            "sesi": session_id[is_missing],
            "sebelum_tutup": closes_after[is_missing],
        }
    )
    # Satu lubang bisa melintasi jadwal tutup, jadi dinilai per potongan sesi dulu.
    pieces = slots.groupby(["lubang", "sesi"])["sebelum_tutup"].agg(["size", "any"])
    # Menempel ke jadwal tutup = early close karena libur, bukan data hilang.
    piece_early = pieces["any"]
    piece_long = pieces["size"] > max_gap_bars

    # Satu potongan libur membuat seluruh lubang dianggap libur.
    per_gap = pd.DataFrame(
        {
            "early_close": piece_early.groupby(level="lubang").any(),
            "too_long": piece_long.groupby(level="lubang").any(),
        }
    )
    # Yang boleh diisi: bukan early close dan tidak melebihi batas panjang lubang.
    per_gap["too_long"] &= ~per_gap["early_close"]
    fillable = ~per_gap["early_close"] & ~per_gap["too_long"]
    early_close, too_long = per_gap["early_close"], per_gap["too_long"]

    # Ambil waktu semua bar yang akan diisi.
    to_fill = missing[fillable.reindex(slots["lubang"]).to_numpy()]

    # Tandai semua bar asli sebagai bukan isian.
    out = df.copy()
    out[FILLED_FLAG] = False
    if len(to_fill):
        # Sisipkan slot kosong, lalu isi OHLC-nya dengan Close terakhir yang valid.
        out = out.reindex(index.union(to_fill))
        new = out[FILLED_FLAG].isna()
        last_close = out["close"].ffill()
        for col in PRICE_COLUMNS:
            out.loc[new, col] = last_close[new]
        # Tidak ada transaksi di bar isian, jadi volumenya 0.
        if "volume" in out.columns:
            out.loc[new, "volume"] = 0
            out["volume"] = out["volume"].astype(df["volume"].dtype)
        out[FILLED_FLAG] = out[FILLED_FLAG].astype(bool)
        out.index.name = df.index.name

    # Ringkasan untuk tabel missing value (Bab IV).
    stats = {
        "slot_buka_diharapkan": len(expected),
        "slot_hilang": len(missing),
        "lubang": len(per_gap),
        "lubang_diisi": int(fillable.sum()),
        "bar_diisi": len(to_fill),
        "lubang_early_close": int(early_close.sum()),
        "lubang_libur_panjang": int(too_long.sum()),
    }
    logger.info(
        "Forward fill: %d bar diisi dari %d lubang (<= %d bar). Dibiarkan: %d lubang "
        "early close, %d lubang panjang (libur)",
        stats["bar_diisi"],
        stats["lubang_diisi"],
        max_gap_bars,
        stats["lubang_early_close"],
        stats["lubang_libur_panjang"],
    )
    return out, stats


def list_filled_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Rangkuman tiap rangkaian bar hasil isian: mulai, selesai, jumlah bar."""
    # Tidak ada bar isian = tabel kosong.
    if FILLED_FLAG not in df.columns or not df[FILLED_FLAG].any():
        return pd.DataFrame(columns=["mulai", "selesai", "bar"])
    # Beri nomor tiap rangkaian bar berurutan dengan status yang sama, lalu ambil yang isian.
    flag = df[FILLED_FLAG].to_numpy()
    run_id = np.cumsum(np.r_[True, flag[1:] != flag[:-1]])
    runs = pd.DataFrame({"t": df.index, "run": run_id})[flag]
    # Ringkas tiap rangkaian: waktu mulai, waktu selesai, dan jumlah barnya.
    grouped = runs.groupby("run")["t"]
    return pd.DataFrame(
        {"mulai": grouped.first(), "selesai": grouped.last(), "bar": grouped.size()}
    ).reset_index(drop=True)


def clean_price_data(
    df: pd.DataFrame,
    freq: str,
    market_tz: str,
    daily_close_hour: int,
    daily_reopen_hour: int,
    max_gap_bars: int,
) -> tuple[pd.DataFrame, dict]:
    """Pintu utama Bab 3.3: kolom huruf kecil -> snap ke grid -> forward fill."""
    # 1) Seragamkan nama kolom, lalu 2) geser bar yang tidak tepat di jam bulat.
    out = standardize_columns(df)
    out, n_snapped = snap_to_grid(out, freq)
    if n_snapped:
        logger.info("Menggeser %d bar di luar grid %s ke slot berikutnya", n_snapped, freq)

    # 3) Isi bar yang hilang di jam pasar buka.
    out, stats = forward_fill_missing(
        out, freq, market_tz, daily_close_hour, daily_reopen_hour, max_gap_bars
    )
    stats = {"bar_awal": len(df), "bar_digeser": n_snapped, **stats, "bar_akhir": len(out)}
    return out, stats
