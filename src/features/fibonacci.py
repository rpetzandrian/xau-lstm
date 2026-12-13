"""Bab 3.4.2 — Fitur Fibonacci Retracement dari swing bergulir.

Swing dihitung dari `window` bar terakhir (sama dengan panjang input LSTM),
jadi tidak ada lookahead. Proximity = |Close - Level| / (SwingHigh - SwingLow).
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def fib_column_name(ratio: float) -> str:
    """0.618 -> 'fib_prox_618', 0.0 -> 'fib_prox_000', 1.0 -> 'fib_prox_1000'."""
    return f"fib_prox_{round(ratio * 1000):03d}"


def compute_swings(high: pd.Series, low: pd.Series, window: int) -> pd.DataFrame:
    """Swing high/low bergulir; NaN sampai `window` bar pertama terkumpul."""
    # Swing butuh minimal 2 bar supaya punya rentang.
    if window < 2:
        raise ValueError("window swing harus >= 2")
    # Harga tertinggi dan terendah dalam `window` bar terakhir, termasuk bar saat ini.
    return pd.DataFrame(
        {
            "swing_high": high.rolling(window, min_periods=window).max(),
            "swing_low": low.rolling(window, min_periods=window).min(),
        }
    )


def fib_levels(swing_high: pd.Series, swing_low: pd.Series, ratio: float) -> pd.Series:
    """Harga level Fibonacci untuk satu rasio (dipakai juga oleh simulasi trading)."""
    # Rasio 0 = swing high, rasio 1 = swing low.
    return swing_high - (swing_high - swing_low) * ratio


def add_fib_proximity_features(
    df: pd.DataFrame,
    window: int,
    ratios: Iterable[float],
) -> pd.DataFrame:
    """Tambah kolom swing_high, swing_low, dan satu kolom proximity per rasio.

    Kolom swing disimpan karena simulasi trading memakainya untuk stop loss.
    """
    # Hitung swing high/low bergulir dan simpan di tabel.
    out = df.copy()
    swings = compute_swings(out["high"], out["low"], window)
    out[["swing_high", "swing_low"]] = swings

    # Rentang swing; bila nol dijadikan NaN supaya tidak terjadi pembagian dengan nol.
    swing_range = (swings["swing_high"] - swings["swing_low"]).where(lambda r: r > 0)
    # Untuk tiap rasio: cari harga levelnya, lalu jarak Close ke level dibagi rentang swing.
    for ratio in ratios:
        level = fib_levels(swings["swing_high"], swings["swing_low"], ratio)
        out[fib_column_name(ratio)] = (out["close"] - level).abs() / swing_range
    return out
