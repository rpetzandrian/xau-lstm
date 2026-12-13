"""Bab 3.3.2 — Pembagian data kronologis tanpa shuffle."""

from __future__ import annotations

import math

import pandas as pd


def time_series_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Potong df menjadi (train, val, test) berurutan waktu menurut rasio jumlah baris."""
    # Periksa dulu: rasio harus berjumlah 1 dan data harus urut waktu.
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(r <= 0 for r in ratios) or not math.isclose(sum(ratios), 1.0):
        raise ValueError(f"Rasio split harus positif dan berjumlah 1, dapat {ratios}")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Index harus urut waktu naik sebelum di-split")

    # Hitung batas tiap bagian dari jumlah baris, lalu potong berurutan tanpa diacak.
    n = len(df)
    train_end = round(n * train_ratio)
    val_end = train_end + round(n * val_ratio)
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]
