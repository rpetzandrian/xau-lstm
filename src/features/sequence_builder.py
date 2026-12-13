"""Bab 3.4.4 — Sliding window: X = 115 bar fitur, y = return t+1..t+24.

Target berupa return (bukan harga) dari Close mentah; Close_t disimpan sebagai
anchor untuk mengembalikan prediksi ke skala harga.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def anchor_positions(
    n_bars: int, seq_len: int, horizon: int, stride: int, first_anchor: int | None = None
) -> np.ndarray:
    """Posisi anchor yang punya histori seq_len bar dan target horizon bar penuh.

    first_anchor menyamakan anchor pertama antar panjang window (eksperimen window).
    """
    if seq_len < 1 or horizon < 1 or stride < 1:
        raise ValueError("seq_len, horizon, dan stride harus >= 1")
    # Anchor pertama harus punya cukup bar di belakangnya untuk satu jendela input.
    start = seq_len - 1 if first_anchor is None else max(seq_len - 1, first_anchor)
    # Anchor terakhir harus masih punya `horizon` bar di depannya untuk target.
    return np.arange(start, n_bars - horizon, stride)


def build_sequences(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    close: pd.Series,
    seq_len: int,
    horizon: int,
    stride: int,
    first_anchor: int | None = None,
) -> dict[str, np.ndarray]:
    """Bentuk X, y, dan metadata anchor dari satu split.

    Jendela tidak melintasi batas split karena dibentuk per split.
    """
    # Fitur dan harga harus berada di waktu yang sama.
    if not df.index.equals(close.index):
        raise ValueError("Index fitur dan close harus sama persis")

    # Ambil nilai fitur dan pastikan tidak ada yang kosong.
    features = df[list(feature_columns)].to_numpy(dtype="float32")
    if np.isnan(features).any():
        raise ValueError("Fitur masih mengandung NaN")
    prices = close.to_numpy(dtype="float64")
    index = pd.DatetimeIndex(df.index)
    # Disimpan sebagai datetime64 UTC tanpa zona (format .npz tidak menyimpan tz).
    times = (index if index.tz is None else index.tz_convert("UTC").tz_localize(None)).to_numpy()

    # Tentukan posisi anchor, lalu posisi input (t-114..t) dan target (t+1..t+24) relatif ke anchor.
    anchors = anchor_positions(len(df), seq_len, horizon, stride, first_anchor)
    input_offsets = np.arange(-seq_len + 1, 1)
    target_offsets = np.arange(1, horizon + 1)

    # Ambil potongan fitur untuk input dan harga masa depan untuk target.
    X = features[anchors[:, None] + input_offsets]
    future = prices[anchors[:, None] + target_offsets]
    anchor_prices = prices[anchors]
    # Target = perubahan harga relatif terhadap Close di anchor.
    y = future / anchor_prices[:, None] - 1

    # Simpan juga harga dan waktu anchor untuk mengembalikan prediksi ke USD.
    return {
        "X": X,
        "y": y.astype("float32"),
        "anchor_prices": anchor_prices,
        "anchor_times": times[anchors],
        "target_times": times[anchors[:, None] + target_offsets],
    }


def returns_to_price(anchor_prices: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Close_pred_{t+h} = Close_t x (1 + Return_pred_h), per baris sampel."""
    return np.asarray(anchor_prices, dtype="float64")[:, None] * (1 + np.asarray(returns))
