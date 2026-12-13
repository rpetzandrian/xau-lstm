"""Bab IV — Segmentasi kondisi pasar: performa model per jenis jendela uji.

Dipakai untuk menguji dugaan bahwa selisih performa validasi vs uji terkait
perubahan kondisi pasar. Tidak melatih apa pun; hanya membaca prediksi yang ada.

Segmen ditentukan dari harga AKTUAL 24 jam setelah anchor (ex-post), jadi ini
alat diagnosis, bukan aturan yang bisa dipakai saat prediksi dibuat.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def segment_masks(
    y_true: np.ndarray, anchor_prices: np.ndarray
) -> tuple[dict[str, np.ndarray], float]:
    """Mask jendela per segmen arah (return t+H aktual) & volatilitas (dibagi di median).

    Volatilitas = (harga aktual tertinggi − terendah selama horizon) / harga anchor.
    Mengembalikan (masks, ambang volatilitas).
    """
    y_true = np.asarray(y_true, dtype="float64")
    anchors = np.asarray(anchor_prices, dtype="float64")
    # Arah pasar: return aktual di jam terakhir (t+24) positif atau tidak.
    up = y_true[:, -1] > 0
    # Volatilitas: rentang harga aktual selama 24 jam dibagi harga anchor.
    path = anchors[:, None] * (1 + y_true)
    price_range = (path.max(axis=1) - path.min(axis=1)) / anchors
    # Bagi dua kelompok volatilitas di nilai mediannya.
    threshold = float(np.median(price_range))
    high = price_range > threshold
    masks = {
        "Harga naik": up,
        "Harga turun": ~up,
        "Volatilitas rendah": ~high,
        "Volatilitas tinggi": high,
    }
    return masks, threshold


def segment_metrics(
    actual_prices: np.ndarray,
    predicted_prices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    masks: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """MAE & RMSE (USD, per jendela lalu dirata-rata) + ketepatan arah t+H per segmen."""
    # Hitung error dan ketepatan arah tiap jendela sekali saja.
    err = np.asarray(predicted_prices, dtype="float64") - np.asarray(actual_prices, dtype="float64")
    mae = np.abs(err).mean(axis=1)
    rmse = np.sqrt((err**2).mean(axis=1))
    direction = np.sign(np.asarray(y_pred)[:, -1]) == np.sign(np.asarray(y_true)[:, -1])
    # Baris pertama: semua jendela tanpa dibagi segmen.
    rows = [
        {
            "segmen": "Semua",
            "n": len(mae),
            "MAE": mae.mean(),
            "RMSE": rmse.mean(),
            "arah_pct": direction.mean() * 100,
        }
    ]
    # Baris berikutnya: rata-rata untuk jendela yang masuk tiap segmen.
    for name, mask in masks.items():
        rows.append(
            {
                "segmen": name,
                "n": int(mask.sum()),
                "MAE": mae[mask].mean(),
                "RMSE": rmse[mask].mean(),
                "arah_pct": direction[mask].mean() * 100,
            }
        )
    return pd.DataFrame(rows)


def split_drift(y_by_split: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Komposisi arah & rata-rata return t+H aktual tiap periode data."""
    # Untuk tiap periode data, hitung porsi naik/turun dan rata-rata return t+24.
    rows = []
    for split, y in y_by_split.items():
        final = np.asarray(y)[:, -1]
        rows.append(
            {
                "data": split,
                "n": len(final),
                "naik_pct": (final > 0).mean() * 100,
                "turun_pct": (final <= 0).mean() * 100,
                "return_t24_rata2_pct": final.mean() * 100,
            }
        )
    return pd.DataFrame(rows)


def prediction_bias(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Rata-rata prediksi vs aktual return t+H (%), dan porsi jendela yang diprediksi naik."""
    # Bandingkan prediksi dan aktual di jam terakhir; selisih rata-ratanya = bias.
    pred, actual = np.asarray(y_pred)[:, -1], np.asarray(y_true)[:, -1]
    return {
        "pred_t24_rata2_pct": pred.mean() * 100,
        "aktual_t24_rata2_pct": actual.mean() * 100,
        "bias_t24_pct": (pred - actual).mean() * 100,
        "prediksi_naik_pct": (pred > 0).mean() * 100,
    }
