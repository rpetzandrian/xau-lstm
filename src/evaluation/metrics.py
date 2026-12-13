"""Bab 3.8 — Metrik evaluasi: MAE/RMSE/MAPE per jendela (dirata-rata), R² pooled,
dan ketepatan arah.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)


def naive_baseline_predict(n_windows: int, horizon: int) -> np.ndarray:
    """Prediksi naif: return 0 di semua jam (harga dianggap tetap)."""
    # Return 0 berarti harga masa depan = harga terakhir.
    return np.zeros((n_windows, horizon), dtype="float32")


def evaluate_rolling_windows(
    actual_prices: np.ndarray, predicted_prices: np.ndarray
) -> tuple[dict[str, float], pd.DataFrame]:
    """Metrik per jendela + ringkasan; input (n_jendela, horizon) di skala harga."""
    # Samakan tipe data dan pastikan bentuk keduanya sama.
    actual = np.asarray(actual_prices, dtype="float64")
    predicted = np.asarray(predicted_prices, dtype="float64")
    if actual.shape != predicted.shape or actual.ndim != 2:
        raise ValueError(f"Bentuk tidak cocok: actual {actual.shape}, predicted {predicted.shape}")

    # Hitung MAE, RMSE, dan MAPE untuk tiap jendela 24 jam.
    per_window = pd.DataFrame(
        {
            "MAE": [mean_absolute_error(a, p) for a, p in zip(actual, predicted, strict=True)],
            "RMSE": [root_mean_squared_error(a, p) for a, p in zip(actual, predicted, strict=True)],
            "MAPE": [
                mean_absolute_percentage_error(a, p) * 100
                for a, p in zip(actual, predicted, strict=True)
            ],
        }
    )
    # Rata-ratakan metrik antar jendela; R2 dihitung dari semua titik yang digabung.
    summary = {
        "MAE": float(per_window["MAE"].mean()),
        "RMSE": float(per_window["RMSE"].mean()),
        "MAPE": float(per_window["MAPE"].mean()),
        "R2": float(r2_score(actual.ravel(), predicted.ravel())),
        "n_windows": int(len(actual)),
    }
    return summary, per_window


def return_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSE langsung di skala return, pooled semua jam & jendela (skor objektif PSO/DE)."""
    # Gabungkan semua jendela dan jam menjadi satu deret sebelum dihitung.
    return float(root_mean_squared_error(np.ravel(y_true), np.ravel(y_pred)))


def directional_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, horizon_index: int | None = None
) -> float:
    """Proporsi arah prediksi yang sama dengan arah aktual (return aktual 0 dilewati).

    horizon_index=None: semua jam; -1: hanya t+24.
    """
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    # Ambil satu horizon saja bila diminta (mis. hanya t+24).
    if horizon_index is not None:
        true, pred = true[:, horizon_index], pred[:, horizon_index]
    true, pred = true.ravel(), pred.ravel()
    # Lewati return aktual 0 karena tidak punya arah.
    has_direction = true != 0
    if not has_direction.any():
        return float("nan")
    # Proporsi tanda (+/-) prediksi yang sama dengan tanda aktual.
    return float((np.sign(true[has_direction]) == np.sign(pred[has_direction])).mean())


def stitch_windows_to_timeline(
    target_times: np.ndarray,
    actual_prices: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Sambung jendela uji yang tidak tumpang tindih menjadi satu garis waktu."""
    # Ratakan waktu target semua jendela; tidak boleh ada waktu yang sama.
    times = pd.DatetimeIndex(np.asarray(target_times).ravel(), name="datetime")
    if times.has_duplicates:
        raise ValueError(
            "Jendela tumpang tindih — stitching butuh jendela uji ber-stride >= horizon"
        )
    # Susun kolom aktual dan prediksi tiap model pada garis waktu yang sama.
    frame = {"actual": np.asarray(actual_prices).ravel()}
    frame.update({name: np.asarray(p).ravel() for name, p in predictions.items()})
    return pd.DataFrame(frame, index=times).sort_index()


def compare_models(
    actual_prices: np.ndarray,
    actual_returns: np.ndarray,
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Tabel perbandingan: satu baris per model, `predictions[nama] = (harga, return)`."""
    rows = {}
    # Hitung metrik error dan ketepatan arah untuk tiap model.
    for name, (prices, returns) in predictions.items():
        summary, _ = evaluate_rolling_windows(actual_prices, prices)
        rows[name] = {
            **{k: summary[k] for k in ("MAE", "RMSE", "MAPE", "R2")},
            "DA_t24": directional_accuracy(actual_returns, returns, horizon_index=-1),
            "DA_all": directional_accuracy(actual_returns, returns),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")


def rmse_per_horizon(actual_prices: np.ndarray, predicted_prices: np.ndarray) -> np.ndarray:
    """RMSE tiap horizon t+1..t+H (skala harga), dihitung dari semua jendela uji."""
    # Error tiap jendela dan jam, lalu RMSE dihitung per kolom jam.
    err = np.asarray(predicted_prices, dtype="float64") - np.asarray(actual_prices, dtype="float64")
    return np.sqrt((err**2).mean(axis=0))


def directional_accuracy_by_actual(
    y_true: np.ndarray, y_pred: np.ndarray, horizon_index: int = -1
) -> dict[str, float | int]:
    """Ketepatan arah dipisah menurut arah aktual: saat harga benar-benar naik vs turun."""
    # Ambil horizon yang dinilai, lalu pisahkan jendela naik dan turun menurut harga aktual.
    true = np.asarray(y_true)[:, horizon_index]
    pred = np.asarray(y_pred)[:, horizon_index]
    up, down = true > 0, true < 0
    # Saat naik: porsi prediksi positif. Saat turun: porsi prediksi negatif.
    return {
        "naik": float((pred[up] > 0).mean()) if up.any() else float("nan"),
        "turun": float((pred[down] < 0).mean()) if down.any() else float("nan"),
        "n_naik": int(up.sum()),
        "n_turun": int(down.sum()),
    }
