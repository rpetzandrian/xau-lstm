"""Bab IV — Diagnostik window: seberapa jauh ke belakang LSTM terlatih "mengingat" input.

Dipakai untuk menjelaskan kenapa hasil pencarian window (23–230 bar) hampir
identik. Tidak melatih apa pun; hanya membaca model & dataset yang sudah ada.

- `forget_gate_activations`: jalankan ulang rumus LSTM dengan NumPy dari bobot
  lapisan Keras, lalu kembalikan aktivasi forget gate tiap langkah.
- `memory_sensitivity`: ganti semua langkah input kecuali `keep` jam terakhir
  dengan nilai rata-rata, lalu ukur perubahan prediksi.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Fungsi aktivasi gate LSTM, hasilnya 0-1.
    return 1.0 / (1.0 + np.exp(-z))


def forget_gate_activations(
    kernel: np.ndarray, recurrent_kernel: np.ndarray, bias: np.ndarray, X: np.ndarray
) -> np.ndarray:
    """Aktivasi forget gate (sampel, langkah, unit) dari bobot LSTM Keras.

    Urutan gate Keras: input, forget, cell (g), output — tiap blok `units` kolom.
    Aktivasi sigmoid untuk gate & tanh untuk cell (default keras.layers.LSTM).
    """
    # Pastikan ukuran bobot cocok dengan jumlah fitur dan unit.
    X = np.asarray(X, dtype="float64")
    units = recurrent_kernel.shape[0]
    if kernel.shape != (X.shape[2], 4 * units) or bias.shape != (4 * units,):
        raise ValueError(
            f"Bobot tidak cocok: kernel {kernel.shape}, recurrent {recurrent_kernel.shape}, "
            f"bias {bias.shape}, input {X.shape}"
        )
    # Hidden state dan cell state dimulai dari nol, seperti di Keras.
    h = np.zeros((len(X), units))
    c = np.zeros_like(h)
    forget = np.empty((len(X), X.shape[1], units))
    # Jalankan LSTM langkah demi langkah mengikuti rumus aslinya.
    for t in range(X.shape[1]):
        # Hitung masukan semua gate sekaligus, lalu pecah per gate.
        z = X[:, t] @ kernel + h @ recurrent_kernel + bias
        i = _sigmoid(z[:, :units])
        f = _sigmoid(z[:, units : 2 * units])
        g = np.tanh(z[:, 2 * units : 3 * units])
        o = _sigmoid(z[:, 3 * units :])
        # Perbarui cell state (memori lama x forget + info baru), lalu hidden state.
        c = f * c + i * g
        h = o * np.tanh(c)
        # Simpan nilai forget gate di langkah ini.
        forget[:, t] = f
    return forget


def summarize_forget_gate(
    forget: np.ndarray, bias: np.ndarray, last_steps: int, decay_hours: Iterable[int]
) -> tuple[dict, pd.DataFrame]:
    """Ringkasan forget gate di `last_steps` langkah terakhir + rata-rata per unit.

    `sisa_<k>j` = f^k: porsi memori lama yang masih tersisa setelah k jam bila
    forget gate konstan (perkiraan kasar; input gate tetap menulis info baru).
    """
    # Rata-rata forget gate tiap unit di langkah-langkah terakhir.
    units = forget.shape[2]
    per_unit = forget[:, -last_steps:].mean(axis=(0, 1))
    mean_f = float(per_unit.mean())
    # Sebaran antar unit: minimum, kuartil, dan maksimum.
    p = np.percentile(per_unit, [0, 25, 50, 75, 100])
    summary = {
        "forget_rata2": mean_f,
        "forget_rata2_semua_langkah": float(forget.mean()),
        "unit_min": p[0],
        "unit_p25": p[1],
        "unit_median": p[2],
        "unit_p75": p[3],
        "unit_maks": p[4],
        "unit_gt_0_8": int((per_unit > 0.8).sum()),
        "bias_forget_rata2": float(bias[units : 2 * units].mean()),
    }
    # Perkirakan sisa memori setelah k jam = forget gate pangkat k.
    for k in decay_hours:
        summary[f"sisa_{k}j_rata2"] = mean_f**k
        summary[f"sisa_{k}j_unit_maks"] = p[4] ** k
    per_unit_df = pd.DataFrame({"unit": np.arange(units), "forget_rata2": per_unit})
    return summary, per_unit_df


def memory_sensitivity(
    predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray, keep_steps: Iterable[int]
) -> pd.DataFrame:
    """Perubahan prediksi bila hanya `keep` jam terakhir yang dipertahankan.

    Langkah lain diganti rata-rata tiap fitur (di atas semua sampel & langkah X).
    `perubahan_pct` = rata-rata |prediksi baru − prediksi asli| dibagi rata-rata
    |prediksi asli − rata-ratanya| (variasi prediksi model), dalam persen.
    """
    # Prediksi asli sebagai acuan, dan seberapa besar variasinya.
    X = np.asarray(X)
    base = predict(X)
    spread = np.abs(base - base.mean(axis=0)).mean()
    # Nilai pengganti: rata-rata tiap fitur.
    fill = X.mean(axis=(0, 1))
    rows = []
    for keep in keep_steps:
        if not 0 < keep < X.shape[1]:
            raise ValueError(f"keep={keep} harus di antara 1 dan {X.shape[1] - 1}")
        # Ganti semua langkah kecuali `keep` jam terakhir, lalu prediksi ulang.
        masked = X.copy()
        masked[:, :-keep, :] = fill
        # Ukur perubahan prediksi, dinyatakan relatif terhadap variasi prediksi asli.
        change = np.abs(predict(masked) - base).mean()
        rows.append(
            {
                "jam_dipertahankan": keep,
                "perubahan_abs_rata2": change,
                "variasi_prediksi": spread,
                "perubahan_pct": change / spread * 100,
            }
        )
    return pd.DataFrame(rows)
