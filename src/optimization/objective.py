"""Bab 3.6 — Fungsi objektif bersama PSO & DE: RMSE return di data validasi.

Seed diset ulang tiap evaluasi supaya skor hanya bergantung pada hyperparameter.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd

from src.evaluation.metrics import return_rmse
from src.models.lstm_model import build_lstm_model, set_seed, train_model
from src.optimization.base_optimizer import ObjectiveFn


def make_lstm_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    patience: int,
    seed: int,
) -> ObjectiveFn:
    """Kembalikan fungsi objective(params) -> RMSE return validasi."""

    def objective(params: dict[str, Any]) -> float:
        keras.backend.clear_session()  # cegah graf/memori menumpuk selama ratusan evaluasi
        # Seed sama untuk setiap kandidat, supaya yang dibandingkan hanya hyperparameternya.
        set_seed(seed)
        # Bangun model dengan hyperparameter kandidat.
        model = build_lstm_model(
            input_shape=X_train.shape[1:],
            output_length=y_train.shape[1],
            **params,
        )
        # Latih dengan anggaran kecil (epoch lebih sedikit daripada model final).
        train_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            verbose=0,
        )
        # Skor kandidat = RMSE return di data validasi.
        return return_rmse(y_val, model.predict(X_val, verbose=0))

    return objective


def _cache_key(units, dropout, learning_rate) -> tuple:
    # 12 angka penting: nilai yang pernah tersimpan di CSV (16 digit) tetap cocok.
    return int(units), float(f"{float(dropout):.12g}"), float(f"{float(learning_rate):.12g}")


def cached_objective(
    objective: ObjectiveFn, cache_dir: Path | str, name: str, tag: str
) -> tuple[ObjectiveFn, dict[str, int]]:
    """Bungkus objektif dengan cache CSV permanen yang dipakai ulang antar run.

    Objektif deterministik (seed tetap), jadi hyperparameter sama = skor sama.
    Semua file *_<tag>.csv dibaca sekali di awal; yang ditulis hanya <name>_<tag>.csv,
    jadi PSO & DE aman dijalankan paralel. tag mengikat dataset & setelan pelatihan.
    """
    # Tiap algoritma menulis ke file cache-nya sendiri.
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    own = cache_dir / f"{name}_{tag}.csv"
    if own.exists():
        # Baris terakhir tanpa newline = tulisan terpotong (proses mati); buang sebelum menambah.
        text = own.read_text()
        if text and not text.endswith("\n"):
            own.write_text(text[: text.rfind("\n") + 1])
    # Muat semua skor yang pernah dihitung untuk dataset dan setelan yang sama.
    scores = {}
    for path in sorted(cache_dir.glob(f"*_{tag}.csv")):
        text = path.read_text()
        complete = text[: text.rfind("\n") + 1]  # file proses lain bisa sedang ditulis
        if not complete.strip():
            continue
        for row in pd.read_csv(io.StringIO(complete)).dropna().itertuples(index=False):
            scores[_cache_key(row.units, row.dropout, row.learning_rate)] = float(row.score)
    # Hitung berapa kandidat yang dilatih dan berapa yang diambil dari cache.
    stats = {"trained": 0, "cached": 0}

    def fn(params: dict[str, Any]) -> float:
        # Kandidat sudah pernah dilatih: langsung pakai skornya.
        key = _cache_key(params["units"], params["dropout"], params["learning_rate"])
        if key in scores:
            stats["cached"] += 1
            return scores[key]
        # Kandidat baru: latih modelnya, lalu simpan skornya ke file.
        score = float(objective(params))
        header = not own.exists()
        with own.open("a") as fh:  # ditulis per baris: run yang terhenti tidak kehilangan hasil
            if header:
                fh.write("units,dropout,learning_rate,score\n")
            fh.write(
                f"{params['units']},{params['dropout']!r},{params['learning_rate']!r},{score!r}\n"
            )
        # Simpan juga di memori supaya bisa dipakai lagi di run ini.
        scores[key] = score
        stats["trained"] += 1
        return score

    return fn, stats
