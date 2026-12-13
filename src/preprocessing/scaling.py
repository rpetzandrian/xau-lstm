from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def fit_scaler(
    train_df: pd.DataFrame,
    columns: Sequence[str],
    feature_range: tuple[float, float] = (0.0, 1.0),
) -> MinMaxScaler:
    """Fit MinMaxScaler pada kolom `columns` data latih saja."""
    # Fit dengan DataFrame supaya sklearn mencatat `feature_names_in_` (urutan kolom).
    return MinMaxScaler(feature_range=feature_range).fit(train_df[list(columns)])


def apply_scaler(scaler: MinMaxScaler, df: pd.DataFrame) -> pd.DataFrame:
    """Transform kolom yang dipakai saat fit; kolom lain dibiarkan apa adanya."""
    # Pakai kolom dan min/max yang sama dengan saat fit di data latih.
    columns = list(scaler.feature_names_in_)
    out = df.copy()
    out[columns] = scaler.transform(df[columns])
    return out


def clip_to_range(
    scaled: pd.DataFrame,
    columns: Sequence[str],
    feature_range: tuple[float, float] = (0.0, 1.0),
) -> pd.DataFrame:
    """Batasi kolom `columns` (yang sudah di-scale) ke `feature_range`."""
    # Nilai di bawah batas menjadi 0, nilai di atas batas menjadi 1.
    out = scaled.copy()
    cols = list(columns)
    out[cols] = out[cols].clip(lower=feature_range[0], upper=feature_range[1])
    return out


def out_of_range_share(scaled: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Proporsi nilai per kolom yang jatuh di luar [0, 1] — diagnosis ekstrapolasi."""
    # Tandai nilai di luar [0, 1], lalu rata-ratanya menjadi proporsi per kolom.
    values = scaled[list(columns)]
    return ((values < 0) | (values > 1)).mean().rename("di_luar_0_1")


def scaler_params(scaler: MinMaxScaler) -> dict[str, np.ndarray]:
    """Parameter scaler sebagai array biasa (untuk disimpan di .npz tanpa pickle)."""
    return {
        "scaler_columns": np.asarray(scaler.feature_names_in_, dtype=str),
        "scaler_data_min": scaler.data_min_,
        "scaler_data_max": scaler.data_max_,
    }
