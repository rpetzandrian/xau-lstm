"""Bab 3.4.1 — Indikator teknikal (EMA, RSI) dan fitur harga relatif."""

from __future__ import annotations

import pandas as pd


def compute_ema(close: pd.Series, period: int) -> pd.Series:
    """EMA dengan alpha = 2 / (period + 1); NaN selama warm-up."""
    if period < 1:
        raise ValueError("period EMA harus >= 1")
    return close.ewm(span=period, adjust=False, min_periods=period).mean().rename(f"ema_{period}")


def compute_rsi(close: pd.Series, period: int) -> pd.Series:
    """RSI versi Wilder (alpha = 1 / period), rentang 0-100; NaN selama warm-up."""
    if period < 1:
        raise ValueError("period RSI harus >= 1")
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return rsi.rename(f"rsi_{period}")


def compute_relative_price_features(df: pd.DataFrame, ema: pd.Series) -> pd.DataFrame:
    """Fitur harga relatif (stasioner) pengganti level harga mentah.

    Level mentah tidak dipakai karena harga uji jauh di luar rentang data latih.
    """
    return pd.DataFrame(
        {
            "ret_1h": df["close"].pct_change(),
            "hl_range": (df["high"] - df["low"]) / df["close"],
            "ema_gap": df["close"] / ema - 1,
        },
        index=df.index,
    )
