"""Bab 3.4.3 — Integrasi variabel makroekonomi ke timeframe H1.

Nilai makro hanya dipakai di bar yang tutup setelah nilai itu diketahui publik:
DXY & FFR mulai D+1 00:00 ET, CPI pada jam rilis resmi (08:30 ET) memakai
nilai rilis pertama dari arsip vintage ALFRED.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

# ---------------------------------------------------------------------------
# CPI: rilis pertama & surprise
# ---------------------------------------------------------------------------


def first_release_changes(vintages: pd.DataFrame, query_start: str | pd.Timestamp) -> pd.DataFrame:
    """Satu baris per rilis CPI: periode, nilai rilis pertama, dan MoM (%).

    MoM dibanding periode sebelumnya menurut vintage yang sama; bila periode itu
    tidak pernah dirilis (CPI Okt 2025), dirata-rata geometrik per bulan.
    """
    v = vintages.sort_values(["realtime_start", "date"], kind="stable")
    cutoff = pd.Timestamp(query_start)
    release_dates = sorted(v.loc[v["realtime_start"] > cutoff, "realtime_start"].unique())

    rows = []
    last_period = None
    for released in release_dates:
        period = v.loc[v["realtime_start"] == released, "date"].max()
        if last_period is not None and period <= last_period:
            continue  # vintage revisi saja, bukan rilis periode baru
        snapshot = (
            v[v["realtime_start"] <= released]
            .drop_duplicates("date", keep="last")
            .set_index("date")["value"]
        )
        value = snapshot.get(period, np.nan)
        previous = snapshot[snapshot.index < period].dropna()
        if pd.isna(value) or previous.empty:
            continue

        prev_date = previous.index[-1]
        months = (period.year - prev_date.year) * 12 + period.month - prev_date.month
        mom = ((value / previous.iloc[-1]) ** (1 / months) - 1) * 100
        rows.append({"release_date": released, "period": period, "value": value, "mom": mom})
        last_period = period

    return pd.DataFrame(rows).set_index("release_date")


def naive_forecast(actual: pd.Series, window: int) -> pd.Series:
    """Forecast proksi = rata-rata `window` nilai actual SEBELUMNYA (tanpa nilai saat ini)."""
    if window < 1:
        raise ValueError("window forecast harus >= 1")
    return actual.shift(1).rolling(window, min_periods=window).mean()


def compute_macro_surprise(actual: pd.Series, forecast: pd.Series) -> pd.Series:
    """Macro_Surprise_t = Actual_t - Forecast_t. Positif = baik untuk USD, buruk untuk emas."""
    return actual - forecast


# ---------------------------------------------------------------------------
# DXY & FFR: bentuk perubahan
# ---------------------------------------------------------------------------


def daily_pct_change(series: pd.Series) -> pd.Series:
    """Perubahan persen dari observasi sebelumnya yang tersedia (libur dilompati)."""
    observed = series.dropna()
    return observed.pct_change().reindex(series.index)


def daily_level_change(series: pd.Series, days: int) -> pd.Series:
    """Selisih level terhadap nilai `days` hari kalender sebelumnya."""
    if days < 1:
        raise ValueError("days harus >= 1")
    observed = series.dropna().sort_index()
    past = observed.reindex(observed.index - pd.Timedelta(days=days), method="ffill")
    change = pd.Series(observed.to_numpy() - past.to_numpy(), index=observed.index)
    return change.reindex(series.index)


# ---------------------------------------------------------------------------
# Penyelarasan ke bar H1
# ---------------------------------------------------------------------------


def daily_available_at(dates: pd.DatetimeIndex, lag_days: int, market_tz: str) -> pd.DatetimeIndex:
    """Tanggal observasi harian -> saat nilainya dianggap diketahui (UTC)."""
    shifted = pd.DatetimeIndex(dates) + pd.Timedelta(days=lag_days)
    return shifted.tz_localize(market_tz).tz_convert("UTC")


def release_available_at(
    release_dates: pd.DatetimeIndex, release_time: str, market_tz: str
) -> pd.DatetimeIndex:
    """Tanggal rilis + jam rilis lokal (mis. '08:30' ET) -> UTC."""
    stamped = pd.DatetimeIndex(release_dates) + pd.Timedelta(f"{release_time}:00")
    return stamped.tz_localize(market_tz).tz_convert("UTC")


def align_to_bars(bar_index: pd.DatetimeIndex, values: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Nilai terakhir yang sudah diketahui saat tiap bar TUTUP (merge_asof backward).

    `values` ber-index waktu tersedia (UTC); tiap kolom digabung terpisah.
    """
    bar_index = pd.DatetimeIndex(bar_index)
    close_time = (bar_index + to_offset(freq)).as_unit("ns")
    left = pd.DataFrame({"t": close_time})

    out = pd.DataFrame(index=bar_index)
    for col in values.columns:
        s = values[col].dropna().sort_index()
        right = pd.DataFrame({"t": pd.DatetimeIndex(s.index).as_unit("ns"), col: s.to_numpy()})
        merged = pd.merge_asof(left, right, on="t", direction="backward")
        out[col] = merged[col].to_numpy()
    return out


def align_macro_to_price(
    bar_index: pd.DatetimeIndex,
    daily: pd.DataFrame,
    releases: pd.DataFrame,
    freq: str,
    market_tz: str,
    daily_lag_days: int,
    release_time: str,
) -> pd.DataFrame:
    """Selaraskan seri harian (index tanggal observasi) dan seri rilis (index tanggal rilis)."""
    daily_at = daily.copy()
    daily_at.index = daily_available_at(daily.index, daily_lag_days, market_tz)

    releases_at = releases.copy()
    releases_at.index = release_available_at(releases.index, release_time, market_tz)

    return pd.concat(
        [align_to_bars(bar_index, daily_at, freq), align_to_bars(bar_index, releases_at, freq)],
        axis=1,
    )
