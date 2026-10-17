"""Bab 3.7 — Simulasi trading & WinRate.

Sinyal dari tanda return t+24, entry di Close anchor, SL = level Fibonacci
terdekat (tanpa fallback), TP = RR x jarak SL. Candle dipindai tanpa batas
waktu; SL & TP di candle sama dianggap SL duluan; candle isian dilewati.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.features.fibonacci import fib_levels


def _to_utc(index) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(index)
    return index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")


def build_signals(
    anchor_times: np.ndarray,
    anchor_prices: np.ndarray,
    predicted_returns: np.ndarray,
    swings: pd.DataFrame,
    threshold: float = 0.0,
) -> pd.DataFrame:
    """Satu baris per jendela uji: arah (+1/-1/0), entry, dan swing di anchor."""
    times = _to_utc(anchor_times)
    swings = swings.set_axis(_to_utc(swings.index))
    missing = times.difference(swings.index)
    if len(missing):
        raise ValueError(f"{len(missing)} anchor tidak punya data swing, mis. {missing[0]}")

    final = np.asarray(predicted_returns)[:, -1]
    direction = np.where(np.abs(final) > threshold, np.sign(final), 0).astype(int)
    return pd.DataFrame(
        {
            "direction": direction,
            "entry": np.asarray(anchor_prices, dtype="float64"),
            "predicted_return": final,
            "swing_high": swings.loc[times, "swing_high"].to_numpy(),
            "swing_low": swings.loc[times, "swing_low"].to_numpy(),
        },
        index=times.rename("anchor_time"),
    )


def nearest_fib_stop(
    entry: float, direction: int, swing_high: float, swing_low: float, ratios: Iterable[float]
) -> float:
    """Level Fibonacci terdekat di sisi rugi posisi; NaN bila tidak ada."""
    levels = np.array([fib_levels(swing_high, swing_low, r) for r in ratios], dtype="float64")
    if direction > 0:
        below = levels[levels < entry]
        return float(below.max()) if below.size else float("nan")
    if direction < 0:
        above = levels[levels > entry]
        return float(above.min()) if above.size else float("nan")
    return float("nan")


def _first_hit(mask: np.ndarray) -> int:
    """Posisi True pertama, atau panjang array bila tidak ada."""
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else len(mask)


def simulate_trades(
    signals: pd.DataFrame,
    bars: pd.DataFrame,
    fib_ratios: Iterable[float],
    rr_ratio: float,
) -> pd.DataFrame:
    """Jalankan semua sinyal pada satu rasio RR; satu baris hasil per sinyal."""
    if rr_ratio <= 0:
        raise ValueError("rr_ratio harus > 0")

    ratios = list(fib_ratios)
    bars = bars.set_axis(_to_utc(bars.index))
    if "is_filled" in bars:
        bars = bars[~bars["is_filled"].astype(bool)]
    times = bars.index
    highs, lows, closes = (bars[c].to_numpy(dtype="float64") for c in ("high", "low", "close"))

    rows = []
    for anchor, sig in signals.iterrows():
        row = {"anchor_time": anchor, "direction": int(sig["direction"]), "entry": sig["entry"]}
        if sig["direction"] == 0:
            rows.append({**row, "outcome": "no_signal"})
            continue

        stop = nearest_fib_stop(
            sig["entry"], sig["direction"], sig["swing_high"], sig["swing_low"], ratios
        )
        if np.isnan(stop):
            rows.append({**row, "outcome": "skipped"})
            continue

        risk = abs(sig["entry"] - stop)
        target = sig["entry"] + sig["direction"] * rr_ratio * risk
        start = times.searchsorted(anchor, side="right")  # candle SETELAH anchor
        hi, lo = highs[start:], lows[start:]
        if sig["direction"] > 0:
            i_sl, i_tp = _first_hit(lo <= stop), _first_hit(hi >= target)
        else:
            i_sl, i_tp = _first_hit(hi >= stop), _first_hit(lo <= target)

        row.update({"stop_loss": stop, "take_profit": target, "risk": risk, "ambiguous": False})
        if i_sl == i_tp == len(hi):
            exit_i = len(hi) - 1
            r_multiple = (
                sig["direction"] * (closes[start + exit_i] - sig["entry"]) / risk
                if len(hi)
                else 0.0
            )
            outcome = "forced"
        elif i_sl == i_tp:
            exit_i, row["ambiguous"] = i_sl, True
            outcome = "loss"  # SL & TP di candle sama: SL dianggap duluan
        else:
            exit_i = min(i_sl, i_tp)
            outcome = "loss" if i_sl < i_tp else "win"

        if outcome != "forced":
            r_multiple = rr_ratio if outcome == "win" else -1.0
        rows.append(
            {
                **row,
                "outcome": outcome,
                "exit_time": times[start + exit_i] if len(hi) else pd.NaT,
                "bars_held": exit_i + 1,
                "r_multiple": r_multiple,
            }
        )
    return pd.DataFrame(rows).set_index("anchor_time")


def expected_value(win_rate: float, rr_ratio: float) -> float:
    """EV per trade dalam R: WinRate x RR - (1 - WinRate) x 1."""
    return win_rate * rr_ratio - (1 - win_rate)


def summarize_trades(trades: pd.DataFrame, rr_ratio: float) -> dict[str, float]:
    """Ringkasan satu skenario RR. WinRate & EV hanya dari trade yang resolved (win/loss)."""
    counts = trades["outcome"].value_counts()
    wins, losses = int(counts.get("win", 0)), int(counts.get("loss", 0))
    resolved = wins + losses
    win_rate = wins / resolved if resolved else float("nan")
    return {
        "rr_ratio": rr_ratio,
        "signals": int((trades["direction"] != 0).sum()),
        "buy": int((trades["direction"] > 0).sum()),
        "sell": int((trades["direction"] < 0).sum()),
        "skipped": int(counts.get("skipped", 0)),
        "wins": wins,
        "losses": losses,
        "forced": int(counts.get("forced", 0)),
        "ambiguous": int(trades.get("ambiguous", pd.Series(dtype=bool)).eq(True).sum()),
        "win_rate": win_rate,
        "expected_value_r": expected_value(win_rate, rr_ratio) if resolved else float("nan"),
        "median_bars_held": float(
            trades.loc[trades["outcome"].isin(["win", "loss"]), "bars_held"].median()
        )
        if resolved
        else float("nan"),
    }
