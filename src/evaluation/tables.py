"""Tabel Bab IV: satu fungsi per tabel (data masuk, DataFrame keluar) + penulis CSV/Markdown.

Semua nama kolom & label baris diambil dari wording.yaml lewat `text`. Kolom
persentase sudah dikali 100.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import directional_accuracy, rmse_per_horizon
from src.features.fibonacci import fib_column_name, fib_levels
from src.utils.wording import Text


@dataclass
class Table:
    name: str  # nama file tanpa .csv
    title: str
    section: str  # subbab Bab IV
    source: str
    frame: pd.DataFrame


def make_table(name: str, text: Text, source: str, frame: pd.DataFrame, **title_values) -> Table:
    # Bungkus tabel dengan judul dan nomor subbab dari wording.yaml.
    return Table(name, text("judul", **title_values), text("subbab"), source, frame)


def select(frame: pd.DataFrame, keys: Sequence[str], text: Text, percent: Sequence[str] = ()):
    """Pilih kolom `keys`, kalikan 100 kolom `percent`, lalu beri nama dari wording."""
    # Ambil kolom yang diminta, lalu ubah proporsi menjadi persen.
    out = frame[list(keys)].copy()
    for col in percent:
        out[col] = out[col] * 100
    # Ganti nama model dan nama kolom dengan teks dari wording.yaml.
    if "model" in out:
        out["model"] = out["model"].map(text.model)
    return out.set_axis(text.cols(keys), axis=1)


def _keyed(rows: Sequence[tuple[str, object]], text: Text, label: str, value: str) -> pd.DataFrame:
    """Tabel dua kolom 'keterangan - nilai' dengan label baris dari wording."""
    # Tiap baris = (kunci label, nilai); labelnya diambil dari wording.yaml.
    return pd.DataFrame(
        {text.col(label): [text.row(k) for k, _ in rows], text.col(value): [v for _, v in rows]}
    )


def _named(rows: Sequence[Mapping], text: Text) -> pd.DataFrame:
    # Ubah daftar baris menjadi tabel, lalu ganti nama kolomnya.
    frame = pd.DataFrame(rows)
    return frame.set_axis(text.cols(frame.columns), axis=1)


# ---------------------------------------------------------------------------
# Data & preprocessing
# ---------------------------------------------------------------------------


def dataset_summary(
    price: pd.DataFrame,
    macro: pd.DataFrame,
    vintages: pd.DataFrame,
    n_releases: int,
    ticker: str,
    series: Mapping[str, str],
    text: Text,
) -> pd.DataFrame:
    """Sumber, frekuensi, rentang, dan jumlah observasi tiap data mentah."""
    content = text.entries["isi"]

    def row(key: str, code: str, start, end, count: int) -> dict:
        # Satu baris ringkasan: teks dari wording.yaml, angka dari data.
        info = content[key]
        return {
            "data": info["data"],
            "sumber": info["sumber"].format(kode=code),
            "frekuensi": info["frekuensi"],
            "mulai": pd.Timestamp(start).strftime("%Y-%m-%d"),
            "akhir": pd.Timestamp(end).strftime("%Y-%m-%d"),
            "jumlah": count,
            "satuan": info["satuan"].format(rilis=n_releases),
        }

    # Baris harga, lalu tiap seri makro, lalu riwayat rilis CPI.
    rows = [row("harga", ticker, price.index.min(), price.index.max(), len(price))]
    for code, column in series.items():
        s = macro[column].dropna()
        rows.append(row(column, code, s.index.min(), s.index.max(), len(s)))
    starts = vintages["realtime_start"]
    rows.append(row("vintage", "", starts.min(), starts.max(), len(vintages)))
    return _named(rows, text)


def missing_value_table(stats: Mapping[str, int], text: Text) -> pd.DataFrame:
    # Susun angka hasil cleaning sesuai urutan baris tabel.
    rows = [
        ("bar_awal", stats["bar_awal"]),
        ("slot_buka_diharapkan", stats["slot_buka_diharapkan"]),
        ("slot_hilang", stats["slot_hilang"]),
        ("lubang", stats["lubang"]),
        ("lubang_dibiarkan", stats["lubang_early_close"] + stats["lubang_libur_panjang"]),
        ("lubang_diisi", stats["lubang_diisi"]),
        ("bar_diisi", stats["bar_diisi"]),
        ("bar_digeser", stats["bar_digeser"]),
        ("bar_akhir", stats["bar_akhir"]),
    ]
    return _keyed(rows, text, "keterangan", "jumlah")


def filled_gaps_table(gaps: pd.DataFrame, market_tz: str, text: Text) -> pd.DataFrame:
    # Tampilkan waktu mulai lubang dalam UTC dan waktu New York, beserta nama harinya.
    start = pd.DatetimeIndex(gaps["mulai"])
    local = start.tz_convert(market_tz)
    days = text.common_text("hari")
    rows = [
        {
            "mulai_utc": s.strftime("%Y-%m-%d %H:%M"),
            "mulai_lokal": loc.strftime("%Y-%m-%d %H:%M"),
            "hari": days.get(loc.day_name(), loc.day_name()),
            "bar": int(bar),
        }
        for s, loc, bar in zip(start, local, gaps["bar"], strict=True)
    ]
    return _named(rows, text)


def split_table(parts: Mapping[str, pd.DataFrame], text: Text) -> pd.DataFrame:
    """parts berkunci latih / validasi / uji."""
    # Untuk tiap periode: jumlah bar, rentang tanggal, dan perubahan harga awal ke akhir.
    periods = text.common_text("periode")
    rows = []
    for key, part in parts.items():
        first, last = part["close"].iloc[0], part["close"].iloc[-1]
        rows.append(
            {
                "bagian": periods[key],
                "jumlah_bar": len(part),
                "mulai": part.index[0].strftime("%Y-%m-%d"),
                "akhir": part.index[-1].strftime("%Y-%m-%d"),
                "harga_awal": first,
                "harga_akhir": last,
                "perubahan": (last / first - 1) * 100,
            }
        )
    return _named(rows, text)


def out_of_range_table(
    shares: Mapping[str, pd.Series],
    model_columns: Sequence[str],
    clip_columns: Sequence[str],
    text: Text,
) -> pd.DataFrame:
    """Proporsi nilai di luar [0, 1] setelah MinMax (fit di latih); shares berkunci validasi/uji."""
    # Satu baris per fitur, dengan proporsi nilai yang keluar dari [0, 1].
    yes, no = text.common_text("ya"), text.common_text("tidak")
    rows = [
        {
            "fitur": col,
            "dipakai": yes if col in model_columns else no,
            "diclip": yes if col in clip_columns else no,
            "validasi": shares["validasi"][col] * 100,
            "uji": shares["uji"][col] * 100,
        }
        for col in shares["validasi"].index
    ]
    return _named(rows, text)


def fib_correlation(
    features: pd.DataFrame, ratios: Sequence[float], signed: bool, text: Text
) -> pd.DataFrame:
    """Korelasi antar fitur Fibonacci; signed=True memakai rumus bertanda (teks awal)."""
    labels = [f"{r:g}".replace(".", ",") for r in ratios]
    # Versi bertanda: jarak Close ke level tanpa nilai mutlak, dihitung ulang dari swing.
    if signed:
        high, low = features["swing_high"], features["swing_low"]
        frame = pd.DataFrame(
            {
                lab: (features["close"] - fib_levels(high, low, r)) / (high - low)
                for lab, r in zip(labels, ratios, strict=True)
            }
        )
    else:
        # Versi yang dipakai model: ambil langsung kolom proximity.
        frame = features[[fib_column_name(r) for r in ratios]].set_axis(labels, axis=1)
    # Hitung korelasi antar rasio.
    return frame.corr().rename_axis(text.col("rasio")).reset_index()


def sequence_dims(
    data: Mapping[str, np.ndarray], parts: Mapping[str, pd.DataFrame], strides, text: Text
) -> pd.DataFrame:
    """parts berkunci latih / validasi / uji, sesuai urutan train / val / test."""
    # Baca ukuran X dan y tiap bagian data langsung dari dataset.
    periods = text.common_text("periode")
    rows = []
    for key, (period, part) in zip(("train", "val", "test"), parts.items(), strict=True):
        X, y = data[f"X_{key}"], data[f"y_{key}"]
        rows.append(
            {
                "bagian": periods[period],
                "jumlah_bar": len(part),
                "stride": strides[key],
                "sampel": X.shape[0],
                "timestep": X.shape[1],
                "fitur": X.shape[2],
                "horizon": y.shape[1],
            }
        )
    return _named(rows, text)


# ---------------------------------------------------------------------------
# Model & evaluasi
# ---------------------------------------------------------------------------


def _spread(pred: np.ndarray) -> float:
    # Standar deviasi prediksi: makin kecil, makin seragam prediksinya.
    return float(np.std(pred))


def _corr(pred: np.ndarray, actual: np.ndarray) -> float:
    # Korelasi Pearson antara prediksi dan aktual dari semua jam.
    return float(np.corrcoef(np.ravel(pred), np.ravel(actual))[0, 1])


def baseline_table(
    hyperparams: Mapping,
    metrics: Mapping,
    settings: Mapping,
    y_val: np.ndarray,
    pred_val: np.ndarray,
    text: Text,
) -> pd.DataFrame:
    # Hyperparameter dan setelan pelatihan, lalu hasilnya di data validasi.
    rows = [
        ("units", hyperparams["units"]),
        ("dropout", hyperparams["dropout"]),
        ("learning_rate", hyperparams["learning_rate"]),
        ("epochs", settings["epochs"]),
        ("patience", settings["early_stopping_patience"]),
        ("epochs_run", metrics["epochs_run"]),
        ("best_epoch", metrics["best_epoch"]),
        ("val_rmse", metrics["val_return_rmse"]),
        ("val_da", directional_accuracy(y_val, pred_val, -1) * 100),
        ("val_corr", _corr(pred_val, y_val)),
        ("val_spread", _spread(pred_val)),
        ("spread_ratio", _spread(pred_val) / _spread(y_val) * 100),
        ("val_pos_pred", (pred_val[:, -1] > 0).mean() * 100),
        ("val_pos_actual", (y_val[:, -1] > 0).mean() * 100),
    ]
    return _keyed(rows, text, "komponen", "nilai")


def horizon_rmse_return(y_true: np.ndarray, y_pred: np.ndarray, text: Text) -> pd.DataFrame:
    # RMSE tiap jam prediksi, dalam persen.
    rmse = np.sqrt(((np.asarray(y_pred) - np.asarray(y_true)) ** 2).mean(axis=0)) * 100
    return pd.DataFrame({text.col("horizon"): np.arange(1, len(rmse) + 1), text.col("rmse"): rmse})


def horizon_rmse_price(
    actual: np.ndarray, prices: Mapping[str, np.ndarray], text: Text
) -> pd.DataFrame:
    # RMSE (USD) tiap model per jam, lalu tambahkan kolom nomor jamnya.
    frame = pd.DataFrame({text.model(n): rmse_per_horizon(actual, p) for n, p in prices.items()})
    frame.insert(0, text.col("horizon"), np.arange(1, len(frame) + 1))
    return frame


def prediction_behavior(
    y_val: np.ndarray,
    y_test: np.ndarray,
    preds_val: Mapping[str, np.ndarray],
    preds_test: Mapping[str, np.ndarray],
    text: Text,
) -> pd.DataFrame:
    """Sebaran, korelasi, dan kecenderungan arah tiap model (validasi vs uji)."""
    # Kelompokkan jendela uji menurut arah aktualnya di t+24.
    up, down = y_test[:, -1] > 0, y_test[:, -1] < 0
    # Daftar ukuran; tiap fungsi menerima (prediksi validasi, prediksi uji).
    measures = {
        "spread_val": lambda pv, pt: _spread(pv),
        "spread_test": lambda pv, pt: _spread(pt),
        "corr_val": lambda pv, pt: _corr(pv, y_val),
        "corr_test": lambda pv, pt: _corr(pt, y_test),
        "pos_pred_test": lambda pv, pt: (pt[:, -1] > 0).mean() * 100,
        "correct_up": lambda pv, pt: (pt[up, -1] > 0).mean() * 100,
        "correct_down": lambda pv, pt: (pt[down, -1] < 0).mean() * 100,
        "pos_actual_test": lambda pv, pt: up.mean() * 100,
    }
    # Hitung semua ukuran untuk tiap model, satu kolom per model.
    frame = pd.DataFrame(
        {
            text.model(name): [f(preds_val[name], preds_test[name]) for f in measures.values()]
            for name in preds_test
        }
    )
    frame.insert(0, text.col("ukuran"), [text.row(k) for k in measures])
    return frame


def optimization_table(rows: Sequence[Mapping], text: Text) -> pd.DataFrame:
    # Susun hasil PSO dan DE, lalu ganti nama algoritma dan kolomnya.
    frame = pd.DataFrame(rows)
    frame["algoritma"] = frame["algoritma"].map(text.model)
    return frame.set_axis(text.cols(frame.columns), axis=1)


def winrate_table(trading: pd.DataFrame, text: Text) -> pd.DataFrame:
    # Satu baris per model dan rasio RR.
    rows = []
    for t in trading.itertuples(index=False):
        # Titik impas = WinRate minimum supaya tidak rugi, 1 / (1 + RR).
        breakeven = 1 / (1 + t.rr_ratio)
        rows.append(
            {
                "model": text.model(t.model),
                "rr": text("format_rr", rr=f"{t.rr_ratio:g}"),
                "signals": t.signals,
                "wins": t.wins,
                "losses": t.losses,
                "ambiguous": t.ambiguous,
                "win_rate": t.win_rate * 100,
                "breakeven": breakeven * 100,
                "margin": (t.win_rate - breakeven) * 100,
                "ev": t.expected_value_r,
            }
        )
    return _named(rows, text)


def signal_composition(trades: Mapping[str, pd.DataFrame], text: Text) -> pd.DataFrame:
    """Buy/sell, WinRate per sisi, trade ambigu, dan median jarak SL (satu skenario RR)."""
    rows = []
    for name, t in trades.items():
        # Hitung sisi beli dan jual secara terpisah.
        row = {"model": text.model(name)}
        for side, key in ((1, "buy"), (-1, "sell")):
            # WinRate tiap sisi hanya dari transaksi yang selesai (menang/kalah).
            part = t[t["direction"] == side]
            resolved = part[part["outcome"].isin(["win", "loss"])]
            row[key] = len(part)
            row[f"winrate_{key}"] = (
                (resolved["outcome"] == "win").mean() * 100 if len(resolved) else np.nan
            )
        # Trade ambigu dan median jarak stop loss dihitung dari semua transaksi model ini.
        row["ambiguous"] = int(t["ambiguous"].eq(True).sum())
        row["median_sl"] = float(t["risk"].median())
        rows.append(row)
    return _named(rows, text)


def ablation_behavior(
    y_test: Mapping[str, np.ndarray], preds: Mapping[str, np.ndarray], text: Text
) -> pd.DataFrame:
    # Untuk tiap kombinasi fitur: sebaran prediksi dan kecenderungan menebak naik.
    rows = []
    for code, pred in preds.items():
        # Jendela yang harganya benar-benar turun di t+24.
        down = y_test[code][:, -1] < 0
        rows.append(
            {
                "kode": code,
                "spread": _spread(pred),
                "pos_pred": (pred[:, -1] > 0).mean() * 100,
                "correct_down": (pred[down, -1] < 0).mean() * 100,
            }
        )
    return _named(rows, text)


# ---------------------------------------------------------------------------
# Penulis
# ---------------------------------------------------------------------------


def _fmt(value, column: str = "") -> str:
    # Teks dan nilai kosong ditulis apa adanya.
    if isinstance(value, (bool, np.bool_)) or value is None:
        return str(value)
    # Bilangan bulat: titik sebagai pemisah ribuan.
    if isinstance(value, (int, np.integer)):
        return f"{value:,}".replace(",", ".")
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "–"
        if value == 0:
            return "0"
        # Desimal: jumlah angka di belakang koma mengikuti satuan di nama kolom.
        if column.endswith(("(%)", "(poin)")):
            decimals = 2
        elif column.endswith("(R)"):
            decimals = 3
        elif float(value).is_integer() and abs(value) >= 1:
            return f"{int(value):,}".replace(",", ".")
        else:
            decimals = 6 if abs(value) < 0.1 else 4 if abs(value) < 1 else 2
        # Tukar format Inggris (1,234.5) ke format Indonesia (1.234,5).
        text = f"{value:,.{decimals}f}"
        return text.replace(",", "\0").replace(".", ",").replace("\0", ".").replace("-", "−")
    return str(value)


def to_markdown(frame: pd.DataFrame) -> str:
    # Susun baris judul, garis pemisah, lalu isi tabel dalam format Markdown.
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = [
        "| " + " | ".join(_fmt(v, str(c)) for v, c in zip(row, frame.columns, strict=True)) + " |"
        for row in frame.itertuples(index=False)
    ]
    return "\n".join([header, rule, *body])


def write_tables(tables: Sequence[Table], out_dir: Path | str, text: Text) -> list[Path]:
    """Satu CSV per tabel, semua_tabel.md (format Indonesia), dan README.md (indeks).

    `text` = bagian berkas_tabel di wording.yaml.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.csv"):  # tabel yang namanya berubah/hilang tidak tertinggal
        old.unlink()
    # Tulis satu file CSV per tabel.
    paths = []
    for t in tables:
        path = out_dir / f"{t.name}.csv"
        t.frame.to_csv(path, index=False)
        paths.append(path)

    # Tulis semua tabel ke satu file Markdown berformat Indonesia.
    sections = [f"# {text('judul_semua')}", "", text("keterangan_semua"), ""]
    for t in tables:
        info = text("baris_sumber", subbab=t.section, file=f"{t.name}.csv", sumber=t.source)
        sections += [f"## {t.title}", "", info, "", to_markdown(t.frame), ""]
    (out_dir / "semua_tabel.md").write_text("\n".join(sections))

    # Tulis README.md sebagai daftar isi folder tabel.
    columns = text.entries["kolom_indeks"]
    index = [f"# {text('judul_indeks')}", "", "| " + " | ".join(columns) + " |"]
    index.append("| " + " | ".join("---" for _ in columns) + " |")
    index += [f"| `{t.name}.csv` | {t.title} | §{t.section} | {t.source} |" for t in tables]
    (out_dir / "README.md").write_text("\n".join(index) + "\n")
    return paths
