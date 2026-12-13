"""Grafik Bab IV (PNG statis). Warna tetap per model, satu sumbu per panel,
format angka dan bulan Indonesia. Semua teks diambil dari wording.yaml (`text`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render ke file, tanpa jendela GUI
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.lines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.wording import Text  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SPAN_FILLS = ["#f2f1ec", "#e9e8e1"]  # arsiran periode: dua langkah netral dari permukaan
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # slot 1, 2, 3
MODEL_COLORS = {
    "Baseline": SERIES[0],
    "LSTM-PSO": SERIES[1],
    "PSO": SERIES[1],
    "LSTM-DE": SERIES[2],
    "DE": SERIES[2],
}
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


# ---------------------------------------------------------------------------
# Format & gaya
# ---------------------------------------------------------------------------


def id_number(x: float, decimals: int = 0) -> str:
    """12345.678 -> '12.345,68' (format Indonesia)."""
    # Format angka biasa dulu, lalu tukar koma dan titik ke gaya Indonesia.
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "\0").replace(".", ",").replace("\0", ".")


def id_date(ts: pd.Timestamp) -> str:
    """Tanggal pendek berbahasa Indonesia, mis. '24 Apr 2026'."""
    return f"{ts.day:02d} {BULAN[ts.month - 1]} {ts.year}"


def _id_formatter(decimals: int = 0, percent: bool = False) -> matplotlib.ticker.Formatter:
    # Format angka di sumbu; mode persen mengalikan nilai dengan 100.
    if percent:
        return matplotlib.ticker.FuncFormatter(lambda x, _: id_number(x * 100, decimals) + "%")
    return matplotlib.ticker.FuncFormatter(lambda x, _: id_number(x, decimals))


def _style(ax: plt.Axes, grid_axis: str = "y") -> None:
    # Gaya dasar semua grafik: latar, garis bantu tipis, dan tanpa bingkai.
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.yaxis.set_major_formatter(_id_formatter(0))


def _new_figure(*args, **kwargs):
    # Buat kanvas grafik dengan warna latar yang seragam.
    fig, axes = plt.subplots(*args, **kwargs)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def model_colors(names: Sequence[str]) -> dict[str, str]:
    """Warna mengikuti identitas model (tetap di semua grafik), bukan peringkat/urutan."""
    # Model yang dikenal memakai warna tetapnya; sisanya memakai warna yang belum terpakai.
    known = {n: MODEL_COLORS[n] for n in names if n in MODEL_COLORS}
    free = [c for c in SERIES if c not in known.values()]
    unknown = [n for n in names if n not in MODEL_COLORS]
    if len(unknown) > len(free):
        raise ValueError(f"Maksimal {len(SERIES)} model per grafik")
    return {**known, **dict(zip(unknown, free, strict=False))}


def _label(ax: plt.Axes, xlabel: str | None = None, ylabel: str | None = None) -> None:
    # Pasang nama sumbu bila diberikan.
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)


def _legend(ax: plt.Axes, **kwargs) -> None:
    # Legenda tanpa bingkai.
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY, **kwargs)


def _save(fig: plt.Figure, path: Path | str) -> Path:
    # Buat foldernya bila belum ada, simpan PNG, lalu tutup grafik supaya memori bebas.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Grafik
# ---------------------------------------------------------------------------


def plot_price_splits(
    close: pd.Series, segments: Sequence[Mapping], path: Path | str, text: Text
) -> Path:
    """Harga penutupan H1 dengan arsiran periode latih/validasi/uji."""
    # Gambar garis harga penutupan.
    fig, ax = _new_figure(figsize=(11, 4.2))
    _style(ax)
    index = pd.DatetimeIndex(close.index)
    index = index.tz_convert(None) if index.tz is not None else index
    ax.plot(index, close.to_numpy(), color=INK, linewidth=0.8)

    # Tandai tiap periode: arsiran, garis batas, dan labelnya di atas.
    top = float(close.max()) * 1.04
    for i, seg in enumerate(segments):
        # Matplotlib memakai waktu tanpa zona, jadi zonanya dilepas.
        start, end = pd.Timestamp(seg["start"]), pd.Timestamp(seg["end"])
        start = start.tz_convert(None) if start.tzinfo else start
        end = end.tz_convert(None) if end.tzinfo else end
        if i > 0:
            ax.axvspan(start, end, color=SPAN_FILLS[(i - 1) % len(SPAN_FILLS)], linewidth=0)
            ax.axvline(start, color=AXIS, linewidth=1)
        ax.text(
            start + (end - start) / 2,
            top,
            seg["label"],
            ha="center",
            va="bottom",
            color=INK_SECONDARY,
            fontsize=9.5,
        )
    # Beri ruang untuk label dan tampilkan bulan tiap triwulan.
    ax.set_ylim(top=top * 1.04)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: id_date(mdates.num2date(x))[3:])
    )
    _label(ax, ylabel=text("sumbu_y"))
    fig.tight_layout()
    return _save(fig, path)


def plot_loss_curve(history: pd.DataFrame, best_epoch: int, path: Path | str, text: Text) -> Path:
    """Loss latih vs validasi per epoch (skala log), dengan penanda epoch terbaik."""
    # Gambar loss latih dan validasi per epoch.
    fig, ax = _new_figure(figsize=(8, 4))
    _style(ax)
    epochs = np.arange(1, len(history) + 1)
    ax.plot(epochs, history["loss"], color=INK_SECONDARY, linewidth=1.5, label=text("loss_latih"))
    ax.plot(epochs, history["val_loss"], color=SERIES[0], linewidth=2, label=text("loss_validasi"))
    # Beri titik dan keterangan di epoch terbaik.
    best = history["val_loss"].iloc[best_epoch - 1]
    ax.plot(
        best_epoch,
        best,
        "o",
        color=SERIES[0],
        markersize=8,
        markeredgecolor=SURFACE,
        markeredgewidth=2,
        zorder=3,
    )
    ax.annotate(
        text("epoch_terbaik", epoch=best_epoch),
        (best_epoch, best),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        color=INK_SECONDARY,
        fontsize=9,
    )
    # Pakai skala log supaya penurunan kecil di akhir tetap terlihat.
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterSciNotation())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(which="minor", length=0)
    _label(ax, text("sumbu_x"), text("sumbu_y"))
    _legend(ax, loc="upper right")
    fig.tight_layout()
    return _save(fig, path)


def plot_actual_vs_predicted(timeline: pd.DataFrame, path: Path | str, text: Text) -> Path:
    """Small multiples: satu panel per model, aktual (tinta) vs prediksi (warna model)."""
    # Satu panel untuk tiap model.
    models = [c for c in timeline.columns if c != "actual"]
    colors = model_colors(models)
    x = range(len(timeline))  # urutan bar perdagangan: akhir pekan tidak jadi garis datar panjang
    fig, axes = _new_figure(
        len(models), 1, figsize=(11, 2.6 * len(models)), sharex=True, sharey=True, squeeze=False
    )
    for ax, name in zip(axes[:, 0], models, strict=True):
        _style(ax)
        # Prediksi di bawah, aktual di atas: garis acuan tidak pernah tertutup.
        ax.plot(
            x,
            timeline[name],
            color=colors[name],
            linewidth=2,
            label=text("prediksi", model=text.model(name)),
        )
        ax.plot(x, timeline["actual"], color=INK, linewidth=1, label=text("aktual"), zorder=3)
        ax.set_title(text.model(name), loc="left", color=INK, fontsize=11, fontweight="bold")
        _legend(ax, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)

    # Tampilkan sekitar 8 tanggal di sumbu bawah saja.
    bottom = axes[-1, 0]
    ticks = list(range(0, len(timeline), max(len(timeline) // 8, 1)))
    bottom.set_xticks(ticks)
    bottom.set_xticklabels([id_date(timeline.index[i]) for i in ticks])
    _label(bottom, text("sumbu_x"))
    fig.supylabel(text("sumbu_y"), color=INK_SECONDARY, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def plot_convergence(histories: Mapping[str, pd.DataFrame], path: Path | str, text: Text) -> Path:
    """RMSE validasi terbaik per iterasi/generasi untuk tiap optimizer (satu sumbu)."""
    # Satu garis skor terbaik untuk tiap algoritma.
    colors = model_colors(list(histories))
    fig, ax = _new_figure(figsize=(8, 4))
    _style(ax)
    ax.yaxis.set_major_formatter(_id_formatter(5))
    for name, history in histories.items():
        ax.plot(
            history["iteration"],
            history["best_score"],
            color=colors[name],
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            label=text.model(name),
        )
        # Tulis skor akhirnya di ujung garis.
        last = history.iloc[-1]
        ax.annotate(
            text("label_akhir", model=text.model(name), skor=id_number(last["best_score"], 5)),
            (last["iteration"], last["best_score"]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK_SECONDARY,
            fontsize=9,
        )
    _label(ax, text("sumbu_x"), text("sumbu_y"))
    _legend(ax, loc="upper right")
    fig.tight_layout()
    return _save(fig, path)


def plot_rmse_per_horizon(rmse: Mapping[str, np.ndarray], path: Path | str, text: Text) -> Path:
    """RMSE (USD) tiap horizon t+1..t+24 untuk tiap model."""
    # Satu garis RMSE untuk tiap model.
    colors = model_colors(list(rmse))
    fig, ax = _new_figure(figsize=(8, 4.2))
    _style(ax)
    for name, values in rmse.items():
        hours = np.arange(1, len(values) + 1)
        ax.plot(hours, values, color=colors[name], linewidth=2, label=text.model(name))
    # Tampilkan beberapa jam penting saja di sumbu x.
    ticks = [1, 6, 12, 18, 24]
    ax.set_xticks(ticks)
    ax.set_xticklabels([text("label_horizon", jam=h) for h in ticks])
    _label(ax, text("sumbu_x"), text("sumbu_y"))
    _legend(ax, loc="upper left")
    fig.tight_layout()
    return _save(fig, path)


def plot_direction_by_condition(
    accuracy: Mapping[str, Mapping], path: Path | str, text: Text
) -> Path:
    """Ketepatan arah t+24 saat harga benar-benar naik vs turun (batang berkelompok)."""
    # Dua kelompok batang: saat harga naik dan saat harga turun.
    models = list(accuracy)
    colors = model_colors(models)
    first = next(iter(accuracy.values()))
    groups = [
        ("naik", text("saat_naik", jumlah=first["n_naik"])),
        ("turun", text("saat_turun", jumlah=first["n_turun"])),
    ]
    fig, ax = _new_figure(figsize=(7.5, 4.2))
    _style(ax)
    # Gambar batang tiap model berdampingan di dalam kelompoknya.
    width = 0.2
    for j, name in enumerate(models):
        xs = np.arange(len(groups)) + (j - (len(models) - 1) / 2) * (width + 0.03)
        vals = [accuracy[name][key] for key, _ in groups]
        ax.bar(xs, vals, width=width, color=colors[name], label=text.model(name))
        # Tulis persentase di atas tiap batang.
        for x, v in zip(xs, vals, strict=True):
            ax.text(
                x,
                v + 0.015,
                id_number(v * 100, 0) + "%",
                ha="center",
                va="bottom",
                color=INK_SECONDARY,
                fontsize=9,
            )
    # Atur sumbu dan legenda.
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([label for _, label in groups], color=INK_SECONDARY, fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(_id_formatter(0, percent=True))
    _label(ax, ylabel=text("sumbu_y"))
    _legend(ax, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(models), borderaxespad=0.2)
    fig.tight_layout()
    return _save(fig, path)


def plot_winrate(summary: pd.DataFrame, path: Path | str, text: Text) -> Path:
    """WinRate per model dan rasio RR, dengan garis titik impas."""
    # Satu panel untuk tiap rasio RR.
    ratios = sorted(summary["rr_ratio"].unique())
    models = list(dict.fromkeys(summary["model"]))
    colors = model_colors(models)
    fig, axes = _new_figure(
        1, len(ratios), figsize=(4.2 * len(ratios), 4.2), sharey=True, squeeze=False
    )
    for ax, rr in zip(axes[0], ratios, strict=True):
        _style(ax)
        # Garis titik impas = 1 / (1 + RR).
        breakeven = 1 / (1 + rr)
        ax.axhline(breakeven, color=MUTED, linewidth=1)
        # Titik WinRate tiap model beserta angkanya.
        part = summary[summary["rr_ratio"] == rr].set_index("model")
        for i, name in enumerate(models):
            row = part.loc[name]
            ax.plot(
                i,
                row["win_rate"],
                "o",
                color=colors[name],
                markersize=9,
                markeredgecolor=SURFACE,
                markeredgewidth=2,
                zorder=3,
            )
            ax.annotate(
                id_number(row["win_rate"] * 100, 1) + "%",
                (i, row["win_rate"]),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=INK_SECONDARY,
                fontsize=9,
            )
        # Atur sumbu, judul panel, dan keterangan titik impas.
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([text.model(m) for m in models], color=INK_SECONDARY, fontsize=9.5)
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_title(
            text("judul_panel", rr=id_number(rr, 0)),
            loc="left",
            color=INK,
            fontsize=11,
            fontweight="bold",
        )
        ax.text(
            1.0,
            1.02,
            text("keterangan_impas", impas=id_number(breakeven * 100, 1)),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            color=MUTED,
            fontsize=8.5,
        )
        ax.yaxis.set_major_formatter(_id_formatter(0, percent=True))
    _label(axes[0, 0], ylabel=text("sumbu_y"))
    fig.tight_layout()
    return _save(fig, path)


def plot_ablation(summary: pd.DataFrame, path: Path | str, text: Text) -> Path:
    """Dot plot ablasi: RMSE validasi dan MAE uji per kombinasi fitur."""
    # Dua panel: RMSE validasi dan MAE uji.
    codes = list(summary["kode"])[::-1]  # A0 di atas
    rows = summary.set_index("kode")
    panels = [
        ("val_return_rmse", text("panel_rmse"), 5),
        ("test_MAE", text("panel_mae"), 2),
    ]
    labels = text.entries.get("kombinasi", {})
    fig, axes = _new_figure(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (col, title, dec) in zip(axes, panels, strict=True):
        _style(ax, grid_axis="x")
        # Satu titik per kombinasi fitur, lengkap dengan angkanya.
        vals = [rows.loc[c, col] for c in codes]
        ax.scatter(
            vals, range(len(codes)), s=70, color=INK, edgecolors=SURFACE, linewidths=2, zorder=3
        )
        for y, v in enumerate(vals):
            ax.annotate(
                id_number(v, dec),
                (v, y),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color=INK_SECONDARY,
                fontsize=9,
            )
        # Sumbu x dipersempit ke sekitar data supaya selisihnya terbaca.
        span = max(vals) - min(vals) or abs(max(vals)) * 0.01
        ax.set_xlim(min(vals) - span * 0.5, max(vals) + span * 0.5)
        ax.set_ylim(-0.6, len(codes) - 0.3)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.xaxis.set_major_formatter(_id_formatter(dec))
        ax.set_title(
            title,
            loc="left",
            color=INK,
            fontsize=10.5,
            fontweight="bold",
        )
        ax.spines["bottom"].set_visible(False)
    # Nama kombinasi cukup ditulis di panel kiri.
    axes[0].set_yticks(range(len(codes)))
    axes[0].set_yticklabels([labels.get(c, c) for c in codes], color=INK_SECONDARY, fontsize=9.5)
    fig.tight_layout()
    return _save(fig, path)


def plot_window_search(summary: pd.DataFrame, chosen: int, path: Path | str, text: Text) -> Path:
    """Hasil pencarian window input: RMSE validasi, MAE uji, dan WinRate per window."""
    # Siapkan posisi dan label tiap panjang window.
    windows = list(summary["window"])
    xs = np.arange(len(windows))
    ticks = [text("label_window", window=w, hari=id_number(w / 23, 0)) for w in windows]
    rr_styles = [("1", INK, "-"), ("2", MUTED, "--")]
    panels = [
        ("val_return_rmse", "panel_rmse", 6),
        ("test_MAE", "panel_mae", 2),
    ]
    fig, axes = _new_figure(1, 3, figsize=(12, 3.9))
    # Semua panel: arsir window yang dipakai model.
    for ax in axes:
        _style(ax)
        ax.axvspan(windows.index(chosen) - 0.4, windows.index(chosen) + 0.4, color=SPAN_FILLS[0])
        ax.set_xticks(xs)
        ax.set_xticklabels(ticks, color=INK_SECONDARY, fontsize=8.5)
        ax.set_xlim(-0.5, len(windows) - 0.5)

    # Panel 1-2: RMSE validasi dan MAE uji per window.
    for ax, (col, title, dec) in zip(axes[:2], panels, strict=True):
        vals = summary[col].to_numpy(dtype=float)
        # Sumbu ±2% dari rata-rata: selisih sekecil apa pun tidak tampak dibesar-besarkan.
        mid, pad = vals.mean(), abs(vals.mean()) * 0.02
        ax.set_ylim(mid - pad, mid + pad)
        ax.plot(xs, vals, color=INK, linewidth=1.5, marker="o", markersize=6, zorder=3)
        for x, v in zip(xs, vals, strict=True):
            ax.annotate(
                id_number(v, dec),
                (x, v),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color=INK_SECONDARY,
                fontsize=8,
            )
        # Selisih terbesar antar window (%) ditulis di judul panel.
        spread = (vals.max() - vals.min()) / vals.mean() * 100
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.yaxis.set_major_formatter(_id_formatter(dec if dec < 4 else 4))
        ax.set_title(
            text(title, selisih=id_number(spread, 3)),
            loc="left",
            color=INK,
            fontsize=10.5,
            fontweight="bold",
        )

    # Panel 3: WinRate per window untuk RR 1:1 dan 1:2, dengan titik impasnya.
    ax = axes[2]
    for rr, color, style in rr_styles:
        vals = summary[f"win_rate_rr{rr}"].to_numpy(dtype=float)
        breakeven = 1 / (1 + float(rr))
        ax.axhline(breakeven, color=color, linewidth=1, linestyle=":", alpha=0.8)
        ax.plot(xs, vals, color=color, linewidth=1.5, linestyle=style, marker="o", markersize=6)
        ax.annotate(
            text("label_rr", rr=rr, winrate=id_number(vals[-1] * 100, 1)),
            (xs[-1], vals[-1]),
            xytext=(0, -16),
            textcoords="offset points",
            ha="right",
            color=color,
            fontsize=8.5,
        )
        ax.annotate(
            text("titik_impas", impas=id_number(breakeven * 100, 1)),
            (xs[0] - 0.4, breakeven),
            xytext=(0, 4),
            textcoords="offset points",
            color=color,
            fontsize=8,
        )
    ax.set_ylim(0, 0.6)
    ax.yaxis.set_major_formatter(_id_formatter(0, percent=True))
    ax.set_title(text("panel_winrate"), loc="left", color=INK, fontsize=10.5, fontweight="bold")

    axes[1].set_xlabel(
        text("sumbu_x", dipakai=chosen),
        color=INK_SECONDARY,
        fontsize=9,
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_tuning(
    results: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]], path: Path | str, text: Text
) -> Path:
    """Konvergensi tiap kombinasi parameter PSO & DE; kombinasi terpilih diberi warna."""
    # Satu panel per algoritma; tiap garis = satu kombinasi parameter.
    titles = {"pso": ("PSO", MODEL_COLORS["PSO"]), "de": ("DE", MODEL_COLORS["DE"])}
    dashes = [(0, (4, 2)), (0, (1, 2)), (0, (6, 2, 1, 2)), (0, (2, 2))]
    fig, axes = _new_figure(1, len(results), figsize=(12, 4.8), sharey=True)
    for ax, (algo, (summary, histories)) in zip(np.atleast_1d(axes), results.items(), strict=True):
        _style(ax)
        # Kombinasi terpilih = RMSE validasi model final paling kecil.
        title, accent = titles[algo]
        chosen = int(summary.loc[summary["val_return_rmse"].idxmin(), "kombinasi"])
        others = iter(dashes)
        # Kombinasi terpilih digambar tebal berwarna, yang lain abu-abu putus-putus.
        for row in summary.itertuples(index=False):
            hist = histories[histories["kombinasi"] == row.kombinasi]
            is_best = row.kombinasi == chosen
            ax.plot(
                hist["iteration"],
                hist["best_score"],
                color=accent if is_best else MUTED,
                linewidth=2.2 if is_best else 1.3,
                linestyle="-" if is_best else next(others),
                marker="o" if is_best else None,
                markersize=4,
                zorder=3 if is_best else 2,
                label=text(
                    "label_terpilih" if is_best else "label_kombinasi",
                    kombinasi=text.param_label(row.label),
                ),
            )
        # Atur sumbu, judul, dan legenda.
        ax.yaxis.set_major_formatter(_id_formatter(5))
        ax.set_title(
            text("judul_panel", algoritma=text.model(title)),
            loc="left",
            color=INK,
            fontsize=10.5,
            fontweight="bold",
        )
        _label(ax, xlabel=text("sumbu_x"))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        _legend(ax, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    _label(np.atleast_1d(axes)[0], ylabel=text("sumbu_y"))
    fig.tight_layout()
    return _save(fig, path)


def plot_screening(
    tables: Mapping[str, pd.DataFrame], top: int, path: Path | str, text: Text
) -> Path:
    """Skor penyaringan tiap kombinasi (urut terbaik di atas); `top` terbaik diberi warna."""
    # Satu panel per algoritma, satu baris per kombinasi.
    titles = {"pso": ("PSO", MODEL_COLORS["PSO"]), "de": ("DE", MODEL_COLORS["DE"])}
    rows = max(len(t) for t in tables.values())
    fig, axes = _new_figure(1, len(tables), figsize=(12, 1.6 + 0.36 * rows))
    for ax, (algo, table) in zip(np.atleast_1d(axes), tables.items(), strict=True):
        _style(ax, grid_axis="x")
        title, accent = titles[algo]
        # Urutkan menurut peringkat; `top` terbaik ditandai sebagai terpilih.
        table = table.sort_values("peringkat")
        ys = rows - 1 - np.arange(len(table))  # peringkat 1 di atas, rata atas
        picked = table["peringkat"] <= top
        # Gambar titik skor beserta angkanya.
        ax.scatter(
            table["screen_score"],
            ys,
            s=60,
            color=np.where(picked, accent, MUTED),
            edgecolors=SURFACE,
            linewidths=1.5,
            zorder=3,
        )
        for y, v, sel in zip(ys, table["screen_score"], picked, strict=True):
            ax.annotate(
                id_number(v, 5),
                (v, y),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color=INK if sel else MUTED,
                fontsize=8,
            )
        # Label kombinasi di sumbu y; yang terpilih ditulis lebih gelap.
        ax.set_yticks(ys)
        ax.set_yticklabels(
            [
                text("label_kombinasi", peringkat=r, kombinasi=text.param_label(lab))
                for r, lab in zip(table["peringkat"], table["label"], strict=True)
            ],
            fontsize=8.5,
        )
        for tick, sel in zip(ax.get_yticklabels(), picked, strict=True):
            tick.set_color(INK if sel else MUTED)
        # Beri ruang di kanan untuk angka skor, lalu atur sumbu dan judul.
        span = table["screen_score"].max() - table["screen_score"].min() or 1e-5
        ax.set_xlim(
            table["screen_score"].min() - span * 0.1, table["screen_score"].max() + span * 0.35
        )
        ax.set_ylim(-0.7, rows - 0.3)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.xaxis.set_major_formatter(_id_formatter(5))
        ax.spines["bottom"].set_visible(False)
        ax.set_title(
            text("judul_panel", algoritma=text.model(title), top=top),
            loc="left",
            color=INK,
            fontsize=10.5,
            fontweight="bold",
        )
        _label(ax, xlabel=text("sumbu_x"))
    fig.tight_layout()
    return _save(fig, path)


def _horizon_ticks(ax: plt.Axes, horizon: int, text: Text) -> None:
    # Tampilkan jam tertentu saja, sampai horizon yang diuji.
    ticks = [t for t in (1, 3, 6, 9, 12, 18, 24) if t <= horizon]
    ax.set_xticks(ticks)
    ax.set_xticklabels([text("label_horizon", jam=t) for t in ticks])


def plot_horizon_rmse_change(
    change: Mapping[str, Mapping[str, np.ndarray]], horizon: int, path: Path | str, text: Text
) -> Path:
    """Perubahan RMSE per horizon (rasio − 1) model t+H vs model resmi; panel validasi & uji."""
    # Dua panel: data validasi dan data uji.
    models = list(change)
    colors = model_colors(models)
    panels = [("validasi", text("panel_validasi")), ("uji", text("panel_uji"))]
    fig, axes = _new_figure(1, 2, figsize=(10, 4.2))
    for ax, (key, title) in zip(axes, panels, strict=True):
        # Garis nol = sama dengan model resmi; di bawahnya berarti lebih baik.
        _style(ax)
        ax.axhline(0, color=MUTED, linewidth=1)
        # Satu garis perubahan RMSE untuk tiap model.
        for name in models:
            values = change[name][key]
            ax.plot(
                np.arange(1, len(values) + 1),
                values,
                color=colors[name],
                linewidth=2,
                marker="o",
                markersize=4,
                label=text.model(name),
            )
        _horizon_ticks(ax, horizon, text)
        ax.yaxis.set_major_formatter(_id_formatter(0, percent=True))
        ax.set_title(title, loc="left", color=INK, fontsize=10.5, fontweight="bold")
        _label(ax, xlabel=text("sumbu_x"))
    _label(axes[0], ylabel=text("sumbu_y", h=horizon))
    _legend(axes[0], loc="best")
    fig.text(0.99, 0.01, text("keterangan", h=horizon), ha="right", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return _save(fig, path)


def plot_horizon_direction(
    accuracy: Mapping[str, Mapping[str, Sequence[float]]],
    horizon: int,
    path: Path | str,
    text: Text,
) -> Path:
    """Ketepatan arah validasi per horizon: model resmi (putus-putus) vs model t+H (utuh)."""
    # Satu panel per model; garis 50% = setara menebak acak.
    models = list(accuracy)
    colors = model_colors(models)
    fig, axes = _new_figure(1, len(models), figsize=(4 * len(models), 3.8), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), models, strict=True):
        _style(ax)
        ax.axhline(0.5, color=MUTED, linewidth=1)
        # Garis putus-putus = model resmi, garis utuh = model horizon pendek.
        for key, style in (("resmi", "--"), ("baru", "-")):
            values = accuracy[name][key]
            ax.plot(
                np.arange(1, len(values) + 1),
                values,
                color=colors[name],
                linewidth=2,
                linestyle=style,
            )
        _horizon_ticks(ax, horizon, text)
        ax.yaxis.set_major_formatter(_id_formatter(0, percent=True))
        ax.set_title(text.model(name), loc="left", color=INK, fontsize=10.5, fontweight="bold")
        _label(ax, xlabel=text("sumbu_x"))
    first = np.atleast_1d(axes)[0]
    _label(first, ylabel=text("sumbu_y"))
    # Legenda dibuat manual karena gaya garisnya sama di semua panel.
    proxies = [
        matplotlib.lines.Line2D([], [], color=INK_SECONDARY, linewidth=2, linestyle=style)
        for style in ("--", "-")
    ]
    first.legend(
        proxies,
        [text("resmi"), text("baru", h=horizon)],
        frameon=False,
        fontsize=9,
        labelcolor=INK_SECONDARY,
        loc="best",
    )
    fig.text(0.99, 0.01, text("keterangan"), ha="right", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return _save(fig, path)


def plot_horizon_winrate(
    winrate: Mapping[str, Mapping[str, Mapping[float, float]]],
    horizon: int,
    path: Path | str,
    text: Text,
) -> Path:
    """WinRate per model untuk tiga varian sinyal (bentuk penanda), panel per rasio RR."""
    # Bentuk penanda dan geseran posisi untuk tiap varian sinyal.
    models = list(winrate)
    colors = model_colors(models)
    variants = list(next(iter(winrate.values())))
    markers = dict(zip(variants, ("o", "s", "D"), strict=False))
    offsets = dict(zip(variants, np.linspace(-0.25, 0.25, len(variants)), strict=True))
    ratios = sorted(next(iter(next(iter(winrate.values())).values())))
    fig, axes = _new_figure(
        1, len(ratios), figsize=(5.2 * len(ratios), 4.4), sharey=True, squeeze=False
    )
    # Satu panel untuk tiap rasio RR, dengan garis titik impas.
    for ax, rr in zip(axes[0], ratios, strict=True):
        _style(ax)
        breakeven = 1 / (1 + rr)
        ax.axhline(breakeven, color=MUTED, linewidth=1)
        # Gambar satu titik per model dan varian, beserta angkanya.
        for i, name in enumerate(models):
            for variant in variants:
                x, y = i + offsets[variant], winrate[name][variant][rr]
                ax.plot(
                    x,
                    y,
                    markers[variant],
                    color=colors[name],
                    markersize=8,
                    markeredgecolor=SURFACE,
                    markeredgewidth=1.5,
                    zorder=3,
                )
                ax.annotate(
                    id_number(y * 100, 0) + "%",
                    (x, y),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    color=INK_SECONDARY,
                    fontsize=8,
                )
        # Atur sumbu, judul panel, dan keterangan titik impas.
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([text.model(m) for m in models], color=INK_SECONDARY, fontsize=9.5)
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_title(
            text("judul_panel", rr=id_number(rr, 0)),
            loc="left",
            color=INK,
            fontsize=11,
            fontweight="bold",
        )
        ax.text(
            1.0,
            1.02,
            text("keterangan_impas", impas=id_number(breakeven * 100, 1)),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            color=MUTED,
            fontsize=8.5,
        )
        ax.yaxis.set_major_formatter(_id_formatter(0, percent=True))
    _label(axes[0, 0], ylabel=text("sumbu_y"))
    # Legenda dibuat manual: bentuk penanda = varian sinyal.
    labels = text.entries.get("varian", {})
    proxies = [
        matplotlib.lines.Line2D(
            [], [], marker=markers[v], color=INK_SECONDARY, linestyle="", markersize=7
        )
        for v in variants
    ]
    fig.legend(
        proxies,
        [str(labels.get(v, v)).format(h=horizon) for v in variants],
        loc="lower center",
        ncol=len(variants),
        frameon=False,
        fontsize=9,
        labelcolor=INK_SECONDARY,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, path)
