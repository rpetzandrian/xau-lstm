"""Folder per run latihan (berlabel waktu, tidak menimpa) dan log ringkasan runs.csv."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
from typing import Any

import pandas as pd


def new_run_dir(runs_dir: Path | str, name: str, now: pd.Timestamp | None = None) -> Path:
    """Buat folder run baru berlabel waktu; tambahkan akhiran bila sudah ada."""
    # Nama folder = waktu run dimulai.
    now = pd.Timestamp.now() if now is None else now
    base = Path(runs_dir) / name / now.strftime("%Y%m%d-%H%M%S")
    # Bila folder sudah ada, tambahkan -1, -2, dan seterusnya.
    path, i = base, 1
    while path.exists():
        path = base.with_name(f"{base.name}-{i}")
        i += 1
    path.mkdir(parents=True)
    return path


def latest_run_dir(runs_dir: Path | str, name: str, seed: int | None = None) -> Path | None:
    """Folder run terbaru untuk name; bila seed diberikan, hanya run dengan seed itu."""
    # Nama folder berlabel waktu, jadi urutan abjad = urutan waktu.
    parent = Path(runs_dir) / name
    runs = sorted(p for p in parent.glob("*") if p.is_dir()) if parent.exists() else []
    # Sisakan run dengan seed yang diminta.
    if seed is not None:
        runs = [p for p in runs if _run_seed(p) == seed]
    return runs[-1] if runs else None


def _run_seed(run_dir: Path) -> int | None:
    # Baca seed dari config.json; None bila filenya tidak ada.
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return None
    return json.loads(config_path.read_text()).get("random_seed")


def save_json(data: dict[str, Any], path: Path | str) -> None:
    # Tulis rapi (indent 2); tipe yang tidak dikenal JSON diubah menjadi teks.
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def append_run_log(row: dict[str, Any], path: Path | str) -> None:
    """Tambah satu baris ke CSV log; kolom baru di run berikutnya tetap tertampung."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Kunci file: tune-pso & tune-de bisa menulis log bersamaan.
    with path.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Tambahkan baris baru di bawah isi lama, lalu tulis ulang filenya.
        new = pd.DataFrame([row])
        if path.exists():
            new = pd.concat([pd.read_csv(path), new], ignore_index=True)
        new.to_csv(path, index=False)
