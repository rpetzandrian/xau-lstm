"""Teks tabel & grafik Bab IV dari wording.yaml (sumber teks, seperti config.py untuk angka)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


class WordingError(SystemExit):
    """Kesalahan di wording.yaml; dicetak sebagai pesan biasa, bukan traceback."""


class Text:
    """Teks satu grafik/tabel. `text("kunci", nilai=...)` mengisi {placeholder}."""

    def __init__(self, scope: str, entries: Mapping[str, Any], common: Mapping[str, Any]):
        # scope = lokasi teks di YAML (untuk pesan error), common = bagian `umum`.
        self.scope = scope
        self.entries = entries
        self.common = common

    def __call__(self, key: str, **values: Any) -> str:
        # Ambil teksnya, lalu isi placeholder {nama} dengan nilai yang diberikan.
        return self._fill(f"{self.scope}.{key}", self._get(self.entries, key, self.scope), values)

    def col(self, key: str) -> str:
        """Nama kolom; parameter algoritma & nama model diambil dari bagian `umum`."""
        # Cari berurutan: kolom milik tabel ini, simbol parameter, lalu nama model.
        columns = self.entries.get("kolom", {})
        if key in columns:
            return str(columns[key])
        if key in self.common.get("parameter", {}):
            return self.param(key)
        if key in self.common.get("model", {}):
            return self.model(key)
        raise WordingError(f"wording.yaml: {self.scope}.kolom tidak punya '{key}'")

    def cols(self, keys) -> list[str]:
        # Nama untuk beberapa kolom sekaligus.
        return [self.col(k) for k in keys]

    def row(self, key: str, **values: Any) -> str:
        # Ambil label baris dari bagian `baris`, lalu isi placeholder-nya.
        rows = self._get(self.entries, "baris", self.scope)
        return self._fill(
            f"{self.scope}.baris.{key}", self._get(rows, key, f"{self.scope}.baris"), values
        )

    def model(self, name: str) -> str:
        # Nama model untuk ditampilkan; bila tidak terdaftar, pakai nama aslinya.
        return str(self.common.get("model", {}).get(name, name))

    def param(self, name: str) -> str:
        # Simbol parameter algoritma, mis. inertia -> w.
        return str(self.common.get("parameter", {}).get(name, name))

    def common_text(self, *keys: str) -> Any:
        # Telusuri bagian `umum` sesuai urutan kunci.
        node: Any = self.common
        for i, key in enumerate(keys):
            node = self._get(node, key, ".".join(("umum", *keys[:i])))
        return node

    def param_label(self, label: str) -> str:
        """'inertia 0.7 · cognitive 1.5' -> 'w 0,7 · c1 1,5' sesuai umum.parameter."""
        # Ganti nama parameter dengan simbolnya, lalu titik desimal menjadi koma.
        for name, symbol in self.common.get("parameter", {}).items():
            label = label.replace(name, str(symbol))
        return label.replace(".", ",")

    @staticmethod
    def _get(node: Mapping, key: str, where: str) -> Any:
        # Kunci yang hilang dilaporkan beserta lokasinya di wording.yaml.
        if not isinstance(node, Mapping) or key not in node:
            raise WordingError(f"wording.yaml: {where} tidak punya '{key}'")
        return node[key]

    @staticmethod
    def _fill(where: str, template: Any, values: Mapping[str, Any]) -> str:
        # Isi placeholder; bila namanya salah, tampilkan placeholder yang tersedia.
        try:
            return str(template).format(**values)
        except KeyError as exc:
            available = ", ".join(f"{{{k}}}" for k in values) or "tidak ada"
            raise WordingError(
                f"wording.yaml: {where} memakai {{{exc.args[0]}}}; yang tersedia: {available}"
            ) from None


class Wording:
    def __init__(self, path: Path | str):
        # Baca file YAML; kesalahan format dilaporkan dengan pesan yang jelas.
        path = Path(path)
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise WordingError(f"wording.yaml tidak bisa dibaca:\n{exc}") from None
        # Pastikan tiga bagian utamanya ada.
        for section in ("umum", "grafik", "tabel"):
            if section not in data:
                raise WordingError(f"wording.yaml: bagian '{section}' tidak ada")
        self.data = data

    def figure(self, name: str) -> Text:
        # Teks untuk satu grafik.
        return Text(
            f"grafik.{name}", Text._get(self.data["grafik"], name, "grafik"), self.data["umum"]
        )

    def table(self, name: str) -> Text:
        # Teks untuk satu tabel.
        return Text(
            f"tabel.{name}", Text._get(self.data["tabel"], name, "tabel"), self.data["umum"]
        )

    def section(self, name: str) -> Text:
        # Teks untuk bagian lain di tingkat atas, mis. berkas_tabel.
        return Text(name, Text._get(self.data, name, "wording.yaml"), self.data["umum"])
