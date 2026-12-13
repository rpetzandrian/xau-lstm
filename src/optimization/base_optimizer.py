"""Bab 3.6 — Kerangka bersama PSO & DE.

Kandidat adalah vektor [0, 1] per hyperparameter; decode() memetakannya ke
nilai asli (learning rate skala log, units dibulatkan). optimize()
mengembalikan dict hyperparameter terbaik.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)

ObjectiveFn = Callable[[dict[str, Any]], float]


class BaseOptimizer(ABC):
    """Kerangka bersama: decode ruang pencarian, cache, dan pencatatan."""

    name = "base"

    def __init__(
        self,
        objective_fn: ObjectiveFn,
        bounds: Mapping[str, tuple[float, float]],
        population_size: int,
        max_iter: int,
        seed: int,
        int_params: Iterable[str] = (),
        log_params: Iterable[str] = (),
    ):
        # Periksa setelan: ukuran populasi, jumlah iterasi, dan batas tiap hyperparameter.
        if population_size < 4:
            raise ValueError("population_size minimal 4 (DE butuh 3 vektor selain target)")
        if max_iter < 1:
            raise ValueError("max_iter harus >= 1")
        for key, (lo, hi) in bounds.items():
            if not lo < hi:
                raise ValueError(f"Bound {key} tidak valid: {lo} >= {hi}")

        # Simpan setelan pencarian.
        self.objective_fn = objective_fn
        self.bounds = dict(bounds)
        self.param_names = list(bounds)
        self.population_size = population_size
        self.max_iter = max_iter
        self.seed = seed
        self.int_params = set(int_params)
        self.log_params = set(log_params)
        # Skala log hanya bisa dipakai bila batas bawahnya lebih besar dari 0.
        for key in self.log_params:
            if bounds[key][0] <= 0:
                raise ValueError(f"Bound log {key} harus > 0")

        # Siapkan catatan pencarian dari kondisi kosong.
        self._reset()

    # --- ruang pencarian ------------------------------------------------

    @property
    def n_dims(self) -> int:
        # Jumlah dimensi = jumlah hyperparameter yang dicari.
        return len(self.param_names)

    def _transformed_bounds(self, key: str) -> tuple[float, float]:
        # Untuk learning rate, batasnya diubah ke log10 supaya pencarian merata di skala log.
        lo, hi = self.bounds[key]
        return (math.log10(lo), math.log10(hi)) if key in self.log_params else (lo, hi)

    def decode(self, position: np.ndarray) -> dict[str, Any]:
        """Vektor [0, 1]^d -> dict hyperparameter siap pakai."""
        params: dict[str, Any] = {}
        for key, u in zip(self.param_names, np.clip(position, 0.0, 1.0), strict=True):
            # Ubah posisi 0-1 menjadi nilai di antara batas bawah dan batas atas.
            lo, hi = self._transformed_bounds(key)
            value = lo + float(u) * (hi - lo)
            # Kembalikan dari skala log, dan bulatkan bila harus bilangan bulat (units).
            if key in self.log_params:
                value = 10**value
            if key in self.int_params:
                value = int(round(value))
            params[key] = value
        return params

    # --- evaluasi & pencatatan ------------------------------------------

    def _reset(self) -> None:
        # Kosongkan generator acak, riwayat, skor terbaik, dan cache skor.
        self.rng = np.random.default_rng(self.seed)
        self.history: list[dict[str, Any]] = []
        self.evaluations: list[dict[str, Any]] = []
        self.best_params: dict[str, Any] | None = None
        self.best_score = math.inf
        self._cache: dict[tuple, float] = {}

    def evaluate(self, position: np.ndarray, iteration: int) -> float:
        """Skor satu kandidat. Kandidat yang ter-decode identik tidak dilatih ulang."""
        # Ubah posisi menjadi hyperparameter; nilainya dipakai sebagai kunci cache.
        params = self.decode(position)
        key = tuple(params[k] for k in self.param_names)
        cached = key in self._cache
        # Latih hanya bila kombinasi ini belum pernah dinilai di pencarian yang sama.
        if not cached:
            self._cache[key] = float(self.objective_fn(params))
        score = self._cache[key]

        # Catat semua evaluasi, termasuk yang diambil dari cache.
        self.evaluations.append(
            {"iteration": iteration, **params, "score": score, "cached": cached}
        )
        # Perbarui kandidat terbaik bila skornya lebih kecil.
        if score < self.best_score:
            self.best_score, self.best_params = score, params
        return score

    def _record_iteration(self, iteration: int, scores: np.ndarray) -> None:
        # Simpan skor terbaik dan rata-rata populasi untuk kurva konvergensi.
        self.history.append(
            {
                "iteration": iteration,
                "best_score": self.best_score,
                "mean_score": float(np.mean(scores)),
                **{f"best_{k}": v for k, v in (self.best_params or {}).items()},
            }
        )
        logger.info(
            "%s iterasi %d/%d | terbaik %.6f %s | rata-rata populasi %.6f",
            self.name.upper(),
            iteration,
            self.max_iter,
            self.best_score,
            self.best_params,
            float(np.mean(scores)),
        )

    def _init_population(self) -> np.ndarray:
        # Populasi awal diacak merata di ruang [0, 1].
        return self.rng.uniform(0.0, 1.0, size=(self.population_size, self.n_dims))

    # --- kontrak publik -------------------------------------------------

    def optimize(self) -> dict[str, Any]:
        """Jalankan pencarian dari awal; kembalikan dict hyperparameter terbaik."""
        # Mulai dari kondisi bersih, jalankan algoritmanya, lalu kembalikan hasil terbaik.
        self._reset()
        self._run()
        assert self.best_params is not None
        return dict(self.best_params)

    @property
    def n_trainings(self) -> int:
        """Jumlah pemanggilan objektif yang sebenarnya (tanpa hit cache)."""
        return len(self._cache)

    @abstractmethod
    def _run(self) -> None:
        """Loop algoritma. Wajib memanggil `evaluate` & `_record_iteration`."""
