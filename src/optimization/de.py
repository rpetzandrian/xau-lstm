"""Bab 3.6.2 — Differential Evolution (DE/rand/1/bin).

Mutan a + F*(b - c), crossover binomial (CR), seleksi greedy. Skor target
tidak dilatih ulang karena dengan seed tetap hasilnya identik.
"""

from __future__ import annotations

import numpy as np

from src.optimization.base_optimizer import BaseOptimizer


class DEOptimizer(BaseOptimizer):
    name = "de"

    def __init__(self, *args, mutation: float, crossover: float, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0.0 <= crossover <= 1.0:
            raise ValueError("crossover (CR) harus di [0, 1]")
        self.mutation = mutation
        self.crossover = crossover

    def _trial_vector(self, population: np.ndarray, target: int) -> np.ndarray:
        others = [i for i in range(len(population)) if i != target]
        a, b, c = population[self.rng.choice(others, size=3, replace=False)]
        mutant = np.clip(a + self.mutation * (b - c), 0.0, 1.0)

        cross = self.rng.random(self.n_dims) < self.crossover
        cross[self.rng.integers(self.n_dims)] = True  # minimal satu gen dari mutan
        return np.where(cross, mutant, population[target])

    def _run(self) -> None:
        population = self._init_population()
        scores = np.array([self.evaluate(p, iteration=0) for p in population])
        self._record_iteration(0, scores)

        for generation in range(1, self.max_iter + 1):
            # Semua vektor uji dibentuk dari populasi generasi SEBELUMNYA (sinkron).
            trials = np.array([self._trial_vector(population, i) for i in range(len(population))])
            trial_scores = np.array([self.evaluate(t, iteration=generation) for t in trials])

            better = trial_scores <= scores
            population[better], scores[better] = trials[better], trial_scores[better]
            self._record_iteration(generation, scores)
