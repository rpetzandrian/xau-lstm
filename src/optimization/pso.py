"""Bab 3.6.1 — Particle Swarm Optimization (global best).

v = w*v + c1*r1*(pBest - x) + c2*r2*(gBest - x); x = x + v
"""

from __future__ import annotations

import numpy as np

from src.optimization.base_optimizer import BaseOptimizer


class PSOOptimizer(BaseOptimizer):
    name = "pso"

    def __init__(
        self,
        *args,
        inertia: float,
        cognitive: float,
        social: float,
        max_velocity: float,
        **kwargs,
    ):
        # Setelan bersama diurus BaseOptimizer; di sini hanya parameter khusus PSO.
        super().__init__(*args, **kwargs)
        self.inertia = inertia
        self.cognitive = cognitive
        self.social = social
        self.max_velocity = max_velocity

    def _run(self) -> None:
        # Iterasi 0: acak posisi dan kecepatan awal, lalu nilai semua partikel.
        positions = self._init_population()
        velocities = self.rng.uniform(-self.max_velocity, self.max_velocity, size=positions.shape)
        scores = np.array([self.evaluate(p, iteration=0) for p in positions])
        # Catat posisi terbaik tiap partikel (pBest) dan terbaik seluruh populasi (gBest).
        pbest, pbest_scores = positions.copy(), scores.copy()
        gbest = pbest[np.argmin(pbest_scores)].copy()
        self._record_iteration(0, scores)

        for iteration in range(1, self.max_iter + 1):
            # Bilangan acak baru untuk tiap partikel dan dimensi.
            r1 = self.rng.random(positions.shape)
            r2 = self.rng.random(positions.shape)
            # Kecepatan baru = inersia + tarikan ke pBest + tarikan ke gBest.
            velocities = (
                self.inertia * velocities
                + self.cognitive * r1 * (pbest - positions)
                + self.social * r2 * (gbest - positions)
            )
            # Batasi kecepatan supaya partikel tidak melompat terlalu jauh, lalu geser posisinya.
            velocities = np.clip(velocities, -self.max_velocity, self.max_velocity)
            positions = positions + velocities

            # Partikel yang menabrak batas berhenti di batas (kecepatan dimensi itu dinolkan).
            out_of_bounds = (positions < 0.0) | (positions > 1.0)
            positions = np.clip(positions, 0.0, 1.0)
            velocities[out_of_bounds] = 0.0

            # Nilai posisi baru, lalu perbarui pBest dan gBest bila ada yang lebih baik.
            scores = np.array([self.evaluate(p, iteration=iteration) for p in positions])
            improved = scores < pbest_scores
            pbest[improved], pbest_scores[improved] = positions[improved], scores[improved]
            gbest = pbest[np.argmin(pbest_scores)].copy()
            self._record_iteration(iteration, scores)
