"""Unit tests for Track B (B-2) Continuous Hopfield Attention Capacity Lab."""

from __future__ import annotations

import math
import random
import unittest

from hopfield_lab import (
    evaluate_capacity_sweep,
    hopfield_energy,
    hopfield_step,
    retrieve_fixed_point,
    softmax,
)


class TestHopfieldLab(unittest.TestCase):
    def test_softmax_numerical_stability(self) -> None:
        probs = softmax([1000.0, 1001.0, 999.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertGreater(probs[1], probs[0])
        self.assertGreater(probs[0], probs[2])

    def test_lyapunov_energy_monotonically_non_increasing(self) -> None:
        rng = random.Random(7)
        dim = 16
        patterns = []
        for _ in range(12):
            vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            norm = math.sqrt(sum(v * v for v in vec))
            scale = math.sqrt(dim) / norm
            patterns.append([v * scale for v in vec])

        query = [v + rng.gauss(0.0, 0.5) for v in patterns[0]]
        beta = 1.0 / math.sqrt(dim)

        energies = [hopfield_energy(query, patterns, beta)]
        curr = list(query)
        for _ in range(15):
            curr = hopfield_step(curr, patterns, beta)
            energies.append(hopfield_energy(curr, patterns, beta))

        for prev_e, next_e in zip(energies, energies[1:]):
            self.assertLessEqual(next_e, prev_e + 1e-9)

        _, iters, max_delta = retrieve_fixed_point(query, patterns, beta, max_iters=15)
        self.assertGreaterEqual(iters, 1)
        self.assertLessEqual(max_delta, 1e-9)

    def test_capacity_dilution_and_beta_or_filtering_recovery(self) -> None:
        rows = evaluate_capacity_sweep(
            dim=32,
            pattern_counts=(8, 64, 512),
            beta_scales=(1.0, 4.0),
            noise_std=0.35,
            trials=30,
            seed=42,
        )
        by_key = {(r.pattern_count, r.beta_scale): r for r in rows}

        r_8_b1 = by_key[(8, 1.0)]
        r_512_b1 = by_key[(512, 1.0)]
        r_512_b4 = by_key[(512, 4.0)]

        # Under standard 1/sqrt(d) attention scaling, crowding N=8 -> N=512 dilutes retrieval.
        self.assertGreater(r_8_b1.top1_accuracy, r_512_b1.top1_accuracy)
        self.assertGreater(r_8_b1.mean_cosine_similarity, r_512_b1.mean_cosine_similarity)
        # Filtering down to N=8 or sharpening beta recovers basin fidelity.
        self.assertGreater(r_512_b4.top1_accuracy, r_512_b1.top1_accuracy)
        self.assertLessEqual(r_512_b1.max_energy_delta, 1e-9)


if __name__ == "__main__":
    unittest.main()
