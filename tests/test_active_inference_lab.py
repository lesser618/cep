"""Unit tests for Track B (B-3) Variational Free Energy & Active Inference Lab."""

from __future__ import annotations

import math
import unittest

from active_inference_lab import (
    exact_posterior,
    kl_divergence,
    minimize_vfe,
    run_policy_comparison,
    variational_free_energy,
)


class TestActiveInferenceLab(unittest.TestCase):
    def test_vfe_exact_mathematical_identity(self) -> None:
        q = [0.55, 0.25, 0.15, 0.05]
        prior = [0.25, 0.25, 0.25, 0.25]
        likelihood = [0.70, 0.15, 0.10, 0.05]

        post, evidence = exact_posterior(prior, likelihood)
        f_val = variational_free_energy(q, prior, likelihood)
        rhs = kl_divergence(q, post) - math.log(evidence)
        self.assertAlmostEqual(f_val, rhs, places=9)

    def test_vfe_minimization_converges_monotonically_to_posterior(self) -> None:
        prior = [0.40, 0.30, 0.20, 0.10]
        likelihood = [0.05, 0.80, 0.10, 0.05]
        post, evidence = exact_posterior(prior, likelihood)

        q_opt, history = minimize_vfe(prior, likelihood, steps=25, lr=0.5)
        for prev_f, next_f in zip(history, history[1:]):
            self.assertLessEqual(next_f, prev_f + 1e-9)

        self.assertLess(kl_divergence(q_opt, post), 1e-4)
        self.assertGreaterEqual(history[-1], -math.log(evidence) - 1e-9)

    def test_surprise_gated_vfe_outperforms_blind_periodic_sampling(self) -> None:
        rows = run_policy_comparison(steps=600, seed=42)
        by_policy = {r.policy: r for r in rows}

        sync = by_policy["synchronous_poll"]
        blind = by_policy["periodic_blind_sample"]
        gated = by_policy["surprise_gated_vfe"]

        self.assertAlmostEqual(sync.heavy_compute_rate, 1.0, places=3)
        self.assertLess(gated.heavy_compute_rate, 0.35)
        self.assertGreater(gated.state_accuracy, blind.state_accuracy)
        self.assertLess(gated.mean_shift_detection_lag, blind.mean_shift_detection_lag)
        self.assertLess(gated.mean_kl_to_bayes, blind.mean_kl_to_bayes)


if __name__ == "__main__":
    unittest.main()
