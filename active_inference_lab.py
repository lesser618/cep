#!/usr/bin/env python3
"""Track B (B-3) Variational Free Energy & Compute-on-Surprise Intake Lab.

Implements exact discrete Variational Free Energy minimization:
    F(q, o) = D_KL(q(theta) || p(theta | o)) - ln p(o)
and compares synchronous polling, periodic blind sampling, and surprise-gated
VFE inference (+ episodic replay consolidation) across a non-stationary stream
using Python stdlib only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
EPS: float = 1e-12


@dataclass(frozen=True)
class PolicySummary:
    policy: str
    steps: int
    heavy_compute_calls: int
    heavy_compute_rate: float
    state_accuracy: float
    mean_kl_to_bayes: float
    mean_shift_detection_lag: float
    episodic_buffer_size: int


def _normalize(probs: Sequence[float]) -> list[float]:
    clamped = [max(EPS, float(x)) for x in probs]
    total = math.fsum(clamped)
    return [x / total for x in clamped]


def kl_divergence(q: Sequence[float], p: Sequence[float]) -> float:
    """Compute D_KL(q || p) in nats safely."""
    if len(q) != len(p):
        raise ValueError("Distributions must have equal length.")
    total = 0.0
    for qk, pk in zip(q, p):
        if qk > 0.0:
            total += qk * math.log(max(EPS, qk) / max(EPS, pk))
    return total


def exact_posterior(
    prior: Sequence[float],
    likelihood: Sequence[float],
) -> tuple[list[float], float]:
    """Compute exact Bayes posterior p(theta | o) and marginal evidence p(o)."""
    unnorm = [max(EPS, p_k) * max(EPS, l_k) for p_k, l_k in zip(prior, likelihood)]
    evidence = math.fsum(unnorm)
    return [u / evidence for u in unnorm], evidence


def variational_free_energy(
    q: Sequence[float],
    prior: Sequence[float],
    likelihood: Sequence[float],
) -> float:
    """Compute F = E_q[ln q(theta) - ln p(o, theta)] = D_KL(q || p(theta|o)) - ln p(o)."""
    if not (len(q) == len(prior) == len(likelihood)):
        raise ValueError("q, prior, and likelihood must have equal length.")
    total = 0.0
    for qk, pk, lk in zip(q, prior, likelihood):
        if qk > 0.0:
            joint = max(EPS, pk) * max(EPS, lk)
            total += qk * (math.log(max(EPS, qk)) - math.log(joint))
    return total


def minimize_vfe(
    prior: Sequence[float],
    likelihood: Sequence[float],
    steps: int = 25,
    lr: float = 0.5,
) -> tuple[list[float], list[float]]:
    """Minimize VFE via mirror/exponentiated-gradient descent from prior."""
    if not (0.0 < lr <= 1.0):
        raise ValueError("lr must lie in (0, 1]")
    q = _normalize(prior)
    history: list[float] = [variational_free_energy(q, prior, likelihood)]
    for _ in range(steps):
        updated = [
            (max(EPS, qk) ** (1.0 - lr)) * ((max(EPS, pk) * max(EPS, lk)) ** lr)
            for qk, pk, lk in zip(q, prior, likelihood)
        ]
        q = _normalize(updated)
        history.append(variational_free_energy(q, prior, likelihood))
    return q, history


def _build_emission_matrix(n_states: int, match_prob: float) -> list[list[float]]:
    off = (1.0 - match_prob) / max(1, n_states - 1)
    return [
        [match_prob if i == j else off for j in range(n_states)]
        for i in range(n_states)
    ]


def _apply_transition_prior(q: Sequence[float], leak: float) -> list[float]:
    n = len(q)
    u = leak / n
    return _normalize([(1.0 - leak) * qk + u for qk in q])


def _predictive_surprise(prior: Sequence[float], obs: int, emission: Sequence[Sequence[float]]) -> float:
    p_obs = math.fsum(pk * emission[theta][obs] for theta, pk in enumerate(prior))
    return -math.log(max(EPS, p_obs))


def _generate_stream(
    steps: int,
    n_states: int,
    regime_len: int,
    emission: Sequence[Sequence[float]],
    rng: random.Random,
) -> tuple[list[int], list[int], list[int]]:
    true_states: list[int] = []
    observations: list[int] = []
    shift_steps: list[int] = []
    curr_state = 0
    for t in range(steps):
        if t > 0 and t % regime_len == 0:
            curr_state = (curr_state + 1 + rng.randrange(max(1, n_states - 1))) % n_states
            shift_steps.append(t)
        probs = emission[curr_state]
        r = rng.random()
        cum = 0.0
        obs = n_states - 1
        for idx, pr in enumerate(probs):
            cum += pr
            if r <= cum:
                obs = idx
                break
        true_states.append(curr_state)
        observations.append(obs)
    return true_states, observations, shift_steps


def _measure_shift_lag(
    beliefs: Sequence[Sequence[float]],
    true_states: Sequence[int],
    shift_steps: Sequence[int],
    regime_len: int,
) -> float:
    if not shift_steps:
        return 0.0
    lags: list[int] = []
    total_steps = len(true_states)
    for start in shift_steps:
        target = true_states[start]
        limit = min(total_steps, start + regime_len)
        found = limit - start
        for t in range(start, limit):
            pred = max(range(len(beliefs[t])), key=lambda k: beliefs[t][k])
            if pred == target:
                found = t - start
                break
        lags.append(found)
    return sum(lags) / len(lags)


def run_policy_comparison(
    steps: int = 600,
    n_states: int = 4,
    regime_len: int = 73,
    match_prob: float = 0.90,
    leak: float = 0.08,
    surprise_threshold: float = 1.25,
    uncertainty_threshold: float = 0.12,
    seed: int = 42,
) -> list[PolicySummary]:
    """Compare synchronous polling, blind periodic sampling, and surprise-gated VFE."""
    rng = random.Random(seed)
    emission = _build_emission_matrix(n_states, match_prob)
    true_states, observations, shift_steps = _generate_stream(
        steps, n_states, regime_len, emission, rng
    )

    # 1. Synchronous full Bayes/VFE polling every tick (upper reference bound)
    sync_beliefs: list[list[float]] = []
    q_sync = [1.0 / n_states] * n_states
    for obs in observations:
        prior = _apply_transition_prior(q_sync, leak)
        lik = [emission[s][obs] for s in range(n_states)]
        q_sync, _ = minimize_vfe(prior, lik, steps=20, lr=0.5)
        sync_beliefs.append(q_sync)

    # 2. Surprise-gated VFE (+ uncertainty settling & episodic replay buffer)
    # Confirmed low-surprise observations preserve the steady belief without
    # heavy VFE optimization; unexpected observations or unsettled beliefs invoke VFE.
    gated_beliefs: list[list[float]] = []
    q_gated = [1.0 / n_states] * n_states
    gated_calls = 0
    episodic_buffer: list[tuple[int, int, float]] = []
    for t, obs in enumerate(observations):
        prior = _apply_transition_prior(q_gated, leak)
        surp = _predictive_surprise(prior, obs, emission)
        uncertainty = 1.0 - max(q_gated)
        if surp >= surprise_threshold or uncertainty > uncertainty_threshold:
            lik = [emission[s][obs] for s in range(n_states)]
            q_gated, _ = minimize_vfe(prior, lik, steps=20, lr=0.5)
            gated_calls += 1
            if surp >= surprise_threshold:
                episodic_buffer.append((t, obs, round(surp, 4)))
        gated_beliefs.append(q_gated)

    # 3. Periodic blind sampling matched to surprise gate's compute cadence
    gated_rate = gated_calls / max(1, steps)
    cadence = max(2, round(1.0 / max(0.04, gated_rate)))
    blind_beliefs: list[list[float]] = []
    q_blind = [1.0 / n_states] * n_states
    blind_calls = 0
    for t, obs in enumerate(observations):
        if t % cadence == 0:
            prior = _apply_transition_prior(q_blind, leak)
            lik = [emission[s][obs] for s in range(n_states)]
            q_blind, _ = minimize_vfe(prior, lik, steps=20, lr=0.5)
            blind_calls += 1
        blind_beliefs.append(q_blind)

    def summarize(
        name: str,
        beliefs: Sequence[Sequence[float]],
        calls: int,
        buf_size: int,
    ) -> PolicySummary:
        correct = sum(
            1
            for q_t, s_true in zip(beliefs, true_states)
            if max(range(n_states), key=lambda k: q_t[k]) == s_true
        )
        mean_kl = math.fsum(
            kl_divergence(q_t, q_ref) for q_t, q_ref in zip(beliefs, sync_beliefs)
        ) / max(1, steps)
        lag = _measure_shift_lag(beliefs, true_states, shift_steps, regime_len)
        return PolicySummary(
            policy=name,
            steps=steps,
            heavy_compute_calls=calls,
            heavy_compute_rate=round(calls / max(1, steps), 4),
            state_accuracy=round(correct / max(1, steps), 4),
            mean_kl_to_bayes=round(mean_kl, 4),
            mean_shift_detection_lag=round(lag, 2),
            episodic_buffer_size=buf_size,
        )

    return [
        summarize("synchronous_poll", sync_beliefs, steps, 0),
        summarize("periodic_blind_sample", blind_beliefs, blind_calls, 0),
        summarize("surprise_gated_vfe", gated_beliefs, gated_calls, len(episodic_buffer)),
    ]


def print_summary_table(rows: Sequence[PolicySummary]) -> None:
    print("\n=== Track B (B-3) Active Inference VFE Compute-on-Surprise Comparison ===")
    header = (
        f"{'Policy':<23} {'Calls':<7} {'Compute%':<9} {'StateAcc':<9} "
        f"{'MeanKL':<8} {'ShiftLag':<9} {'ReplayBuf':<10}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.policy:<23} {r.heavy_compute_calls:<7d} {r.heavy_compute_rate * 100:<9.2f} "
            f"{r.state_accuracy:<9.4f} {r.mean_kl_to_bayes:<8.4f} "
            f"{r.mean_shift_detection_lag:<9.2f} {r.episodic_buffer_size:<10d}"
        )


def run_self_test() -> int:
    """Offline deterministic verification of VFE math and surprise-gating efficiency."""
    q = [0.55, 0.25, 0.15, 0.05]
    prior = [0.25, 0.25, 0.25, 0.25]
    lik = [0.70, 0.15, 0.10, 0.05]
    post, ev = exact_posterior(prior, lik)
    assert abs(variational_free_energy(q, prior, lik) - (kl_divergence(q, post) - math.log(ev))) < 1e-9

    rows = run_policy_comparison(steps=600, seed=42)
    by_p = {r.policy: r for r in rows}
    gated = by_p["surprise_gated_vfe"]
    blind = by_p["periodic_blind_sample"]
    assert gated.heavy_compute_rate < 0.35
    assert gated.state_accuracy > blind.state_accuracy
    assert gated.mean_shift_detection_lag < blind.mean_shift_detection_lag

    print(
        "PASS: active_inference_lab self-test verified "
        f"(VFE gated compute={gated.heavy_compute_rate * 100:.1f}%, "
        f"acc={gated.state_accuracy:.3f} vs blind={blind.state_accuracy:.3f})."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Track B (B-3) Active Inference VFE Lab")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--regime-len", type=int, default=73)
    parser.add_argument("--surprise-threshold", type=float, default=1.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "runs")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    rows = run_policy_comparison(
        steps=args.steps,
        regime_len=args.regime_len,
        surprise_threshold=args.surprise_threshold,
        seed=args.seed,
    )
    print_summary_table(rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = args.out_dir / f"active_inference_lab_{stamp}.csv"
    json_path = args.out_dir / f"active_inference_lab_{stamp}.json"

    dict_rows = [asdict(r) for r in rows]
    fieldnames = list(dict_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in dict_rows:
            writer.writerow(row)

    json_path.write_text(
        json.dumps(
            {
                "timestamp_utc": stamp,
                "steps": args.steps,
                "regime_len": args.regime_len,
                "surprise_threshold": args.surprise_threshold,
                "seed": args.seed,
                "summaries": dict_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nCSV summary:  {csv_path}")
    print(f"JSON details: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
