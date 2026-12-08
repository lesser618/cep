#!/usr/bin/env python3
"""Track B (B-2) Continuous Hopfield Network & Attention Capacity Lab.

Models Transformer scaled dot-product attention as continuous Hopfield network
fixed-point retrieval (Ramsauer et al., 2020) using Python stdlib only.
Quantifies Lyapunov energy monotonicity and attractor basin dilution as context
pattern count N scales, providing mathematical grounding for CEP relevance filtering.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import operator
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SweepSummary:
    dim: int
    pattern_count: int
    beta_scale: float
    beta: float
    trials: int
    top1_accuracy: float
    mean_cosine_similarity: float
    spurious_mixture_rate: float
    mean_iterations: float
    max_energy_delta: float


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(map(operator.mul, a, b))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(math.fsum(x * x for x in v))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    na = _norm(a)
    nb = _norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return _dot(a, b) / (na * nb)


def softmax(logits: Sequence[float]) -> list[float]:
    """Numerically stable softmax over arbitrary float logits."""
    if not logits:
        raise ValueError("softmax requires non-empty logits")
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = math.fsum(exps)
    return [e / total for e in exps]


def hopfield_energy(
    query: Sequence[float],
    patterns: Sequence[Sequence[float]],
    beta: float,
) -> float:
    """Ramsauer et al. (2020) continuous Hopfield Lyapunov energy function."""
    if not patterns:
        raise ValueError("patterns must be non-empty")
    if beta <= 0.0:
        raise ValueError("beta must be > 0")

    scaled_dots = [beta * _dot(p, query) for p in patterns]
    max_sd = max(scaled_dots)
    lse = max_sd + math.log(math.fsum(math.exp(v - max_sd) for v in scaled_dots))
    max_norm_sq = max(_dot(p, p) for p in patterns)
    q_norm_sq = _dot(query, query)
    n_patterns = len(patterns)
    return (-lse / beta) + 0.5 * q_norm_sq + (math.log(n_patterns) / beta) + 0.5 * max_norm_sq


def hopfield_step(
    query: Sequence[float],
    patterns: Sequence[Sequence[float]],
    beta: float,
) -> list[float]:
    """Single continuous Hopfield / Transformer cross-attention retrieval step."""
    logits = [beta * _dot(p, query) for p in patterns]
    weights = softmax(logits)
    dim = len(query)
    out = [0.0] * dim
    for w, p in zip(weights, patterns):
        if w == 0.0:
            continue
        for j in range(dim):
            out[j] += w * p[j]
    return out


def retrieve_fixed_point(
    query: Sequence[float],
    patterns: Sequence[Sequence[float]],
    beta: float,
    max_iters: int = 15,
    tol: float = 1e-6,
) -> tuple[list[float], int, float]:
    """Iterate attention updates until convergence, returning (state, iters, max_energy_delta)."""
    curr = list(query)
    prev_energy = hopfield_energy(curr, patterns, beta)
    max_delta = 0.0
    iters_done = 0

    for step in range(1, max_iters + 1):
        nxt = hopfield_step(curr, patterns, beta)
        nxt_energy = hopfield_energy(nxt, patterns, beta)
        delta_e = nxt_energy - prev_energy
        if delta_e > max_delta:
            max_delta = delta_e
        step_diff = math.sqrt(math.fsum((a - b) * (a - b) for a, b in zip(nxt, curr)))
        curr = nxt
        prev_energy = nxt_energy
        iters_done = step
        if step_diff < tol:
            break

    return curr, iters_done, max_delta


def _sample_pattern(rng: random.Random, dim: int, target_norm: float) -> list[float]:
    vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    nrm = _norm(vec) or 1.0
    scale = target_norm / nrm
    return [v * scale for v in vec]


def evaluate_capacity_sweep(
    dim: int = 32,
    pattern_counts: Sequence[int] = (8, 32, 128, 512, 1024),
    beta_scales: Sequence[float] = (1.0, 2.0, 4.0),
    noise_std: float = 0.35,
    trials: int = 40,
    max_iters: int = 12,
    seed: int = 42,
) -> list[SweepSummary]:
    """Sweep context size N and inverse-temperature beta across noisy retrieval trials."""
    rng = random.Random(seed)
    target_norm = math.sqrt(dim)
    beta_base = 1.0 / math.sqrt(dim)
    summaries: list[SweepSummary] = []

    for n_pat in pattern_counts:
        # Generate one deterministic trial bank per N so all beta_scales compare on identical queries.
        trial_cases: list[tuple[list[list[float]], list[float]]] = []
        for _ in range(trials):
            patterns = [_sample_pattern(rng, dim, target_norm) for _ in range(n_pat)]
            noisy = [v + rng.gauss(0.0, noise_std) for v in patterns[0]]
            nrm = _norm(noisy) or 1.0
            query = [v * (target_norm / nrm) for v in noisy]
            trial_cases.append((patterns, query))

        for b_scale in beta_scales:
            beta = b_scale * beta_base
            recovered = 0
            spurious = 0
            cos_sum = 0.0
            iter_sum = 0
            worst_delta = 0.0

            for patterns, query in trial_cases:
                final_state, iters, max_delta = retrieve_fixed_point(
                    query, patterns, beta, max_iters=max_iters
                )
                if max_delta > worst_delta:
                    worst_delta = max_delta
                iter_sum += iters

                cos_target = cosine_similarity(final_state, patterns[0])
                cos_sum += cos_target

                weights = softmax([beta * _dot(p, final_state) for p in patterns])
                if max(weights) < 0.75:
                    spurious += 1

                # Crisp top-1 recovery requires target to win similarity AND avoid metastable collapse.
                best_idx = max(range(n_pat), key=lambda idx: _dot(final_state, patterns[idx]))
                if best_idx == 0 and cos_target >= 0.80:
                    recovered += 1

            summaries.append(
                SweepSummary(
                    dim=dim,
                    pattern_count=n_pat,
                    beta_scale=b_scale,
                    beta=round(beta, 6),
                    trials=trials,
                    top1_accuracy=round(recovered / max(1, trials), 3),
                    mean_cosine_similarity=round(cos_sum / max(1, trials), 4),
                    spurious_mixture_rate=round(spurious / max(1, trials), 3),
                    mean_iterations=round(iter_sum / max(1, trials), 2),
                    max_energy_delta=worst_delta,
                )
            )

    return summaries


def print_summary_table(rows: Sequence[SweepSummary]) -> None:
    print("\n=== Track B (B-2) Continuous Hopfield Attention Capacity Sweep ===")
    header = (
        f"{'N_Pat':<7} {'BetaScale':<10} {'Beta':<9} {'Top1Acc':<8} "
        f"{'MeanCos':<9} {'MixRate':<8} {'AvgIter':<8} {'MaxDeltaE':<12}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.pattern_count:<7d} {r.beta_scale:<10.1f} {r.beta:<9.5f} {r.top1_accuracy:<8.3f} "
            f"{r.mean_cosine_similarity:<9.4f} {r.spurious_mixture_rate:<8.3f} "
            f"{r.mean_iterations:<8.2f} {r.max_energy_delta:<12.3e}"
        )


def run_self_test() -> int:
    """Offline deterministic verification of Hopfield energy descent & dilution."""
    rows = evaluate_capacity_sweep(
        dim=32,
        pattern_counts=(8, 512),
        beta_scales=(1.0, 4.0),
        noise_std=0.35,
        trials=20,
        seed=42,
    )
    by_key = {(r.pattern_count, r.beta_scale): r for r in rows}
    assert by_key[(8, 1.0)].top1_accuracy > by_key[(512, 1.0)].top1_accuracy
    assert by_key[(512, 4.0)].top1_accuracy > by_key[(512, 1.0)].top1_accuracy
    assert all(r.max_energy_delta <= 1e-9 for r in rows)
    print(
        "PASS: hopfield_lab self-test verified "
        f"(N=8 top1={by_key[(8, 1.0)].top1_accuracy:.2f} vs "
        f"N=512 top1={by_key[(512, 1.0)].top1_accuracy:.2f}, max_dE<=1e-9)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Track B (B-2) Continuous Hopfield Attention Lab")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--noise-std", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "runs")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    rows = evaluate_capacity_sweep(
        dim=args.dim,
        pattern_counts=(8, 32, 128, 512, 1024),
        beta_scales=(1.0, 2.0, 4.0),
        noise_std=args.noise_std,
        trials=args.trials,
        seed=args.seed,
    )
    print_summary_table(rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = args.out_dir / f"hopfield_lab_{stamp}.csv"
    json_path = args.out_dir / f"hopfield_lab_{stamp}.json"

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
                "dim": args.dim,
                "trials": args.trials,
                "noise_std": args.noise_std,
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
