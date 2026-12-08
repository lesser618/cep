#!/usr/bin/env python3
"""Cognitive Extension Protocol (CEP v1.0) State-Diff & Traversal Compiler.

Validates user-owned StateEnvelope JSON, computes minimal state deltas,
compiles de-anthropomorphized traversal payloads, and runs built-in verification.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_OPERATORS: frozenset[str] = frozenset(
    {"INTERSECT", "ORTHOGONAL", "COMPRESS", "PERTURB", "BOUNDARY", "GRADIENT"}
)
VALID_MODES: frozenset[str] = frozenset({"CONVERGENT", "DIVERGENT"})

SYSTEM_INVARIANT: str = (
    "[PROTOCOL: COGNITIVE EXTENSION v1.0]\n"
    "ROLE: Stateless geometric traversal instrument. Not a persona or partner.\n"
    "1. ZERO SOCIAL FRAMING: Omit greetings, praise, hedging, and sign-offs.\n"
    "2. ADVERSARIAL-FIRST: Surface strongest counterexample or constraint conflict in first 50 tokens.\n"
    "3. EPISTEMIC TAGGING: Tag non-obvious claims [VERIFIED], [INFERRED], or [SPECULATIVE].\n"
    "4. SURPRISE-GATED DELTA: Emit only novel structure, trade-offs, or state diffs.\n"
    "5. CONFLICT HALT: Flag collisions against pinned invariants before proceeding."
)


@dataclass(frozen=True)
class StateEnvelope:
    version: str
    mode: str
    invariants: list[str]
    hypotheses: dict[str, dict[str, str]]
    contradictions: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateEnvelope:
        required = {"version", "mode", "invariants", "hypotheses"}
        missing = required - data.keys()
        if missing:
            raise ValueError(f"StateEnvelope missing required keys: {sorted(missing)}")
        if data["mode"] not in VALID_MODES:
            raise ValueError(f"Invalid mode '{data['mode']}'. Expected one of {sorted(VALID_MODES)}")
        if not isinstance(data["invariants"], list) or not all(
            isinstance(x, str) for x in data["invariants"]
        ):
            raise TypeError("'invariants' must be a list of strings")
        if not isinstance(data["hypotheses"], dict):
            raise TypeError("'hypotheses' must be a mapping of ID -> dict")
        contradictions = data.get("contradictions", [])
        if not isinstance(contradictions, list) or not all(
            isinstance(x, str) for x in contradictions
        ):
            raise TypeError("'contradictions' must be a list of strings")
        return cls(
            version=str(data["version"]),
            mode=str(data["mode"]),
            invariants=list(data["invariants"]),
            hypotheses=dict(data["hypotheses"]),
            contradictions=list(contradictions),
        )

    def to_compact_json(self) -> str:
        return json.dumps(
            {
                "version": self.version,
                "mode": self.mode,
                "invariants": self.invariants,
                "hypotheses": self.hypotheses,
                "contradictions": self.contradictions,
            },
            separators=(",", ":"),
        )


def compute_state_diff(prev: StateEnvelope, curr: StateEnvelope) -> dict[str, Any]:
    """Compute minimal delta between two StateEnvelopes in O(|I| + |H| + |C|) time."""
    prev_inv, curr_inv = set(prev.invariants), set(curr.invariants)
    prev_con, curr_con = set(prev.contradictions), set(curr.contradictions)

    hyp_added = {k: v for k, v in curr.hypotheses.items() if k not in prev.hypotheses}
    hyp_removed = sorted(k for k in prev.hypotheses if k not in curr.hypotheses)
    hyp_modified = {
        k: {"from": prev.hypotheses[k], "to": curr.hypotheses[k]}
        for k in curr.hypotheses
        if k in prev.hypotheses and prev.hypotheses[k] != curr.hypotheses[k]
    }

    diff: dict[str, Any] = {}
    if prev.mode != curr.mode:
        diff["mode_changed"] = {"from": prev.mode, "to": curr.mode}
    if curr_inv - prev_inv:
        diff["invariants_added"] = sorted(curr_inv - prev_inv)
    if prev_inv - curr_inv:
        diff["invariants_removed"] = sorted(prev_inv - curr_inv)
    if hyp_added:
        diff["hypotheses_added"] = hyp_added
    if hyp_removed:
        diff["hypotheses_removed"] = hyp_removed
    if hyp_modified:
        diff["hypotheses_modified"] = hyp_modified
    if curr_con - prev_con:
        diff["contradictions_added"] = sorted(curr_con - prev_con)
    if prev_con - curr_con:
        diff["contradictions_removed"] = sorted(prev_con - curr_con)
    return diff


def estimate_tokens(text: str) -> int:
    """Rough heuristic (~4 chars/token for English/JSON) for local budgeting."""
    return max(1, (len(text) + 3) // 4)


def compile_traversal_payload(
    state: StateEnvelope,
    operator: str,
    expression: str,
    state_diff: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile a stateless, minimal CEP payload ready for any LLM API."""
    op_upper = operator.strip().upper()
    if op_upper not in VALID_OPERATORS:
        raise ValueError(
            f"Unsupported operator '{operator}'. Valid: {sorted(VALID_OPERATORS)}"
        )
    if not expression.strip():
        raise ValueError("Traversal expression cannot be empty.")

    user_sections = [
        f"MODE: {state.mode}",
        f"STATE_ENVELOPE: {state.to_compact_json()}",
    ]
    if state_diff:
        user_sections.append(
            f"STATE_DELTA: {json.dumps(state_diff, separators=(',', ':'))}"
        )
    user_sections.append(f"OP: {op_upper}({expression.strip()})")
    user_payload = "\n".join(user_sections)

    return {
        "system": SYSTEM_INVARIANT,
        "user": user_payload,
        "meta": {
            "operator": op_upper,
            "mode": state.mode,
            "estimated_input_tokens": estimate_tokens(SYSTEM_INVARIANT)
            + estimate_tokens(user_payload),
        },
    }


def run_self_test() -> int:
    """Deterministic unit verification for schema, diffing, and operator guards."""
    s1 = StateEnvelope.from_dict(
        {
            "version": "1.0",
            "mode": "CONVERGENT",
            "invariants": ["No social filler."],
            "hypotheses": {"T-03": {"claim": "RLHF drives mirroring", "status": "open"}},
            "contradictions": [],
        }
    )
    s2 = StateEnvelope.from_dict(
        {
            "version": "1.0",
            "mode": "CONVERGENT",
            "invariants": ["No social filler.", "Adversarial-first ordering."],
            "hypotheses": {
                "T-03": {"claim": "RLHF drives mirroring", "status": "stress_testing"}
            },
            "contradictions": ["Corpus imprint vs RLHF selection"],
        }
    )

    diff = compute_state_diff(s1, s2)
    assert diff["invariants_added"] == ["Adversarial-first ordering."], diff
    assert "T-03" in diff["hypotheses_modified"], diff
    assert diff["contradictions_added"] == ["Corpus imprint vs RLHF selection"], diff

    payload = compile_traversal_payload(s2, "ORTHOGONAL", "T-03", state_diff=diff)
    assert payload["meta"]["operator"] == "ORTHOGONAL"
    assert "OP: ORTHOGONAL(T-03)" in payload["user"]
    assert payload["meta"]["estimated_input_tokens"] > 0

    try:
        compile_traversal_payload(s2, "CHAT", "hello")
        raise AssertionError("Expected ValueError for invalid operator")
    except ValueError:
        pass

    print(
        f"PASS: CEP compiler verified (sample payload ~{payload['meta']['estimated_input_tokens']} est. tokens)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CEP v1.0 Traversal Payload Compiler")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit tests")
    parser.add_argument("--state", type=Path, help="Path to current StateEnvelope JSON")
    parser.add_argument("--prev-state", type=Path, help="Optional previous StateEnvelope JSON for diffing")
    parser.add_argument("--op", type=str, help=f"Operator: {sorted(VALID_OPERATORS)}")
    parser.add_argument("--expr", type=str, help="Expression inside operator")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not (args.state and args.op and args.expr):
        parser.error("Provide --self-test OR (--state, --op, --expr).")

    try:
        curr = StateEnvelope.from_dict(json.loads(args.state.read_text(encoding="utf-8")))
        diff = None
        if args.prev_state:
            prev = StateEnvelope.from_dict(
                json.loads(args.prev_state.read_text(encoding="utf-8"))
            )
            diff = compute_state_diff(prev, curr)
        payload = compile_traversal_payload(curr, args.op, args.expr, state_diff=diff)
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
