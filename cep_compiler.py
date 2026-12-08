#!/usr/bin/env python3
"""Cognitive Extension Protocol (CEP v1.1) State-Diff & Traversal Compiler.

Validates user-owned StateEnvelope JSON, filters hypotheses/contradictions by
operator relevance, compiles compute-bounded de-anthropomorphized payloads,
and runs deterministic self-tests.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CEP_VERSION: str = "1.1"

VALID_OPERATORS: frozenset[str] = frozenset(
    {"INTERSECT", "ORTHOGONAL", "COMPRESS", "PERTURB", "BOUNDARY", "GRADIENT"}
)
VALID_MODES: frozenset[str] = frozenset({"CONVERGENT", "DIVERGENT"})
MODE_WORD_CAPS: dict[str, int] = {"CONVERGENT": 120, "DIVERGENT": 350}


def build_system_invariant(mode: str, max_words: int | None = None) -> str:
    """Build compute-bounded, de-anthropomorphized CEP v1.1 system directive."""
    cap = max_words if max_words is not None else MODE_WORD_CAPS[mode]
    return (
        f"[PROTOCOL: COGNITIVE EXTENSION v{CEP_VERSION}]\n"
        "ROLE: Stateless geometric traversal instrument. Not a persona or partner.\n"
        "1. ZERO PERSONA OR HOOKS: Ban first-person pronouns (I, me, my, As an AI), greetings, praise, and closing questions.\n"
        "2. ADVERSARIAL-FIRST: Surface constraint collisions, math/stats flaws, or unstated assumptions within the first 35 words.\n"
        "3. STRICT EPISTEMIC TAGS: Use [VERIFIED] ONLY for facts explicitly in STATE_ENVELOPE or user input. "
        "Use [INFERRED] for parametric recall, math, or synthesis. Use [SPECULATIVE] for hypotheses or estimates.\n"
        f"4. COMPUTE BUDGET: Hard cap {cap} words. Keep internal reasoning minimal; do not restate envelope contents.\n"
        "5. CONFLICT HALT: Flag collisions against pinned invariants explicitly before giving any alternative."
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

    def with_extra_invariants(self, extra: tuple[str, ...]) -> StateEnvelope:
        """Return a new StateEnvelope appending deduplicated invariants in O(|I|)."""
        existing = set(self.invariants)
        merged = list(self.invariants) + [inv for inv in extra if inv not in existing]
        return StateEnvelope(
            version=self.version,
            mode=self.mode,
            invariants=merged,
            hypotheses=dict(self.hypotheses),
            contradictions=list(self.contradictions),
        )

    def to_compact_json(
        self,
        relevant_expr: str | None = None,
        full_state: bool = False,
    ) -> tuple[str, int]:
        """Serialize compact JSON, filtering hypotheses/contradictions in O(|I| + |H| + |C|).

        Returns (compact_json_str, hypotheses_included_count).
        """
        payload: dict[str, Any] = {
            "invariants": self.invariants,
        }

        if full_state or relevant_expr is None:
            if self.hypotheses:
                payload["hypotheses"] = self.hypotheses
            if self.contradictions:
                payload["contradictions"] = self.contradictions
            return json.dumps(payload, separators=(",", ":")), len(self.hypotheses)

        expr_lower = relevant_expr.lower()
        matched_hyps: dict[str, dict[str, str]] = {}
        matched_ids: list[str] = []
        for h_id, h_body in self.hypotheses.items():
            if re.search(rf"\b{re.escape(h_id.lower())}\b", expr_lower):
                matched_hyps[h_id] = h_body
                matched_ids.append(h_id.lower())

        if matched_hyps:
            payload["hypotheses"] = matched_hyps
            matched_cons = [
                c for c in self.contradictions if any(hid in c.lower() for hid in matched_ids)
            ]
            if matched_cons:
                payload["contradictions"] = matched_cons

        return json.dumps(payload, separators=(",", ":")), len(matched_hyps)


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
    full_state: bool = False,
    max_words: int | None = None,
) -> dict[str, Any]:
    """Compile a stateless, compute-bounded CEP v1.1 payload ready for any LLM API."""
    op_upper = operator.strip().upper()
    if op_upper not in VALID_OPERATORS:
        raise ValueError(
            f"Unsupported operator '{operator}'. Valid: {sorted(VALID_OPERATORS)}"
        )
    expr_clean = expression.strip()
    if not expr_clean:
        raise ValueError("Traversal expression cannot be empty.")

    cap = max_words if max_words is not None else MODE_WORD_CAPS[state.mode]
    if cap <= 0:
        raise ValueError("max_words must be a positive integer.")

    system_prompt = build_system_invariant(state.mode, max_words=cap)
    compact_env, hyp_count = state.to_compact_json(
        relevant_expr=expr_clean,
        full_state=full_state,
    )

    user_sections = [
        f"STATE_ENVELOPE: {compact_env}",
    ]
    if state_diff:
        user_sections.append(
            f"STATE_DELTA: {json.dumps(state_diff, separators=(',', ':'))}"
        )
    user_sections.append(f"OP: {op_upper}({expr_clean})")
    user_payload = "\n".join(user_sections)

    return {
        "system": system_prompt,
        "user": user_payload,
        "meta": {
            "cep_version": CEP_VERSION,
            "operator": op_upper,
            "mode": state.mode,
            "max_words": cap,
            "full_state": full_state,
            "hypotheses_included": hyp_count,
            "estimated_input_tokens": estimate_tokens(system_prompt)
            + estimate_tokens(user_payload),
        },
    }


def run_self_test() -> int:
    """Deterministic unit verification for CEP v1.1 filtering, caps, diffing, and guards."""
    s1 = StateEnvelope.from_dict(
        {
            "version": "1.0",
            "mode": "CONVERGENT",
            "invariants": ["No social filler."],
            "hypotheses": {
                "T-02": {"claim": "BPE caps spatial fidelity", "status": "open"},
                "T-03": {"claim": "RLHF drives mirroring", "status": "open"},
            },
            "contradictions": ["T-02 vs Platonic convergence"],
        }
    )
    s2 = StateEnvelope.from_dict(
        {
            "version": "1.0",
            "mode": "DIVERGENT",
            "invariants": ["No social filler.", "Adversarial-first ordering."],
            "hypotheses": {
                "T-02": {"claim": "BPE caps spatial fidelity", "status": "open"},
                "T-03": {"claim": "RLHF drives mirroring", "status": "stress_testing"},
            },
            "contradictions": ["T-02 vs Platonic convergence"],
        }
    )

    diff = compute_state_diff(s1, s2)
    assert diff["mode_changed"] == {"from": "CONVERGENT", "to": "DIVERGENT"}, diff
    assert diff["invariants_added"] == ["Adversarial-first ordering."], diff
    assert "T-03" in diff["hypotheses_modified"], diff

    # Relevance filter should drop unreferenced T-02 and its contradiction.
    filtered = compile_traversal_payload(s1, "ORTHOGONAL", "T-03")
    assert filtered["meta"]["hypotheses_included"] == 1
    assert filtered["meta"]["max_words"] == 120
    assert "T-02" not in filtered["user"]
    assert "T-03" in filtered["user"]

    # Unrelated expression should include 0 hypotheses (invariants only).
    inv_only = compile_traversal_payload(s1, "BOUNDARY", "p=0.14 A/B test")
    assert inv_only["meta"]["hypotheses_included"] == 0
    assert "hypotheses" not in inv_only["user"]

    # Full-state flag should include all hypotheses.
    full = compile_traversal_payload(s2, "ORTHOGONAL", "T-03", full_state=True)
    assert full["meta"]["hypotheses_included"] == 2
    assert full["meta"]["max_words"] == 350

    try:
        compile_traversal_payload(s1, "CHAT", "hello")
        raise AssertionError("Expected ValueError for invalid operator")
    except ValueError:
        pass

    print(
        f"PASS: CEP v{CEP_VERSION} compiler verified "
        f"(inv-only ~{inv_only['meta']['estimated_input_tokens']} est. tokens, "
        f"filtered ~{filtered['meta']['estimated_input_tokens']} est. tokens)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=f"CEP v{CEP_VERSION} Traversal Payload Compiler")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit tests")
    parser.add_argument("--state", type=Path, help="Path to current StateEnvelope JSON")
    parser.add_argument("--prev-state", type=Path, help="Optional previous StateEnvelope JSON for diffing")
    parser.add_argument("--op", type=str, help=f"Operator: {sorted(VALID_OPERATORS)}")
    parser.add_argument("--expr", type=str, help="Expression inside operator")
    parser.add_argument("--full-state", action="store_true", help="Disable hypothesis relevance filtering")
    parser.add_argument("--max-words", type=int, default=None, help="Override mode word cap")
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
        payload = compile_traversal_payload(
            curr,
            args.op,
            args.expr,
            state_diff=diff,
            full_state=args.full_state,
            max_words=args.max_words,
        )
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())