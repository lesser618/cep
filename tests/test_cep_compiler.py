"""Unit tests for CEP v1.1 dual-schema StateEnvelope and ingestion payload compiler."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from cep_compiler import (
    CEP_VERSION,
    StateEnvelope,
    compile_ingestion_payload,
    compile_traversal_payload,
    compute_state_diff,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestCepCompilerV11(unittest.TestCase):
    def test_load_v11_state_envelope_schema(self) -> None:
        raw = json.loads((ROOT_DIR / "state_envelope.json").read_text(encoding="utf-8"))
        env = StateEnvelope.from_dict(raw)
        self.assertEqual(env.version, "CEP_v1.1")
        self.assertEqual(env.mode, "CONVERGENT")
        self.assertEqual(len(env.invariants), 5)
        self.assertTrue(env.invariants[0].startswith("INV-01:"))
        self.assertEqual(set(env.hypotheses.keys()), {"T-01", "T-02", "T-03", "T-04"})
        for h_id in ("T-01", "T-02", "T-03", "T-04"):
            self.assertIn("title", env.hypotheses[h_id])
            self.assertIn("claim", env.hypotheses[h_id])
            self.assertIn("status", env.hypotheses[h_id])
            self.assertIn("evidence_and_next_step", env.hypotheses[h_id])
            self.assertIn("falsification_criteria", env.hypotheses[h_id])
        self.assertEqual(len(env.contradictions), 5)
        self.assertTrue(env.contradictions[0].startswith("Tension A (Extension vs. Persona):"))

    def test_backward_compatibility_with_v10_state_prev(self) -> None:
        raw = json.loads((ROOT_DIR / "state_prev.json").read_text(encoding="utf-8"))
        env = StateEnvelope.from_dict(raw)
        self.assertEqual(env.version, "1.0")
        self.assertEqual(env.mode, "CONVERGENT")
        self.assertEqual(len(env.invariants), 2)
        self.assertEqual(set(env.hypotheses.keys()), {"T-02", "T-03"})
        self.assertEqual(len(env.contradictions), 1)

    def test_compute_state_diff_across_v11_envelopes(self) -> None:
        raw1 = json.loads((ROOT_DIR / "state_envelope.json").read_text(encoding="utf-8"))
        raw2 = json.loads((ROOT_DIR / "state_envelope.json").read_text(encoding="utf-8"))
        raw2["hypotheses"][0]["status"] = "Calibrated (Run #4 Audited)"
        raw2["invariants"].append({"id": "INV-06", "rule": "Test invariant"})

        s1 = StateEnvelope.from_dict(raw1)
        s2 = StateEnvelope.from_dict(raw2)
        diff = compute_state_diff(s1, s2)
        self.assertIn("T-01", diff["hypotheses_modified"])
        self.assertEqual(diff["invariants_added"], ["INV-06: Test invariant"])

    def test_relevance_filtering_matches_t01_and_tension_d(self) -> None:
        raw = json.loads((ROOT_DIR / "state_envelope.json").read_text(encoding="utf-8"))
        env = StateEnvelope.from_dict(raw)
        filtered = compile_traversal_payload(env, "INTERSECT", "T-01 and Tension D")
        self.assertEqual(filtered["meta"]["hypotheses_included"], 1)
        self.assertEqual(filtered["meta"]["max_words"], 120)
        self.assertIn("T-01", filtered["user"])
        self.assertIn("Tension D", filtered["user"])
        self.assertNotIn("T-02", filtered["user"])
        self.assertNotIn("T-03", filtered["user"])
        self.assertNotIn("T-04", filtered["user"])
        self.assertNotIn("Tension A", filtered["user"])

    def test_with_mode_switches_word_cap(self) -> None:
        raw = json.loads((ROOT_DIR / "state_envelope.json").read_text(encoding="utf-8"))
        env = StateEnvelope.from_dict(raw)
        div = env.with_mode("DIVERGENT")
        self.assertEqual(div.mode, "DIVERGENT")
        payload = compile_traversal_payload(div, "ORTHOGONAL", "T-03")
        self.assertEqual(payload["meta"]["max_words"], 350)
        self.assertIn("Hard cap 350 words", payload["system"])

        conv = div.with_mode("CONVERGENT")
        self.assertEqual(conv.mode, "CONVERGENT")
        payload_c = compile_traversal_payload(conv, "ORTHOGONAL", "T-03")
        self.assertEqual(payload_c["meta"]["max_words"], 120)

    def test_compile_ingestion_payload_contract(self) -> None:
        raw = json.loads((ROOT_DIR / "state_envelope.json").read_text(encoding="utf-8"))
        env = StateEnvelope.from_dict(raw)
        payload = compile_ingestion_payload(
            state=env,
            operator="INTERSECT",
            new_inputs="arXiv:2412.09871 Byte Latent Transformer replaces BPE with entropy-gated byte patches.",
            mode="CONVERGENT",
            relevant_ids="T-02 Tension B",
            full_state=False,
        )
        self.assertIn("system", payload)
        self.assertIn("user", payload)
        self.assertIn("meta", payload)

        sys_p = payload["system"]
        self.assertIn(f"CEP v{CEP_VERSION}", sys_p)
        self.assertIn("MAX_WORDS: 120", sys_p)
        self.assertIn("first 35 words", sys_p)
        self.assertIn("[VERIFIED]", sys_p)
        self.assertIn("[INFERRED]", sys_p)
        self.assertIn("[SPECULATIVE]", sys_p)
        self.assertIn("SURPRISE GATE", sys_p)
        self.assertIn("DROP: <reason in <=15 words>", sys_p)
        self.assertIn("STANDARD INGESTION EXTRACTION", sys_p)
        self.assertIn("TRACKER DELTA (JSON PATCH)", sys_p)
        self.assertIn("hypotheses_patch", sys_p)
        self.assertIn("contradictions_patch", sys_p)
        self.assertIn("delta_next", sys_p)

        usr_p = payload["user"]
        self.assertIn("ACTIVE_OPERATOR: INTERSECT", usr_p)
        self.assertIn("STATE_ENVELOPE:", usr_p)
        self.assertIn("T-02", usr_p)
        self.assertIn("Tension B", usr_p)
        self.assertNotIn("T-04", usr_p)
        self.assertIn("NEW_INPUTS: arXiv:2412.09871", usr_p)
        self.assertEqual(payload["meta"]["mode"], "CONVERGENT")
        self.assertEqual(payload["meta"]["max_words"], 120)
        self.assertEqual(payload["meta"]["hypotheses_included"], 1)


if __name__ == "__main__":
    unittest.main()
