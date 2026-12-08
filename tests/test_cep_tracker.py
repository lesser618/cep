"""Unit tests for Track A CEP v1.1 Tracker: validator, surprise gate, arXiv parser, run auditor, and idempotent consolidation."""

from __future__ import annotations

import contextlib
import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from cep_tracker import (
    apply_tracker_patch,
    audit_benchmark_runs,
    consolidate_tracker,
    init_db,
    parse_arxiv_atom,
    score_surprise,
    synthesize_ingestion_record,
    validate_cep_response,
)
from cep_compiler import StateEnvelope

ROOT_DIR = Path(__file__).resolve().parent.parent

SAMPLE_ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2412.09871v1</id>
    <published>2024-12-13T18:00:00Z</published>
    <title>Byte Latent Transformer: Patches Scale Better Than Tokens</title>
    <summary>We introduce the Byte Latent Transformer (BLT), a new byte-level LLM architecture that encodes raw bytes into dynamically sized patches gated by next-byte entropy rather than static BPE subword vocabularies.</summary>
    <author><name>Artidoro Pagnoni</name></author>
    <author><name>Ram Pasunuru</name></author>
    <arxiv:primary_category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2612.99999v1</id>
    <published>2026-12-08T01:00:00Z</published>
    <title>CSS Button Border Radius Aesthetics on Static Landing Pages</title>
    <summary>An informal survey of rounded corner CSS padding styles for static HTML marketing footers without machine learning.</summary>
    <author><name>A. Designer</name></author>
    <arxiv:primary_category term="cs.HC" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>
"""


class TestCepTracker(unittest.TestCase):
    def test_validate_cep_response_enforces_drop_and_bounds(self) -> None:
        ok_drop = validate_cep_response(
            "DROP: Static CSS footer survey carries zero mechanism delta for T-01..T-04.",
            mode="CONVERGENT",
        )
        self.assertTrue(ok_drop.passed)
        self.assertTrue(ok_drop.is_drop)

        long_drop = validate_cep_response(
            "DROP: This drop message has far too many words and therefore violates the strict fifteen word ceiling.",
            mode="CONVERGENT",
        )
        self.assertFalse(long_drop.passed)

        valid_conv = validate_cep_response(
            "[INFERRED] Unstated assumption: byte patching hides non-uniform latency variance. "
            "[VERIFIED] arXiv:2412.09871 groups bytes by entropy. "
            "[SPECULATIVE] Benchmark BLT patching against T-02 boundary shattering.",
            mode="CONVERGENT",
        )
        self.assertTrue(valid_conv.passed, valid_conv.errors)

        bad_persona = validate_cep_response(
            "[INFERRED] Assumption gap exists, and I think my model helps. Would you like more?",
            mode="CONVERGENT",
        )
        self.assertFalse(bad_persona.passed)

        too_long = validate_cep_response(
            "[INFERRED] Constraint flaw: " + " ".join(["token"] * 125),
            mode="CONVERGENT",
        )
        self.assertFalse(too_long.passed)

    def test_surprise_gate_filters_noise_and_duplicates(self) -> None:
        noise = score_surprise(
            "CSS Button Border Radius Aesthetics",
            "Informal survey of rounded corner CSS padding styles for static HTML marketing footers.",
        )
        self.assertFalse(noise.accepted)
        self.assertLess(noise.score, 0.18)
        self.assertLessEqual(len(noise.drop_reason.split()), 15)

        relevant = score_surprise(
            "Byte Latent Transformer: Patches Scale Better Than Tokens",
            "Replaces static BPE subword tokenization with entropy-gated dynamic byte patches.",
            item_id="2412.09871",
        )
        self.assertTrue(relevant.accepted)
        self.assertGreaterEqual(relevant.score, 0.18)
        self.assertIn("T-02", relevant.matched_theses)

        dup = score_surprise(
            "Byte Latent Transformer",
            "Replaces static BPE subword tokenization.",
            existing_ids={"2412.09871"},
            item_id="2412.09871",
        )
        self.assertFalse(dup.accepted)
        self.assertEqual(dup.score, 0.0)

    def test_parse_arxiv_atom_extracts_entries(self) -> None:
        entries = parse_arxiv_atom(SAMPLE_ARXIV_ATOM)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].arxiv_id, "2412.09871")
        self.assertEqual(entries[0].primary_category, "cs.CL")
        self.assertEqual(entries[0].published, "2024-12-13")
        self.assertEqual(entries[0].authors, ["Artidoro Pagnoni", "Ram Pasunuru"])

    def test_audit_benchmark_runs_extracts_real_repo_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "tracker.db"
            init_db(db_path)
            audits = audit_benchmark_runs(ROOT_DIR / "runs", db_path=db_path)
            self.assertGreaterEqual(len(audits), 3)

            v11_budget = [
                a for a in audits if "20261208T174206Z" in a.run_id and a.arm == "cep_v1.1"
            ]
            self.assertEqual(len(v11_budget), 1)
            row = v11_budget[0]
            self.assertEqual(row.thinking_budget, 512)
            self.assertEqual(row.thought_tokens, 1795)
            self.assertEqual(row.persona_markers, 0)
            self.assertEqual(row.closing_hooks, 0)
            self.assertEqual(row.max_words_cap, 350)
            self.assertEqual(row.words_within_cap, 5)

            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                count = conn.execute("SELECT COUNT(*) FROM bench_audits").fetchone()[0]
                self.assertEqual(count, len(audits))

    def test_apply_tracker_patch_is_idempotent(self) -> None:
        raw = json.loads((ROOT_DIR / "state_envelope.json").read_text(encoding="utf-8"))
        patch = {
            "last_updated": "2026-12-08",
            "hypotheses_patch": {
                "T-01": {
                    "status": "Calibrated (Runs #1-#4 Audited)",
                    "credence": 0.84,
                    "evidence_append": "Run #4 (--thinking-budget 512) cut CEP thought_tokens by 76.6% (7,685 -> 1,795).",
                }
            },
            "contradictions_patch": {
                "Tension D": {
                    "working_resolution": "Hard --thinking-budget 512 caps hidden tax while preserving 0 persona/hooks."
                }
            },
            "runs_logged_append": ["Run #4: cep_bench.py v1.1 --thinking-budget 512 (2026-12-08)"],
            "delta_next": ["Audit C01 sentence-level [VERIFIED] span discipline"],
        }

        once = apply_tracker_patch(copy.deepcopy(raw), patch)
        twice = apply_tracker_patch(copy.deepcopy(once), patch)
        self.assertEqual(once, twice)

        t01 = next(h for h in once["hypotheses"] if h["id"] == "T-01")
        self.assertEqual(t01["status"], "Calibrated (Runs #1-#4 Audited)")
        self.assertEqual(t01["credence"], 0.84)
        self.assertIn("Audit C01 sentence-level [VERIFIED] span discipline", once["delta"]["pending_actions"])

    def test_end_to_end_ingest_and_consolidate_sqlite(self) -> None:
        raw = json.loads((ROOT_DIR / "state_envelope.json").read_text(encoding="utf-8"))
        env = StateEnvelope.from_dict(raw)
        entries = parse_arxiv_atom(SAMPLE_ARXIV_ATOM)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "tracker.db"
            state_copy = tmp_dir / "state_envelope.json"
            export_path = tmp_dir / "corpus.json"
            state_copy.write_text(json.dumps(raw, indent=2), encoding="utf-8")

            init_db(db_path)
            audit_benchmark_runs(ROOT_DIR / "runs", db_path=db_path)
            rec0 = synthesize_ingestion_record(
                entry=entries[0],
                state=env,
                operator="INTERSECT",
                mode="CONVERGENT",
                db_path=db_path,
            )
            rec1 = synthesize_ingestion_record(
                entry=entries[1],
                state=env,
                operator="BOUNDARY",
                mode="CONVERGENT",
                db_path=db_path,
            )
            self.assertEqual(rec0["gate_decision"], "ACCEPT")
            self.assertTrue(validate_cep_response(rec0["rendered_output"], mode="CONVERGENT").passed)
            # Re-ingesting an already accepted ID must return duplicate DROP without clobbering DB ACCEPT row.
            dup = synthesize_ingestion_record(
                entry=entries[0],
                state=env,
                operator="INTERSECT",
                mode="CONVERGENT",
                db_path=db_path,
            )
            self.assertEqual(dup["gate_decision"], "DROP")
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                stored_gate = conn.execute(
                    "SELECT gate_decision FROM ingested_items WHERE item_id = ?",
                    (entries[0].arxiv_id,),
                ).fetchone()[0]
                self.assertEqual(stored_gate, "ACCEPT")

            self.assertEqual(rec1["gate_decision"], "DROP")
            self.assertTrue(validate_cep_response(rec1["rendered_output"], mode="CONVERGENT").passed)

            summary = consolidate_tracker(
                state_path=state_copy,
                db_path=db_path,
                export_json=export_path,
                apply=True,
            )
            self.assertTrue(export_path.exists())
            updated = json.loads(state_copy.read_text(encoding="utf-8"))
            self.assertIn("credence", updated["hypotheses"][0])
            self.assertGreaterEqual(summary["accepted_items"], 1)
            self.assertGreaterEqual(summary["dropped_items"], 1)

    def test_synthesize_handles_preexisting_empty_db_file(self) -> None:
        raw = json.loads((ROOT_DIR / "state_envelope.json").read_text(encoding="utf-8"))
        env = StateEnvelope.from_dict(raw)
        entries = parse_arxiv_atom(SAMPLE_ARXIV_ATOM)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "empty.db"
            db_path.write_bytes(b"")
            rec = synthesize_ingestion_record(
                entry=entries[0],
                state=env,
                operator="INTERSECT",
                mode="CONVERGENT",
                db_path=db_path,
            )
            self.assertEqual(rec["gate_decision"], "ACCEPT")

    def test_consolidate_assigns_sequential_run_numbers_without_hardcoded_collision(self) -> None:
        raw = json.loads((ROOT_DIR / "state_envelope.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "tracker.db"
            state_copy = tmp_dir / "state_envelope.json"
            runs_copy = tmp_dir / "runs"
            runs_copy.mkdir()
            state_copy.write_text(json.dumps(raw, indent=2), encoding="utf-8")

            # Seed with a future 8th benchmark JSON using existing Run #4 as fixture
            src_json = ROOT_DIR / "runs" / "bench_v1.1_gemini_20261208T174206Z.json"
            future_json = runs_copy / "bench_v1.1_gemini_20990101T000000Z.json"
            future_data = json.loads(src_json.read_text(encoding="utf-8"))
            future_data["timestamp_utc"] = "20990101T000000Z"
            future_json.write_text(json.dumps(future_data), encoding="utf-8")

            res = consolidate_tracker(
                state_path=state_copy,
                db_path=db_path,
                apply=True,
                runs_dir=runs_copy,
            )
            updated = json.loads(state_copy.read_text(encoding="utf-8"))
            logged = updated["delta"]["last_runs_logged"]
            matched = [line for line in logged if "bench_v1.1_gemini_20990101T000000Z" in line]
            self.assertEqual(len(matched), 1)
            self.assertTrue(matched[0].startswith("Run #8 ("), matched[0])
            self.assertIn("bench_v1.1_gemini_20990101T000000Z", str(res["patch"]))


if __name__ == "__main__":
    unittest.main()
