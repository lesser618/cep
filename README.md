# Cognitive Extension Protocol (CEP v1.1) — Active Theses & Research Lab

Local-first, Python standard-library instrumentation for **CEP v1.1** (`INV-01..INV-05`): stateless latent-space traversal compilation, fair A/B benchmark calibration, surprise-gated arXiv/log ingestion with SQLite offline consolidation (`T-04`), and Track B foundational micro-benchmarks (`T-02`, Hopfield attention capacity, and Variational Free Energy active inference).

## Architecture Overview

```
state_envelope.json (CEP_v1.1)
   │
   ├──▶ cep_compiler.py ──▶ Relevance-filtered traversal & 3-stage ingestion prompts
   ├──▶ cep_bench.py    ──▶ Fair-invariant A/B harness (Gemini / Ollama / OpenAI-compat)
   ├──▶ cep_tracker.py  ──▶ Track A: Run auditor, Surprise Gate, arXiv ingestion, SQLite WAL consolidation
   │
   └── Track B Micro-Benchmarks (stdlib only)
       ├──▶ token_probe.py          ──▶ B-1 (T-02): Byte vs BPE vs \d{1,3} vs right-aligned vs \d{1}
       ├──▶ hopfield_lab.py         ──▶ B-2: Continuous Hopfield / Attention capacity & basin dilution
       └──▶ active_inference_lab.py ──▶ B-3: Exact VFE minimization & compute-on-surprise gating
```

## Non-Negotiable Constraints (`INV-01..INV-05`)
- **Python 3.15+ stdlib only** for all core scripts and unit tests (optional `tiktoken` comparison in `token_probe.py` when present).
- **Local-first storage:** SQLite (`cep_tracker.db` with `PRAGMA journal_mode=WAL;`, git-ignored) + versioned JSON/CSV/Markdown artifacts (`state_envelope.json`, `research/ingested_corpus.json`).
- **Compute & persona bounds:** `CONVERGENT MAX_WORDS=120`, `DIVERGENT MAX_WORDS=350`, zero first-person pronouns or closing retention hooks, adversarial check within first 35 words, strict `[VERIFIED]` / `[INFERRED]` / `[SPECULATIVE]` tags.

## Quickstart & CLI Reference

### 1. Traversal & Ingestion Payload Compiler
```powershell
python cep_compiler.py --self-test
python cep_compiler.py --state state_envelope.json --op INTERSECT --expr "T-01 Tension D"
python cep_compiler.py --state state_envelope.json --op INTERSECT --mode DIVERGENT --ingest-input "arXiv:2412.09871 Byte Latent Transformer"
```

### 2. Active Theses Tracker, Run Auditor & Consolidation (Track A)
```powershell
python cep_tracker.py --self-test
python cep_tracker.py audit-runs
python cep_tracker.py ingest-arxiv --ids 2412.09871,2412.06769,2501.00663 --mode DIVERGENT
python cep_tracker.py consolidate --state state_envelope.json --export-json research/ingested_corpus.json --apply
```

### 3. Fair A/B Calibration Benchmark
```powershell
python cep_bench.py --self-test
# Requires GEMINI_API_KEY, local Ollama, or OpenAI-compatible server:
python cep_bench.py --provider gemini --thinking-budget 512
```

### 4. Track B Foundational Micro-Benchmarks
```powershell
python token_probe.py --self-test
python token_probe.py

python hopfield_lab.py --self-test
python hopfield_lab.py

python active_inference_lab.py --self-test
python active_inference_lab.py
```

## Verified Results Summary (`Runs #1–#7`)
- **CEP v1.1 Thinking-Budget Pareto Calibration (Run #4 vs. Run #3):** Capping `--thinking-budget 512` reduced CEP v1.1 hidden `thought_tokens` by **76.6%** (`7,685 -> 1,795`) and total latency by **73.4%** (`76.7s -> 20.4s`), holding `5/5` early premise flags, `0` persona markers, and `0` closing hooks.
- **Tokenization Floor (`T-02`, Run #5):** Left-to-right `\d{1,3}` (`mini_bpe_160_d3`) leaves `1` ambiguous right-digit slot and `3` power collisions; right-aligned `\d{1,3}` (`mini_bpe_160_d3_ralign`) without atomic 3-digit codes shows `3` ambiguous slots; single-digit `\d{1}` (`mini_bpe_160_d1`) reaches `0` numeric drift yet retains `2.625x` edit distortion and `+3` 2D grid ripple (`byte_utf8` = `0` across all distortion axes).
- **Hopfield Capacity Dilution (`B-2`, Run #6):** Under $1/\sqrt{d}$ scaling ($d=32$), top-1 basin retrieval collapses from `1.000` ($N=8$) to `0.025` ($N=32$) and `0.000` ($N \ge 128$), empirically grounding CEP `STATE_ENVELOPE` relevance filtering.
- **VFE Surprise Gating (`B-3`, Run #7):** Predictive-surprise gating executes heavy VFE inference on **18.67%** of steps (`112/600` calls, `81.33%` compute reduction) while achieving `0.9550` state accuracy and `0.88`-step shift lag vs. `0.8967` accuracy / `7.75`-step lag for cadence-matched blind periodic sampling.

See [research_synthesis_v1.1.md](research/research_synthesis_v1.1.md) for full run logs, arXiv ingestion ledger, and `v1.2` falsification backlog.

## Running Tests
```powershell
python -m unittest discover -s tests -v
```
