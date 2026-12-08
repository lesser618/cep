#!/usr/bin/env python3
"""Track B (T-02) Tokenization Floor Probe.

Compares ByteTokenizer (uniform baseline) vs. deterministic MiniBPE (and optional
tiktoken o200k_base/cl100k_base) across four geometric distortion probes:
  1. Boundary shattering (1-char edit token distortion & Jaccard discontinuity)
  2. Arithmetic place-value misalignment (right-aligned slot power-of-10 ambiguity)
  3. 2D spatial grid anisotropy & single-cell edit ripple
  4. Sub-token character occlusion (internal character opacity)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent

# Pre-tokenizer attaching leading spaces to words (reproduces standard BPE leading-space cliffs)
# while keeping digit runs isolated so numeric chunking behavior is measured cleanly.
PRETOKEN_PATTERN: re.Pattern[str] = re.compile(
    r" ?[A-Za-z]+|[0-9]+| ?[^\sA-Za-z0-9]+|\s+"
)


def build_default_corpus() -> str:
    """Compact deterministic corpus yielding realistic English, numeric, and grid BPE merges."""
    blocks = [
        (" the apple fell from the tree and an apple core rolled across the ground." * 35),
        (" transformer attention network architecture maps spatial latent geometry cleanly." * 30),
        (" python strawberry cognition perception representation embedding manifold." * 30),
        (" 123 456 789 100 000 2026 123456 100000 123450 456789" * 40),
        (" ........\n ########\n ........\n" * 40),
        (" 1000 1001 1002 1010 1024 1050 1099 999 1234 12345 4567 45678" * 15),
    ]
    return "\n".join(blocks)


class Tokenizer(Protocol):
    name: str

    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...
    def token_str(self, token_id: int) -> str: ...


class ByteTokenizer:
    """Uniform UTF-8 byte baseline: 1 byte = 1 token, zero cross-byte merges."""

    def __init__(self) -> None:
        self.name = "byte_utf8"

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")

    def token_str(self, token_id: int) -> str:
        return bytes([token_id]).decode("utf-8", errors="replace")


def pretokenize_text(
    text: str,
    digit_cap: int | None = None,
    right_align_digits: bool = False,
) -> list[str]:
    """Split text into pre-tokens with optional left-to-right or right-aligned digit caps."""
    if digit_cap is None:
        if right_align_digits:
            raise ValueError("right_align_digits requires a positive digit_cap")
        return PRETOKEN_PATTERN.findall(text)
    if digit_cap < 1:
        raise ValueError("digit_cap must be >= 1")
    if not right_align_digits:
        pattern = re.compile(rf" ?[A-Za-z]+|[0-9]{{1,{digit_cap}}}| ?[^\sA-Za-z0-9]+|\s+")
        return pattern.findall(text)

    chunks: list[str] = []
    for chunk in PRETOKEN_PATTERN.findall(text):
        if len(chunk) > digit_cap and chunk.isascii() and chunk.isdigit():
            head = len(chunk) % digit_cap
            if head:
                chunks.append(chunk[:head])
            for idx in range(head, len(chunk), digit_cap):
                chunks.append(chunk[idx : idx + digit_cap])
        else:
            chunks.append(chunk)
    return chunks


class MiniBPE:
    """Deterministic byte-level Byte-Pair Encoding tokenizer (stdlib only)."""

    def __init__(
        self,
        num_merges: int = 160,
        digit_cap: int | None = None,
        right_align_digits: bool = False,
    ) -> None:
        if num_merges < 1:
            raise ValueError("num_merges must be >= 1")
        if digit_cap is not None and digit_cap < 1:
            raise ValueError("digit_cap must be >= 1")
        if right_align_digits and digit_cap is None:
            raise ValueError("right_align_digits requires digit_cap")
        suffix = f"_d{digit_cap}" if digit_cap is not None else ""
        if right_align_digits:
            suffix += "_ralign"
        self.name = f"mini_bpe_{num_merges}{suffix}"
        self.num_merges = num_merges
        self.digit_cap = digit_cap
        self.right_align_digits = right_align_digits
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merge_ranks: dict[tuple[int, int], int] = {}
        self.merges_map: dict[tuple[int, int], int] = {}

    @classmethod
    def train(
        cls,
        corpus: str,
        num_merges: int = 160,
        digit_cap: int | None = None,
        right_align_digits: bool = False,
    ) -> MiniBPE:
        """Train BPE merges in O(M * U * L_bar) time with deterministic tie-breaking."""
        tok = cls(
            num_merges=num_merges,
            digit_cap=digit_cap,
            right_align_digits=right_align_digits,
        )
        chunks = pretokenize_text(
            corpus,
            digit_cap=digit_cap,
            right_align_digits=right_align_digits,
        )
        chunk_freqs: dict[tuple[int, ...], int] = Counter(
            tuple(c.encode("utf-8")) for c in chunks
        )

        for rank in range(num_merges):
            pair_counts: dict[tuple[int, int], int] = defaultdict(int)
            for seq, freq in chunk_freqs.items():
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_freq = max(
                pair_counts.items(), key=lambda kv: (kv[1], kv[0])
            )
            if best_freq < 2:
                break

            new_id = 256 + rank
            tok.merge_ranks[best_pair] = rank
            tok.merges_map[best_pair] = new_id
            tok.vocab[new_id] = tok.vocab[best_pair[0]] + tok.vocab[best_pair[1]]

            updated: dict[tuple[int, ...], int] = defaultdict(int)
            for seq, freq in chunk_freqs.items():
                if len(seq) < 2:
                    updated[seq] += freq
                    continue
                merged: list[int] = []
                idx = 0
                n = len(seq)
                while idx < n:
                    if idx < n - 1 and (seq[idx], seq[idx + 1]) == best_pair:
                        merged.append(new_id)
                        idx += 2
                    else:
                        merged.append(seq[idx])
                        idx += 1
                updated[tuple(merged)] += freq
            chunk_freqs = updated

        return tok

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            new_id = self.merges_map[best_pair]
            merged: list[int] = []
            idx = 0
            n = len(ids)
            while idx < n:
                if idx < n - 1 and (ids[idx], ids[idx + 1]) == best_pair:
                    merged.append(new_id)
                    idx += 2
                else:
                    merged.append(ids[idx])
                    idx += 1
            ids = merged
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in pretokenize_text(
            text,
            digit_cap=self.digit_cap,
            right_align_digits=self.right_align_digits,
        ):
            out.extend(self._encode_chunk(chunk.encode("utf-8")))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def token_str(self, token_id: int) -> str:
        return self.vocab[token_id].decode("utf-8", errors="replace")


class TiktokenAdapter:
    """Optional wrapper for OpenAI tiktoken encodings when installed locally."""

    def __init__(self, encoding_name: str) -> None:
        import tiktoken  # type: ignore[import-not-found]

        self._enc = tiktoken.get_encoding(encoding_name)
        self.name = f"tiktoken_{encoding_name}"

    def encode(self, text: str) -> list[int]:
        return list(self._enc.encode(text))

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._enc.decode(list(ids)))

    def token_str(self, token_id: int) -> str:
        return self._enc.decode_single_token_bytes(token_id).decode(
            "utf-8", errors="replace"
        )


def levenshtein(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Exact Levenshtein edit distance in O(|a|*|b|) time and O(min(|a|,|b|)) space."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def jaccard_discontinuity(a: Sequence[int], b: Sequence[int]) -> float:
    """Returns 1 - Jaccard(set(a), set(b)) in [0.0, 1.0]. 1.0 = zero shared token IDs."""
    sa, sb = set(a), set(b)
    union = sa | sb
    if not union:
        return 0.0
    return 1.0 - (len(sa & sb) / len(union))


@dataclass(frozen=True)
class ProbeSummary:
    tokenizer: str
    mean_edit_distortion: float
    mean_jaccard_discontinuity: float
    boundary_shatter_rate: float
    ambiguous_right_digit_slots: int
    multidigit_power_collisions: int
    grid_horizontal_compression: float
    grid_single_cell_ripple: int
    subtoken_occlusion_pct: float
    mean_bytes_per_token: float


EDIT_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("leading_space_word", " apple", "apple"),
    ("leading_space_tech", " transformer", "transformer"),
    ("single_typo_mid", " transformer", " transforner"),
    ("case_flip_lead", " python", " Python"),
    ("number_separator", "100000", "100,000"),
    ("number_increment", "123456", "123457"),
    ("grid_run_break", "........", "...X...."),
    ("word_plural_suffix", " network", " networks"),
)

OCCLUSION_SAMPLES: tuple[str, ...] = (
    " strawberry",
    " transformer",
    " architecture",
    " representation",
    " cognition",
    "123456",
    "........",
)


def probe_boundary_shattering(tok: Tokenizer) -> tuple[float, float, float, list[dict[str, Any]]]:
    distortions: list[float] = []
    jaccards: list[float] = []
    shattered = 0
    details: list[dict[str, Any]] = []

    for label, s1, s2 in EDIT_PAIRS:
        c_dist = max(1, levenshtein(s1, s2))
        t1, t2 = tok.encode(s1), tok.encode(s2)
        t_dist = levenshtein(t1, t2)
        ratio = t_dist / c_dist
        j_disc = jaccard_discontinuity(t1, t2)
        is_shattered = int(t_dist >= 2 or j_disc == 1.0)

        distortions.append(ratio)
        jaccards.append(j_disc)
        shattered += is_shattered
        details.append(
            {
                "pair": label,
                "s1": s1,
                "s2": s2,
                "char_edit": c_dist,
                "token_edit": t_dist,
                "distortion_ratio": round(ratio, 3),
                "jaccard_discontinuity": round(j_disc, 3),
                "t1_pieces": [tok.token_str(i) for i in t1],
                "t2_pieces": [tok.token_str(i) for i in t2],
            }
        )

    n = len(EDIT_PAIRS)
    return (
        round(sum(distortions) / n, 3),
        round(sum(jaccards) / n, 3),
        round(shattered / n, 3),
        details,
    )


def probe_arithmetic_alignment(tok: Tokenizer) -> tuple[int, int, dict[str, Any]]:
    numbers = [
        "123", "1234", "12345", "123456",
        "456", "4567", "45678", "456789",
        "100", "1000", "10000", "100000",
        "999", "123000", "123450",
    ] + [str(n) for n in range(1000, 1100)]

    slot_powers: dict[int, set[int]] = defaultdict(set)
    multidigit_powers: dict[str, set[int]] = defaultdict(set)
    examples: dict[str, list[str]] = {}

    for num_str in numbers:
        ids = tok.encode(num_str)
        pieces = [tok.token_str(i) for i in ids]
        if num_str in ("123", "1234", "12345", "123456", "999", "1000"):
            examples[num_str] = pieces

        digits_to_right = 0
        for pos_from_right, piece in enumerate(reversed(pieces), start=1):
            if pos_from_right >= 2:
                slot_powers[pos_from_right].add(digits_to_right)
            if len(piece) >= 2 and piece.isdigit():
                multidigit_powers[piece].add(digits_to_right)
            digits_to_right += len(piece)

    ambiguous_slots = sum(1 for powers in slot_powers.values() if len(powers) > 1)
    collisions = sum(1 for powers in multidigit_powers.values() if len(powers) > 1)
    detail = {
        "examples": examples,
        "slot_powers": {str(-k): sorted(v) for k, v in sorted(slot_powers.items())},
        "colliding_tokens": {
            k: sorted(v) for k, v in sorted(multidigit_powers.items()) if len(v) > 1
        },
    }
    return ambiguous_slots, collisions, detail


def probe_spatial_grid(tok: Tokenizer) -> tuple[float, int, dict[str, Any]]:
    width, height = 8, 8
    base_rows = ["." * width for _ in range(height)]
    edited_rows = list(base_rows)
    edited_rows[3] = "..." + "X" + "...."

    grid_base = "\n".join(base_rows) + "\n"
    grid_edit = "\n".join(edited_rows) + "\n"

    row_tokens = len(tok.encode(base_rows[0]))
    horiz_compression = round(width / max(1, row_tokens), 3)

    t_base = tok.encode(grid_base)
    t_edit = tok.encode(grid_edit)
    t_dist = levenshtein(t_base, t_edit)
    ripple = max(0, t_dist - 1)

    detail = {
        "grid_shape": f"{height}x{width}",
        "empty_row_tokens": row_tokens,
        "base_total_tokens": len(t_base),
        "edit_total_tokens": len(t_edit),
        "single_cell_token_edit_distance": t_dist,
        "extra_neighbor_ripple": ripple,
        "edited_row_pieces": [tok.token_str(i) for i in tok.encode(edited_rows[3])],
    }
    return horiz_compression, ripple, detail


def probe_subtoken_occlusion(tok: Tokenizer) -> tuple[float, float, list[dict[str, Any]]]:
    total_chars = 0
    occluded_chars = 0
    total_bytes = 0
    total_tokens = 0
    breakdown: list[dict[str, Any]] = []

    for sample in OCCLUSION_SAMPLES:
        ids = tok.encode(sample)
        pieces = [tok.token_str(i) for i in ids]
        sample_chars = len(sample)
        sample_occluded = sum(len(p) for p in pieces if len(p) > 1)
        total_chars += sample_chars
        occluded_chars += sample_occluded
        total_bytes += len(sample.encode("utf-8"))
        total_tokens += len(ids)
        breakdown.append({"sample": sample, "token_count": len(ids), "pieces": pieces})

    occlusion_pct = round(100.0 * occluded_chars / max(1, total_chars), 1)
    bytes_per_tok = round(total_bytes / max(1, total_tokens), 3)
    return occlusion_pct, bytes_per_tok, breakdown


def evaluate_tokenizer(tok: Tokenizer) -> tuple[ProbeSummary, dict[str, Any]]:
    dist, jacc, shatter, edit_details = probe_boundary_shattering(tok)
    amb_slots, pow_coll, arith_details = probe_arithmetic_alignment(tok)
    h_comp, ripple, grid_details = probe_spatial_grid(tok)
    occ_pct, bpt, occ_details = probe_subtoken_occlusion(tok)

    summary = ProbeSummary(
        tokenizer=tok.name,
        mean_edit_distortion=dist,
        mean_jaccard_discontinuity=jacc,
        boundary_shatter_rate=shatter,
        ambiguous_right_digit_slots=amb_slots,
        multidigit_power_collisions=pow_coll,
        grid_horizontal_compression=h_comp,
        grid_single_cell_ripple=ripple,
        subtoken_occlusion_pct=occ_pct,
        mean_bytes_per_token=bpt,
    )
    return summary, {
        "tokenizer": tok.name,
        "summary": asdict(summary),
        "boundary_shattering": edit_details,
        "arithmetic_alignment": arith_details,
        "spatial_grid": grid_details,
        "subtoken_occlusion": occ_details,
    }


def print_table(summaries: list[ProbeSummary]) -> None:
    print("\n=== T-02 Tokenization Floor Probe Summary ===")
    header = (
        f"{'Tokenizer':<24} {'EditDist':<9} {'Jaccard':<8} {'Shatter':<8} "
        f"{'AmbSlot':<8} {'PowColl':<8} {'GridCmp':<8} {'Ripple':<7} {'Occl%':<7} {'B/Tok':<6}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.tokenizer:<24} {s.mean_edit_distortion:<9.3f} {s.mean_jaccard_discontinuity:<8.3f} "
            f"{s.boundary_shatter_rate:<8.3f} {s.ambiguous_right_digit_slots:<8d} "
            f"{s.multidigit_power_collisions:<8d} {s.grid_horizontal_compression:<8.3f} "
            f"{s.grid_single_cell_ripple:<7d} {s.subtoken_occlusion_pct:<7.1f} {s.mean_bytes_per_token:<6.3f}"
        )


def run_self_test() -> int:
    """Deterministic unit verification covering roundtrip, math, and all 4 probes."""
    # 1. Exact Levenshtein checks
    assert levenshtein([1, 2, 3], [1, 4, 3]) == 1
    assert levenshtein([], [1, 2]) == 2
    assert levenshtein("apple", " apple") == 1

    # 2. Pre-tokenizer lossless coverage on ASCII + UTF-8
    tricky = "  apple 123456\n...X....\nπ ≈ 3.14, 100°C!"
    assert "".join(PRETOKEN_PATTERN.findall(tricky)) == tricky

    # 3. ByteTokenizer baseline invariants
    byte_tok = ByteTokenizer()
    assert byte_tok.decode(byte_tok.encode(tricky)) == tricky
    byte_sum, _ = evaluate_tokenizer(byte_tok)
    assert byte_sum.mean_edit_distortion == 1.0, byte_sum
    assert byte_sum.ambiguous_right_digit_slots == 0, byte_sum
    assert byte_sum.multidigit_power_collisions == 0, byte_sum
    assert byte_sum.grid_single_cell_ripple == 0, byte_sum
    assert byte_sum.subtoken_occlusion_pct == 0.0, byte_sum

    # 4. MiniBPE lossless roundtrip + deterministic distortion assertions
    bpe = MiniBPE.train(build_default_corpus(), num_merges=160)
    assert bpe.decode(bpe.encode(tricky)) == tricky

    # Leading-space boundary shatter: " apple" collapses to 1 token containing leading space
    t_space_apple = bpe.encode(" apple")
    t_bare_apple = bpe.encode("apple")
    assert len(t_space_apple) == 1, f"Expected single merged token, got {t_space_apple}"
    assert jaccard_discontinuity(t_space_apple, t_bare_apple) == 1.0

    # Grid run-length shattering: 8-dot run collapses to 1 token; 1-cell edit creates >=3 token diff
    t_dots = bpe.encode("........")
    t_broken = bpe.encode("...X....")
    assert len(t_dots) == 1, f"Expected single 8-dot token, got {t_dots}"
    assert levenshtein(t_dots, t_broken) >= 3

    # End-to-end BPE distortion exceeds uniform byte baseline on all 4 axes
    bpe_sum, _ = evaluate_tokenizer(bpe)
    assert bpe_sum.mean_edit_distortion > byte_sum.mean_edit_distortion, bpe_sum
    assert bpe_sum.ambiguous_right_digit_slots >= 1, bpe_sum
    assert bpe_sum.multidigit_power_collisions >= 1, bpe_sum
    assert bpe_sum.grid_single_cell_ripple >= 2, bpe_sum
    assert bpe_sum.subtoken_occlusion_pct > 50.0, bpe_sum

    # 5. Production o200k-style 3-digit cap parity vs right-aligned control
    bpe_d3 = MiniBPE.train(build_default_corpus(), num_merges=160, digit_cap=3)
    assert bpe_d3.decode(bpe_d3.encode(tricky)) == tricky
    d3_sum, _ = evaluate_tokenizer(bpe_d3)
    assert d3_sum.ambiguous_right_digit_slots >= 1, d3_sum

    bpe_d3_r = MiniBPE.train(build_default_corpus(), num_merges=160, digit_cap=3, right_align_digits=True)
    assert bpe_d3_r.decode(bpe_d3_r.encode(tricky)) == tricky
    d3_r_sum, _ = evaluate_tokenizer(bpe_d3_r)
    assert d3_r_sum.ambiguous_right_digit_slots >= 1, d3_r_sum
    assert d3_r_sum.grid_single_cell_ripple >= 2, d3_r_sum

    bpe_d1 = MiniBPE.train(build_default_corpus(), num_merges=160, digit_cap=1)
    assert bpe_d1.decode(bpe_d1.encode(tricky)) == tricky
    d1_sum, _ = evaluate_tokenizer(bpe_d1)
    assert d1_sum.ambiguous_right_digit_slots == 0, d1_sum
    assert d1_sum.multidigit_power_collisions == 0, d1_sum
    assert d1_sum.grid_single_cell_ripple >= 2, d1_sum

    print(
        f"PASS: token_probe self-test verified "
        f"(MiniBPE edit_dist={bpe_sum.mean_edit_distortion}x, "
        f"amb_slots={bpe_sum.ambiguous_right_digit_slots}, "
        f"grid_ripple={bpe_sum.grid_single_cell_ripple}, "
        f"occlusion={bpe_sum.subtoken_occlusion_pct}%)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Track B (T-02) Tokenization Floor Probe")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit tests")
    parser.add_argument(
        "--merges",
        type=int,
        default=160,
        help="Number of BPE merges for built-in MiniBPE (default: 160)",
    )
    parser.add_argument(
        "--tiktoken",
        type=str,
        default="o200k_base",
        help="Optional tiktoken encoding to include if installed (default: o200k_base; set 'none' to skip)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=SCRIPT_DIR / "runs",
        help="Directory for CSV/JSON reports (default: ./runs)",
    )
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    corpus = build_default_corpus()
    tokenizers: list[Tokenizer] = [
        ByteTokenizer(),
        MiniBPE.train(corpus, num_merges=args.merges),
        MiniBPE.train(corpus, num_merges=args.merges, digit_cap=3),
        MiniBPE.train(corpus, num_merges=args.merges, digit_cap=3, right_align_digits=True),
        MiniBPE.train(corpus, num_merges=args.merges, digit_cap=1),
    ]

    if args.tiktoken.lower() != "none":
        try:
            tokenizers.append(TiktokenAdapter(args.tiktoken))
        except ImportError:
            print(
                "Note: optional 'tiktoken' package not installed; running ByteTokenizer vs. MiniBPE only "
                "(install with `pip install tiktoken` to compare production o200k_base)."
            )
        except Exception as exc:
            print(f"WARNING: Could not load tiktoken encoding '{args.tiktoken}': {exc}", file=sys.stderr)

    summaries: list[ProbeSummary] = []
    full_reports: list[dict[str, Any]] = []
    for tok in tokenizers:
        summary, detail = evaluate_tokenizer(tok)
        summaries.append(summary)
        full_reports.append(detail)

    print_table(summaries)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = args.out_dir / f"token_probe_{stamp}.csv"
    json_path = args.out_dir / f"token_probe_{stamp}.json"

    fieldnames = list(asdict(summaries[0]).keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(asdict(row))

    json_path.write_text(
        json.dumps(
            {
                "timestamp_utc": stamp,
                "reports": full_reports,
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
