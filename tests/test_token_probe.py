"""Unit tests for Track B (B-1 / T-02) Tokenization Probe v1.1 digit-cap parity."""

from __future__ import annotations

import unittest

from token_probe import (
    ByteTokenizer,
    MiniBPE,
    build_default_corpus,
    evaluate_tokenizer,
)


class TestTokenProbeV11(unittest.TestCase):
    def test_left_to_right_3digit_cap_prevents_6digit_collapse_but_leaks_place_value(self) -> None:
        corpus = build_default_corpus()
        bpe_d3 = MiniBPE.train(corpus, num_merges=160, digit_cap=3)
        self.assertEqual(bpe_d3.name, "mini_bpe_160_d3")

        tricky = "  apple 123456\n...X....\nπ ≈ 3.14, 100°C!"
        self.assertEqual(bpe_d3.decode(bpe_d3.encode(tricky)), tricky)
        self.assertGreaterEqual(len(bpe_d3.encode("123456")), 2)

        summary, _ = evaluate_tokenizer(bpe_d3)
        self.assertGreaterEqual(summary.ambiguous_right_digit_slots, 1)
        self.assertGreaterEqual(summary.multidigit_power_collisions, 1)
        self.assertGreaterEqual(summary.boundary_shatter_rate, 0.75)
        self.assertGreaterEqual(summary.grid_single_cell_ripple, 2)

    def test_right_aligned_3digit_bpe_still_splits_infrequent_chunks(self) -> None:
        corpus = build_default_corpus()
        bpe_r = MiniBPE.train(corpus, num_merges=160, digit_cap=3, right_align_digits=True)
        self.assertEqual(bpe_r.name, "mini_bpe_160_d3_ralign")

        tricky = "  apple 123456\n...X....\nπ ≈ 3.14, 100°C!"
        self.assertEqual(bpe_r.decode(bpe_r.encode(tricky)), tricky)

        summary, _ = evaluate_tokenizer(bpe_r)
        self.assertGreaterEqual(summary.ambiguous_right_digit_slots, 1)
        self.assertGreaterEqual(summary.multidigit_power_collisions, 1)
        self.assertGreaterEqual(summary.grid_single_cell_ripple, 2)

    def test_single_digit_cap_fixes_place_value_yet_retains_spatial_ripple(self) -> None:
        corpus = build_default_corpus()
        bpe_d1 = MiniBPE.train(corpus, num_merges=160, digit_cap=1)
        self.assertEqual(bpe_d1.name, "mini_bpe_160_d1")

        tricky = "  apple 123456\n...X....\nπ ≈ 3.14, 100°C!"
        self.assertEqual(bpe_d1.decode(bpe_d1.encode(tricky)), tricky)
        self.assertEqual([bpe_d1.token_str(i) for i in bpe_d1.encode("1234")], ["1", "2", "3", "4"])

        summary, _ = evaluate_tokenizer(bpe_d1)
        self.assertEqual(summary.ambiguous_right_digit_slots, 0)
        self.assertEqual(summary.multidigit_power_collisions, 0)
        self.assertGreaterEqual(summary.grid_single_cell_ripple, 2)

    def test_byte_baseline_remains_exact_zero_ripple(self) -> None:
        byte_sum, _ = evaluate_tokenizer(ByteTokenizer())
        self.assertEqual(byte_sum.ambiguous_right_digit_slots, 0)
        self.assertEqual(byte_sum.grid_single_cell_ripple, 0)


if __name__ == "__main__":
    unittest.main()
