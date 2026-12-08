"""Security & URL validation unit tests for cep_bench.py."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from cep_bench import _http_post_json, call_gemini, call_openai_compat


class TestCepBenchSecurity(unittest.TestCase):
    def test_http_post_json_rejects_non_http_schemes(self) -> None:
        with self.assertRaises(ValueError):
            _http_post_json("file:///etc/passwd", {"a": 1}, {"Content-Type": "application/json"})

    def test_call_openai_compat_rejects_plaintext_non_loopback_with_api_key(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-dummy-value"}):
            with self.assertRaises(ValueError):
                call_openai_compat(
                    model="local-model",
                    base_url="http://example.com:8000",
                    system_prompt="sys",
                    user_prompt="usr",
                    temperature=0.0,
                    timeout_sec=5,
                )

    def test_call_gemini_rejects_invalid_model_path_characters(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-dummy-value"}):
            with self.assertRaises(ValueError):
                call_gemini(
                    model="gemini-4-hydrogen/../../evil",
                    system_prompt="sys",
                    user_prompt="usr",
                    temperature=0.0,
                    timeout_sec=5,
                )


if __name__ == "__main__":
    unittest.main()
