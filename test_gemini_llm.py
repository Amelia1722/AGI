"""Offline tests for the Gemini free-tier backend (no network, no quota spent)."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import gemini_llm as g


class ParseTests(unittest.TestCase):
    def test_json_contract(self) -> None:
        content = json.dumps({"programs": [{"code": "def transform(g):\n    return g"}]})
        self.assertEqual(
            g.parse_programs(content), ["def transform(g):\n    return g"]
        )

    def test_json_with_prose_around_it(self) -> None:
        content = 'Here you go:\n{"programs":[{"code":"def f(g):\\n    return g"}]}\nThanks'
        self.assertEqual(len(g.parse_programs(content)), 1)

    def test_fenced_fallback(self) -> None:
        content = "```python\ndef f(g):\n    return g\n```\n```python\ndef h(g):\n    return g[0]\n```"
        self.assertEqual(len(g.parse_programs(content)), 2)

    def test_rejects_prose(self) -> None:
        self.assertEqual(g.parse_programs("I cannot help with that."), [])


class LedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = g.Ledger(Path(self.tmp.name), cap=3)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_charge_and_cap(self) -> None:
        self.assertEqual(self.ledger.remaining(), 3)
        for _ in range(3):
            self.ledger.charge("programs")
        self.assertEqual(self.ledger.remaining(), 0)
        self.assertEqual(self.ledger.used(), 3)

    def test_refund_only_undelivered(self) -> None:
        self.ledger.charge("programs")
        self.ledger.refund("spawn-failure")
        self.assertEqual(self.ledger.used(), 0)

    def test_survives_corrupt_file(self) -> None:
        self.ledger.path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger.path.write_text("not json", encoding="utf-8")
        self.assertEqual(self.ledger.used(), 0)
        self.ledger.charge("programs")
        self.assertEqual(self.ledger.used(), 1)


class CacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.generator = g.GeminiProgramGenerator(
            command=["definitely-not-gemini"], state_dir=root, cap=5
        )
        self.sent: list[str] = []

        def fake_invoke(prompt: str, deadline: float | None, kind: str) -> str:
            self.sent.append(kind)
            self.generator.ledger.charge(kind)
            return json.dumps({"programs": [{"code": "def f(g):\n    return g"}]})

        self.generator._invoke = fake_invoke  # type: ignore[method-assign]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_cache_replays_without_spending_quota(self) -> None:
        deadline = time.perf_counter() + 30
        first = self.generator.generate("task prompt", 1, deadline, seed=7)
        spent = self.generator.ledger.used()
        second = self.generator.generate("task prompt", 1, deadline, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(self.generator.ledger.used(), spent)
        self.assertEqual(self.generator.replayed, 1)

    def test_new_seed_requests_again(self) -> None:
        deadline = time.perf_counter() + 30
        self.generator.generate("task prompt", 1, deadline, seed=1)
        self.generator.generate("task prompt", 1, deadline, seed=2)
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.generator.ledger.used(), 2)

    def test_exhausted_budget_returns_empty(self) -> None:
        self.generator.ledger.cap = 0
        self.assertEqual(
            self.generator.generate("prompt", 1, time.perf_counter() + 30, seed=3), []
        )
        self.assertEqual(self.sent, [])  # no request left the machine

    def test_missing_binary_fails_fast(self) -> None:
        with self.assertRaises(RuntimeError):
            self.generator.prepare()


class NoPaidTests(unittest.TestCase):
    """Paid routes must be refused, and paid env vars stripped, by default."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.generator = g.GeminiProgramGenerator(
            command=["node"], state_dir=Path(self.tmp.name)
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_api_key_auth_refused(self) -> None:
        self.generator._detect_auth_mode = lambda: "gemini-api-key"  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError) as caught:
            self.generator.prepare()
        self.assertIn("Refusing to run", str(caught.exception))

    def test_vertex_auth_refused(self) -> None:
        self.generator._detect_auth_mode = lambda: "vertex-ai"  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            self.generator.prepare()

    def test_paid_allowed_only_on_request(self) -> None:
        self.generator.allow_paid = True
        self.generator._detect_auth_mode = lambda: "gemini-api-key"  # type: ignore[method-assign]
        self.generator.prepare()
        self.assertTrue(self.generator.model_details["paid_usage_allowed"])

    def test_oauth_personal_accepted(self) -> None:
        self.generator._detect_auth_mode = lambda: "oauth-personal"  # type: ignore[method-assign]
        self.generator.prepare()
        self.assertEqual(self.generator.model_details["auth_mode"], "oauth-personal")

    def test_paid_env_vars_stripped(self) -> None:
        import os

        previous = {name: os.environ.get(name) for name in g.PAID_ENVIRONMENT}
        try:
            for name in g.PAID_ENVIRONMENT:
                os.environ[name] = "secret-value"
            cleaned = self.generator._environment()
            for name in g.PAID_ENVIRONMENT:
                self.assertNotIn(name, cleaned)
            self.generator.allow_paid = True
            kept = self.generator._environment()
            for name in g.PAID_ENVIRONMENT:
                self.assertEqual(kept[name], "secret-value")
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_vertex_env_detected_as_paid(self) -> None:
        import os

        previous = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI")
        try:
            os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
            self.assertEqual(self.generator._detect_auth_mode(), "vertex-ai")
        finally:
            if previous is None:
                os.environ.pop("GOOGLE_GENAI_USE_VERTEXAI", None)
            else:
                os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = previous


if __name__ == "__main__":
    unittest.main()
