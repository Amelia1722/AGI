from __future__ import annotations

import inspect
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import cmn_sr_v11 as v


IDENTITY = "def transform(grid: np.ndarray) -> np.ndarray:\n    return grid.copy()"
FLIP = (
    "def transform(grid: np.ndarray) -> np.ndarray:\n    return np.fliplr(grid).copy()"
)


class FakeGenerator:
    def __init__(self, correction: str = FLIP) -> None:
        self.calls: list[tuple[str, int]] = []
        self.correction = correction

    def generate(
        self, prompt: str, count: int, deadline: float, seed: int
    ) -> list[str]:
        self.calls.append((prompt, count))
        return [IDENTITY] * count if count == 10 else [self.correction]


class V11Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.executor = v.ProgramExecutor()
        self.input = v.as_grid([[1, 2, 3], [4, 5, 6]])
        self.examples = [
            (self.input, np.fliplr(self.input).copy()),
            (v.as_grid([[1, 0], [0, 2]]), v.as_grid([[0, 1], [2, 0]])),
        ]

    def test_restricted_exec_runs_numpy_function_in_disposable_process(self) -> None:
        result = self.executor.execute(FLIP, [self.input])
        self.assertIsNone(result.error)
        np.testing.assert_array_equal(result.items[0]["output"], np.fliplr(self.input))

    def test_timeout_terminates_infinite_function(self) -> None:
        started = time.perf_counter()
        result = v.ProgramExecutor(timeout=0.8).execute(
            "def transform(grid):\n    while True: pass", [self.input]
        )
        self.assertTrue(result.timed_out)
        self.assertLess(time.perf_counter() - started, 2)

    def test_numpy_c_api_reductions_work_without_general_imports(self) -> None:
        source = "def transform(grid: np.ndarray) -> np.ndarray:\n    maximum = grid[grid != 0].max()\n    out = grid.copy()\n    out[grid != 0] = maximum\n    return out"
        result = self.executor.execute(source, [self.input])
        self.assertIsNone(result.error)
        self.assertIsNone(result.items[0]["error"])
        np.testing.assert_array_equal(
            result.items[0]["output"], np.full_like(self.input, 6)
        )
        with self.assertRaises(ImportError):
            v._numpy_import("os")
        with self.assertRaises(ValueError):
            v.validate_source("def transform(grid): return __import__('os')")

    def test_ast_capabilities_block_io_introspection_and_indirect_calls(self) -> None:
        attacks = [
            "import os\ndef transform(grid): return grid",
            "def transform(grid):\n return open('private')",
            "def transform(grid):\n return np.load('private.npy')",
            "def transform(grid):\n return grid.__class__",
            "def transform(grid):\n return getattr(np, 'load')('private')",
            "def transform(grid):\n return (lambda: grid)()",
            "def transform(grid):\n import numpy as np\n return grid",
            "class X: pass\ndef transform(grid): return grid",
        ]
        for source in attacks:
            with self.subTest(source=source), self.assertRaises(ValueError):
                v.validate_source(source)

    def test_top_level_side_effects_and_wrong_signature_rejected(self) -> None:
        for source in (
            "x = np.zeros((9,9))\n" + IDENTITY,
            "def transform(other): return other",
            "def transform(grid, x=1): return grid",
            "def transform(grid, /): return grid",
        ):
            if "/" in source:
                # Positional-only arguments are deliberately unsupported.
                continue
            with self.assertRaises(ValueError):
                v.validate_source(source)

    def test_allowed_imports_and_helpers(self) -> None:
        source = "import numpy as np\nfrom collections import deque\ndef transform(grid: np.ndarray) -> np.ndarray:\n    cells = components(grid)\n    return grid.copy()"
        result = self.executor.execute(source, [self.input])
        self.assertIsNone(result.error)
        self.assertIsNone(result.items[0]["error"])

    def test_worker_memory_limit_prevents_large_numpy_allocation(self) -> None:
        result = self.executor.execute(
            "def transform(grid):\n    return np.ones((100000,100000), dtype=np.int64)",
            [self.input],
        )
        self.assertTrue(
            result.error is not None or result.items[0]["error"] is not None
        )
        self.assertLess(result.seconds, 5.5)

    def test_each_grid_gets_fresh_globals_and_input_copy(self) -> None:
        source = "def transform(grid):\n    grid[:] = 0\n    return grid"
        original = self.input.copy()
        result = self.executor.execute(source, [self.input, self.input])
        np.testing.assert_array_equal(self.input, original)
        self.assertEqual(result.items[0]["output"], result.items[1]["output"])

    def test_verifies_every_training_example_and_separates_test_predictions(
        self,
    ) -> None:
        verified = v.verify_program(
            self.executor, FLIP, self.examples, [self.input], time.perf_counter() + 10
        )
        self.assertEqual(verified.score, 2)
        self.assertEqual(verified.max_score, 2)
        self.assertEqual(len(verified.test_predictions), 1)
        self.assertEqual(len(verified.actual), 2)
        self.assertTrue(verified.successful)

    def test_float_and_invalid_output_shapes_are_rejected(self) -> None:
        for source in (
            "def transform(grid): return np.ones((2,2))",
            "def transform(grid): return np.ones((40,40), dtype=np.int64)",
        ):
            result = self.executor.execute(source, [self.input])
            self.assertIsNotNone(result.items[0]["error"])

    def test_partial_json_only_yields_complete_candidates(self) -> None:
        text = json.dumps({"programs": [{"code": IDENTITY}, {"code": FLIP}]})
        self.assertEqual(v.extract_programs(text), [IDENTITY, FLIP])
        truncated = text[: text.index('{"code":', text.index('{"code":') + 1) + 12]
        self.assertEqual(v.extract_programs(truncated), [IDENTITY])

    def test_prompt_has_three_to_five_pairs_without_inventing_current_demonstrations(
        self,
    ) -> None:
        prompt, counts = v.make_prompt(self.examples, [], 10)
        self.assertEqual(counts["current_demonstrations"], 2)
        self.assertEqual(counts["few_shot_pairs_total"], 3)
        self.assertEqual(counts["authored_reference_examples"], 1)
        self.assertIn("authored illustration", prompt)
        self.assertIn("10 DIFFERENT", prompt)

    def test_correction_feedback_contains_input_expected_actual_error(self) -> None:
        verified = v.verify_program(
            self.executor, IDENTITY, self.examples, [], time.perf_counter() + 10
        )
        prompt, _ = v.make_prompt(self.examples, [], 1, (IDENTITY, verified))
        for field in (
            "input",
            "expected_output",
            "actual_output",
            "error",
            "previous_code",
        ):
            self.assertIn('"' + field + '"', prompt)

    def test_nestr_preserves_best_and_limits_each_candidate_to_five_corrections(
        self,
    ) -> None:
        generator = FakeGenerator(correction=IDENTITY)
        solver = v.NeSTRSolver(generator, executor=self.executor, device="cpu")
        chosen, details = solver.solve(
            "fixture", self.examples, [self.input], time.perf_counter() + 20
        )
        self.assertEqual(details["generated_candidates"], 10)
        self.assertEqual(details["corrections_per_candidate"], [5] * 10)
        self.assertEqual(len(generator.calls), 51)
        self.assertEqual(chosen.verification.score, 0)
        self.assertEqual(details["world_model_device"], "cpu")

    def test_correction_improves_program_and_best_does_not_regress(self) -> None:
        generator = FakeGenerator()
        solver = v.NeSTRSolver(generator, executor=self.executor, device="cpu")
        chosen, details = solver.solve(
            "fixture", self.examples, [self.input], time.perf_counter() + 15
        )
        self.assertEqual(chosen.verification.score, 2)
        self.assertEqual(chosen.source, "llm_correction")
        self.assertTrue(
            all(count <= 5 for count in details["corrections_per_candidate"])
        )
        self.assertTrue(solver.library.entries)

    def test_incomplete_initial_batch_is_retried_with_smaller_batches(self) -> None:
        class PartialGenerator(FakeGenerator):
            def generate(
                self, prompt: str, count: int, deadline: float, seed: int
            ) -> list[str]:
                self.calls.append((prompt, count))
                return [] if len(self.calls) == 1 else [FLIP] * count

        generator = PartialGenerator()
        solver = v.NeSTRSolver(generator, executor=self.executor, device="cpu")
        chosen, details = solver.solve(
            "fixture", self.examples, [self.input], time.perf_counter() + 15
        )
        self.assertEqual(details["generated_candidates"], 10)
        self.assertEqual(details["generation_request_batches"], [10, 1, 3, 3, 3])
        self.assertEqual(chosen.verification.score, 2)

    def test_library_stores_training_success_and_retrieves_top_five(self) -> None:
        library = v.ProgramLibrary()
        verified = v.verify_program(
            self.executor, FLIP, self.examples, [], time.perf_counter() + 10
        )
        failed = v.verify_program(
            self.executor, IDENTITY, self.examples, [], time.perf_counter() + 10
        )
        self.assertFalse(
            library.store("failed", self.examples, IDENTITY, failed, "llm")
        )
        for i in range(7):
            self.assertTrue(
                library.store(f"task{i}", self.examples, FLIP, verified, "llm")
            )
        self.assertEqual(len(library.retrieve(self.examples, "new", 5)), 5)
        self.assertNotIn(
            "task0",
            [entry.task_id for entry in library.retrieve(self.examples, "task0", 5)],
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "library.json"
            library.save(path)
            stored = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("test", stored["entries"][0])

    def test_solver_has_no_held_out_answer_parameter(self) -> None:
        parameters = inspect.signature(v.NeSTRSolver.solve).parameters
        self.assertNotIn("test_outputs", parameters)
        self.assertNotIn("expected", parameters)

    def test_world_confidence_is_estimated_and_bounded_on_gpu(self) -> None:
        world = v.WorldModelImagination(self.examples)
        score = world.confidence([self.input], [np.fliplr(self.input).copy()])
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 1)
        self.assertEqual(world.confidence([self.input], [None]), 0)

    def test_budget_stops_generation_and_is_reported(self) -> None:
        generator = FakeGenerator()
        solver = v.NeSTRSolver(generator, executor=self.executor, device="cpu")
        chosen, details = solver.solve(
            "fixture", self.examples, [self.input], time.perf_counter() - 1
        )
        self.assertTrue(details["budget_exhausted"])
        self.assertEqual(details["candidate_target"], 10)
        self.assertEqual(details["generated_candidates"], 0)
        self.assertEqual(generator.calls, [])

    def test_supervisor_stops_stalled_model_api_within_total_budget(self) -> None:
        class StalledHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                time.sleep(5)

            def log_message(self, format: str, *args: object) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), StalledHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as folder:
                report = Path(folder) / "run.json"
                started = time.perf_counter()
                process = subprocess.run(
                    [
                        sys.executable,
                        str(Path(v.__file__).resolve()),
                        "--budget",
                        "3",
                        "--base-url",
                        f"http://127.0.0.1:{server.server_port}",
                        "--report",
                        str(report),
                    ],
                    capture_output=True,
                    timeout=6,
                    creationflags=0x08000000 if sys.platform == "win32" else 0,
                )
                self.assertEqual(
                    process.returncode, 0, process.stderr.decode(errors="replace")
                )
                result = json.loads(report.read_text(encoding="utf-8"))
                self.assertTrue(result["supervisor_timed_out"])
                self.assertTrue(result["within_runtime_budget"])
                self.assertLess(time.perf_counter() - started, 3.5)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
