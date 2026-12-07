from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import cmn_sr_v10 as v10


class FakeLLM:
    def __init__(self, responses: list[dict[str, object]]) -> None:
        self.responses = responses
        self.prompts: list[str] = []

    def generate_json(self, prompt: str) -> dict[str, object]:
        self.prompts.append(prompt)
        return self.responses[len(self.prompts) - 1]


class V10Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.executor = v10.ProgramExecutor(cache_size=64)
        self.verifier = v10.ProgramVerifier(self.executor)

    def execute(self, value: list[list[int]], op: str, *args: v10.Argument) -> v10.Grid:
        return self.executor.execute(
            v10.Program((v10.Operation(op, args),)), v10.grid(value)
        )

    def test_dsl_rejects_code_and_resource_excess(self) -> None:
        for value in (
            "__import__('os').system('whoami')",
            [{"op": "eval", "args": []}],
            [{"op": "rotate", "args": [True]}],
            [{"op": "identity"}] * 9,
            [{"op": "upscale", "args": [10_000, 10_000]}],
        ):
            with self.assertRaises(ValueError):
                v10.parse_program(value)
        with self.assertRaises(ValueError):
            self.execute([[1, 2], [3, 4]], "upscale", 30, 30)

    def test_execution_is_pure_and_cache_is_not_mutable(self) -> None:
        original = v10.grid([[0, 1], [2, 0]])
        before = original.copy()
        program = v10.Program((v10.Operation("replace", (1, 3)),))
        result = self.executor.execute(program, original)
        result.fill(9)
        np.testing.assert_array_equal(original, before)
        np.testing.assert_array_equal(
            self.executor.execute(program, original), [[0, 3], [2, 0]]
        )

    def test_objects_crop_and_connectivity(self) -> None:
        a = v10.grid([[0, 1, 0], [0, 0, 2], [3, 0, 0]])
        self.assertEqual(len(v10.objects(a, 4)), 3)
        self.assertEqual(len(v10.objects(a, 8)), 2)
        np.testing.assert_array_equal(
            self.execute([[0, 0, 0], [0, 2, 0], [0, 0, 0]], "crop"), [[2]]
        )

    def test_signed_geometry_and_color_mapping(self) -> None:
        np.testing.assert_array_equal(
            self.execute([[1, 2, 3], [4, 5, 6]], "rotate", 1), [[3, 6], [2, 5], [1, 4]]
        )
        np.testing.assert_array_equal(
            self.execute([[1, 0], [0, 0]], "translate", 1, 1), [[0, 0], [0, 1]]
        )
        np.testing.assert_array_equal(
            self.execute([[1, 2]], "map_colors", *tuple(reversed(range(10)))), [[8, 7]]
        )

    def test_panel_boolean_composition_and_separators(self) -> None:
        a = [[1, 0, 9, 0, 1], [0, 1, 9, 1, 0]]
        np.testing.assert_array_equal(
            self.execute(a, "combine_panels", 1, 2, "and", 2), [[0, 0], [0, 0]]
        )
        np.testing.assert_array_equal(
            self.execute(a, "combine_panels", 1, 2, "xor", 2), [[2, 2], [2, 2]]
        )

    def test_fill_holes_does_not_fill_exterior(self) -> None:
        a = [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
        result = self.execute(a, "fill_holes", 2)
        self.assertEqual(result[2, 2], 2)
        self.assertEqual(result[0, 0], 0)

    def test_resize_and_mirror_tiling(self) -> None:
        np.testing.assert_array_equal(
            self.execute([[1, 2]], "mirror_tile", 1, 2, "alternating"), [[1, 2, 2, 1]]
        )
        expanded = self.execute([[1, 2], [3, 4]], "upscale", 2, 2)
        result = self.executor.execute(
            v10.Program((v10.Operation("downscale", (2, "majority")),)), expanded
        )
        np.testing.assert_array_equal(result, [[1, 2], [3, 4]])

    def test_verification_reports_mismatch_and_execution_error(self) -> None:
        examples = [(v10.grid([[1, 2]]), v10.grid([[2, 1]]))]
        rejected = self.verifier.verify(v10.Program(), examples)
        self.assertFalse(rejected.verified)
        self.assertTrue(rejected.errors)
        invalid = self.verifier.verify(
            v10.Program((v10.Operation("flip", (99,)),)), examples
        )
        self.assertFalse(invalid.verified)
        self.assertIn("ValueError", invalid.errors[0])

    def test_synthesis_composes_and_generalizes(self) -> None:
        examples = [
            (
                v10.grid([[0, 0, 0, 0], [0, 1, 2, 0], [0, 3, 1, 0], [0, 0, 0, 0]]),
                v10.grid([[2, 1], [1, 3]]),
            ),
            (
                v10.grid([[0, 0, 0, 0, 0], [0, 2, 3, 1, 0], [0, 0, 0, 0, 0]]),
                v10.grid([[1, 3, 2]]),
            ),
        ]
        engine = v10.ProgramSynthesisEngine(self.executor, max_depth=3, beam_width=12)
        result = engine.search(examples, seconds=5)
        self.assertTrue(any(c.verification.verified for c in result.candidates))
        structural = next(
            c
            for c in result.candidates
            if c.verification.verified and v10._is_structural(c.program)
        )
        actual = self.executor.execute(
            structural.program, v10.grid([[0, 0, 0, 0], [0, 1, 3, 0], [0, 0, 0, 0]])
        )
        np.testing.assert_array_equal(actual, [[3, 1]])

    def test_search_enforces_node_budget(self) -> None:
        examples = [(v10.grid([[1, 0], [0, 0]]), v10.grid([[1, 1, 1]]))]
        result = v10.ProgramSynthesisEngine(self.executor, max_nodes=2).search(
            examples, 1
        )
        self.assertLessEqual(result.expanded, 2)
        self.assertTrue(result.truncated)

    def test_meta_transfer_rebinds_colors_from_two_examples(self) -> None:
        meta = v10.MetaLearningModule(self.executor)
        old = [
            (v10.grid([[1, 2]]), v10.grid([[3, 4]])),
            (v10.grid([[2, 1, 2]]), v10.grid([[4, 3, 4]])),
        ]
        binding = v10.fit_color_map([a for a, _ in old], [b for _, b in old])
        self.assertIsNotNone(binding)
        self.assertTrue(
            meta.store("training_fixture", old, v10.Program((binding,)), "training")
        )
        new = [
            (v10.grid([[1, 2, 2]]), v10.grid([[5, 6, 6]])),
            (v10.grid([[2, 1]]), v10.grid([[6, 5]])),
        ]
        retrieved = meta.retrieve(new)
        self.assertTrue(any(c.verification.verified for c in retrieved))
        with self.assertRaises(ValueError):
            meta.store("evaluation_fixture", new, v10.Program(), "evaluation")
        self.assertEqual(meta.retrieve(new, {"training_fixture"}), [])

    def test_meta_persistence_and_schema_validation(self) -> None:
        meta = v10.MetaLearningModule(self.executor)
        example = [(v10.grid([[1]]), v10.grid([[1]]))]
        meta.store("training_fixture", example, v10.Program(), "training")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "memory.json"
            meta.save(path)
            loaded = v10.MetaLearningModule(self.executor)
            loaded.load(path)
            self.assertEqual(meta.patterns, loaded.patterns)
            path.write_text(
                json.dumps({"schema": 1, "source_split": "evaluation"}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                loaded.load(path)

    def test_nestr_rejects_then_corrects_using_demonstrations(self) -> None:
        llm = FakeLLM(
            [
                {"hypothesis": "Identity", "programs": [[]]},
                {
                    "hypothesis": "Flip left to right",
                    "programs": [[{"op": "flip", "args": [1]}]],
                },
            ]
        )
        nestr = v10.NeSTRProgramVerifier(
            v10.LLMHypothesisGenerator(llm), self.verifier, 1
        )
        examples = [
            (v10.grid([[1, 2, 3]]), v10.grid([[3, 2, 1]])),
            (v10.grid([[3, 1, 2]]), v10.grid([[2, 1, 3]])),
        ]
        candidates = nestr.propose(examples)
        self.assertEqual(nestr.log[0]["status"], "REJECTED")
        self.assertEqual(nestr.log[1]["status"], "TRAIN_VERIFIED")
        self.assertTrue(candidates[-1].verification.verified)
        self.assertIn("Symbolic execution failed", llm.prompts[1])

    def test_unknown_llm_operation_cannot_execute(self) -> None:
        llm = FakeLLM(
            [{"hypothesis": "bad", "programs": [[{"op": "import", "args": []}]]}]
        )
        nestr = v10.NeSTRProgramVerifier(
            v10.LLMHypothesisGenerator(llm), self.verifier, 0
        )
        result = nestr.propose([(v10.grid([[1]]), v10.grid([[1]]))])
        self.assertEqual(result, [])

    def test_local_rule_cross_validation_penalizes_memorization(self) -> None:
        examples = [
            (v10.grid([[1, 2]]), v10.grid([[3, 4]])),
            (v10.grid([[2, 1, 2]]), v10.grid([[4, 3, 4]])),
        ]
        operation = next(
            op for op in v10.learned_operations(examples) if op.op == "local_rule"
        )
        program = v10.Program((operation,))
        self.assertTrue(self.verifier.verify(program, examples).verified)
        self.assertLess(
            v10.MetaLearningModule(self.executor).adaptation_score(program, examples), 1
        )

    def test_test_answers_are_only_scored_and_memory_is_frozen(self) -> None:
        engine = v10.ProgramSynthesisEngine(self.executor, max_depth=1, max_nodes=50)
        solver = v10.EnhancedARCSolver(engine=engine, search_seconds=0.5)
        task: v10.v9.ARCTask = {
            "id": "fixture",
            "train": [
                {"input": [[1, 2, 3]], "output": [[1, 2, 3]]},
                {"input": [[3, 2]], "output": [[3, 2]]},
            ],
            "test": [
                {"input": [[2, 3]], "output": [[2, 3]]},
                {"input": [[1, 3]], "output": [[9, 9]]},
            ],
        }
        first = solver.evaluate([task])
        self.assertEqual(first["correct"], 0)
        self.assertEqual(first["test_correct"], 1)
        predictions = first["tasks"][0]["predictions"]
        task["test"][0]["output"] = [[8, 8]]
        second = solver.evaluate([task])
        self.assertEqual(predictions, second["tasks"][0]["predictions"])
        self.assertTrue(second["memory_frozen_during_evaluation"])
        self.assertFalse(second["target_met"])

    def test_imagination_is_batched_gpu_and_does_not_act_in_environment(self) -> None:
        torch.manual_seed(5)
        model = v10.WorldModel(4, 3, 8, device=v10.DEVICE)
        imagination = v10.WorldModelImagination(model)
        states = torch.rand(8, 4, device=v10.DEVICE)
        actions = torch.arange(8, device=v10.DEVICE) % 3
        rewards = -states.norm(dim=1)
        metrics = imagination.fit(states, actions, states * 0.9, rewards, epochs=2)
        self.assertTrue(np.isfinite(metrics["reward_loss"]))
        before = states[0].clone()
        scenarios = imagination.imagine(states[0], horizon=3, beam_width=4)
        self.assertEqual(len(scenarios), 4)
        self.assertTrue(all(len(s.actions) == 3 for s in scenarios))
        self.assertEqual(
            [s.predicted_reward for s in scenarios],
            sorted((s.predicted_reward for s in scenarios), reverse=True),
        )
        self.assertTrue(torch.equal(before, states[0]))

    def test_learned_rule_malformed_table_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.execute([[0, 1]], "local_rule", "[]")
        with self.assertRaises(ValueError):
            self.execute([[0, 1]], "periodic_rule", 0, 2, "{}")

    def test_transformed_tiles_are_inferred_and_transfer_to_new_colors(self) -> None:
        pattern = [0, 4, 2, 5]
        known = v10.Program(
            (v10.Operation("tile_transforms", (2, 2, json.dumps(pattern))),)
        )
        sources = [v10.grid([[1, 2], [3, 4]]), v10.grid([[5, 6], [7, 8]])]
        examples = [(a, self.executor.execute(known, a)) for a in sources]
        learned = next(
            op for op in v10.learned_structures(examples) if op.op == "tile_transforms"
        )
        novel = v10.grid([[2, 9], [7, 6]])
        np.testing.assert_array_equal(
            self.executor.execute(v10.Program((learned,)), novel),
            self.executor.execute(known, novel),
        )

    def test_region_classifier_learns_small_object_recoloring(self) -> None:
        source = v10.grid([[0, 0, 0, 0, 0, 0], [0, 1, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0]])
        target = source.copy()
        target[1, 1] = 2
        learned = next(
            op
            for op in v10.learned_structures([(source, target)])
            if op.op == "region_classifier"
        )
        novel = v10.grid([[0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0]])
        predicted = self.executor.execute(v10.Program((learned,)), novel)
        self.assertEqual(predicted[1, 4], 2)
        np.testing.assert_array_equal(predicted[1, 1:3], [1, 1])

    def test_classifier_validation_and_dfs(self) -> None:
        with self.assertRaises(ValueError):
            v10.validate_tree({"feature": 99, "threshold": 1, "left": 0, "right": 2})
        with self.assertRaises(ValueError):
            v10.parse_program([{"op": "select_object", "args": ["largest", 0, 1]}])
        examples = [(v10.grid([[1, 2], [3, 4]]), v10.grid([[2, 1], [4, 3]]))]
        result = v10.ProgramSynthesisEngine(self.executor, strategy="dfs").search(
            examples, 1
        )
        self.assertTrue(any(c.verification.verified for c in result.candidates))


if __name__ == "__main__":
    unittest.main(verbosity=2)
