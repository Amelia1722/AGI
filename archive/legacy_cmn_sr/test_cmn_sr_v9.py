from __future__ import annotations

import itertools
import math
import unittest

import numpy as np
import torch
from torch import nn

import cmn_sr_v9 as v9


class ComponentTests(unittest.TestCase):
    device = v9.DEVICE

    def model(self, chunk_size: int = 2) -> v9.ScalableAGI:
        return v9.ScalableAGI(24, 3, 4, self.device, chunk_size=chunk_size)

    def test_coo_direction_cache_and_mutation(self) -> None:
        graph = v9.ScalableCausalGraph(4, self.device)
        graph.add_edges([0, 2], [1, 1], [0.8, -0.3])
        adjacency = graph.to_sparse()
        self.assertEqual(adjacency.layout, torch.sparse_coo)
        self.assertIs(adjacency, graph.to_sparse())
        values = torch.tensor([[1.0], [0.0], [2.0], [0.0]], device=self.device)
        self.assertTrue(
            torch.allclose(
                torch.sparse.mm(adjacency, values).flatten(),
                torch.tensor([0.0, 0.2, 0.0, 0.0], device=self.device),
            )
        )
        self.assertIs(graph.get_children(0), graph.adj_list[0])
        self.assertEqual(graph.get_parents(1), [0, 2])
        graph.add_edge(0, 1, 0.4)
        self.assertEqual(graph.count, 2)
        self.assertIsNot(adjacency, graph.to_sparse())
        self.assertEqual(graph.in_degree[1].item(), 2)
        graph.remove_edge(2, 1)
        self.assertEqual(graph.get_parents(1), [0])
        self.assertEqual(graph.count, 1)
        self.assertEqual(graph.get_descendants(0), {1})
        graph.remove_edge(0, 1)
        self.assertEqual(graph.to_sparse()._nnz(), 0)

    def test_duplicate_bulk_edges_and_atomic_validation(self) -> None:
        graph = v9.ScalableCausalGraph(3, self.device)
        graph.add_edges([0, 0, 0], [1, 1, 2], [0.2, 0.6, -0.4])
        self.assertEqual(graph.count, 2)
        self.assertAlmostEqual(graph.weights[0].item(), 0.6, places=6)
        self.assertEqual(graph.get_children(0), [1, 2])
        with self.assertRaises(IndexError):
            graph.add_edges([0, 99], [1, 2], [0.2, 0.4])
        self.assertAlmostEqual(graph.weights[0].item(), 0.6, places=6)

    def test_expert_signed_zero_sum_parents(self) -> None:
        expert = v9.ScalableExpert(0, "visual", 4, 4, self.device)
        expert.graph.add_edges([0, 2], [1, 1], [0.8, -0.8])
        expert.step(torch.tensor([0, 1, 2]), torch.tensor([1.0, 0.5, 1.0]))
        self.assertAlmostEqual(
            expert.values[1].item(), math.tanh(0.3 * math.tanh(0.5)), places=6
        )
        self.assertEqual(expert.values[3].item(), 0)
        self.assertIsNotNone(dict(expert.named_buffers()).get("values"))

    def test_batch_matches_independent_recurrent_runs(self) -> None:
        batched = self.model()
        singles = [self.model(), self.model(), self.model()]
        for model in [batched, *singles]:
            model.add_causal_edge("e0_n0", "e0_n1", 0.7)
            model.add_causal_edge("e0_n1", "e1_n0", 0.6)
            model.add_causal_edge("e1_n0", "e2_n0", -0.4)
        ids = [["e0_n0"], ["e1_n0"], ["e2_n0", "e2_n0"]]
        values = [[1.0], [-0.5], [0.3, 0.4]]
        for _ in range(5):
            batched.step_batch(ids, values)
            for lane, (single, lane_ids, lane_values) in enumerate(
                zip(singles, ids, values)
            ):
                single.step(lane_ids, lane_values)
                self.assertTrue(
                    torch.allclose(
                        batched._batch_values[lane], single._batch_values[0], atol=1e-6
                    )
                )
        self.assertTrue(
            torch.equal(batched.experts[0].values, batched._batch_values[0, :8])
        )

    def test_cross_links_sum_and_are_synchronous(self) -> None:
        model = self.model()
        model.add_causal_edge("e0_n0", "e1_n0", 0.8)
        model.add_causal_edge("e2_n0", "e1_n0", -0.3)
        model.add_causal_edge("e1_n0", "e2_n1", 0.5)
        model.step(["e0_n0", "e2_n0"], [1.0, 1.0])
        expected = math.tanh(0.1 * 0.5 * math.tanh(1.0))
        self.assertAlmostEqual(model.experts[1].values[0].item(), expected, places=6)
        self.assertEqual(model.experts[2].values[1].item(), 0.0)

    def test_batch_validation_does_not_mutate(self) -> None:
        model = self.model()
        model.step(["e0_n0"], [1.0])
        before = model._batch_values.clone()
        for ids, values, exception in (
            ([["unknown"]], [[1.0]], KeyError),
            ([["e0_n0"]], [[]], ValueError),
            ([["e0_n0"]], [[float("nan")]], ValueError),
        ):
            with self.assertRaises(exception):
                model.step_batch(ids, values)
            self.assertTrue(torch.equal(before, model._batch_values))
        self.assertEqual(model.step_batch([], []), [])

    def test_naming_capacity_and_state_reset(self) -> None:
        model = self.model()
        model.add_neuron("named", "visual", 0)
        self.assertNotIn("e0_n0", model.global_to_expert)
        model.step(["named"], [1.0])
        self.assertGreater(model.get_all_neurons()["named"], 0)
        model.reset_state()
        self.assertEqual(model.get_all_neurons()["named"], 0)
        for i in range(7):
            model.add_neuron(f"custom{i}", "visual", 0)
        with self.assertRaises(OverflowError):
            model.add_neuron("excess", "visual", 0)
        self.assertEqual(model.get_summary()["total_neurons"], 24)

    def test_fisher_is_mean_of_squared_sample_gradients(self) -> None:
        model = nn.Linear(1, 1, bias=False).to(self.device)
        with torch.no_grad():
            model.weight.zero_()
        samples = [
            (torch.tensor([[1.0]]), torch.tensor([[1.0]])),
            (torch.tensor([[1.0]]), torch.tensor([[-1.0]])),
        ]
        ewc = v9.EWCRegularizer(lambda_ewc=2.0, device=self.device)
        ewc.compute_fisher(
            model,
            samples,
            lambda m, sample: 0.5 * (m(sample[0]) - sample[1]).square().sum(),
        )
        self.assertAlmostEqual(ewc.fisher["weight"].item(), 1.0)
        self.assertEqual(ewc.penalty(model).item(), 0)
        with torch.no_grad():
            model.weight.fill_(0.5)
        penalty = ewc.penalty(model)
        self.assertAlmostEqual(penalty.item(), 0.5)
        penalty.backward()
        self.assertAlmostEqual(model.weight.grad.item(), 2.0)
        self.assertEqual(ewc.fisher["weight"].device, model.weight.device)

    def test_sat_against_exhaustive_truth_tables(self) -> None:
        verifier = v9.SATVerifier(device=self.device)
        rng = np.random.default_rng(2026)
        formulas = [[[1], [-1]], [[1, 1], [-1]], [[1, -1]], [[]], []]
        for _ in range(25):
            formulas.append(
                [
                    [
                        int(rng.choice([-1, 1])) * int(rng.integers(1, 5))
                        for _ in range(int(rng.integers(1, 5)))
                    ]
                    for _ in range(int(rng.integers(1, 12)))
                ]
            )
        for clauses in formulas:
            expected = any(
                all(
                    any(values[abs(lit) - 1] == (lit > 0) for lit in c) for c in clauses
                )
                for values in itertools.product((False, True), repeat=4)
            )
            result = verifier.solve_cnf(clauses, 4)
            self.assertEqual(result.status, "SAT" if expected else "UNSAT", clauses)
            if result.assignment is not None:
                values = result.assignment.cpu().tolist()
                self.assertTrue(
                    all(
                        any(values[abs(lit) - 1] == (1 if lit > 0 else -1) for lit in c)
                        for c in clauses
                    )
                )

    def test_sat_unknown_and_entailment(self) -> None:
        verifier = v9.SATVerifier(device=self.device, max_branches=1)
        self.assertEqual(verifier.solve_cnf([[1, 2], [-1, -2]], 2).status, "UNKNOWN")
        symbolic = v9.SymbolicReasoner()
        symbolic.add_fact("a")
        symbolic.add_rule("b", ["a"])
        symbolic.add_rule("c", ["absent"])
        sat = v9.SATVerifier(symbolic, self.device)
        self.assertIs(sat.verify_property("b")[0], True)
        self.assertIsNone(sat.verify_property("c")[0])
        self.assertIs(sat.verify_property("not_b")[0], False)
        symbolic.add_fact("not_b")
        self.assertIs(sat.check_consistency()[0], False)
        self.assertIsNone(sat.verify_property("b")[0])

    def test_signed_multihop_interval_contains_corner_simulations(self) -> None:
        graph = v9.ScalableCausalGraph(4, self.device)
        graph.add_edges([0, 1, 2], [2, 2, 3], [0.8, -0.6, -0.5])
        lower = torch.tensor([-0.5, -0.2, 0.0, 0.0], device=self.device)
        upper = torch.tensor([0.7, 0.9, 0.0, 0.0], device=self.device)
        verifier = v9.SATVerifier(device=self.device)
        lo, hi = verifier.bound_propagation(lower, upper, graph, steps=3)
        for x, y in itertools.product((-0.5, 0.7), (-0.2, 0.9)):
            values = torch.tensor([x, y, 0.0, 0.0], device=self.device)
            for _ in range(3):
                values = torch.where(
                    graph.in_degree > 0,
                    torch.tanh(
                        torch.sparse.mm(graph.to_sparse(), values[:, None])[:, 0]
                    ),
                    values,
                )
            self.assertTrue(bool(((values >= lo - 1e-6) & (values <= hi + 1e-6)).all()))

    def test_world_model_training_and_device(self) -> None:
        model = v9.WorldModel(15, 5, 8, self.device)
        state = torch.randn(4, 15, device=self.device)
        action = torch.arange(4, device=self.device)
        before = next(model.parameters()).detach().clone()
        metrics = model.train_step(state, action, state * 0.5)
        self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
        self.assertFalse(torch.equal(before, next(model.parameters())))
        self.assertEqual(
            model.predict_next(np.zeros(15, dtype=np.float32), 0).shape, (15,)
        )

    def test_embodiment_grid_and_physics(self) -> None:
        for env in (v9.GridWorldEnv(seed=3), v9.PhysicsSimEnv(seed=3)):
            model = v9.WorldModel(len(env.get_state()), env.n_actions, 8, self.device)
            loop = v9.EmbodimentLoop(env, model, self.model())
            result = loop.run_episode(2)
            self.assertEqual(result["steps"], 2)
            self.assertIsInstance(result["success"], bool)
            self.assertEqual(loop.get_stats()["buffer_size"], 2)
            self.assertEqual(loop.experience_buffer.maxlen, 1000)

    def test_arc_all_tests_counted_and_no_label_dependency(self) -> None:
        solver = v9.ARCTaskSolver(self.model())
        examples = [
            (np.array([[1, 2, 1], [2, 2, 1]]), np.array([[3, 4, 3], [4, 4, 3]]))
        ]
        prediction = solver.solve_task(examples, np.array([[2, 1, 2]]))
        np.testing.assert_array_equal(prediction, [[4, 3, 4]])
        task: v9.ARCTask = {
            "id": "fixture",
            "train": [
                {"input": [[1, 2, 1], [2, 2, 1]], "output": [[3, 4, 3], [4, 4, 3]]}
            ],
            "test": [
                {"input": [[2, 1, 2]], "output": [[4, 3, 4]]},
                {"input": [[1]], "output": [[9]]},
            ],
        }
        report = solver.evaluate([task])
        self.assertEqual(report["total"], 1)
        self.assertEqual(report["correct"], 0)
        self.assertEqual(report["test_total"], 2)
        self.assertEqual(report["test_correct"], 1)

    def test_memory_and_cpu_fallback(self) -> None:
        manager = v9.MemoryManager("cpu")
        manager.ensure_capacity(2)
        self.assertEqual(manager.get_memory_stats()["allocated_mb"], 0)
        self.assertIsNotNone(manager.checkpoint(100))
        if torch.cuda.is_available():
            with self.assertRaises(MemoryError):
                v9.MemoryManager("cuda").ensure_capacity(8000)
        graph = v9.ScalableCausalGraph(2, "cpu")
        graph.add_edge(0, 1)
        self.assertEqual(graph.to_sparse().device.type, "cpu")

    def test_module_eval_and_device_moves_include_graphs(self) -> None:
        model = self.model()
        model.add_causal_edge("e0_n0", "e0_n1", 0.5)
        model.add_causal_edge("e0_n0", "e1_n0", 0.5)
        model.step(["e0_n0"], [1.0])
        model.eval().to("cpu")
        self.assertFalse(model.training)
        self.assertEqual(model.cross_graph.to_sparse().device.type, "cpu")
        self.assertEqual(model.experts[0].graph.to_sparse().device.type, "cpu")
        self.assertEqual(model.memory_manager.device.type, "cpu")
        model.step(["e0_n0"], [1.0])
        self.assertGreater(model.experts[0].values[1].item(), 0)
        graph = v9.ScalableCausalGraph(2, self.device)
        graph.add_edge(0, 1)
        graph.to_sparse()
        graph.to("cpu")
        self.assertEqual(graph.to_sparse().device.type, "cpu")

    def test_full_scale_all_experts_have_real_tensor_state(self) -> None:
        model = v9.ScalableAGI(device=self.device)
        self.assertEqual(len(model.experts), 20)
        self.assertEqual(len(model.global_to_expert), 100_000)
        self.assertTrue(all(e.values.numel() == 5000 for e in model.experts))
        self.assertEqual(sum(e.embeddings.shape[0] for e in model.experts), 100_000)
        results = model.step_batch([[f"e{i}_n0" for i in range(20)]], [[1.0] * 20])
        self.assertTrue(all(r["active_count"] == 1 for r in results[0].values()))
        self.assertLess(
            model.memory_manager.get_memory_stats()["max_reserved_mb"], 8000
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
