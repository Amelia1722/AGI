import unittest
import torch
import experiment as e
from prediction import forecast, predict
from live_v6 import compile_policy
from bridge import Train


class TestPolicy(unittest.TestCase):
    def test_indices(self) -> None:
        self.assertTrue(torch.equal(e.index(e.grid()), torch.arange(2401)))

    def test_residual(self) -> None:
        x = torch.randn(1, 8, 20)
        y = e.residual(torch.tensor([[0, 0, 0, 0], [3, 0, 0, 0]]), x)
        self.assertTrue(bool((y[0] == 0).all() and (y[1] == 0.5).all()))

    def test_additive(self) -> None:
        p = e.grid()
        score = p[:, 0].float() - p[:, 2].float()
        a = forecast(p, score)
        torch.testing.assert_close(
            predict(p, a), score / score.std(), atol=0.0001, rtol=0.0001
        )

    def test_pair(self) -> None:
        p = e.grid()[:16]
        old = p.clone()
        n = e.noise(16, 2, e.rng(3))
        q = e.propose(p.repeat(2, 1), p.repeat(2, 1), torch.zeros(32, 4), n)
        self.assertTrue(torch.equal(q[:16], q[16:]) and torch.equal(p, old))
        self.assertLessEqual(int(q.abs().max()), 3)

    def test_memory(self) -> None:
        x = torch.zeros(1, 4)
        m = e.update(x, x, torch.ones_like(x), torch.tensor([-1.0]))
        self.assertTrue(bool((m < 0).all()))

    def test_no_test_leak(self) -> None:
        s = torch.randn(2401, 8, generator=e.rng(7))
        w = e.grid()[:7]
        a = e.solve(s, w, 4, 3, slice(4), slice(4, 8))
        s[:, 4:] += 100
        b = e.solve(s, w, 4, 3, slice(4), slice(4, 8))
        self.assertTrue(torch.equal(a[1], b[1]))
        torch.testing.assert_close(a[0] + 100, b[0])

    def test_reject(self) -> None:
        with self.assertRaises(ValueError):
            compile_policy(Train("causal"), [0, 1, 2, 4])

    def test_compile(self) -> None:
        compile(compile_policy(Train("causal"), [3, 0, 0, 0]), "policy", "exec")
