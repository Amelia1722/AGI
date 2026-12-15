from __future__ import annotations
import unittest
import torch
from vm import N, K, initial, active, edit, execute, validate, render, update
from verify import scalar


class Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = torch.Generator().manual_seed(17)
        self.writer = initial(16, self.rng, True)
        self.noise = torch.rand((16, K, N + 5), generator=self.rng)
        self.credit = torch.zeros(16, 8)

    def test_edit_itself(self) -> None:
        out, _, idx = edit(self.writer, self.writer, self.credit, self.noise)
        self.assertTrue(torch.equal(idx, self.noise[:, :, N + 4].argmax(1)))
        self.assertTrue(torch.all((out != self.writer).any(2).sum(1) == 1))
        for row in out.tolist():
            validate(row)

    def test_visible_only(self) -> None:
        self.assertTrue(torch.all(active(self.writer).sum(1) == 1))

    def test_input_purity(self) -> None:
        old = self.writer.clone()
        edit(self.writer, self.writer, self.credit, self.noise)
        self.assertTrue(torch.equal(old, self.writer))

    def test_next_generation(self) -> None:
        next_gen, _, _ = edit(self.writer, self.writer, self.credit, self.noise)
        a, _, _ = edit(next_gen, next_gen, self.credit, self.noise)
        b, _, _ = edit(self.writer, next_gen, self.credit, self.noise)
        self.assertFalse(torch.equal(a, b))

    def test_bad_edge(self) -> None:
        code = self.writer[0].tolist()
        code[0][1] = 8
        with self.assertRaises(ValueError):
            render(code)

    def test_bad_op(self) -> None:
        code = self.writer[0].tolist()
        code[-1][0] = 8
        with self.assertRaises(ValueError):
            validate(code)

    def test_independent_scalar(self) -> None:
        code, _, _ = edit(self.writer, self.writer, self.credit, self.noise)
        x = torch.randn((16, 8, 7), generator=self.rng)
        results = execute(code, x)
        for i, g in enumerate(code.tolist()):
            for k in range(7):
                self.assertAlmostEqual(
                    results[i, k].item(), scalar(g, x[i, :, k].tolist()), places=5
                )

    def test_history(self) -> None:
        out = update(self.credit, torch.arange(16) % 8, torch.ones(16))
        self.assertTrue(torch.all(out.sum(1) > 0))
        self.assertEqual(self.credit.sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
