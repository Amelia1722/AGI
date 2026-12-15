import unittest
import torch
from trial import hosts, offspring
from vm import validate, active
from verify import compare
from radius import Radius
from bounded import Bounded
from score import Judge
from report import audit


class Tests(unittest.TestCase):
    def test_matching(self) -> None:
        p, n = hosts(32, 1, "cpu")
        c, k = offspring(p[:1].repeat(2, 1, 1), p, n)
        self.assertTrue(torch.equal(c[0], c[1]) and torch.equal(k[0], k[1]))

    def test_causal_effect(self) -> None:
        p, n = hosts(32, 2, "cpu")
        p[1, -1] = torch.tensor([6, 4, 4])
        _, k = offspring(p[:2], p, n)
        self.assertGreater(int((k[0] != k[1]).sum()), 0)

    def test_edit(self) -> None:
        p, n = hosts(32, 3, "cpu")
        before = p.clone()
        c, _ = offspring(p[:1], p, n)
        mask = (c[0] != p).any(-1)
        self.assertTrue(torch.equal(before, p))
        self.assertTrue(bool((mask.sum(1) == 1).all()))
        self.assertFalse(bool((mask & ~active(p)).any()))
        for g in c[0].tolist():
            validate(g)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            validate([[0, 8, 0]] * 5)

    def test_flip(self) -> None:
        self.assertEqual(
            compare([1.0] * 12, [0.0] * 12)["paired_sign_flip_p"], 2 / 4096
        )

    def test_chain(self) -> None:
        with self.assertRaises(ValueError):
            audit([{"programs": [[]], "trace": []}])

    def test_radius(self) -> None:
        p, _ = hosts(32, 5, "cpu")
        for d in ("causal", "sym"):
            j = Radius.__new__(Radius)
            j.d = d
            j.base = torch.ones(8)
            j.scale = torch.ones(8) * 10
            x = torch.rand((1, 8, 48), generator=torch.Generator().manual_seed(10))
            j.x = x
            j.labels = torch.ones((2, 48))
            j.reference = torch.zeros(8)
            j.radii = torch.tensor([6.0, 0.15])
            actual = j.score(p.repeat(2, 1, 1))
            torch.testing.assert_close(actual[:32], Judge.score(j, p))
            if d == "causal":
                b = Bounded.__new__(Bounded)
                b.__dict__.update(j.__dict__)
                torch.testing.assert_close(actual[32:], b.score(p))
