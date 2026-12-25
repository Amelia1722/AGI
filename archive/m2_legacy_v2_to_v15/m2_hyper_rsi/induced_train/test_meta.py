import unittest
from dataclasses import asdict
from experiment_train import ROOT, step0
from arena import Arena
from induce import (
    Candidate,
    genome,
    compile_edit,
    features,
    validate,
    learn,
    infer,
    choose,
    pool,
    Evidence,
)


class Tests(unittest.TestCase):
    base: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Arena(ROOT, "azr").pool[-1]

    def test_preconditions(self) -> None:
        step0()

    def test_invalid_data(self) -> None:
        for v in (None, float("nan"), float("inf"), -1.0):
            row = asdict(Evidence(-45.0, 2, 3.0, False, 4.0))
            row["violation_mag"] = v
            with self.assertRaises(ValueError):
                validate(row)

    def test_reject_inconsistent(self) -> None:
        with self.assertRaises(ValueError):
            validate(asdict(Evidence(-45.0, 2, 3.0, True, 4.0)))

    def test_call_site(self) -> None:
        c = Candidate(genome(self.base).rank, "rng.randint(1, 4)")
        self.assertEqual(genome(compile_edit(self.base, c)), c)

    def test_corpus(self) -> None:
        c = genome(self.base)
        donor = Candidate("(dv[v], dc[v])", c.duration)
        batch = pool([c, donor])
        self.assertEqual(batch, pool([c, donor]))
        self.assertGreater(len(batch), 2)
        self.assertEqual(features(c), features(genome(compile_edit(self.base, c))))

    def test_tree(self) -> None:
        x = [frozenset(s) for s in ("a", "ab", "ac")]
        y = {0: 0.0, 1: 2.0, 2: -2.0}
        tree = learn(x, y)
        for i in y:
            self.assertEqual(infer(tree, x[i]), y[i])

    def test_control(self) -> None:
        x = [frozenset(s) for s in ("a", "b", "ab", "ac")]
        self.assertEqual(
            choose(x, {0: 0.0, 1: 3.0}, False), choose(x, {0: 0.0, 1: -3.0}, False)
        )

    def test_distinct(self) -> None:
        x = [frozenset(s) for s in ("a", "b", "ab", "ac")]
        for active in (True, False):
            self.assertEqual(choose(x, {0: 0.0, 1: 3.0, 3: 2.0}, active)[0], 2)
