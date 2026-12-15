import math

import pytest
import torch

import selector_cpu as s


def test_paired_statistics() -> None:
    x = torch.tensor([12., -2., -3., 0., 1., 2., 3., 5.])
    d = x.expand(4, s.L, 1, 8)
    genes = torch.zeros(4, s.L, 4)
    arms = ("self", "mean", "median", "lower")
    verdict = s.judge(d, genes, arms)
    torch.testing.assert_close(verdict[0], verdict[1])
    assert verdict[2, 0, 0] == 1.5
    torch.testing.assert_close(verdict[3, 0, 0], x.mean() - x.std() / math.sqrt(8))
    torch.testing.assert_close(verdict, s.judge(d.flip(-1), genes, arms))
    genes[0, :, 0] = 3
    assert bool((s.judge(d, genes, arms)[0] < 0).all())
    assert bool((s.judge(d, genes.flip(-1), arms)[0] > 0).all())
    with pytest.raises(ValueError):
        s.judge(d * float("nan"), genes, arms)


def test_common_random_and_blind_selection() -> None:
    torch.set_num_threads(2)
    scores = torch.randn((2401, 8), generator=s.e.rng(230))
    s.check(scores)
    genes = torch.zeros(2, s.L, 4)
    args = (genes, ("self", "mean"), 319, slice(4))
    states, signals = s.improve(scores, *args)
    assert torch.equal(states[:, 0], states[:, 1])
    assert torch.equal(signals[:, 0], signals[:, 1])
    scores[:, 4:] *= -100
    second, other = s.improve(scores, *args)
    assert torch.equal(states, second)
    assert torch.equal(signals, other)
