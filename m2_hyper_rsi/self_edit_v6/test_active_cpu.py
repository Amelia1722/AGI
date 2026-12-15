from collections import Counter

import torch

import active_cpu as a


def test_blind_world_and_weights() -> None:
    torch.set_num_threads(2)
    a.check()
    for i in range(4):
        x = torch.randn((2401, 4), generator=a.e.rng(32))
        ids = torch.full((5, 4), i)
        rules = a.e.grid()[:5]
        y, p, m = a.path(x, rules, ids, 33, Counter())
        x[:, i] *= -2
        z, q, n = a.path(x, rules, ids, 33, Counter())
        assert torch.equal(p, q) and torch.equal(m, n)
        torch.testing.assert_close(z, -2*y)


def test_uniform_policy_and_partition_isolation() -> None:
    torch.set_num_threads(2)
    scores = torch.randn((2401, 8), generator=a.e.rng(81))
    genes = torch.zeros((3, a.L, 4))
    args = genes, ("learned", "uniform", "uncorrected"), 831, slice(4)
    states, traces = a.improve(scores, *args)
    assert torch.equal(states[:, 0], states[:, 1])
    assert torch.equal(states[:, 0], states[:, 2])
    assert bool((traces[..., 4, :] == 1).all())
    scores[:, 4:] *= -10
    repeat, repeated = a.improve(scores, *args)
    assert torch.equal(states, repeat) and torch.equal(traces, repeated)


def test_full_control_matches_existing_draws() -> None:
    scores = torch.randn((2401, 8), generator=a.e.rng(342))
    rules = a.e.grid()[::200]
    ids = torch.full((len(rules), 4), -1)
    y, _, _ = a.path(scores[:, :4], rules, ids, 101, Counter())
    target = a.e.solve(scores, rules, 4, 101, slice(4), slice(4))[0]
    torch.testing.assert_close(y.mean(1), target)
