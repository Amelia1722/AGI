import torch

import horizon_cpu as h


def test_restart_and_wiring() -> None:
    torch.set_num_threads(2)
    scores = torch.randn((2401, 8), generator=h.e.rng(702))
    rules = h.e.grid()[::200][:h.L]
    editors = rules[None, None].repeat(1, 3, 1, 1)
    initial = torch.randint(-2, 3, (h.P, 4), generator=h.e.rng(23))
    fit, test = slice(4), slice(4, 8)
    args = editors, initial, (1, 3, 6), 89, fit, test
    curve, states = h.segments(scores, *args)
    assert torch.equal(states[0, 0, 0], states[0, 0, 1])
    assert torch.equal(states[:3, 0, 1], states[:3, 0, 2])
    assert torch.equal(states[3, 0, 0], states[3, 0, 1])
    noise = h.e.rng(91)
    p = initial.repeat(h.L, 1)
    for i in range(h.H):
        q = h.e.propose(rules.repeat_interleave(h.P, 0), p, p.float()*0, h.e.noise(h.P, h.L, noise))
        a, b = h.e.solve(scores, torch.cat((p, q)), h.S, 99+i, fit, fit)[0].chunk(2)
        expected = torch.where((b-a > h.EPS)[:, None], q, p)
        assert torch.equal(expected, states[i, 0, 0].reshape(-1, 4))
    scores[:, 4:] += 7
    changed, repeat = h.segments(scores, *args)
    assert torch.equal(states, repeat)
    torch.testing.assert_close(changed, curve+7)


def test_retention_includes_temporary_regression() -> None:
    x = torch.zeros(h.H+1, len(h.ARMS), h.L, h.P)
    x[1, 2, 0, 0] = -1
    x[-1] = 1
    stats = h.summarize([{"curve": x.tolist()}])
    assert stats["h6"]["retained"] == h.L*h.P-1
    assert stats["h1"]["retained"] == h.L*h.P
    assert stats["h6"]["final"] == stats["h1"]["final"] == 1
