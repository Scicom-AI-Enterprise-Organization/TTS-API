"""The two small decoder losses: zero where they should be, up for the fault they target, finite gradients. CPU only."""
import pytest

torch = pytest.importorskip('torch')
from finetune.decoder.guard import SR, HighBandGuard, ShortErrors


def voice(sec=1.0, f0=200):
    t = torch.arange(int(SR * sec)) / SR
    k = torch.arange(1, 50)
    amp = 0.1 / k.float() ** 0.7
    return t, (amp[:, None] * torch.sin(2 * torch.pi * f0 * k[:, None] * t + k[:, None] ** 2)).sum(0)[None]


def run(f, y, *a, **k):
    y = y.clone().requires_grad_(True)
    v = f(y, *a, **k)
    v.backward()
    assert torch.isfinite(v) and torch.isfinite(y.grad).all()
    return float(v.detach())


def at(t, a, b):
    return ((t >= a) & (t < b)).float()


def test_guard_free_changes():
    t, x = voice()
    g = HighBandGuard('cpu')
    assert run(g, x, x) < 1e-6 and run(g, x * 0, x * 0) == 0 and run(g, x * 1.05, x) < 1e-6
    assert run(g, x + 0.1 * torch.sin(2 * torch.pi * 300 * t), x) < 1e-5            # below 4 kHz is free


def test_guard_sees_noise_and_dulling():
    t, x = voice()
    g = HighBandGuard('cpu')
    torch.manual_seed(0)
    n = torch.randn_like(x) * at(t, .4, .5)
    assert run(g, x + 0.02 * n, x) > run(g, x + 0.005 * n, x) > 1e-4
    X = torch.fft.rfft(x)
    X[:, 4000:] *= 0.5
    assert run(g, torch.fft.irfft(X, x.shape[1]), x) > 0.05


def test_guard_can_start_lower():
    t, x = voice()
    g, h = HighBandGuard('cpu'), HighBandGuard('cpu', lo=1000)
    y = x + 0.02 * torch.sin(2 * torch.pi * 2100 * t)
    assert run(h, x, x) < 1e-6 and run(g, y, x) < 1e-5 and run(h, y, x) > 1e-3


def test_guard_keep_mask():
    t, x = voice()
    g = HighBandGuard('cpu')
    bad = x * (1 - at(t, .4, .5))
    keep = at(t, .3, .6)[None] == 0
    assert run(g, bad, x) > 0.1 and run(g, bad, x, keep=keep) < 1e-3
    assert run(g, bad, x, keep=keep & False) == 0


def test_errors_zero_inside_the_margins():
    t, x = voice()
    e = ShortErrors('cpu')
    assert run(e, x, x) == 0 and run(e, x * 0, x * 0) == 0
    assert run(e, x * 10 ** (-3 / 20), x) == 0 and run(e, x * 10 ** (5 / 20), x) == 0


@pytest.mark.parametrize('ms', [15, 30, 100])
def test_errors_see_a_dropout_and_pull_it_up(ms):
    t, x = voice()
    e = ShortErrors('cpu')
    y = (x * (1 - 0.95 * at(t, .4, .4 + ms / 1000))).requires_grad_(True)
    v = e(y, x)
    v.backward()
    assert v > 0.02
    s = slice(int(.4 * SR), int((.4 + ms / 1000) * SR))
    assert float((y.grad[:, s] * x[:, s]).sum()) < 0                                # a step against the gradient adds the speech back


def test_errors_see_a_burst():
    t, x = voice()
    torch.manual_seed(0)
    assert run(ShortErrors('cpu'), x + torch.randn_like(x) * at(t, .4, .43), x) > 0.02


def test_rows_do_not_leak():
    t, x = voice()
    bad = x * (1 - at(t, .4, .5))
    for f in (HighBandGuard('cpu'), ShortErrors('cpu')):
        a, b = float(f(bad, x)), float(f(torch.cat([bad, x * 0]), torch.cat([x, x * 0])))
        assert abs(b - a / 2) < 1e-5


def test_trusted_leaves_out_the_dropout():
    t, x = voice()
    ok = ShortErrors('cpu').trusted(x * (1 - at(t, .4, .45)), x)[0]
    assert not ok[int(.38 * SR):int(.47 * SR)].any() and ok[:int(.3 * SR)].all() and ok[int(.56 * SR):].all()
