"""Stream gain transitions on the actual sample boundaries produced by Crossfade."""
import numpy as np
import pytest

from app.crossfade import Crossfade
from app.loudness import StreamNormalizer


def normalizer(**overrides):
    settings = dict(target_db=-16, max_gain_db=12, slew_db=1, lock_samples=24000)
    return StreamNormalizer(**{**settings, **overrides})


@pytest.mark.parametrize('opening,body,direction', [(.08, .22, -1), (.25, .03, 1)])
def test_gain_slews_in_both_directions_without_a_step(opening, body, direction):
    j = Crossfade(17760, 4800, 288)
    norm = normalizer()
    a = j.push(np.full(22560, opening), 0, 17760, False)
    first = norm.process(a, j.join_start, j.ramp)
    old = norm.gain_db
    assert len(first) == 17616
    np.testing.assert_allclose(first, 10 ** (-16 / 20))

    # Constant waveform through the join. Only the rest of the packet shifts the estimate.
    b = np.full(4800 + 35520, body)
    b[:5200] = opening
    packet = j.push(b, 4800, len(b), True)
    second = norm.process(packet, j.join_start, j.ramp)
    assert norm.gain_db == pytest.approx(old + direction)
    assert len(first) + len(second) == 17760 + 35520
    assert second[0] == pytest.approx(first[-1])
    assert second[287] == pytest.approx(second[288])
    assert np.all(direction * np.diff(second[:288]) >= 0)
    assert max(abs(np.diff(second[:288]))) < abs(second[287] - first[-1]) * .006
    np.testing.assert_array_equal(second[288:], packet[288:] * (10 ** (norm.gain_db / 20)))


def test_gain_follows_forward_search_and_keeps_the_prefix_at_the_old_gain():
    j = Crossfade(6000, 4800, 288, search=2400)
    norm = normalizer()
    wave = np.random.default_rng(312).uniform(-.12, .12, 12000)
    first = j.push(wave[:10800], 0, 6000, False)
    norm.process(first, j.join_start, j.ramp)
    old = 10 ** (norm.gain_db / 20)
    right = -wave[1200:].copy()
    right[4800:5000] = .1
    right[8000:] = .32
    raw = j.push(right, 4800, len(right), True)
    before = raw.copy()
    out = norm.process(raw, j.join_start, j.ramp)
    i = j.join_start
    assert i > 0
    new = 10 ** (norm.gain_db / 20)
    assert old > new
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(out[:i + 1], raw[:i + 1] * old)
    np.testing.assert_array_equal(out[i + 287:], raw[i + 287:] * new)
    np.testing.assert_allclose(out[i:i + 288], raw[i:i + 288] * (old + j.ramp * (new - old)))


def test_first_estimate_after_silence_ramps_from_unity():
    norm = normalizer()
    r = Crossfade(480, 480, 288).ramp
    silence = np.full(480, .001)
    np.testing.assert_array_equal(norm.process(silence, None, r), silence)
    assert norm.gain_db is None
    y = np.full(480, .06)
    out = norm.process(y, 0, r)
    assert out[0] == y[0]
    assert out[-1] == pytest.approx(10 ** (-16 / 20))
    assert norm.own[1] == 480


def test_carry_uses_history_once_and_measures_whole_raw_turn_after_lock():
    seed = (.02 ** 2 * 100, 100, .02)
    norm = normalizer(seed=seed, lock_samples=150)
    r = Crossfade(480, 480, 288).ramp
    norm.process(np.full(480, .1), None, r)
    first_db = -16 - 10 * np.log10((seed[0] + .1 ** 2 * 480) / 580)
    assert norm.gain_db == pytest.approx(first_db)
    second = np.full(480, .35)
    np.testing.assert_allclose(norm.process(second, 0, r), second * 10 ** (first_db / 20))
    assert norm.gain_db == pytest.approx(first_db)
    assert norm.own == pytest.approx((480 * (.1 ** 2 + .35 ** 2), 960, .35))


@pytest.mark.parametrize('lock', [1, 24000])
def test_limiter_uses_the_actual_ramped_or_locked_gain(lock):
    norm = normalizer(lock_samples=lock)
    r = Crossfade(480, 480, 288).ramp
    norm.process(np.full(960, .02), None, r)
    start = 10 ** (norm.gain_db / 20)
    x = np.tile([.1, -.1, .24, -.24, .9, -.9], 160)
    out = norm.process(x, 0, r)
    end = 10 ** (norm.gain_db / 20)
    gain = np.r_[start * (1 - r) + end * r, np.full(len(x) - len(r), end)]
    z = x * gain
    expected = np.where(abs(z) > .85, np.sign(z) * (.85 + .15 * np.tanh((abs(z) - .85) / .15)), z)
    np.testing.assert_allclose(out, expected)
    assert np.isfinite(out).all() and np.abs(out).max() <= 1.0
