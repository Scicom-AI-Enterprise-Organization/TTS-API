"""Exercise the streaming decoder's sample boundaries without a model or GPU."""
import numpy as np
import pytest

from app.crossfade import Crossfade, choose_join


def simulate(signal, chunk, ctx, search, delta, signs=(1,), growth=2):
    # A context-sensitive mock decoder. Its output for each window is known,
    # including the parts that will be discarded. Positions below are samples.
    join = Crossfade(chunk, ctx, 288, search)
    start = 0
    size = chunk
    emitted, windows = [], []

    def push(end, final):
        lo = max(0, start - ctx)
        hi = end if final else end + ctx
        windows.append((lo, hi))
        audio = signal[lo:hi] * signs[(len(windows) - 1) % len(signs)]
        emitted.append(join.push(audio, start - lo, end - lo, final).copy())
        audio.fill(np.nan)  # storage may be reused immediately by the next decode

    for have in range(delta, len(signal) + delta, delta):
        while start + size + ctx <= min(have, len(signal)):
            push(start + size, False)
            start += size
            size *= growth
    push(len(signal), True)
    return np.concatenate(emitted), list(map(len, emitted)), windows


def test_default_is_the_original_fixed_ramp_even_for_inverted_audio():
    wave = np.random.default_rng(9).standard_normal(18000).astype('f')
    y, lengths, _ = simulate(wave, 12000, 4800, 0, 480, signs=(1, -1))
    r = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, 288)))
    w = wave[12000 - 144:12000 + 144]
    expected = np.r_[wave[:11856], w * (1 - r) - w * r, -wave[12144:]]
    np.testing.assert_array_equal(y, expected)
    assert lengths == [11856, 6144]


@pytest.mark.parametrize('chunk,ctx', [(37 * 480, 4800), (960, 480), (480, 480), (1440, 2400)])
@pytest.mark.parametrize('growth', [1, 2])
def test_carried_polarity_preserves_samples_packet_sizes_and_first_decode(chunk, ctx, growth):
    # End exactly one context beyond a boundary, the shortest possible final flush.
    n = chunk * (1 + growth + growth ** 2) + ctx
    t = np.arange(n) / 24000
    wave = (0.2 * np.sin(2 * np.pi * 175 * t)).astype('f')
    _, lengths, windows = simulate(wave, chunk, ctx, 0, 480, growth=growth)
    for delta in (480, 1920, n):
        y, got, decodes = simulate(wave, chunk, ctx, 2400, delta, signs=(1, -1, -1, 1), growth=growth)
        assert got == lengths and decodes == windows and decodes[0] == (0, chunk + ctx)
        np.testing.assert_allclose(y, wave, atol=1e-7)


def test_forward_search_never_shifts_audio_or_repeats_samples():
    wave = np.random.default_rng(12).uniform(-.25, .25, 12000)
    j = Crossfade(6000, 4800, 288, 2400)
    a = j.push(wave[:10800], 0, 6000, False)
    right = -wave[1200:].copy()
    right[4800:4800 + 192] = .5
    b = j.push(right, 4800, len(right), True)
    np.testing.assert_allclose(np.r_[a, b], wave, atol=1e-7)


def test_no_sign_or_position_change_below_gate():
    a = np.full(2688, 0.004)
    a[300:] = 0.2
    assert choose_join(a, -a, 288) == (0, False)
    assert choose_join(np.zeros_like(a), a, 288) == (0, False)
    assert choose_join(-a * 10, a * 10, 288) == (0, True)


def test_short_utterance_and_missing_context():
    wave = np.arange(480, dtype='f')
    j = Crossfade(480, 480, 288, 2400)
    np.testing.assert_array_equal(j.push(wave, 0, 480, True), wave)
    with pytest.raises(ValueError):
        j.push(wave, 0, 480, False)
