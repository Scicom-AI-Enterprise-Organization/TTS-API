"""Offline voice checks. Run with numpy, soundfile and praat-parselmouth."""
import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("parselmouth") and find_spec("soundfile"):
    from bench.voice_repair import edit, scan


@unittest.skipUnless(find_spec("parselmouth") and find_spec("soundfile"), "optional audio tools")
class TestVoiceRepair(unittest.TestCase):
    sr = 24000

    def setUp(self):
        self.t = np.arange(self.sr) / self.sr

    def tone(self, hz):
        return .3 * np.sin(2 * np.pi * np.cumsum(hz) / self.sr)

    def test_silence_and_flat_voice(self):
        for x in (np.zeros(self.sr), self.tone(np.full(self.sr, 220.))):
            self.assertEqual(scan(x, self.sr)[0], [])

    def test_rise(self):
        hz = np.interp(self.t, [0, .55, .69], [155, 155, 315])
        x = self.tone(hz)
        x[self.t >= .70] = 0
        events, t, f = scan(x, self.sr)
        event, = [e for e in events if e.kind == 'rise']
        original = x.copy()
        edit(x, self.sr, t, f, event)
        outside = (self.t < event.start) | (self.t > event.end)
        np.testing.assert_array_equal(original[outside], x[outside])
        _, _, after = scan(x, self.sr)
        self.assertLess(after.max(), f.max() * .90)

    def test_rough_segment(self):
        clean = self.tone(np.full(self.sr, 200.))
        x = clean.copy()
        noisy = (self.t > .5) & (self.t < .63)
        x[noisy] += np.random.default_rng(1).normal(0, .12, noisy.sum())
        events, t, f = scan(x, self.sr)
        event, = [e for e in events if e.kind == 'rough']
        original = x.copy()
        edit(x, self.sr, t, f, event)
        changed = (self.t >= event.start) & (self.t <= event.end)
        np.testing.assert_array_equal(original[~changed], x[~changed])
        self.assertLess(np.linalg.norm(x-clean), np.linalg.norm(original-clean))
        self.assertLessEqual(np.max(np.abs(x)), np.max(np.abs(original)))


if __name__ == '__main__':
    unittest.main()
