"""Per-request loudness for the crossfade stitcher. All measurements use the raw audio."""

import numpy as np


class StreamNormalizer:
    KNEE = 0.85
    DRIVE = 1.4

    def __init__(self, *, target_db, max_gain_db, slew_db, lock_samples, seed=(0.0, 0, 0.0)):
        self.target_db = target_db
        self.max_gain_db = max_gain_db
        self.slew_db = slew_db
        self.lock_samples = lock_samples
        self.sq, self.n, self.peak = seed
        self.gain_db = None
        # Only this turn's measurements go back into interleave history. Keep
        # collecting them after the estimate locks, without counting the seed twice.
        self.own = (0.0, 0, 0.0)

    def _measure(self, y):
        active = y[np.abs(y) > 10 ** (-50 / 20)]
        count = len(active)
        if count:
            sq = float(np.sum(active.astype(np.float64) ** 2))
            peak = float(np.abs(active).max())
            total, n, high = self.own
            self.own = total + sq, n + count, max(high, peak)

        if self.gain_db is not None and self.n >= self.lock_samples:
            return
        if count:
            self.sq += sq
            self.n += count
            self.peak = max(self.peak, peak)
        if not self.n:
            return
        rms_db = 10 * np.log10(self.sq / self.n)
        want = float(np.clip(self.target_db - rms_db, -self.max_gain_db, self.max_gain_db))
        # This limits the target. During slew and after lock, peaks can still
        # exceed DRIVE, so the final soft knee applies to every packet.
        if self.peak > 0:
            want = min(want, 20 * np.log10(self.DRIVE / self.peak))
        if self.gain_db is None:
            self.gain_db = want
        else:
            self.gain_db += float(np.clip(want - self.gain_db, -self.slew_db, self.slew_db))

    def process(self, y, join_start, ramp):
        """Apply gain, changing it over the same samples as the waveform blend.

        The first packet has no join and takes its estimate immediately. A packet
        below the measurement gate with no estimate yet plays at unity.
        """
        previous = self.gain_db if self.gain_db is not None else 0.0
        self._measure(y)
        if self.gain_db is None:
            return y
        gain = 10 ** (self.gain_db / 20)
        scaled = y * gain
        if join_start is not None and previous != self.gain_db:
            old_gain = 10 ** (previous / 20)
            # A forward search can leave an unblended tail of the old window
            # at the start of this packet. Keep its gain until the actual join.
            scaled[:join_start] = y[:join_start] * old_gain
            fade = slice(join_start, join_start + len(ramp))
            scaled[fade] = y[fade] * (old_gain * (1.0 - ramp) + gain * ramp)

        over = np.abs(scaled) > self.KNEE
        if np.any(over):
            headroom = 1.0 - self.KNEE
            scaled = np.where(
                over,
                np.sign(scaled) * (self.KNEE + headroom * np.tanh((np.abs(scaled) - self.KNEE) / headroom)),
                scaled,
            )
        return scaled
