"""Join time-aligned speech windows. The optional search never shifts a sample in time."""

import numpy as np


def choose_join(left, right, width, step=24):
    """Return (forward offset in samples, invert right) for two matching overlaps.

    The same codes can decode with opposite polarity in different contexts. Prefer
    the strongest absolute waveform correlation across a full ramp, then match
    polarity. Near silence there is no reliable phase to match. Keep the original
    boundary if either side is quiet there. Ties go to the earliest candidate.
    """
    # Running sums keep work linear even with a long ramp and many candidate positions.
    def sums(v):
        c = np.empty(len(v) + 1)
        c[0] = 0
        np.cumsum(v, dtype=np.float64, out=c[1:])
        return c[width::step] - c[:len(v) - width + 1:step]

    x, y = sums(left * left), sums(right * right)
    active = np.minimum(x, y) > width * 10 ** (-45 / 10)
    if not active[0]:
        return 0, False
    dot = sums(left * right)
    quality = np.divide(dot * dot, x * y, out=np.zeros_like(x), where=active)
    i = int(np.argmax(quality))
    return i * step, bool(dot[i] < 0)


class Crossfade:
    """Stitch decode windows by sample index. Hold the tail with its actual output polarity."""

    def __init__(self, chunk, context, width, search=0):
        # At most half a chunk for the ramp. A final tail following any prior
        # emission is at least 'context' samples long, even at an exact boundary.
        self.half = max(1, min(width, context, chunk // 2) // 2)
        width = 2 * self.half
        self.ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, width)))
        self.adaptive = search > 0
        self.extra = max(0, min(search, context - self.half, chunk - width))
        self.pending = None
        self.join_start = None  # ramp offset in the last emitted packet, absent on the first

    def push(self, audio, start, end, final):
        """Emit core [start, end) from this decode, including the previous join if any."""
        h = self.half
        stop = end if final else end - h
        save_to = end if final else end + h + self.extra
        if not 0 <= start <= stop <= save_to <= len(audio):
            raise ValueError("decoder window lacks core or future context")
        parts = []
        self.join_start = None
        if self.pending is not None:
            left = self.pending
            lo = start - h
            if lo < 0 or lo + len(left) > stop:
                raise ValueError("decoder window lacks room for the previous join")
            right = audio[lo:lo + len(left)]
            i, invert = choose_join(left, right, len(self.ramp)) if self.adaptive else (0, False)
            self.join_start = i
            if invert:
                # Invert the entire new window, including the tail used by the next join.
                audio = -audio
            start = lo + i + len(self.ramp)
            fade = left[i:i + len(self.ramp)] * (1.0 - self.ramp) + audio[lo + i:start] * self.ramp
            if i:
                parts.append(left[:i])
            parts.append(fade)
        self.pending = None if final else audio[stop:save_to].copy()
        parts.append(audio[start:stop])
        return np.concatenate(parts) if len(parts) > 1 else parts[0]
