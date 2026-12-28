"""Offline triage and local A/B edits for mono PCM16 TTS takes.

Install numpy, soundfile and praat-parselmouth. Scan first, listen, then select
a time inside each candidate to audition. Never bulk-apply these heuristics:
a genuine question rise or creaky voice can also trigger them.

    python bench/voice_repair.py takes/*.wav > candidates.jsonl
    python bench/voice_repair.py take.wav --at 4.72 6.95 --output audition.wav
"""
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import parselmouth
import soundfile as sf


@dataclass(frozen=True)
class Event:
    kind: str
    start: float
    end: float
    rise_st: float
    mean_strength: float


def scan(x, sr):
    """Return candidates and the 5 ms pitch track. Strength is periodicity."""
    pitch = parselmouth.Sound(x, sr).to_pitch(.005, 110, 410)
    t = pitch.xs()
    f = pitch.selected_array['frequency']
    strength = pitch.selected_array['strength']
    events = []
    edges = np.flatnonzero(np.diff(np.r_[False, f > 0, False]))
    for a, b in edges.reshape(-1, 2):
        if b - a < 24:
            continue
        # Look for a sustained late swoop ending at a pause. Ignore octave
        # tracking steps, including steps caused by alternating weak pulses.
        lo = max(a, b - 32)
        i = lo + np.argmin(f[lo:b - 9])
        st = 12 * np.log2(f[i:b] / f[i])
        rise = np.median(st[-3:])
        pause = not f[b:b + 16].any()
        if pause and rise >= 8 and np.max(np.abs(np.diff(st))) < 2.5:
            events.append(Event('rise', t[i], t[b-1], rise, strength[i:b].mean()))
            b = i

        # A weakly periodic vowel following a stable voiced onset. Exclude
        # isolated consonants, sudden pitch steps and low-energy tails.
        for j in range(a + 8, b - 13):
            k = j + 14
            if (strength[j-8:j].mean() < .92 or strength[j:k].mean() > .86
                    or np.max(np.abs(np.diff(12*np.log2(f[j-1:k])))) > 1.6):
                continue
            segment = x[round(t[j]*sr):round(t[k-1]*sr)]
            if np.mean(segment**2) < .001:
                continue
            events.append(Event('rough', t[j], t[min(b-1, k+7)], 0., strength[j:k].mean()))
            break
    return sorted(events, key=lambda event: event.start), t, f


def edit(x, sr, t, f, event):
    """Change only the selected interval, using local pitch cycles as a clock."""
    start, end = event.start, event.end
    left = max(0, round((start - .024) * sr))
    right = min(len(x), round((end + .024) * sr))
    time = np.arange(left, right) / sr
    inside = (t >= start) & (t <= end)
    hz = np.interp(time, t[inside], f[inside])
    phase = np.cumsum(hz) / sr
    source = x[left:right]

    def sample(at):
        return np.interp(at, phase, source)

    if event.kind == 'rough':
        # Keep the original attack and most of the direct waveform. The two
        # neighbouring cycles reinforce periodic energy without a fixed comb.
        wet = .5 * source + .25 * (sample(phase - 1) + sample(phase + 1))
        fade = .012
    else:
        # Reduce excess lift above three semitones. Crossfade between the
        # nearest two source cycles so that the syllable duration stays fixed.
        knee = hz[0] * 2**(3/12)
        excess = np.where((time >= start) & (time < end), np.maximum(hz - knee, 0), 0)
        lag = np.cumsum(excess) / sr
        # Land on a whole cycle at the boundary to avoid a pitch jump back
        # to the unedited signal during the final crossfade.
        if lag[-1] < 1:
            return
        lag *= round(.65 * lag[-1]) / lag[-1]
        frac = lag % 1
        wet = (1-frac)*sample(phase-frac) + frac*sample(phase+1-frac)
        fade = .004
    weight = np.clip(np.minimum(time-start, end-time) / fade, 0, 1)
    weight = .5 - .5*np.cos(np.pi*weight)
    x[left:right] += weight * (wet - source)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', nargs='+', type=Path)
    p.add_argument('--at', nargs='+', type=float)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if bool(args.at) != bool(args.output) or (args.output and len(args.paths) != 1):
        p.error('supply one input, --at and --output together for an edit')
    for path in args.paths:
        with sf.SoundFile(path) as src:
            if src.channels != 1 or src.subtype != 'PCM_16':
                p.error(f'{path} needs mono PCM16')
            x, sr = src.read(), src.samplerate
        events, t, f = scan(x, sr)
        for event in events:
            print(json.dumps(dict(path=str(path), **asdict(event))))
        if args.output:
            selected = set()
            for when in args.at:
                matches = [e for e in events if e.start <= when <= e.end]
                if len(matches) != 1:
                    p.error(f'expected one candidate at {when}, got {len(matches)}')
                selected.add(matches[0])
            for event in sorted(selected, key=lambda e: e.start):
                edit(x, sr, t, f, event)
            with args.output.open('xb') as out:
                sf.write(out, np.rint(x*32768).astype(np.int16), sr, format='WAV')


if __name__ == '__main__':
    main()
