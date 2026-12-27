"""Two losses that touch little, for a decoder that already sounds right most of the time.

  HighBandGuard   holds 4 to 10 kHz to what a FROZEN decoder writes for the same codes. Every fine-tune so far lost the
                  released decoder's harmonics up there. Proposed and first written by Codex (2026-12-28).
                  With `lo=4000` alone the loss moved to 1 to 4 kHz (0.5 dB shallower harmonics), hence `lo`.
  ShortErrors     looks at the level of the recording in three bands, on 12 and 32 ms windows, and charges only the worst
                  5 % of the frames, and only what is more than 4 dB short or 6 dB over: dropouts and bursts.

    guard(y, released, keep)     zero at y == released; a gain within 10 % and anything below 4 kHz are free
    errors(y, recording)         zero while the levels stay inside the margins

`trusted(released, recording)` marks the samples where the frozen decoder itself is worth holding on to: it leaves out
its own dropouts and bursts, 40 ms wider on both sides. The guard would teach them otherwise.
"""
import torch
import torch.nn.functional as F

SR = 24_000


def _worst(err, active, tail):
    """Mean of the largest `tail` share of the active entries of every row; 0 for a row without any. [N, K] -> [N]"""
    err = err.masked_fill(~active, 0)
    n = active.sum(1)
    k = (tail * n).ceil().long().clamp_min(1)
    top = err.topk(int(k.max()), 1).values
    return (top * (torch.arange(top.shape[1], device=err.device)[None] < k[:, None])).sum(1) / k


class HighBandGuard:
    def __init__(self, dev, slack=0.10, tail=0.05, lo=4000):
        self.n, self.hop, self.slack, self.tail = 960, 120, slack, tail
        self.a, self.k = lo // 25, 80 if lo >= 4000 else 40                          # 25 Hz a bin; bands of 2 kHz, 1 kHz when it starts lower
        assert (400 - self.a) % self.k == 0, lo
        self.win = torch.hann_window(self.n, device=dev)

    def _bands(self, x):
        s = torch.stft(x.float(), self.n, self.hop, window=self.win, center=False, return_complex=True)
        return s[:, self.a:400].abs().transpose(1, 2).unflatten(-1, (-1, self.k))    # up to 10 kHz

    def __call__(self, y, ref, keep=None):
        with torch.no_grad():
            b = self._bands(ref)
            power = b.square().sum(-1)
            floor = (power.amax((1, 2), keepdim=True) * 1e-4).clamp_min(1e-6)
            active = power > floor
            if keep is not None:                                                    # a frame counts when all its samples do
                ok = -F.max_pool1d(-keep.float()[:, None], self.n, self.hop)[:, 0]
                active = active & (ok > 0.5)[:, :, None]
        a = self._bands(y)
        gain = ((a * b).sum(-1) / power.clamp_min(1e-6)).clamp(1 - self.slack, 1 + self.slack)
        err = torch.log1p((a - gain.unsqueeze(-1) * b).square().sum(-1) / (power + floor)).flatten(1)
        active = active.flatten(1)
        mean = err.masked_fill(~active, 0).sum(1) / active.sum(1).clamp_min(1)
        return (0.5 * (mean + _worst(err, active, self.tail))).mean()


class ShortErrors:
    BANDS = ((100, 700, 1.0), (700, 3500, 1.0), (3500, 10000, 0.25))                # low, high, weight

    def __init__(self, dev, wins=(288, 768), hop=72, short=4.0, over=6.0, tail=0.05):
        self.hop, self.short, self.over, self.tail = hop, short, over, tail
        self.w = [torch.hann_window(n, device=dev)[None, None] / torch.hann_window(n).sum().item() for n in wins]
        self.bw = torch.tensor([b[2] for b in self.BANDS], device=dev)

    def _split(self, x):
        """[B, T] -> [B, 3, T]: the bands, with 50 Hz wide raised-cosine edges."""
        T = x.shape[1]
        n = T + SR // 10                                                            # room, so that the end does not wrap to the start
        X = torch.fft.rfft(x.float(), n)
        f = torch.arange(X.shape[1], device=x.device) * SR / n
        m = torch.stack([(((f - lo) / 50 + 0.5).clamp(0, 1) * ((hi - f) / 50 + 0.5).clamp(0, 1)) for lo, hi, _ in self.BANDS])
        m = 0.5 - 0.5 * torch.cos(torch.pi * m)
        return torch.fft.irfft(X[:, None] * m, n)[..., :T]

    def levels(self, x):
        """Level in dB per window size: [B, 3, frames], frame i centred on sample i * hop."""
        p = self._split(x).square().flatten(0, 1)[:, None]
        return [(10 * torch.log10(F.conv1d(p, w, stride=self.hop, padding=w.shape[-1] // 2).clamp_min(0) + 1e-10)).unflatten(0, (-1, 3))[:, :, 0]
                for w in self.w]

    def errors(self, y, ref):
        """Per window size: (excess in units of 6 dB, active), each [B, 3, frames]."""
        out = []
        for e, r in zip(self.levels(y), self.levels(ref)):
            hi = F.max_pool1d(r, 3, 1, 1)
            lo = -F.max_pool1d(-r, 3, 1, 1)
            err = (F.relu(lo - e - self.short) + 0.5 * F.relu(e - hi - self.over)) / 6
            out.append((err, (r > r.amax(2, keepdim=True) - 35) & (r > -65)))
        return out

    def __call__(self, y, ref):
        tot = 0.0
        for err, act in self.errors(y, ref):
            w = _worst(err.flatten(0, 1), act.flatten(0, 1), self.tail).unflatten(0, (-1, 3))
            tot = tot + ((w * self.bw).sum(1) / self.bw.sum()).mean()
        return tot / len(self.w)

    @torch.no_grad()
    def trusted(self, y, ref, pad=0.04):
        """[B, T] bool: where decode `y` is neither short of nor above the recording, `pad` seconds around left out."""
        bad = sum(((e > 0) & a).any(1).float() for e, a in self.errors(y, ref))     # [B, frames]
        k = 2 * int(pad * SR / self.hop) + 1
        bad = F.max_pool1d(bad[:, None], k, 1, k // 2)
        return F.interpolate(bad, size=y.shape[1], mode='nearest')[:, 0] == 0
