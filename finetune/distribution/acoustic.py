"""Classify decoded frames and perturb the original PCM. Use a fresh output directory."""

import argparse
import json
from pathlib import Path

import numpy as np
import soxr
import torch

from finetune.decoder.parts import load_codec


def read_pcm(x):
    return (
        np.fromfile(
            x["wav"], dtype="<i2", offset=960 * x["off"], count=len(x["tokens"]) * 480
        ).astype("f")
        / 32768
    )


def classes(y):
    # Center a 40 ms periodicity measurement on each 20 ms frame.
    a = torch.nn.functional.pad(y, (240, 240)).unfold(0, 960, 480)
    a = a - a.mean(-1, keepdim=True)
    power = a.square().mean(-1)
    ac = torch.fft.irfft(torch.fft.rfft(a, n=2048).abs().square())
    peak = ac[:, 60:321].amax(1) / ac[:, 0].clamp_min(1e-10)
    return torch.where(power < 1e-5, 0, 1 + (peak > 0.4).long()).tolist()


def perturb(x, codec, rng, draws):
    import torchaudio

    wave = read_pcm(x)

    def encode(y):
        t = torch.from_numpy(soxr.resample(y, 24000, 16000))
        return codec.encode_code(t[None, None]).flatten()[: len(wave) // 480]

    base = encode(wave)
    # Control for different front ends by comparing against a fresh unshifted encode.
    decode = lambda t: codec.decode_code(t[None, None]).flatten()
    ref = decode(base)
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=24000, n_fft=1024, hop_length=480, n_mels=80, f_min=60, f_max=11000
    ).cuda()

    def db(y):
        return 10 * mel(y).clamp_min(1e-10).log10()

    out = {}

    def shift(k):
        return encode(np.pad(wave[k:], (0, k)))

    for key in ["control", "noise", 1, 24, 120, 240, 479]:
        k = key if isinstance(key, int) else 0
        y = (
            wave
            if key != "noise"
            else wave
            + rng.normal(0, np.sqrt(np.mean(wave**2)) * 1e-3, len(wave)).astype("f")
        )
        codes = shift(k) if k else encode(y)
        # For > half a hop compare the nearest frame. Also retain same-index agreement.
        delta = int(k > 240)
        u = base[5 + delta : len(base) - 5 + delta]
        v = codes[5:-5]
        a = db(ref[k:])[..., 5:-5]
        b = db(decode(codes)[: len(ref) - k])[..., 5:-5]
        floor = a.max() - 70
        q = (a.clamp_min(floor) - b.clamp_min(floor)).abs()
        diff = (
            u[:, None] // (4 ** torch.arange(8, device="cuda")) % 4
            != v[:, None] // (4 ** torch.arange(8, device="cuda")) % 4
        )
        out[str(key)] = [
            len(u),
            (u != v).float().mean().item(),
            (base[5:-5] != v).float().mean().item(),
            q.mean().item(),
            *diff.float().mean(0).tolist(),
        ]
    # Empirical conditional entropy across random sub-frame offsets of the same sound.
    z = []
    for k in rng.integers(0, 480, draws):
        t = shift(int(k))
        j = 5 - int(k > 240)
        z.append(t[j : j + len(t) - 10].cpu().numpy())
    z = np.stack(z)

    def ent(t):
        p = np.unique(t + 65536 * np.arange(t.shape[1]), return_counts=True)[1] / len(t)
        return float(-p @ np.log(p) / t.shape[1])

    out["entropy"] = [
        ent(z[: draws // 2]),
        ent(z),
        *[ent(z // 4**j % 4) for j in range(8)],
    ]
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("takes", type=Path)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--draws", type=int, default=32)
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(
        16 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    rows = json.loads(args.data.read_text())
    out = args.data.parent
    codec = load_codec()
    assert codec.generator.quantizer.layers[0]._basis.tolist() == [
        4**j for j in range(8)
    ]
    rng = np.random.default_rng(388)
    with open(out / "noise.jsonl", "w") as f:
        for i, x in enumerate(rows[: args.n]):
            f.write(json.dumps(perturb(x, codec, rng, args.draws)) + "\n")
            f.flush()
            if i % 4 == 0:
                print("perturb", i)
    with open(out / "class.jsonl", "w") as f, args.takes.open() as g:
        for i, x in enumerate(rows + list(map(json.loads, g))):
            if i % 100 == 0:
                print("decode", i)
            if not x["tokens"]:
                continue
            y = codec.decode_code(
                torch.tensor(x["tokens"], device="cuda")[None, None]
            ).flatten()
            c = classes(y)
            assert len(c) == len(x["tokens"])
            f.write(json.dumps([x["id"], x.get("k", -1), c]) + "\n")
    print("peak GB", torch.cuda.max_memory_reserved() / 1e9)


if __name__ == "__main__":
    main()
