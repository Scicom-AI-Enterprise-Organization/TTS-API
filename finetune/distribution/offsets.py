"""Re-encode one fixed and several shifted versions per recording. Keep all output private."""

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import soxr
import torch
from acoustic import read_pcm

from finetune.decoder.parts import load_codec


def normalize(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def encode(codec, wave, shifts, check):
    # Every member of this batch has the same duration. No inter-clip padding.
    n = len(wave) // 480
    inputs = np.stack(
        [soxr.resample(np.pad(wave[k:], (0, k)), 24000, 16000) for k in shifts]
    )
    raw = torch.from_numpy(inputs)[:, None]
    y = codec._prepare_audio(raw)
    features = codec.feature_extractor(
        list(y[:, 0].numpy()), sampling_rate=16000, return_tensors="pt"
    ).input_features.cuda()
    ac = codec.CodecEnc(y.cuda()).transpose(1, 2)
    sem = codec.SemanticEncoder_module(
        codec.semantic_model(features).hidden_states[16].transpose(1, 2)
    )
    width = min(ac.size(-1), sem.size(-1))
    z = codec.fc_prior(
        torch.cat([sem[:, :, :width], ac[:, :, :width]], dim=1).transpose(1, 2)
    )
    _, codes, _ = codec.generator(z.transpose(1, 2), vq=True)
    codes = codes.reshape(len(shifts), -1)[:, :n]
    assert codes.shape == (len(shifts), n)
    if check:
        ref = codec.encode_code(raw[:1]).flatten()[:n]
        agree = (ref == codes[0]).float().mean().item()
        print("batch agreement", agree)
        assert agree > 0.99
    return codes.tolist()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=3)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(
        9 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    rows = json.loads(a.data.read_text())
    checks = json.loads((a.data.parent / "check.json").read_text())
    train = [x for x in rows if x["source"] == "early"]
    late = [x for x in rows if x["source"] == "late"]
    assert not {normalize(x["text"]) for x in train} & {
        normalize(x["text"]) for x in late
    }
    assert len({x["speaker"] for x in rows}) == 1
    codec = load_codec()
    for name, items, count in [
        ("train", train, a.epochs),
        ("eval", [x for x in late if checks[x["id"]] >= 0.6], 2),
    ]:
        rng = random.Random(388 if name == "train" else 389)
        with (a.out / (name + ".jsonl")).open("x") as f:
            for i, x in enumerate(items):
                shifts = [0] + rng.sample(range(1, 480), count)
                tokens = encode(codec, read_pcm(x), shifts, i < 3)
                row = {k: x[k] for k in ("text", "speaker", "source")}
                if name == "eval":
                    row["original"] = x["tokens"]
                f.write(json.dumps({**row, "shifts": shifts, "tokens": tokens}) + "\n")
                if i % 50 == 0:
                    f.flush()
                    print(name, i + 1, "GB", torch.cuda.max_memory_reserved() / 1e9)
        print("finished", name, len(items))


if __name__ == "__main__":
    main()
