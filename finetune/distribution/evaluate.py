"""Compare checkpoints and optional weight interpolations on held-out recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fit import batch, head
from summarize import bootstrap
from transformers import AutoTokenizer, Qwen3ForCausalLM


def load(path):
    return Qwen3ForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()


def score(model, tok, rows, alternate):
    results = []
    for i, x in enumerate(rows):
        prompt = head(tok, x)
        targets = [x["original"], *x["tokens"]] if alternate else [x["tokens"]]
        assert x["source"] == "late"
        n = len(targets[0])
        assert all(len(t) == n for t in targets)
        s, y = batch(model, [(prompt, t) for t in targets])
        values = []
        for h, t in zip(s.split(384), y.split(384)):
            logp = model.lm_head(h).float().log_softmax(-1)
            loss = -logp.gather(1, t[:, None]).squeeze(1)
            entropy = -(logp.exp() * logp).sum(1)
            values.append(torch.stack([loss, entropy], dim=1))
        means = torch.cat(values).reshape(len(targets), n, 2).mean(1).cpu().numpy()
        if alternate:
            assert len(targets) == 4
            means = np.vstack([means, means[2:].mean(0)])
        results.append(means.flatten())
        if i % 50 == 0:
            print("evaluated", i + 1, "GB", torch.cuda.max_memory_reserved() / 1e9)
    return np.array(results)


@torch.no_grad()
def interpolate(model, a, b, w):
    # Read endpoints from the host each time so rounding does not accumulate.
    for key, p in model.named_parameters():
        p.copy_(torch.lerp(a[key].float(), b[key].float(), w).to(p.dtype))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("base")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--folder", type=Path)
    mode.add_argument("--blend")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.base)
    torch.cuda.set_per_process_memory_fraction(
        9 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    results = {}
    if args.blend:
        rows = json.loads(args.data.read_text())
        weights = np.array([len(x["tokens"]) for x in rows])
        a = dict(load(args.base).named_parameters())
        b = dict(load(args.blend).named_parameters())
        assert a.keys() == b.keys()
        model = load(args.base).cuda()
        for w in [0, 0.25, 0.5, 0.75, 1]:
            if w:
                interpolate(model, a, b, w)
            results[w] = score(model, tok, rows, False)
            print("weight", w, "nll entropy", bootstrap(results[w], weights))
        contrasts = [(w, 0) for w in [0.25, 0.5, 0.75, 1]]
    else:
        with args.data.open() as f:
            rows = list(map(json.loads, f))
        weights = np.array([len(x["original"]) for x in rows])
        print("NLL, entropy for original, fixed, offset A, offset B, average offset")
        for name in ["base", "fixed", "shifted"]:
            model = load(args.base if name == "base" else args.folder / name).cuda()
            results[name] = score(model, tok, rows, True)
            print(name, bootstrap(results[name], weights))
            del model
            torch.cuda.empty_cache()
        contrasts = [("fixed", "base"), ("shifted", "base"), ("shifted", "fixed")]
    print("lines", len(rows), "frames", weights.sum())
    for a, b in contrasts:
        print(a, "minus", b, bootstrap(results[a] - results[b], weights))


if __name__ == "__main__":
    main()
