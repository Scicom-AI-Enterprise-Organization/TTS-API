"""Compare gold speech likelihood and stop probabilities at the final recorded frame."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate import load
from fit import head
from summarize import bootstrap
from teacher import OFFSET, STOP, first_use
from transformers import AutoTokenizer


def score(model, prompt, codes):
    ids = torch.tensor(prompt + [OFFSET + x for x in codes], device="cuda")
    n = len(codes)
    h = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, -n - 1 :]
    first = first_use(ids, n, model.config.vocab_size)
    first[STOP] = n + 1
    stop = []
    speech = []
    for a in range(0, n + 1, 384):
        z = model.lm_head(h[a : a + 384]).float()
        pos = torch.arange(a, a + len(z), device=z.device)
        mask = first[None, :] < pos[:, None]
        penalized = torch.where(mask, torch.where(z > 0, z / 1.15, z * 1.15), z)
        l = z.log_softmax(-1)
        p = (penalized / 0.3).log_softmax(-1)
        stop.append(torch.stack([u[:, STOP].logsumexp(-1) for u in (l, p)], 1))
        m = min(n - a, len(z))
        if m:
            nll = -l[:m].gather(1, ids[-n:][a : a + m, None]).flatten()
            entropy = -(l[:m].exp() * l[:m]).sum(1)
            speech.append(torch.stack([nll, entropy], 1))
    return torch.cat(speech).mean(0).cpu().numpy(), torch.cat(stop).cpu().numpy()


def describe(log_probs):
    v = log_probs.astype(float)
    # Each prefix is teacher forced. Window maxima are not cumulative hazards.
    return np.stack(
        [np.exp(v[-1]), -v[-1], np.exp(v[-11:]).max(0), np.exp(v[:-11]).max(0)]
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--takes", type=Path)
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(
        16 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    rows = json.loads(args.data.read_text())
    index = {x["id"]: i for i, x in enumerate(rows)}
    outliers = []
    if args.takes:
        with args.takes.open() as f:
            for r in map(json.loads, f):
                i = index[r["id"]]
                if len(r["tokens"]) > 1.6 * len(rows[i]["tokens"]):
                    outliers.append((i, r["k"], r["tokens"]))
    print("rows", len(rows), "outliers", len(outliers), "stop columns raw, T0.3 RP1.15")
    ref = None
    for j, path in enumerate(args.models):
        m = load(path).cuda()
        tok = AutoTokenizer.from_pretrained(path)
        assert tok.convert_tokens_to_ids("<|s_0|>") == OFFSET
        for i, k, codes in outliers:
            _, l = score(m, head(tok, rows[i]), codes)
            n = len(rows[i]["tokens"])
            print(
                "outlier",
                j,
                i,
                k,
                len(codes),
                "at reference length",
                np.exp(l[n]).tolist(),
                "peak before final 10",
                np.exp(l[:-11]).max(0).tolist(),
                "peak indices",
                l[:-11].argmax(0).tolist(),
                "final",
                np.exp(l[-1]).tolist(),
            )
        results = []
        for i, r in enumerate(rows):
            metrics, l = score(m, head(tok, r), r["tokens"])
            results.append(np.r_[metrics, describe(l).flatten()])
            if i % 100 == 0:
                print("progress", j, i, torch.cuda.max_memory_reserved() / 1e9)
        a = np.array(results)
        if ref is None:
            ref = a
        w = np.array([len(x["tokens"]) for x in rows])
        for label, x in [("absolute", a), ("difference", a - ref)]:
            print("model", j, label, "speech nll,entropy", bootstrap(x[:, :2], w))
            for q, key in enumerate(["end", "end_nll", "max_last11", "max_earlier"]):
                print(
                    "model",
                    j,
                    label,
                    key,
                    bootstrap(x[:, 2 + 2 * q : 4 + 2 * q], np.ones(len(rows))),
                )
        print("median_end", j, np.median(a[:, 2:4], axis=0).tolist())
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
