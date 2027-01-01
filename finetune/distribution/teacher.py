"""Score observed codes given their real prefixes. Never generate or save speech logits."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

OFFSET = 151670
SIZE = 65536
STOP = [151643, 151645]


def neighbours(y, basis):
    digit = y[:, None] // basis % 4
    ids = torch.cat([y[:, None] - basis, y[:, None] + basis], 1)
    valid = torch.cat([digit > 0, digit < 3], 1)
    return ids.masked_fill(~valid, 0), valid, digit


def first_use(ids, n, vocab):
    # History and prompt have negative indices, current target is never included.
    first = torch.full((vocab,), n, device=ids.device, dtype=torch.long)
    first.scatter_reduce_(
        0, ids, torch.arange(n - len(ids), n, device=ids.device), reduce="amin"
    )
    first[STOP] = n
    return first


def score(logits, y, mask, projection, study_sampler, prev):
    i = torch.arange(len(y), device=y.device)
    ids, valid, digit = neighbours(y, 4 ** torch.arange(8, device=y.device))
    out = {
        "repeat": mask[i, y + OFFSET].float(),
        "adjacent": (prev == y + OFFSET).float(),
    }
    arms = (
        [(1, False), (1, True), (0.3, False), (0.3, True)]
        if study_sampler
        else [(1, False)]
    )
    for temp, pen in arms:
        name = f"{temp:g}_{int(pen)}_"
        z = logits
        if pen:
            z = torch.where(mask, torch.where(z > 0, z / 1.15, z * 1.15), z)
        logp = (z / temp).log_softmax(-1)
        p = logp.exp()
        speech = p[:, OFFSET : OFFSET + SIZE]
        exact = speech[i, y]
        nll = -logp[i, y + OFFSET]
        entropy = -(logp * p).sum(1)
        out.update(
            {
                name + k: v
                for k, v in {
                    "nll": nll,
                    "h": entropy,
                    "gap": nll - entropy,
                    "exact": exact,
                    "near": exact + (speech.gather(1, ids) * valid).sum(1),
                    "used": (p * mask).sum(1),
                    "same": p[i, prev] * (prev >= OFFSET),
                    "stop": p[:, STOP].sum(1),
                }.items()
            }
        )
        if temp == 1 and not pen:
            conf, guess = p.max(1)
            hit = (guess == y + OFFSET).float()
            out.update(
                conf=conf,
                hit=hit,
                topgap=conf - hit,
                top50=(logp > -nll[:, None]).sum(1).lt(50).float(),
            )
            # Condition on speech for marginal digits. Use FP32 to sum all codes per level.
            d = (speech @ projection).view(-1, 8, 4)
            d = d / d.sum(2, keepdim=True).clamp_min(1e-30)
            logd = d.clamp_min(1e-30).log()
            for j in range(8):
                out[f"d{j}_nll"] = -logd[i, j, digit[:, j]]
                out[f"d{j}_h"] = -(logd[:, j] * d[:, j]).sum(1)
    return out


def cuts(classes, digits):
    pos = np.arange(len(classes))
    spans = np.isin(pos, digits)
    yield "all", pos >= 0
    yield "first", pos < 50
    yield "middle", (pos >= 50) & (pos < len(pos) - 50)
    yield "last", (pos >= 50) & (pos >= len(pos) - 50)
    for j, name in enumerate(["quiet", "unvoiced", "voiced"]):
        yield name, classes == j
    if spans.any():
        yield "digits", spans & (classes != 0)
        yield "other", ~spans & (classes != 0)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("model")
    ap.add_argument("output", type=Path)
    ap.add_argument("--sampler", action="store_true")
    ap.add_argument("--history", type=int, default=0)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(
        11 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    root = args.data.parent
    rows = json.loads(args.data.read_text())
    classes = {
        i: np.array(c)
        for i, k, c in map(json.loads, (root / "class.jsonl").open())
        if k == -1
    }
    digits = json.loads((root / "digits.json").read_text())
    checks = json.loads((root / "check.json").read_text())
    rows = [x for x in rows if checks.get(x["id"], 1) >= 0.6]
    pool = [x for x in rows if x["source"] == "early" and len(x["tokens"]) < 700]
    rng = random.Random(388)
    rng.shuffle(rows)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = (
        Qwen3ForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    assert tok.convert_tokens_to_ids("<|s_0|>") == OFFSET
    assert tok.convert_tokens_to_ids("<|im_end|>") == 151645
    code = torch.arange(SIZE, device="cuda")
    projection = (
        torch.nn.functional.one_hot(
            code[:, None] // (4 ** torch.arange(8, device="cuda")) % 4, 4
        )
        .float()
        .reshape(SIZE, 32)
    )

    def turn(x):
        head = tok.encode(
            f"<|im_start|>{x['speaker']}: {x['text']}<|speech_start|>",
            add_special_tokens=False,
        )
        return head + [OFFSET + c for c in x["tokens"]]

    with args.output.open("w") as f:
        for idx, x in enumerate(rows[: args.limit]):
            n = len(x["tokens"])
            history = rng.sample([t for t in pool if t["id"] != x["id"]], args.history)
            ids = torch.tensor(
                [i for t in history for i in turn(t) + [151645]] + turn(x),
                device="cuda",
            )
            assert len(ids) <= 8192 and n == len(classes[x["id"]])
            states = model.model(
                input_ids=ids[None], use_cache=False
            ).last_hidden_state[0, -n - 1 : -1]
            first = first_use(ids, n, model.config.vocab_size)
            parts = []
            for start in range(0, n, 384):
                logits = model.lm_head(states[start : start + 384]).float()
                mask = (
                    first[None, :]
                    < torch.arange(start, start + len(logits), device="cuda")[:, None]
                )
                metrics = score(
                    logits,
                    ids[-n:][start : start + 384] - OFFSET,
                    mask,
                    projection,
                    args.sampler,
                    ids[-n - 1 : -1][start : start + 384],
                )
                parts.append(torch.stack(list(metrics.values()), 1))
            a = torch.cat(parts).cpu().numpy().astype(float)
            result = {}
            for name, k in cuts(classes[x["id"]], digits.get(x["id"], [])):
                if k.any():
                    result[name] = dict(
                        n=int(k.sum()), **dict(zip(metrics, a[k].mean(0).tolist()))
                    )
            f.write(
                json.dumps(
                    {
                        "index": idx,
                        "source": x["source"],
                        "overlap": x.get("overlap"),
                        "cuts": result,
                    }
                )
                + "\n"
            )
            if idx % 25 == 0:
                f.flush()
                print("lines", idx + 1, "GB", torch.cuda.max_memory_reserved() / 1e9)


if __name__ == "__main__":
    main()
