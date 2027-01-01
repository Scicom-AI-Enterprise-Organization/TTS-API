"""Train matched fixed and offset LoRAs. This script reads the early partition only."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from teacher import OFFSET
from torch import nn
from transformers import AutoTokenizer, Qwen3ForCausalLM


class Adapter(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.layer = layer
        self.a = nn.Parameter(
            torch.empty(rank, layer.in_features, device=layer.weight.device)
        )
        self.b = nn.Parameter(
            torch.zeros(layer.out_features, rank, device=layer.weight.device)
        )
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.layer(x) + 2 * F.linear(
            F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)
        )

    @torch.no_grad()
    def merge(self):
        self.layer.weight.add_((2 * (self.b @ self.a)).to(self.layer.weight.dtype))
        return self.layer


def head(tok, x):
    return tok.encode(
        f"<|im_start|>{x['speaker']}: {x['text']}<|speech_start|>",
        add_special_tokens=False,
    )


def batch(model, rows, device="cuda"):
    # Right padding cannot affect preceding states in a causal decoder.
    size = math.ceil(max(len(h) + len(c) for h, c in rows) / 64) * 64
    ids = torch.full((len(rows), size), 151643)
    pos = torch.zeros_like(ids, dtype=torch.bool)
    for i, (h, c) in enumerate(rows):
        end = len(h) + len(c)
        ids[i, :end] = torch.tensor(h + [OFFSET + j for j in c])
        pos[i, len(h) - 1 : end - 1] = True
    ids, pos = ids.to(device), pos.to(device)
    states = model.model(input_ids=ids, use_cache=False).last_hidden_state
    return states[pos], ids[:, 1:][pos[:, :-1]]


def backward_head(head_layer, states, y, denom):
    # The large output matrix is frozen. Backpropagate exact cross-entropy
    # through it in chunks so the full [batch, time, vocab] never materializes.
    grads = []
    total = states.new_zeros((), dtype=torch.float32)
    for s, t in zip(states.detach().split(384), y.split(384)):
        s.requires_grad_(True)
        loss = F.cross_entropy(head_layer(s).float(), t, reduction="sum")
        grads.append(torch.autograd.grad(loss / denom, s)[0])
        total += loss.detach()
    states.backward(torch.cat(grads))
    return total


def batches(a, tok, epoch, shifted, rng):
    """The first epoch may start as the encoder writes records, in deterministic blocks."""
    with a.data.open() as stream:
        for base in range(0, a.count, 64):
            data = []
            while len(data) < min(64, a.count - base):
                mark = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    if not a.stream or time.time() - a.data.stat().st_mtime > 300:
                        raise ValueError("incomplete training data")
                    stream.seek(mark)
                    time.sleep(2)
                    continue
                x = json.loads(line)
                assert x["source"] == "early" and x["shifts"][0] == 0
                assert (
                    len(x["tokens"]) > a.epochs
                    and len({len(c) for c in x["tokens"]}) == 1
                )
                data.append((head(tok, x), x["tokens"][epoch if shifted else 0]))
            data.sort(key=lambda x: len(x[0]) + len(x[1]))
            groups = [data[k : k + 8] for k in range(0, len(data), 8)]
            rng.shuffle(groups)
            yield from groups
        if stream.readline():
            raise ValueError("unexpected extra training rows")


def fit(a, tok, path, shifted):
    model = (
        Qwen3ForCausalLM.from_pretrained(
            a.base, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    model.requires_grad_(False)
    torch.manual_seed(388)
    layers = []
    for parent in list(model.model.modules()):
        for name, layer in list(parent.named_children()):
            if isinstance(layer, nn.Linear):
                adapter = Adapter(layer, a.rank)
                setattr(parent, name, adapter)
                layers.append((parent, name, adapter))
    assert len(layers) == 7 * model.config.num_hidden_layers
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    rng = random.Random(388)
    steps = 0
    for epoch in range(1, a.epochs + 1):
        num = 0
        total = 0.0
        for group in batches(a, tok, epoch, shifted, rng):
            steps += 1
            n = sum(len(c) for _, c in group)
            opt.zero_grad(set_to_none=True)
            loss = torch.zeros((), device="cuda")
            for j in range(0, len(group), a.micro):
                s, y = batch(model, group[j : j + a.micro])
                loss += backward_head(model.lm_head, s, y, n)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            num += n
            total += loss.item()
            if steps == 1 or steps % 20 == 0:
                print(
                    "shifted",
                    shifted,
                    "steps",
                    steps,
                    "epoch NLL",
                    total / num,
                    "grad",
                    norm.item(),
                    "GB",
                    torch.cuda.max_memory_reserved() / 1e9,
                )
        print(
            "epoch",
            epoch,
            "shifted",
            shifted,
            "steps",
            steps,
            "frames",
            num,
            "train NLL",
            total / num,
        )
    for parent, name, adapter in layers:
        setattr(parent, name, adapter.merge())
    model.save_pretrained(path)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(path)
    print("saved", path.name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("base")
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--arm", choices=["fixed", "shifted", "both"], default="both")
    p.add_argument("--stream", action="store_true")
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(
        18 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    tok = AutoTokenizer.from_pretrained(a.base)
    for arm in ("fixed", "shifted"):
        if a.arm not in ("both", arm):
            continue
        path = a.out / arm
        path.mkdir(parents=True, exist_ok=False)
        fit(a, tok, path, arm == "shifted")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
