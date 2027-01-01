"""Compare code counts, repeat rates and sparse bigrams, preserving clip boundaries."""

import json
import sys
from pathlib import Path

import numpy as np


def entropy(freq):
    p = freq[freq > 0] / freq.sum()
    return -p @ np.log(p)


def histogram(counts):
    return [int((counts == i).sum()) for i in range(1, 5)] + [int((counts >= 5).sum())]


def stats(group):
    codes, prev, runs, counts = [], [], [], []
    for x, k in group:
        pos = np.flatnonzero(k)
        if not len(pos):
            continue
        first = np.unique(x, return_index=True)[1]
        used = k.copy()
        used[first] = False
        adj = np.r_[False, x[:-1] == x[1:]]
        # Runs stop at class boundaries. For bigrams condition on the target class only.
        start = k & ~(adj & np.r_[False, k[:-1]])
        stop = k & ~np.r_[adj[1:] & k[1:], False]
        runs.extend(np.flatnonzero(stop) - np.flatnonzero(start) + 1)
        codes.append(x[pos])
        p = pos[pos > 0]
        prev.append(x[p - 1] * 65536 + x[p])
        counts.append([len(pos), used.sum(), adj[pos].sum()])
    x = np.concatenate(codes)
    f = np.bincount(x, minlength=65536)
    a = np.sort(f)[::-1].cumsum()
    bg = np.concatenate(prev)
    _, b = np.unique(bg, return_counts=True)
    h = entropy(f)
    return {
        "frames": len(x),
        "clips": len(codes),
        "used": int((f > 0).sum()),
        "top1000": float(a[999] / len(x)),
        "tail": int(f[f <= 5].sum()) / len(x),
        "coverage90": int(np.searchsorted(a, 0.9 * len(x))) + 1,
        "single": int((f == 1).sum()),
        "entropy": h,
        "digits": [entropy(np.bincount(x // 4**j % 4)) for j in range(8)],
        "runs": histogram(np.array(runs)),
        "longest": int(max(runs)),
        "bigrams": len(b),
        "singleton_bigram_mass": int((b == 1).sum()) / len(bg),
        "conditional_plugin": entropy(b) - entropy(np.bincount(bg // 65536)),
    }, np.array(counts)


def interval(a):
    rng = np.random.default_rng(388)
    v = a[rng.integers(len(a), size=(2000, len(a)))].sum(1)
    return np.stack(
        [
            a.sum(0)[1:] / a.sum(0)[0],
            *np.percentile(v[:, 1:] / v[:, :1], [2.5, 97.5], axis=0),
        ]
    ).T.tolist()


def main():
    data, takes = map(Path, sys.argv[1:])
    classes = {
        (i, k): np.array(v)
        for i, k, v in map(json.loads, (data.parent / "class.jsonl").open())
    }
    checks = json.loads((data.parent / "check.json").read_text())
    real = [x for x in json.loads(data.read_text()) if checks.get(x["id"], 1) >= 0.6]
    gen = list(map(json.loads, takes.open()))
    matches = {x["id"] for x in gen}
    old = [x for x in real if x["source"] == "early"]
    paired = sorted([x for x in old if x["id"] in matches], key=lambda x: x["id"])
    groups = {
        "early": old,
        "late": [x for x in real if x["source"] == "late"],
        "matched": paired,
    }
    for k in sorted({x["k"] for x in gen}):
        groups[f"take{k}"] = sorted(
            [x for x in gen if x["k"] == k], key=lambda x: x["id"]
        )
        assert [x["id"] for x in groups[f"take{k}"]] == [x["id"] for x in paired]
    for name, g in groups.items():
        for j, label in enumerate(["all", "quiet", "unvoiced", "voiced"]):
            items = []
            for x in g:
                c = classes[x["id"], x.get("k", -1)]
                items.append(
                    (
                        np.array(x["tokens"], dtype=np.int64),
                        c >= 0 if not j else c == j - 1,
                    )
                )
            metrics, a = stats(items)
            print(
                json.dumps(
                    dict(group=name, cut=label, repeat_adj=interval(a), **metrics)
                )
            )


if __name__ == "__main__":
    main()
