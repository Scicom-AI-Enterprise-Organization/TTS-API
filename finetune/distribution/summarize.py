"""Summarize teacher scores as frame means with percentile intervals clustered by line."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def bootstrap(values, weights):
    rng = np.random.default_rng(388)
    n = len(weights)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=2000)
    a = draws * weights
    reps = (a @ values) / a.sum(1, keepdims=True)
    return np.stack(
        [
            np.average(values, weights=weights, axis=0),
            *np.percentile(reps, [2.5, 97.5], axis=0),
        ]
    ).T.tolist()


def summarize(rows):
    cuts = defaultdict(list)
    for r in rows:
        for name, stats in r["cuts"].items():
            if "0.3_1_h" in stats:
                for k in ["same", "used", "near", "exact", "nll", "h"]:
                    stats["delta_" + k] = stats["0.3_1_" + k] - stats["0.3_0_" + k]
            for arm in ("1_0", "1_1", "0.3_0", "0.3_1"):
                if arm + "_same" in stats:
                    stats[arm + "_adjgap"] = stats[arm + "_same"] - stats["adjacent"]
            cuts[(r["source"], name)].append(stats)
            if name == "all" and r["source"] == "early":
                cuts[("overlap" if r["overlap"] else "rest", name)].append(stats)
    for (group, name), items in cuts.items():
        keys = [k for k in items[0] if k != "n"]
        weights = np.array([x["n"] for x in items])
        values = np.array([[x[k] for k in keys] for x in items])
        assert np.isfinite(values).all()
        out = dict(zip(keys, bootstrap(values, weights)))
        yield dict(
            group=group, cut=name, lines=len(items), frames=int(weights.sum()), **out
        )


def compare(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert (x["index"], x["source"], x["overlap"]) == (
            y["index"],
            y["source"],
            y["overlap"],
        )
        for key, u in x["cuts"].items():
            v = y["cuts"][key]
            assert u["n"] == v["n"]
            x["cuts"][key] = {
                k: u[k] - v[k] if k != "n" else u[k] for k in u.keys() & v.keys()
            }
    return a


if __name__ == "__main__":
    inputs = []
    for p in sys.argv[1:]:
        with Path(p).open() as stream:
            inputs.append(list(map(json.loads, stream)))
    rows = inputs[0] if len(inputs) == 1 else compare(*inputs)
    for row in summarize(rows):
        print(json.dumps(row))
