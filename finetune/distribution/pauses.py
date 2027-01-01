"""Pause placement and duration errors on a paired panel of recordings and takes."""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from summarize import bootstrap


def measure(db, windows, marks):
    """20 ms RMS in dB every 10 ms. CTC inter-word windows use 10 ms units."""
    db = np.asarray(db)
    if db.ndim != 1 or not db.size or not np.isfinite(db).all():
        raise ValueError("expected nonempty finite frame levels")
    if not windows or len(windows) != len(marks):
        raise ValueError("expected one alignment window per internal word boundary")
    active = np.flatnonzero(db > np.quantile(db, 0.95) - 30)
    gaps = []
    for a, b in itertools.pairwise(active):
        hops = int(b - a - 1)
        if hops < 6:
            continue
        mid = (a + 1 + b) / 2
        distance, j = min(
            (max(start - mid, mid - stop, 0), i)
            for i, (start, stop) in enumerate(windows)
        )
        # Keep both assignments for the alignment sensitivity check.
        gaps.append(
            [
                10 * hops,
                marks[j] if distance <= 3 else "none",
                j if distance <= 3 else -1,
                marks[j] if distance <= 10 else "none",
            ]
        )
    return {
        "before": int(active[0]) * 10,
        "after": int(len(db) - 1 - active[-1]) * 10,
        "total": (len(db) + 1) * 10,
        "g": gaps,
    }


def counts(row, wide=False):
    m = Counter({k: row[k] for k in ("before", "after", "total")})
    for ms, mark, _, alt in row["g"]:
        label = alt if wide else mark
        m["inside"] += ms
        m[label + "_ms"] += ms
        if ms >= 250:
            m["long"] += 1
            m[label] += 1
    m["residual"] = m["total"] - m["inside"] - m["before"] - m["after"]
    return m


def placement(row):
    return {
        (mark, j)
        for ms, mark, j, _ in row["g"]
        if ms >= 250 and j >= 0 and mark != "none"
    }


def read(path):
    panel = defaultdict(dict)
    with path.open() as f:
        for line in f:
            x = json.loads(line)
            i, k = x["i"], x["k"]
            if k in panel[i] or not x.get("aligned", True):
                raise ValueError("duplicate or unaligned row")
            panel[i][k] = x
    return panel


def compare(ref, panel, wide=False):
    if panel.keys() != ref.keys() or not panel:
        raise ValueError("line mismatch")
    takes = sorted(next(iter(panel.values())))
    out = {}
    for i, rows in panel.items():
        if sorted(rows) != takes or len(ref[i]) != 1:
            raise ValueError("incomplete panel")
        original = next(iter(ref[i].values()))
        target = counts(original, wide)
        values = []
        for k in takes:
            x = rows[k]
            m = counts(x, wide)
            r = {}
            for key in (
                "inside",
                "long",
                "residual",
                "total",
                "before",
                "after",
                "comma",
                "period",
                "other",
                "none",
                "comma_ms",
                "period_ms",
                "other_ms",
                "none_ms",
            ):
                r[key] = m[key]
                r["delta_" + key] = m[key] - target[key]
                r["abs_" + key] = abs(m[key] - target[key])
            if not wide:
                a, b = placement(x), placement(original)
                r["extra_marked"] = len(a - b)
                r["missed_marked"] = len(b - a)
                r["disagree_marked"] = len(a ^ b)
            values.append(r)
        out[i] = {k: sum(x[k] for x in values) / len(values) for k in values[0]}
    return out


def summarize(rows, control=None):
    keys = list(next(iter(rows.values())))
    x = np.array(
        [
            [r[k] - (control[i][k] if control is not None else 0) for k in keys]
            for i, r in rows.items()
        ]
    )
    return dict(zip(keys, bootstrap(x, np.ones(len(x)))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("live", type=Path)
    p.add_argument("candidate", type=Path, nargs="+")
    a = p.parse_args()
    ref, live = read(a.reference), read(a.live)
    for wide in [False, True]:
        control = compare(ref, live, wide)
        for path in a.candidate:
            sample = read(path)
            if any(sample[i].keys() != live[i].keys() for i in live):
                raise ValueError("take mismatch")
            rows = compare(ref, sample, wide)
            print(
                json.dumps(
                    {
                        "name": path.stem,
                        "lines": len(rows),
                        "wide": wide,
                        "estimates": summarize(rows),
                        "vs_live": summarize(rows, control),
                    }
                )
            )


if __name__ == "__main__":
    main()
