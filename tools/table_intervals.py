"""95% clip-bootstrap intervals for the physics columns of the paper's tables (UPDATES 2026-11-25).

Reads per-clip statistics (`per_clip.csv`, plain or .gz, from eval_biomech.py; generated rows only: the rows
computed on real motion, variant "gt", are skipped and never printed) and, for each table row, computes the change
against FP32 on the same clips, captions and noise:

    change = sum over clips and replications of the configuration / the same sum for FP32 - 1   (ratio of means)

A row with several calibration seeds averages the per-seed changes, each against the FP32 of its own run. The
interval resamples whole clips with replacement (all replications of a clip move together), with the same draws for
every seed of a row, 2,000 times, and takes the 2.5 and 97.5 percentiles.

Row specs are Python dicts in a JSON file: {"table": ..., "row": ..., "measure": [...], "seeds": [[file, ckpt, ref_ckpt], ...]}
with file paths relative to the repository. Each file is read once.

    python tools/table_intervals.py --spec specs.json --out intervals.json [--max-clips 50]
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

MEASURES = {"bone": "bls_violation_rate", "jerk": "avg_jerk", "fs": "foot_sliding", "fs_h": "foot_sliding_h",
            "pen": "ground_penetration"}


def load(path: Path, max_clips: int) -> tuple[list, dict]:
    """One pass over a per-clip file: {(ckpt, column): {name: sum over replications}} for generated rows."""
    import csv
    opener = gzip.open if path.suffix == ".gz" else open
    sums, names = {}, {}
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        r = csv.reader(fh)
        head = next(r)
        # eval_biomech per_clip.csv has ckpt / variant columns; the MoGenTS per-configuration files
        # (per_clip_<label>.csv) have neither: one configuration per file, label "_"
        ic = head.index("ckpt") if "ckpt" in head else None
        iv = head.index("variant") if "variant" in head else None
        inm = head.index("name")
        cols = {k: head.index(v) for k, v in MEASURES.items()}
        for row in r:
            if iv is not None and row[iv] != "gen":
                continue
            ck = row[ic] if ic is not None else "_"
            n = row[inm]
            if n not in names:
                if max_clips and len(names) >= max_clips:
                    continue
                names[n] = len(names)
            for k, i in cols.items():
                d = sums.setdefault((ck, k), {})
                d[n] = d.get(n, 0.0) + float(row[i])
    return list(names), sums


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--max-clips", type=int, default=0, help="first N clips only (timing test)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    specs = json.loads(a.spec.read_text())
    t0 = time.time()
    data = {}
    # a seed entry is [file, ckpt, ref_ckpt] (both in one file) or [file, ckpt, ref_file, ref_ckpt]
    norm = lambda s: (s[0], s[1], s[0], s[2]) if len(s) == 3 else tuple(s)
    for row in specs:
        row["seeds"] = [norm(s) for s in row["seeds"]]
    for f in sorted({x for row in specs for s in row["seeds"] for x in (s[0], s[2])}):
        t = time.time()
        data[f] = load(Path(f), a.max_clips)
        print(f"read {f}: {len(data[f][0])} clips, {time.time() - t:.1f} s", flush=True)
    rng = np.random.default_rng(a.seed)
    out = []
    for row in specs:
        names = None
        for f, ck, rf, ref in row["seeds"]:
            nm = set(data[f][0]) & set(data[rf][0])
            names = nm if names is None else names & nm
        names = sorted(names)
        idx = {n: i for i, n in enumerate(names)}
        w = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=a.boot).astype(np.float64)
        res = {"table": row["table"], "row": row["row"], "clips": len(names), "seeds": len(row["seeds"])}
        for m in row["measure"]:
            est, boots = [], []
            for f, ck, rf, ref in row["seeds"]:
                c = np.array([data[f][1][(ck, m)][n] for n in names])
                r0 = np.array([data[rf][1][(ref, m)][n] for n in names])
                est.append(c.sum() / r0.sum() - 1)
                boots.append((w @ c) / (w @ r0) - 1)
            e, b = float(np.mean(est)), np.mean(boots, axis=0)
            lo, hi = np.percentile(b, [2.5, 97.5])
            res[m] = {"change_pct": 100 * e, "ci_pct": [100 * float(lo), 100 * float(hi)],
                      "per_seed_pct": [100 * x for x in est]}
        out.append(res)
        print(f"{row['table']:>9s} {row['row']:<34s} " + "  ".join(
            f"{m} {res[m]['change_pct']:+.0f} [{res[m]['ci_pct'][0]:+.0f}, {res[m]['ci_pct'][1]:+.0f}]" for m in row["measure"]),
            flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"boot": a.boot, "max_clips": a.max_clips, "rows": out}, indent=1))
    print(f"done in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
