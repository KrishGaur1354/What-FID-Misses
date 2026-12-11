"""Summary of the Pi 5 INT8 session (``pi/session_pi5_int8.sh``; UPDATES amendment 2026-11-25b, 25c).

Reads an ``out_pi5int8_<stamp>`` folder (timing JSONs, ``validity.tsv``, text checks) and applies the decision rule
fixed on 2026-11-05d: a configuration is faster if its median is at most 0.95x the reference's with every valid run
of it below every valid run of the reference, slower if at least 1.05x with the runs separated the other way,
otherwise no difference. Only valid runs (throttle flags 0x0 before, during and after) count.

Part 1 (denoiser): reference fp32_lean; time = median ms per motion of each run, text encoder not included.
Part 2 (text encoder, pre-registered): clip_dyn against e2e_clip_fp32; time = median encoder ms per motion.
Part 3 (post hoc): clip_dyn_b0 against its own reference e2e_clip_fp32_p3.

    python tools/pi5_int8_summary.py results/pi5_1125_int8/out_pi5int8_<stamp> [--out summary.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

PARTS = {
    1: ("fp32_lean", ["recipe_qdq", "recipe_qop", "recipe_dyn"], "median_ms"),
    2: ("e2e_clip_fp32", ["e2e_clip_dyn"], "median_encoder_ms"),
    3: ("e2e_clip_fp32_p3", ["e2e_clip_dyn_b0"], "median_encoder_ms"),
}


def runs(folder: Path, part: int, config: str, valid: dict, key: str) -> list:
    out = []
    for k in range(1, 6):
        f = folder / f"{config}_b{k}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        r = d["rounds"][0]
        out.append({"block": k, "ms": r[key], "total_ms": r["median_ms"], "peak_rss_mib": d["peak_rss_mib"],
                    "valid": valid.get((str(part), str(k), config)) == "yes"})
    return out


def decide(c: list, ref: list) -> tuple:
    cm, rm = statistics.median(c), statistics.median(ref)
    ratio = cm / rm
    if ratio <= 0.95 and max(c) < min(ref):
        return ratio, "faster"
    if ratio >= 1.05 and min(c) > max(ref):
        return ratio, "slower"
    return ratio, "no difference"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    valid = {}
    with open(a.folder / "validity.tsv", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            valid[(row["part"], row["block"], row["config"])] = row["valid"]
    res = {"folder": str(a.folder), "invalid_runs": [list(k) for k, v in valid.items() if v != "yes"], "parts": {}}
    for part, (ref, configs, key) in PARTS.items():
        rr = runs(a.folder, part, ref, valid, key)
        rv = [r["ms"] for r in rr if r["valid"]]
        p = {"reference": ref, "measure": key, ref: {"runs": rr, "valid": len(rv),
                                                     "median": statistics.median(rv) if rv else None}}
        print(f"part {part}: {ref} ({key}) valid {len(rv)}/{len(rr)}, median "
              + (f"{statistics.median(rv):.1f} ms" if rv else "-")
              + (f", runs {', '.join(f'{x:.1f}' for x in rv)}" if rv else "")
              + (f", peak RSS {max(r['peak_rss_mib'] for r in rr):.0f} MiB" if rr else ""))
        for c in configs:
            cr = runs(a.folder, part, c, valid, key)
            cv = [r["ms"] for r in cr if r["valid"]]
            entry = {"runs": cr, "valid": len(cv), "median": statistics.median(cv) if cv else None}
            if len(cv) >= 2 and len(rv) >= 2:
                entry["ratio"], entry["decision"] = decide(cv, rv)
            else:
                entry["ratio"], entry["decision"] = None, "fewer than 2 valid runs"
            p[c] = entry
            print(f"  {c}: valid {len(cv)}/{len(cr)}, median "
                  + (f"{entry['median']:.1f} ms, {entry['ratio']:.3f}x reference -> {entry['decision']}"
                     if entry["ratio"] else entry["decision"])
                  + (f"; runs {', '.join(f'{x:.1f}' for x in cv)}" if cv else "")
                  + (f"; peak RSS {max(r['peak_rss_mib'] for r in cr):.0f} MiB" if cr else ""))
        res["parts"][str(part)] = p
    for f in sorted(a.folder.glob("check_text_*.json")):
        d = json.loads(f.read_text())
        res[f.stem] = d
        print(f"{f.stem}: relative error {d['rel_error']:.3g}, empty prompt {d['empty_rel_error']:.3g}")
    if res["invalid_runs"]:
        print("invalid runs:", res["invalid_runs"])
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
