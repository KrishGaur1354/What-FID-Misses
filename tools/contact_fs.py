"""Foot sliding normalised by contact time, scored on saved GENERATED joints (review of 7 Dec 2026).

Protocol: the authors' research log 2026-12-07e. Reads ``<run>/joints/<label>_rep<r>.npz`` written by
tools/eval_biomech.py --save-joints or tools/mogents_gen.py (generated motion, float16, with the
model's own foot-contact labels and ``m_lens``). Real motion is never read: files under a
``joints_gt`` folder or named ``real_*`` are skipped.

Per file and contact definition (``fs``: the model's contact labels, as ``foot_sliding``;
``fsh``: foot joint below 5 cm at both ends of a step, as ``foot_sliding_h``) it reports
  * sliding (m/s), the panel's measure: mean over clips of disp / T * fps (recomputed from the
    saved float16 joints, so it can differ slightly from the run's own summary)
  * contact speed, pooled (primary): sum of disp / sum of contact steps * fps, m/s while in contact
  * contact speed, mean over clips with contact (secondary), and the number of clips without contact
  * contact rate: sum of contact steps / sum of all (step, foot joint) pairs
and, when the folder holds an ``FP32_rep<r>.npz`` of the same replication (same clips), the
change of each against FP32 in %. Aggregates only; no per-clip rows are written.

    python tools/contact_fs.py --runs results/c2/375401 results/mogents_final/431579 --out fs.json
    python tools/contact_fs.py --root results --list                     # what would be scored
    python tools/contact_fs.py --root results --max-clips 50 --out pilot.json   # timing pilot
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from haarq.biomech import foot_contact_terms                      # noqa: E402
from haarq.skeletons import KIT                                    # noqa: E402

FPS = {"hml": 20.0, "kit": 12.5}
NAME = re.compile(r"^(?P<label>.+)_rep(?P<rep>\d+)\.npz$")


def find_files(root: Path, runs: list) -> list:
    """Generated-joint files under ``root/*/*/joints`` or the given run folders (and their
    sub-folders, e.g. MoGenTS ``kit/``), never under ``joints_gt``."""
    bases = [Path(r) for r in runs] if runs else [root]
    out = []
    for b in bases:
        for f in sorted(b.rglob("joints/*_rep*.npz")):
            if f.parent.name != "joints" or f.name.startswith("real"):
                continue
            out.append(f)
    return out


def dataset_of(f: Path) -> str:
    """KIT-ML if the path says so (MoGenTS kit/ folders, KIT jobs), else HumanML3D."""
    return "kit" if any(p.lower() in ("kit", "kit_ml") or "kit" in p.lower() for p in f.parts[-4:-1]) else "hml"


def score(f: Path, max_clips: int = 0) -> dict:
    t_load = time.time()
    z = np.load(f, allow_pickle=False)
    joints, contacts = z["joints"], z["contacts"]          # read once, then slice in memory
    lens = z["m_lens"].astype(int)
    load_s = time.time() - t_load
    ds = dataset_of(f)
    spec, fps = (KIT, float(KIT.fps)) if ds == "kit" else (None, FPS["hml"])
    if spec is not None:
        joints = joints.astype(np.float64) * spec.require_units()
    ends = np.cumsum(lens)
    n = len(lens) if not max_clips else min(max_clips, len(lens))
    rows, t0 = [], time.time()
    for i in range(n):
        e = ends[i]
        L = lens[i]
        j = joints[e - L:e].astype(np.float64)
        r = foot_contact_terms(j, contacts=contacts[e - L:e].astype(np.float64), spec=spec)
        r["T"] = float(L)
        rows.append(r)
        if (i + 1) % 1000 == 0:
            el = time.time() - t0
            print(f"    {f.name}: {i + 1}/{n} clips, {el:.0f} s, ETA {el / (i + 1) * (n - i - 1):.0f} s", flush=True)
    sec = time.time() - t0
    agg = {"dataset": ds, "clips": n, "clips_in_file": int(len(lens)), "load_s": round(load_s, 2),
           "seconds": sec, "s_per_clip": sec / max(n, 1)}
    for p in ("fs", "fsh"):
        disp = np.array([r[f"{p}_contact_disp"] for r in rows])
        steps = np.array([r[f"{p}_contact_steps"] for r in rows])
        T = np.array([r["T"] for r in rows])
        allst = np.array([r["fs_all_steps"] for r in rows])
        has = steps > 0
        agg[p] = {
            "sliding": float(np.mean(disp / T * fps)),
            "contact_speed_pooled": float(disp.sum() / steps.sum() * fps) if steps.sum() > 0 else float("nan"),
            "contact_speed_clip_mean": float(np.mean(disp[has] / steps[has] * fps)) if has.any() else float("nan"),
            "clips_without_contact": int((~has).sum()),
            "contact_rate": float(steps.sum() / allst.sum()) if allst.sum() > 0 else float("nan"),
        }
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--runs", nargs="*", default=[], help="run folders (default: everything under --root)")
    ap.add_argument("--list", action="store_true", help="only list the files that would be scored")
    ap.add_argument("--max-clips", type=int, default=0, help="pilot: the first N clips of each file")
    ap.add_argument("--max-files", type=int, default=0, help="pilot: the first N files")
    ap.add_argument("--budget-min", type=float, default=0.0,
                    help="with --max-clips: exit 3 if the estimated full run exceeds this many minutes")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    files = find_files(a.root, a.runs)
    print(f"{len(files)} generated-joint files", flush=True)
    if a.list:
        for f in files:
            print(f"  {f}")
        return
    if a.max_files:
        files = files[:a.max_files]
    res, total_clips, t0 = {}, 0, time.time()
    for f in files:
        key = str(f)
        try:
            res[key] = score(f, a.max_clips)
        except Exception as exc:                           # keep going; record the failure
            res[key] = {"error": repr(exc)}
            print(f"  {f}: FAILED {exc!r}", flush=True)
            continue
        total_clips += res[key]["clips"]
        print(f"  {f}: {res[key]['clips']} clips, {res[key]['s_per_clip'] * 1000:.2f} ms/clip", flush=True)
    # change against the FP32 file of the same folder and replication
    for key, r in res.items():
        m = NAME.match(Path(key).name)
        if "error" in r or not m or m["label"] == "FP32":
            continue
        ref = res.get(str(Path(key).with_name(f"FP32_rep{m['rep']}.npz")))
        if not ref or "error" in ref or ref["clips"] != r["clips"]:
            continue
        r["change_vs_FP32_pct"] = {p: {k: 100.0 * (r[p][k] / ref[p][k] - 1.0)
                                       for k in ("sliding", "contact_speed_pooled", "contact_speed_clip_mean", "contact_rate")
                                       if ref[p][k] and np.isfinite(ref[p][k])} for p in ("fs", "fsh")}
    el = time.time() - t0
    if a.max_clips and total_clips:
        ok = [r for r in res.values() if "error" not in r]
        per = sum(r["seconds"] for r in ok) / total_clips                     # scoring, per clip
        load = sum(r["load_s"] for r in ok) / len(ok)                          # reading, per file
        full = sum(r["clips_in_file"] for r in ok)
        n_files = len(find_files(a.root, a.runs)) if a.max_files else len(files)
        est = (load * n_files + per * full * n_files / len(ok)) / 60
        print(f"pilot: {total_clips} clips in {el:.1f} s ({per * 1000:.2f} ms/clip scoring, {load:.2f} s/file loading); "
              f"full run of {n_files} files about {est:.1f} min", flush=True)
        if a.budget_min and est is not None and est > a.budget_min:
            print(f"estimated {est:.1f} min exceeds the budget of {a.budget_min} min: stopping", flush=True)
            if a.out:
                a.out.write_text(json.dumps({"pilot": res, "estimate_min": est}, indent=1))
            sys.exit(3)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
