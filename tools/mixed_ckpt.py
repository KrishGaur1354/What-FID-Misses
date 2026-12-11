"""Phase C2: build mixed-precision GPTQ checkpoints at one fixed size budget.

    python tools/mixed_ckpt.py --ckpt $LT2M/checkpoints/hml3d.ckpt --repo $LT2M \
        --calib .../calib_train_n512_s0.pt --screen results/c1/375071/results.json \
        --grad results/c1/375071/grad_scores.json --out-dir $LT2M/checkpoints/quant

Budget: the bytes of uniform W<budget-bits> (default 5; integer weights + FP16 scales).
Every layer is quantized with GPTQ at its allocated bit-width (calibration statistics
from the train split). Allocations written (``hml3d_mix_<name>.ckpt``):

    at the budget
      uniform5     every layer W5 (the reference)
      firstlast    first and last layers W8, the rest W5, lowered to W4 in order of smallest
                   max-abs INT4 weight error until the budget is met (standard practice)
      dapq         DA-PTQ style: layers by gradient magnitude, top ones to W8 while they fit
      taylor       greedy on the first-order score |dL/dW x dW| (train captions)
      fid          greedy on the measured FID increase of the one-layer INT4 screen
      phys         greedy on the measured physics damage of the same screen
      phys_pen     as phys with ground penetration as a fifth measure (sensitivity analysis only)
      mixdq       MixDQ-style baseline: exact integer program over the FID and physics
                   scores of the same screen, each normalised, equal weights
    below the budget (reported with their own size)
      uniform4     every layer W4
      w4_head8     W4, output head W8
      w4_firstlast8  W4, first and last layers W8

The ``fid`` and ``phys`` scores must come from a screen on the VALIDATION split
(``sensitivity.py --split val``), so that no allocation is tuned on the test clips it is
scored on; ``dapq`` and ``taylor`` use train captions. ``--screen-test`` only reports how
well the validation screen agrees with the earlier test-split screen.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantize_ckpt as qc                                    # noqa: E402
from haarq import mixed_alloc as ma                           # noqa: E402
from haarq import ptq                                         # noqa: E402
from haarq.ptq_calib import load_stats                        # noqa: E402

FIRST, LAST = "denoiser.m_input_proj.weight", "denoiser.m_output_proj.weight"
PHYS = ("bls_violation_rate", "avg_jerk", "foot_sliding", "foot_sliding_h")
# Sensitivity analysis only (protocol the authors' research log 2026-12-07e): the same rule with penetration
# added as a fifth measure. ``phys`` above stays the reported allocation whatever this gives.
PHYS_PEN = PHYS + ("ground_penetration",)


def screen_scores(results: list, measures=PHYS) -> tuple:
    """(FID increase, physics damage) per key from a C1 weight screen; physics damage is the
    mean relative increase over ``measures``."""
    base = results[0]
    fid, phys = {}, {}
    for r in results:
        if r.get("kind") != "weight":
            continue
        n = r["reps"]
        fid[r["key"]] = r["FID"] - base[f"FID_first_{n}"]
        phys[r["key"]] = float(np.mean([r[f"gen_{m}"] / base[f"gen_{m}_first_{n}"] - 1.0 for m in measures]))
    return fid, phys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--repo", default="")
    ap.add_argument("--calib", required=True, type=Path)
    ap.add_argument("--screen", required=True, type=Path,
                    help="results.json of the one-layer weight screen that ranks the layers")
    ap.add_argument("--screen-split", default="val", help="split that screen was measured on (recorded)")
    ap.add_argument("--screen-test", type=Path,
                    help="results.json of the same screen on the test split: only compared, never used")
    ap.add_argument("--grad", required=True, type=Path, help="grad_scores.json of the C1 run")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--budget-bits", type=int, default=5)
    ap.add_argument("--only", nargs="+", default=[], help="build only these allocations")
    ap.add_argument("--tag", default="", help="suffix of the checkpoint and manifest names, e.g. _s1 for a calibration seed")
    ap.add_argument("--dry-run", action="store_true", help="print the allocations, write no checkpoint")
    args = ap.parse_args()

    if args.repo:
        sys.path.insert(0, str(Path(args.repo).resolve()))
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    keys = qc.select_keys(state, "denoiser.", "embed")
    shapes = {k: (state[k].numel(), state[k].shape[0]) for k in keys}
    stats, cmeta = load_stats(args.calib)
    if cmeta.get("split") != "train":
        sys.exit("GPTQ statistics must come from the train split")
    screen = json.loads(args.screen.read_text())
    fid, phys = screen_scores(screen)
    _, phys_pen = screen_scores(screen, PHYS_PEN)
    grads = json.loads(args.grad.read_text())["layers"]
    missing = [k for k in keys if k not in fid or k not in grads or k not in stats]
    if missing:
        sys.exit(f"scores or statistics missing for {len(missing)} layers, e.g. {missing[:2]}")

    budget = ma.uniform_budget(shapes, args.budget_bits)
    werr = {k: float(((ptq.quant_maxabs(state[k].float(), ma.LADDER[0]) - state[k].float()) ** 2).sum()) for k in keys}
    lower_order = sorted(keys, key=lambda k: werr[k])
    split = args.screen_split
    agreement = None
    if args.screen_test:                                # how well does the screen transfer between splits?
        from haarq.analysis import spearman
        tf, tp = screen_scores(json.loads(args.screen_test.read_text()))
        agreement = {"fid": spearman([fid[k] for k in keys], [tf[k] for k in keys]),
                     "physics": spearman([phys[k] for k in keys], [tp[k] for k in keys]),
                     "top10_fid_overlap": len(set(sorted(keys, key=lambda k: -fid[k])[:10])
                                              & set(sorted(keys, key=lambda k: -tf[k])[:10])),
                     "top10_physics_overlap": len(set(sorted(keys, key=lambda k: -phys[k])[:10])
                                                  & set(sorted(keys, key=lambda k: -tp[k])[:10]))}
        print(f"screen on {split} vs screen on test, Spearman over {len(keys)} layers: "
              f"FID {agreement['fid']:.2f}, physics {agreement['physics']:.2f}; top-10 overlap "
              f"{agreement['top10_fid_overlap']} (FID), {agreement['top10_physics_overlap']} (physics)", flush=True)
    low = {k: ma.LADDER[0] for k in keys}
    allocs = {
        "uniform5": ({k: args.budget_bits for k in keys}, "uniform", "none"),
        "firstlast": (ma.allocate_pinned(shapes, [FIRST, LAST], budget, lower_order, args.budget_bits),
                      "first and last layers W8, rest W5, lowered to W4 by smallest max-abs INT4 weight error until the budget is met", "none"),
        "dapq": (ma.allocate_topk(shapes, {k: grads[k]["output"]["grad"] for k in keys}, budget), "gradient magnitude, top-k to W8 (DA-PTQ style)", "train"),
        "taylor": (ma.allocate_ladder(shapes, {k: grads[k]["output"]["taylor"] for k in keys}, budget), "first-order |g x dW|, greedy", "train"),
        "fid": (ma.allocate_ladder(shapes, fid, budget), "measured FID increase (one-layer screen), greedy", split),
        "phys": (ma.allocate_ladder(shapes, phys, budget), "measured physics damage (one-layer screen), greedy", split),
        "phys_pen": (ma.allocate_ladder(shapes, phys_pen, budget),
                     "as phys, with ground penetration as a fifth measure (sensitivity analysis, 2026-12-07)", split),
        "mixdq": (ma.allocate_ip(shapes, {"fid": fid, "phys": phys}, budget),
                  "integer program over normalised FID and physics screen scores, equal weights (MixDQ style)", split),
        "uniform4": (dict(low), "uniform, below budget", "none"),
        "w4_head8": ({**low, LAST: 8}, "W4 with the output head at W8, below budget", "none"),
        "w4_firstlast8": ({**low, FIRST: 8, LAST: 8}, "W4 with first and last layers at W8, below budget", "none"),
    }
    if args.only:
        allocs = {k: v for k, v in allocs.items() if k in args.only}

    fp_bytes = sum(v.numel() * 4.0 for k, v in state.items()
                   if k.startswith("denoiser.") and torch.is_tensor(v) and v.is_floating_point())
    other = fp_bytes - sum(state[k].numel() * 4.0 for k in keys)       # parameters kept FP32
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": str(args.ckpt), "method": "gptq, per-layer bit-width", "ladder": list(ma.LADDER),
                "budget_bits": args.budget_bits, "budget_bytes": budget,
                "calibration": {k: cmeta.get(k) for k in ("split", "n_clips", "seed", "job_id")},
                "screen": str(args.screen), "grad": str(args.grad),
                "screen_split": split, "screen_vs_test_agreement": agreement,
                "note": "fid / phys allocations use the screen on screen_split; a screen on the test split, "
                        "if given, is only compared with it",
                "git_commit": qc.git_commit(), "job_id": os.environ.get("SLURM_JOB_ID", ""), "allocations": {}}
    cache = {}
    for name, (bits, rule, split) in allocs.items():
        d = ma.describe(shapes, bits, budget)
        comp = fp_bytes / (d["bytes"] + other)
        at_budget = d["bytes"] <= budget + 1e-6
        print(f"{name:14s} {comp:.2f}x  mean {d['mean_bits']:.2f} bits  fill {100 * d['fill']:.1f}%  "
              f"layers per bits {d['layers_per_bits']}  head W{bits[LAST]}  ({rule})", flush=True)
        if name not in ("uniform4", "w4_head8", "w4_firstlast8") and not at_budget:
            sys.exit(f"{name} exceeds the budget")
        entry = {"rule": rule, "score_split": split, "compression": comp, **d, "bits": bits}
        if not args.dry_run:
            t0 = time.time()
            q = dict(state)
            for k in keys:
                if (k, bits[k]) not in cache:
                    cache[(k, bits[k])] = ptq.quantize_weight(state[k].float(), bits[k], "gptq", stats=stats[k]).to(state[k].dtype)
                q[k] = cache[(k, bits[k])]
            path = out / f"{Path(args.ckpt).stem}_mix_{name}{args.tag}.ckpt"   # hml3d_mix_..., kit_mix_...
            torch.save({**ckpt, "state_dict": q}, path)
            entry.update(path=str(path), seconds=round(time.time() - t0, 1))
        manifest["allocations"][name] = entry
    mpath = out / f"mixed_manifest{args.tag}.json"
    mpath.write_text(json.dumps(manifest, indent=1))
    print(f"budget: uniform W{args.budget_bits} = {budget / 1e6:.3f} MB of quantized weights; wrote {mpath}")


if __name__ == "__main__":
    main()
