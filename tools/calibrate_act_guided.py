"""8-bit activation ranges chosen on the guided output (in the spirit of Shafi and Suma, arXiv 2607.08241, who
calibrate on the guided output instead of the guidance gap). Baseline for the last-step guidance gate (the authors' research log
2026-11-06c, review item M2).

The main tables use per-step percentile ranges (0.01 / 99.99 per layer input and sampler step, `calibrate_act.py`),
which have no objective. Here every quantization point gets one clipping factor r (its per-step ranges are scaled by
r, zero kept inside), chosen by a greedy pass over the points in network order to minimise the mean squared error
of the GUIDED prediction x_u + s (x_c - x_u) against FP32, over denoiser calls recorded from the FP32 sampler on
train captions (all 10 steps, both branches). All other points stay quantized with their current factors.

    python tools/calibrate_act_guided.py --lt2m $LT2M --ckpt $QDIR/hml3d_int8.ckpt --fp-ckpt $LT2M/checkpoints/hml3d.ckpt \
        --act-calib $QDIR/act_train_n512_s0.json --n-clips 64 --out $QDIR/act_guided_s0.json
    # eval: eval_biomech.py --act LABEL=pct_step:8 --act-calib LABEL=$QDIR/act_guided_s0.json

Train split only. Needs the GPU (Mamba's module path is used while hooks are active).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))

GRID = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
FIELDS_LO, FIELDS_HI = ("min", "lo999", "lo9999"), ("max", "hi999", "hi9999")


def scaled(layer: dict, r: float) -> dict:
    """The layer's per-step ranges multiplied by r (0 stays inside, as `act_quant.ranges_for` requires)."""
    out = dict(layer)
    for f in FIELDS_LO:
        out[f] = [min(v * r, 0.0) for v in layer[f]]
    for f in FIELDS_HI:
        out[f] = [max(v * r, 0.0) for v in layer[f]]
    return out


def greedy_factors(keys: Sequence[str], loss: Callable[[Dict[str, float]], float], grid=GRID,
                   log: Callable[[str], None] = lambda s: None) -> tuple:
    """One greedy pass: for each key in order, the factor in `grid` that minimises `loss` with the others fixed.
    Returns (factors, loss at all-1, final loss)."""
    fac = {k: 1.0 for k in keys}
    l0 = best = loss(fac)
    t0 = time.time()
    for i, k in enumerate(keys):
        for r in grid:
            if r == fac[k]:
                continue
            trial = dict(fac, **{k: r})
            l = loss(trial)
            if l < best:
                best, fac = l, trial
        left = (time.time() - t0) / (i + 1) * (len(keys) - i - 1)
        log(f"  {i + 1}/{len(keys)} {k}: r={fac[k]}  loss {best:.4e} ({best / l0:.3f} of the start), about {left / 60:.1f} min left")
    return fac, l0, best


def main() -> None:
    import torch
    from calibrate import build_train, seed_all
    from brecq_quant import to_cpu_clone, to_dev
    from haarq.act_quant import ActQuantizer, load_act_stats, save_act_stats
    from haarq.ptq_calib import slow_path

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lt2m", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, help="weights the ranges are for (e.g. max-abs W8)")
    ap.add_argument("--fp-ckpt", required=True, help="FP32 checkpoint: reference outputs and the recorded inputs")
    ap.add_argument("--act-calib", required=True, help="per-step percentile ranges (calibrate_act.py), the start point")
    ap.add_argument("--mode", default="pct_step")
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--n-clips", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-minutes", type=float, default=30, help="stop before the search if it would take longer")
    args = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)

    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    dataset, model, cfg = build_train(args.lt2m.resolve(), out.parent, args.batch_size)
    if not getattr(dataset, "is_train", False):
        sys.exit("calibration must use the train split")

    def load(path):
        st = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        return {k.replace("_orig_mod.", ""): v for k, v in st.items()}

    dev = "cuda"
    model.load_state_dict(load(args.fp_ckpt), strict=False)
    model.to(dev).eval()
    den = model.ema_denoiser.model if getattr(model, "ema_denoiser", None) is not None else model.denoiser
    s = float(model.hparams.guidance_scale)

    seed_all(args.seed)
    from src.data.utils import gcn_collate
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0,
                                         collate_fn=gcn_collate, generator=torch.Generator().manual_seed(args.seed))
    calls, seen = [], 0
    h = den.register_forward_pre_hook(lambda m, a: calls.append(tuple(to_cpu_clone(x) for x in a)))
    with torch.no_grad():
        for batch in loader:
            if seen >= args.n_clips:
                break
            length = batch["motion_len"].to(dev)
            model.sample_motion(batch["motion"][:, :int(length.max())].to(dev), length, list(batch["text"]))
            seen += len(batch["text"])
    h.remove()
    steps = int(cfg.model.step_num)
    assert len(calls) % steps == 0, "every sampling run must make exactly step_num denoiser calls"
    log(f"{seen} train clips, {len(calls)} denoiser calls")

    def guided(o):
        c, u = o.chunk(2)
        return u + s * (c - u)

    with torch.no_grad():
        ref = [guided(den(*to_dev(c, dev))).float() for c in calls]
    qden = copy.deepcopy(den)
    qstate = load(args.ckpt)
    prefix = "ema_denoiser.model." if getattr(model, "ema_denoiser", None) is not None else "denoiser."
    sub = {k[len(prefix):]: v for k, v in qstate.items() if k.startswith(prefix)}
    res = qden.load_state_dict(sub, strict=False)
    if not sub or res.unexpected_keys or any(k.endswith(".weight") for k in res.missing_keys):
        sys.exit(f"quantized weights did not load: {len(sub)} keys, unexpected {res.unexpected_keys[:3]}, "
                 f"missing {[k for k in res.missing_keys if k.endswith('.weight')][:3]}")
    log(f"quantized weights: {len(sub)} tensors from {args.ckpt}")
    qden.to(dev).eval()
    stats, meta = load_act_stats(args.act_calib)

    def loss(fac: Dict[str, float]) -> float:
        st = {k: scaled(v, fac.get(k, 1.0)) for k, v in stats.items()}
        aq = ActQuantizer(qden, st, args.mode, args.bits)          # step = call count mod n_steps, from 0
        tot = n = 0.0
        try:
            with torch.no_grad(), slow_path(qden):
                for c, r in zip(calls, ref):
                    a = to_dev(c, dev)
                    m = a[1][: r.shape[0]].to(r.dtype).unsqueeze(-1)       # valid frames of the conditional half
                    tot += float((((guided(qden(*a)).float() - r) ** 2) * m).sum())
                    n += float(m.sum()) * r.shape[-1]
        finally:
            aq.remove()
        return tot / max(n, 1.0)

    keys = ActQuantizer(qden, stats, args.mode, args.bits)
    order = list(keys.keys)
    keys.remove()
    t0 = time.time()
    loss({})
    est = (time.time() - t0) * len(order) * (len(GRID) - 1) / 60
    log(f"one evaluation {time.time() - t0:.1f} s; {len(order)} points x {len(GRID) - 1} factors: about {est:.0f} min")
    if est > args.max_minutes:
        sys.exit(f"estimated {est:.0f} min > --max-minutes {args.max_minutes:.0f}: lower --n-clips (nothing written)")
    fac, l0, l1 = greedy_factors(order, loss, log=log)
    new = {k: scaled(v, fac.get(k, 1.0)) for k, v in stats.items()}
    save_act_stats(out, new, {**meta, "source": "calibrate_act_guided.py", "start": str(args.act_calib), "mode": args.mode,
                              "objective": "guided-output MSE vs FP32", "guidance_scale": s, "grid": list(GRID),
                              "factors": fac, "loss_start": l0, "loss_final": l1, "n_clips": seen, "split": "train"})
    log(f"guided-output error {l0:.4e} -> {l1:.4e} ({l1 / l0:.3f}); "
        f"{sum(1 for v in fac.values() if v < 1)} of {len(fac)} points clipped; wrote {out}")


if __name__ == "__main__":
    main()
