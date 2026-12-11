"""Guidance-scale test: does guidance amplify an error made on the last sampler step by
sqrt(s^2 + (s-1)^2)? (plan addition 1, week 1 of the plan to submission)

Light-T2M predicts x0. On the last step the sampler output is the guided prediction
u + s (c - u) = s c - (s - 1) u, so an error confined to that step reaches the output as
s e_c - (s - 1) e_u. Independent branch errors of equal size would be amplified by
sqrt(s^2 + (s-1)^2) = 2.2, 5.0 and 7.8 at s = 2, 4, 6, relative to guidance off on the
last step (output c, error e_c); fully correlated ones of equal size by 1.

For each scale the FP32 checkpoint samples every test batch twice on the same noise: in
FP32, and with 8-bit activations on the last step only (pct_step ranges, as in W8A8), so
steps 1 to 9 are identical and the difference is the last-step error alone. Both runs use
Mamba's module path (``slow_path``), so the fused kernel is not part of the difference; a
third FP32 run on the first batches measures the run-to-run floor.

Per clip, over valid frames, in the model's normalised feature space:
  e_c, e_u  last-step x0 errors of the conditional and the unconditional branch
  e_out     error of the sampler output
  pred      s e_c - (s - 1) e_u; e_out = coef * pred if the last step is linear in x0
and, from the joints, the root-relative joint shift (mm) and the mean jerk of both outputs,
for the guided output and for the conditional x0 alone (guidance off on the last step).
The same error sums are kept for the third difference in time of each error (the part of it
that jerk sees), so the branch correlation and the amplification are also reported for the
frame-to-frame jitter alone ("_hf").
Writes per_clip.csv and summary.json: statistics of generated motion only, no motion.

Activation ranges were calibrated at s = 4; at s = 2 and 6 the last-step activations are
quantized with the ranges of another scale.

    python tools/guidance_scale_test.py --lt2m $LT2M --ckpt $LT2M/checkpoints/hml3d.ckpt \
        --act-calib $QDIR/act_train_n512_s0.json --scales 2,4,6 --out $OUT/scale_test
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]           # 
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from eval_biomech import FPS, build, load_weights, seed_all                # noqa: E402
from haarq.act_quant import ActQuantizer, load_act_stats, parse_act_spec  # noqa: E402
from haarq.ptq_calib import slow_path                                    # noqa: E402

FIELDS = ("scale", "idx", "name", "length", "nel", "cc", "uu", "cu", "oo", "pp", "op", "ff",
          "nel3", "cc3", "uu3", "cu3", "oo3", "pp3",
          "shift_mm", "shift_c_mm", "jerk_fp", "jerk_q", "jerk_c_fp", "jerk_c_q")


def independent_factor(s: float) -> float:
    """Amplification of independent, equal-size branch errors at guidance scale s."""
    return math.sqrt(s * s + (s - 1) ** 2)


def per_clip_jerk(p: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    """Mean jerk magnitude (m/s^3) over joints and valid frames. p (B, L, J, 3) in metres."""
    j = (p[:, 3:] - 3 * p[:, 2:-1] + 3 * p[:, 1:-2] - p[:, :-3]).norm(dim=-1).mean(-1) * FPS ** 3
    ok = (torch.arange(j.shape[1], device=p.device)[None] < (length[:, None] - 3)).float()
    return (j * ok).sum(1) / ok.sum(1).clamp(min=1)


def per_clip_shift_mm(a: torch.Tensor, b: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    """Mean root-relative joint distance (mm) between two motions over valid frames."""
    d = ((a - a[:, :, :1]) - (b - b[:, :, :1])).norm(dim=-1).mean(-1)
    ok = (torch.arange(d.shape[1], device=a.device)[None] < length[:, None]).float()
    return 1000 * (d * ok).sum(1) / ok.sum(1)


def summarise(rows: list, scales: list, n_boot: int = 1000) -> dict:
    out = {}
    rng = np.random.default_rng(0)
    for s in scales:
        r = [x for x in rows if x["scale"] == s]
        col = {k: np.array([x[k] for x in r], float) for k in FIELDS[3:]}
        cc, uu, cu, oo, pp, op = (col[k].sum() for k in ("cc", "uu", "cu", "oo", "pp", "op"))
        nel = col["nel"].sum()
        idx = rng.integers(0, len(r), (n_boot, len(r)))
        boot = np.sqrt(col["pp"][idx].sum(1) / col["cc"][idx].sum(1))
        floor = ~np.isnan(col["ff"])
        ex = col["jerk_q"] - col["jerk_fp"]
        ex_c = col["jerk_c_q"] - col["jerk_c_fp"]

        def ci(v):
            m = v[idx].mean(1)
            return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
        out[str(s)] = {
            "n_clips": len(r),
            "rms_e_c": float(np.sqrt(cc / nel)), "rms_e_u": float(np.sqrt(uu / nel)),
            "rho_c_u": float(cu / np.sqrt(cc * uu)),
            "rms_out": float(np.sqrt(oo / nel)), "rms_pred": float(np.sqrt(pp / nel)),
            # least-squares coefficient of e_out on pred, and what is left unexplained
            "coef_out_on_pred": float(op / pp),
            "resid_rel": float(np.sqrt(max(oo - op * op / pp, 0.0) / oo)) if oo > 0 else float("nan"),
            # guided error / guidance-off error at the same step-10 input (pooled), 95% bootstrap CI
            "factor": float(np.sqrt(pp / cc)),
            "factor_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "factor_out": float(np.sqrt(oo / cc)),
            "factor_independent": independent_factor(s),
            "floor_rms": float(np.sqrt(col["ff"][floor].sum() / col["nel"][floor].sum()))
            if floor.any() else None,
            "shift_mm_guided": ci(col["shift_mm"]), "shift_mm_guidance_off_last": ci(col["shift_c_mm"]),
            "jerk_fp": float(col["jerk_fp"].mean()), "jerk_c_fp": float(col["jerk_c_fp"].mean()),
            "excess_jerk_guided": ci(ex), "excess_jerk_guidance_off_last": ci(ex_c),
        }
        # the same for the third difference in time (frame-to-frame jitter)
        cc3, uu3, cu3, oo3, pp3 = (col[k].sum() for k in ("cc3", "uu3", "cu3", "oo3", "pp3"))
        boot3 = np.sqrt(col["pp3"][idx].sum(1) / col["cc3"][idx].sum(1))
        out[str(s)].update({
            "rho_c_u_hf": float(cu3 / np.sqrt(cc3 * uu3)),
            "factor_hf": float(np.sqrt(pp3 / cc3)),
            "factor_hf_ci95": [float(np.percentile(boot3, 2.5)), float(np.percentile(boot3, 97.5))],
            "factor_out_hf": float(np.sqrt(oo3 / cc3)),
            "hf_share_of_e_c": float(np.sqrt((cc3 / col["nel3"].sum()) / (cc / nel))),
        })
    if "4.0" in out:
        for k, v in out.items():
            v["factor_vs_s4"] = v["factor"] / out["4.0"]["factor"]
            v["factor_independent_vs_s4"] = v["factor_independent"] / out["4.0"]["factor_independent"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lt2m", required=True, type=Path, help="Light-T2M repo root")
    ap.add_argument("--ckpt", required=True, help="FP32 checkpoint")
    ap.add_argument("--act-calib", required=True, type=Path, help="ranges from tools/calibrate_act.py")
    ap.add_argument("--act", default="pct_step:8", help="mode:bits[:skip=regex] of the last-step quantizer")
    ap.add_argument("--scales", default="2,4,6")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-clips", type=int, default=0, help="first N test clips (0 = all)")
    ap.add_argument("--floor-batches", type=int, default=2,
                    help="batches per scale with a second FP32 run (run-to-run floor)")
    ap.add_argument("--max-minutes", type=float, default=45,
                    help="stop after the first batch if the estimated run time is longer")
    ap.add_argument("--override", action="append", default=[], help="Hydra override of the model config, repeatable, e.g. model.step_num=20 or +model.sample_scheduler.lower_order_final=false")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    scales = [float(s) for s in args.scales.split(",")]
    stats, meta = load_act_stats(args.act_calib.resolve())
    if meta.get("split") != "train":
        sys.exit("activation ranges must be calibrated on the train split")
    spec = parse_act_spec(args.act)
    if spec["steps"] is not None or spec["fp16_steps"] is not None:
        sys.exit("--act sets the mode, bits and skip only; the step is always the last one")

    dm, model = build(args.lt2m.resolve(), out, args.batch_size, extra=args.override)
    dataset = dm.test_dataset
    from src.data.humanml.scripts.motion_process import recover_from_ric
    from src.data.utils import gcn_collate
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                         num_workers=0, collate_fn=gcn_collate)
    load_weights(model, args.ckpt)
    model.to("cuda").eval()
    net = model.ema_denoiser.model if model.ema_denoiser is not None else model.denoiser
    steps = [int(t) for t in model.sample_scheduler.timesteps]
    last = len(steps) - 1
    if len(next(iter(stats.values()))["min"]) != len(steps):
        sys.exit("activation ranges and the sampler have different step counts")

    grab = {}

    def keep_last(module, inputs, output):            # denoiser(motion, mask, timestep, text)
        if steps.index(int(inputs[2].reshape(-1)[0])) == last:
            grab["x0"] = output.detach().float()
    handle = net.register_forward_hook(keep_last)

    def run(motion, length, text, seed):
        torch.manual_seed(seed)                       # same initial noise for every run of a batch
        y = model.sample_motion(motion, length, text).float()
        return y, grab.pop("x0")

    def joints(x):
        return recover_from_ric(dataset.inv_transform(x).float(), 22)

    n_clips = len(dataset) if args.n_clips <= 0 else min(args.n_clips, len(dataset))
    n_batches = math.ceil(n_clips / args.batch_size)
    total, done, t0 = len(scales) * n_batches, 0, time.time()
    base = float(model.hparams.guidance_scale)
    rows = []
    print(f"test clips {n_clips} in {n_batches} batches, scales {scales}, last step {last}, "
          f"A{spec['bits']} {spec['mode']} on step {last} only", flush=True)
    with open(out / "per_clip.csv", "w", newline="", encoding="utf-8") as fh, \
            torch.no_grad(), slow_path(net):
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        try:
            for s in scales:
                model.hparams.guidance_scale = s
                seed_all(args.seed)                   # same clips, captions and crops at every scale
                for b, batch in enumerate(loader):
                    if b >= n_batches:
                        break
                    motion = batch["motion"].cuda()
                    length = batch["motion_len"].cuda()
                    text = batch["text"]
                    seed = args.seed + b
                    y_f, x_f = run(motion, length, text, seed)
                    aq = ActQuantizer(net, stats, spec["mode"], spec["bits"], skip=spec["skip"], steps=[last])
                    try:
                        y_q, x_q = run(motion, length, text, seed)
                    finally:
                        aq.remove()
                    y_r = run(motion, length, text, seed)[0] if b < args.floor_batches else None

                    m = (torch.arange(motion.shape[1], device=motion.device)[None]
                         < length[:, None]).float()[..., None]
                    c_f, u_f = x_f.chunk(2)
                    c_q, u_q = x_q.chunk(2)
                    e_c, e_u, e_o = c_q - c_f, u_q - u_f, y_q - y_f
                    pred = s * e_c - (s - 1) * e_u

                    def ssum(a, z, mask=m):
                        return (a * z * mask).sum(dim=(1, 2)).tolist()

                    def d3(a):                             # third difference in time
                        return a[:, 3:] - 3 * a[:, 2:-1] + 3 * a[:, 1:-2] - a[:, :-3]
                    m3 = (torch.arange(motion.shape[1] - 3, device=motion.device)[None]
                          < (length[:, None] - 3)).float()[..., None]
                    c3, u3, o3, p3 = d3(e_c), d3(e_u), d3(e_o), d3(pred)
                    sums = {"cc": ssum(e_c, e_c), "uu": ssum(e_u, e_u), "cu": ssum(e_c, e_u),
                            "oo": ssum(e_o, e_o), "pp": ssum(pred, pred), "op": ssum(e_o, pred),
                            "ff": ssum(y_r - y_f, y_r - y_f) if y_r is not None else [float("nan")] * len(text),
                            "nel3": (m3.sum(dim=(1, 2)) * motion.shape[2]).tolist(),
                            "cc3": ssum(c3, c3, m3), "uu3": ssum(u3, u3, m3), "cu3": ssum(c3, u3, m3),
                            "oo3": ssum(o3, o3, m3), "pp3": ssum(p3, p3, m3)}
                    j_f, j_q = joints(y_f), joints(y_q)
                    jc_f, jc_q = joints(c_f * m), joints(c_q * m)
                    vals = {"shift_mm": per_clip_shift_mm(j_q, j_f, length).tolist(),
                            "shift_c_mm": per_clip_shift_mm(jc_q, jc_f, length).tolist(),
                            "jerk_fp": per_clip_jerk(j_f, length).tolist(),
                            "jerk_q": per_clip_jerk(j_q, length).tolist(),
                            "jerk_c_fp": per_clip_jerk(jc_f, length).tolist(),
                            "jerk_c_q": per_clip_jerk(jc_q, length).tolist()}
                    for i, n in enumerate(length.tolist()):
                        idx = b * args.batch_size + i
                        row = {"scale": s, "idx": idx, "name": dataset.idx2name[idx], "length": n,
                               "nel": n * motion.shape[2], **{k: v[i] for k, v in sums.items()},
                               **{k: v[i] for k, v in vals.items()}}
                        rows.append(row)
                        writer.writerow(row)
                    fh.flush()
                    done += 1
                    el = time.time() - t0
                    if done == 1:
                        t_first = el                  # includes warm-up
                        print(f"first batch {el:.1f} s", flush=True)
                    if done == min(3, total):
                        per = (el - t_first) / max(done - 1, 1) if done > 1 else el
                        est = (el + per * (total - done)) / 60
                        print(f"{per:.2f} s per batch ({per / len(text):.4f} s per clip) after warm-up; "
                              f"estimated {est:.1f} min for {total} batches", flush=True)
                        if est > args.max_minutes:
                            sys.exit(f"estimate {est:.1f} min > --max-minutes {args.max_minutes}; "
                                     "rerun with --n-clips")
                    if done > 3 and (done % 5 == 0 or done == total):
                        print(f"  s={s:g} batch {b + 1}/{n_batches}  {done}/{total}  "
                              f"{el / 60:.1f} min, about {el / done * (total - done) / 60:.1f} min left",
                              flush=True)
        finally:
            handle.remove()
            model.hparams.guidance_scale = base

    summary = {"scales": summarise(rows, scales),
               "config": {"ckpt": args.ckpt, "act": args.act, "act_calib": str(args.act_calib),
                          "last_step": last, "seed": args.seed, "n_clips": len(rows) // len(scales),
                          "floor_batches": args.floor_batches, "batch_size": args.batch_size,
                          "overrides": args.override, "steps": len(steps)}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n s   factor [95% CI]        indep.  rho(e_c,e_u)  coef   excess jerk guided / off-last (m/s^3)"
          "   | jitter only: rho, factor [95% CI]")
    for k, v in summary["scales"].items():
        print(f" {float(k):g}   {v['factor']:.2f} [{v['factor_ci95'][0]:.2f}, {v['factor_ci95'][1]:.2f}]"
              f"   {v['factor_independent']:.2f}   {v['rho_c_u']:+.3f}      {v['coef_out_on_pred']:.3f}"
              f"  {v['excess_jerk_guided'][0]:+.3f} / {v['excess_jerk_guidance_off_last'][0]:+.3f}"
              f"   | {v['rho_c_u_hf']:+.3f}, {v['factor_hf']:.2f} [{v['factor_hf_ci95'][0]:.2f}, {v['factor_hf_ci95'][1]:.2f}]")
    print(f"wrote {out / 'per_clip.csv'} and {out / 'summary.json'}")


if __name__ == "__main__":
    main()
