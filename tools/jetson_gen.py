"""What does FP16 on the Jetson cost in FID and physics? Generate on the board, score on the laptop.

The TensorRT engines have a fixed length of 196 frames, so the test is run on the test
clips that are 196 frames long (all frames valid, as the exported graph assumes). The
engines get the same text embeddings and the same start noise; the strict FP32 engine
(``trtexec --noTF32``) reproduces PyTorch to 1e-6 and is the reference.

    1. the data server (inside a job): evaluator embeddings of the real test motions
         python tools/jetson_gen.py real-emb --lt2m $LT2M --hml $HML --out $OUT/real_emb.npz
    2. laptop: text embeddings + start noise for the 196-frame test clips
         python tools/jetson_gen.py make-pack --clips results/375401/per_clip.csv \
             --out results/onnx/gen_pack.npz
    3. Jetson, once per engine
         python jetson_gen.py run --engine ~/onnx_test/denoiser_fp16.engine \
             --pack ~/onnx_test/gen_pack.npz --out ~/onnx_test/gen_fp16.npz
    4. laptop: FID against the real embeddings of the same clips, physics panel, paired changes
         python tools/jetson_gen.py score --real-emb results/<job>/real_emb.npz \
             --gen fp32=... --gen fp16=... --out results/jetson_fp16

The pack holds clip names, text embeddings and noise: no caption text and no motion.
Nothing here is a timing measurement.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trt_check                                                      # noqa: E402

PHYS = ("avg_jerk", "foot_sliding", "foot_sliding_h", "bls_violation_rate", "ground_penetration")


def real_emb(args):
    """Evaluator embeddings of every real test motion (no motion leaves the cluster)."""
    import torch
    import eval_biomech as eb
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    dm, model = eb.build(args.lt2m.resolve(), out.parent, args.batch_size)
    dataset = dm.test_dataset
    from src.data.utils import gcn_collate
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                         num_workers=0, collate_fn=gcn_collate)
    model.to("cuda").eval()
    embs, lens = [], []
    with torch.no_grad():
        for batch in loader:
            motion, length = batch["motion"].to("cuda"), batch["motion_len"].to("cuda")
            embs.append(model.t2m_evaluator.extract_motion_embedding(dataset.inv_transform(motion), length).float().cpu().numpy())
            lens += length.tolist()
    names = [dataset.idx2name[i] for i in range(len(lens))]
    np.savez_compressed(out, emb=np.concatenate(embs), names=np.asarray(names), lengths=np.asarray(lens, np.int16),
                        mean=np.asarray(dataset.mean, np.float32), std=np.asarray(dataset.std, np.float32))
    print(f"real-motion embeddings: {len(names)} test clips, {int((np.asarray(lens) == 196).sum())} of 196 frames; wrote {out}")


def make_pack(args):
    rows = {}
    with open(args.clips, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):                      # one caption per clip: replication 0 of the first checkpoint
            if r["rep"] != "0" or r["variant"] != "gen":
                continue
            if rows and r["ckpt"] != first:
                break
            first = r["ckpt"]
            if int(r["length"]) == args.frames:
                rows[r["name"]] = r["caption"]
    names = sorted(rows)[:args.n] if args.n else sorted(rows)
    model, den = trt_check.laptop_model()
    import torch
    cond, uncond = [], []
    with torch.no_grad():
        for i in range(0, len(names), 64):
            caps = [rows[n] for n in names[i:i + 64]]
            te = model.text_encoder(caps + [""] * len(caps), "cpu")["text_emb"].float()
            cond.append(te[:len(caps)].numpy())
            uncond.append(te[len(caps):].numpy())
    cond, uncond = np.concatenate(cond), np.concatenate(uncond)
    if np.abs(uncond - uncond[0]).max() > 1e-5:
        sys.exit("the empty-prompt embedding differs between clips")
    gen = torch.Generator().manual_seed(args.seed)
    noise = torch.randn(len(names), args.frames, 263, generator=gen).numpy().astype(np.float16)
    sched = model.sample_scheduler
    out = args.out.resolve()
    np.savez_compressed(out, names=np.asarray(names), cond=cond.astype(np.float32), uncond=uncond[0].astype(np.float32),
                        noise=noise, seed=args.seed, frames=args.frames, step_num=int(model.hparams.step_num),
                        guidance_scale=float(model.hparams.guidance_scale),
                        scheduler_class=type(sched).__name__, scheduler_config=json.dumps(dict(sched.config)))
    print(f"{len(names)} test clips of {args.frames} frames; wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")
    if args.reference:                                    # the same loop with the PyTorch denoiser, first clips only
        L = args.frames
        pt = lambda x, t, te: den(x, torch.ones(2, L, dtype=torch.bool), t,
                                  {"text_emb": te, "hidden": torch.zeros(2, 1, 512), "mask": torch.ones(2, 1, dtype=torch.bool)})
        with torch.no_grad():
            ref = generate(pt, np.load(out, allow_pickle=False), torch, args.reference)
        path = out.with_name(out.stem + f"_pytorch{args.reference}.npz")
        np.savez_compressed(path, motion=ref, names=np.asarray(names[:args.reference]))
        print(f"PyTorch FP32 on the first {args.reference} clips: wrote {path}")


def make_calib(args):
    """Denoiser inputs for INT8 calibration of a TensorRT engine: the FP32 model samples
    train-split captions with its own sampler, and the engine inputs (x, t, text_emb) of
    the chosen sampler steps are recorded. Captions come from a text file, one per line
    (train split only; the file is made on the cluster, see the README, Jetson section)."""
    caps = [c.strip() for c in args.captions.read_text(encoding="utf-8").splitlines() if c.strip()]
    rng = np.random.default_rng(args.seed)
    caps = [caps[i] for i in rng.permutation(len(caps))[:args.n]]
    steps = set(trt_check_steps(args.steps, 10))
    out = args.out
    model, den = trt_check.laptop_model()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    den = den.to(dev).eval()
    L = args.frames
    with torch.no_grad():
        te = model.text_encoder(caps + [""], "cpu")["text_emb"].float().numpy()
    sched = model.sample_scheduler
    pk = dict(names=np.arange(len(caps)), cond=te[:-1], uncond=te[-1], frames=L, step_num=int(model.hparams.step_num),
              guidance_scale=float(model.hparams.guidance_scale), scheduler_class=type(sched).__name__,
              scheduler_config=json.dumps(dict(sched.config)),
              noise=torch.randn(len(caps), L, 263, generator=torch.Generator().manual_seed(args.seed)).numpy())
    mask, tmask, hidden = (torch.ones(2, L, dtype=torch.bool, device=dev), torch.ones(2, 1, dtype=torch.bool, device=dev),
                           torch.zeros(2, 1, 512, device=dev))
    rec, calls = {"x": [], "t": [], "text_emb": []}, [0]

    def denoise(x, t, text):
        step = calls[0] % pk["step_num"]
        calls[0] += 1
        if step in steps:
            rec["x"].append(x.numpy().astype(np.float16))
            rec["t"].append(t.numpy().astype(np.int64))
            rec["text_emb"].append(text.numpy().astype(np.float32))
        return den(x.to(dev), mask, t.to(dev), {"text_emb": text.to(dev), "hidden": hidden, "mask": tmask}).float().cpu()

    t0 = time.time()
    with torch.no_grad():
        generate(denoise, pk, torch)
    np.savez_compressed(out, x=np.stack(rec["x"]), t=np.stack(rec["t"]), text_emb=np.stack(rec["text_emb"]),
                        split="train", n_clips=len(caps), seed=args.seed, steps=np.asarray(sorted(steps)),
                        captions_file=args.captions.name, frames=L)
    print(f"{len(rec['x'])} calibration batches ({len(caps)} train captions x {len(steps)} sampler steps, seed {args.seed}) "
          f"in {time.time() - t0:.0f} s; wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")


def generate(denoise, pk, torch, n=0, scales=None, denoisers=None, sampler="diffusers"):
    """Run the model's sampler for the first ``n`` clips of the pack (0 = all).
    ``sampler``: "diffusers" (the scheduler object, the reference) or "fixed" (trt_check.FixedUniPC)."""
    pk = {k: pk[k] for k in pk.files} if hasattr(pk, "files") else pk   # an .npz re-reads an array on every access
    n = n or len(pk["names"])
    out = np.zeros((n, int(pk["frames"]), 263), np.float32)
    one = {k: pk[k] for k in ("scheduler_config", "scheduler_class", "step_num", "guidance_scale")}
    uncond = pk["uncond"]
    loop = trt_check.FixedUniPC(one).run if sampler == "fixed" else trt_check.run_loop
    t0 = time.time()
    for i in range(n):
        one["text_emb"] = np.stack([pk["cond"][i], uncond]).astype(np.float32)
        one["init"] = pk["noise"][i:i + 1].astype(np.float32)
        out[i] = loop(denoise, one, torch, scales, denoisers)[0].numpy()
        if not np.isfinite(out[i]).all():
            print(f"clip {i}: non-finite output")
        if i == 4 or (i + 1) % 100 == 0:                  # progress, so a long run is not mistaken for a hang
            el = time.time() - t0
            print(f"  {i + 1}/{n} clips, {el:.0f} s elapsed, about {el / (i + 1) * (n - i - 1):.0f} s left", flush=True)
    return out


def _last(n_steps, k):
    return list(range(n_steps - k, n_steps))


def run(args):
    import torch
    pk = np.load(os.path.expanduser(str(args.pack)), allow_pickle=False)
    steps = int(pk["step_num"])
    denoise = trt_check.load_engine(args.engine)
    denoisers = None
    if args.last_engine:                                  # another engine for the last sampler steps
        other = trt_check.load_engine(args.last_engine)
        denoisers = {s: other for s in _last(steps, args.last_steps)}
    for spec in args.step_engine:                         # STEP=file: a separate engine for one step
        s, _, path = spec.partition("=")
        denoisers = denoisers or {}
        denoisers[int(s)] = trt_check.load_engine(path)
    scales = {s: 1.0 for s in _last(steps, args.guidance_off_last)}
    print(f"engine {args.engine}; per-step engines {sorted(int(e.split('=')[0]) for e in args.step_engine)}; "
          f"last {args.last_steps if args.last_engine else 0} step(s) on "
          f"{args.last_engine or '-'}; guidance off on the last {args.guidance_off_last} step(s)", flush=True)
    t0 = time.time()
    motion = generate(denoise, pk, torch, args.n, scales, denoisers, args.sampler)
    out = os.path.expanduser(str(args.out))
    np.savez_compressed(out, motion=motion, names=pk["names"][:len(motion)], engine=str(args.engine),
                        last_engine=str(args.last_engine or ""), last_steps=args.last_steps,
                        guidance_off_last=args.guidance_off_last, sampler=args.sampler)
    print(f"{len(motion)} motions in {time.time() - t0:.0f} s (not a measurement); wrote {out}")


def run_torch(args):
    """The same pack through the PyTorch denoiser on this machine: FP32, or half precision
    on some steps (``haarq.half_steps``). For checking an FP16 emulation against the
    outputs of the real FP16 engine."""
    pk = np.load(args.pack, allow_pickle=False)
    out = args.out
    model, den = trt_check.laptop_model()
    import torch
    from haarq.half_steps import half_copy, run_half
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    den = den.to(dev).eval()
    L, steps = int(pk["frames"]), int(pk["step_num"])
    mask, tmask, hidden = (torch.ones(2, L, dtype=torch.bool, device=dev), torch.ones(2, 1, dtype=torch.bool, device=dev),
                           torch.zeros(2, 1, 512, device=dev))

    def call(x, t, te):
        return (x.to(dev), mask, t.to(dev), {"text_emb": te.to(dev), "hidden": hidden, "mask": tmask})

    fp32 = lambda x, t, te: den(*call(x, t, te)).float().cpu()
    half_net = half_copy(den) if args.half_mode == "half" else None
    half = lambda x, t, te: run_half(den, args.half_mode, half_net, *call(x, t, te)).cpu()
    denoisers = {s: half for s in trt_check_steps(args.half_steps, steps)}
    scales = {s: 1.0 for s in _last(steps, args.guidance_off_last)}
    print(f"device {dev}; half precision ({args.half_mode}) on steps {sorted(denoisers)}; "
          f"guidance off on the last {args.guidance_off_last} step(s)", flush=True)
    t0 = time.time()
    with torch.no_grad():
        motion = generate(fp32, pk, torch, args.n, scales, denoisers)
    np.savez_compressed(out, motion=motion, names=pk["names"][:len(motion)], half_mode=args.half_mode,
                        half_steps=args.half_steps, guidance_off_last=args.guidance_off_last)
    print(f"{len(motion)} motions in {time.time() - t0:.0f} s; wrote {out}")


def trt_check_steps(spec, n_steps):
    """"" -> [], "9" -> [9], "0-9" -> [0..9], "all" -> every step."""
    if not spec:
        return []
    if spec == "all":
        return list(range(n_steps))
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def to_joints(args):
    """Outputs of `run` -> the joint files `smooth_joints.py` reads (<label>_rep0.npz)."""
    import torch
    lt2m = Path(__file__).resolve().parents[1] / "vendor" / "light-t2m"
    sys.path.insert(0, str(lt2m))
    from src.data.humanml.scripts.motion_process import recover_from_ric
    real = dict(np.load(args.real_emb, allow_pickle=False))
    mean, std = torch.from_numpy(real["mean"]), torch.from_numpy(real["std"])
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in args.gen:
        label, path = spec.split("=", 1)
        z = dict(np.load(path, allow_pickle=False))
        un = torch.from_numpy(z["motion"]).float() * std + mean
        joints = recover_from_ric(un, 22).numpy()
        n, L = joints.shape[:2]
        np.savez_compressed(args.out / f"{label}_rep0.npz", joints=joints.reshape(n * L, 22, 3).astype(np.float32),
                            contacts=(un[..., -4:] > 0.5).numpy().reshape(n * L, 4),
                            m_lens=np.full(n, L, np.int16), names=z["names"])
        print(f"{label}: {n} clips of {L} frames -> {args.out / (label + '_rep0.npz')}")


def fid(a, b):
    from src.models.metrics.utils import calculate_activation_statistics_np, calculate_frechet_distance_np
    return float(calculate_frechet_distance_np(*calculate_activation_statistics_np(a), *calculate_activation_statistics_np(b)))


def score(args):
    real = dict(np.load(args.real_emb, allow_pickle=False))   # read once: an .npz re-reads on every access
    row_of = {n: i for i, n in enumerate(real["names"].tolist())}
    model, _ = trt_check.laptop_model()
    import torch
    from src.data.humanml.scripts.motion_process import recover_from_ric
    from haarq.analysis import md_table
    from smooth_joints import clip_metrics
    mean, std = torch.from_numpy(real["mean"]), torch.from_numpy(real["std"])
    rng = np.random.default_rng(0)
    data, feats = {}, {}
    names = None
    for spec in args.gen:
        label, path = spec.split("=", 1)
        z = dict(np.load(path, allow_pickle=False))
        if names is None:
            names = z["names"].tolist()[:args.n or None]
            if any(n not in row_of for n in names):
                sys.exit("a clip of the pack is missing from the real embeddings")
            # the dataset crops each clip at random by up to one unit (4 frames) per pass, so the
            # real embedding of a 196-frame clip may come from a 192-frame crop of the same motion
            short = sum(int(real["lengths"][row_of[n]]) != z["motion"].shape[1] for n in names)
            print(f"real embeddings: {len(names)} clips, {short} of them from a crop 4 frames shorter")
            ref_emb = real["emb"][[row_of[n] for n in names]]
        elif z["names"].tolist()[:len(names)] != names:
            sys.exit(f"{label}: clips differ from the first --gen")
        m = torch.from_numpy(z["motion"][:len(names)]).float()
        un = m * std + mean
        L = torch.full((len(m),), m.shape[1])
        with torch.no_grad():
            emb = torch.cat([model.t2m_evaluator.extract_motion_embedding(un[i:i + 128], L[i:i + 128]).float()
                             for i in range(0, len(m), 128)]).numpy()
        joints = recover_from_ric(un, 22).numpy()
        contacts = (un[..., -4:] > 0.5).numpy()
        phys = np.array([clip_metrics(joints[i], contacts[i]) for i in range(len(m))])
        feats[label] = (m.numpy(), joints, emb)
        data[label] = {"clips": len(m), "FID_vs_real_same_clips": fid(emb, ref_emb), "phys_per_clip": phys}
        print(f"{label}: scored {len(m)} clips", flush=True)
    base = next(iter(data))
    table = []
    for label, d in data.items():
        row = [label, d["clips"], f"{d['FID_vs_real_same_clips']:.4f}"]
        a, b = data[base]["phys_per_clip"], d["phys_per_clip"]
        d["phys"] = dict(zip(PHYS, b.mean(0).tolist()))
        d["pct_vs_" + base] = {}
        ix = rng.integers(0, len(a), (2000, len(a)))
        for k, name in enumerate(PHYS):
            if label == base:
                row.append(f"{b[:, k].mean():.4g}")
                continue
            r = 100 * (b[:, k][ix].mean(1) / a[:, k][ix].mean(1) - 1)
            p = 100 * (b[:, k].mean() / a[:, k].mean() - 1)
            d["pct_vs_" + base][name] = [p, float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
            row.append(f"{b[:, k].mean():.4g} ({p:+.1f}% [{np.percentile(r, 2.5):+.1f}, {np.percentile(r, 97.5):+.1f}])")
        m0, j0, e0 = feats[base]
        m1, j1, e1 = feats[label]
        d["feature_rel_diff"] = float(np.linalg.norm(m1 - m0) / np.linalg.norm(m0))
        d["joint_shift_mm"] = float(1000 * np.linalg.norm(j1 - j0, axis=-1).mean())
        d["FID_vs_" + base] = fid(e1, e0) if label != base else 0.0
        row += [f"{d['FID_vs_' + base]:.4f}", f"{100 * d['feature_rel_diff']:.2f}%", f"{d['joint_shift_mm']:.1f}"]
        table.append(row)
    for d in data.values():
        del d["phys_per_clip"]
    md = md_table(["engine", "clips", "FID vs real (same clips)", "jerk", "foot sliding, CAI", "foot sliding, height",
                   "bone-length rate", "penetration (m)", f"FID vs {base}", "feature difference", "mean joint shift (mm)"], table)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "jetson_gen.md").write_text(md + "\n", encoding="utf-8")
    (args.out / "jetson_gen.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(md)
    print(f"reference for the changes: {base}. FID on {len(names)} clips is biased upward against the "
          "4,648-clip protocol; compare engines with each other, not with the tables of the paper.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("real-emb")
    a.add_argument("--lt2m", required=True, type=Path)
    a.add_argument("--hml", required=True, type=Path)
    a.add_argument("--batch-size", type=int, default=128)
    a.add_argument("--out", required=True, type=Path)
    b = sub.add_parser("make-pack")
    b.add_argument("--clips", required=True, type=Path, help="per_clip.csv of an eval_biomech run (names, lengths, captions)")
    b.add_argument("--out", required=True, type=Path)
    b.add_argument("--frames", type=int, default=196)
    b.add_argument("--n", type=int, default=0, help="first N clips by name (0 = every clip of that length)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--reference", type=int, default=0, help="also sample the first N clips with PyTorch on this machine")
    c = sub.add_parser("run")
    c.add_argument("--engine", required=True)
    c.add_argument("--pack", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--n", type=int, default=0)
    c.add_argument("--last-engine", default="", help="engine used for the last --last-steps sampler steps")
    c.add_argument("--last-steps", type=int, default=1)
    c.add_argument("--guidance-off-last", type=int, default=0, help="guidance scale 1 on the last N sampler steps")
    c.add_argument("--step-engine", action="append", default=[],
                   help="STEP=engine.onnx/.engine for one sampler step (0 = first), repeatable; e.g. per-step INT8 graphs")
    c.add_argument("--sampler", default="diffusers", choices=["diffusers", "fixed"],
                   help="diffusers: the UniPC scheduler (reference); fixed: its precomputed arithmetic (trt_check.FixedUniPC)")
    e = sub.add_parser("run-torch")
    e.add_argument("--pack", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--n", type=int, default=0)
    e.add_argument("--half-steps", default="", help='sampler steps in half precision: "", "9", "8-9", "all"')
    e.add_argument("--half-mode", default="autocast", choices=["autocast", "half"])
    e.add_argument("--guidance-off-last", type=int, default=0)
    g = sub.add_parser("make-calib")
    g.add_argument("--captions", required=True, type=Path, help="text file, one TRAIN-split caption per line")
    g.add_argument("--out", required=True, type=Path)
    g.add_argument("--n", type=int, default=64, help="number of captions")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--steps", default="0-7", help="sampler steps whose inputs are recorded (0 = first)")
    g.add_argument("--frames", type=int, default=196)
    f = sub.add_parser("to-joints")
    f.add_argument("--real-emb", required=True, type=Path, help="for the dataset mean and std")
    f.add_argument("--gen", action="append", required=True, help="label=file.npz from `run`")
    f.add_argument("--out", required=True, type=Path)
    d = sub.add_parser("score")
    d.add_argument("--real-emb", required=True, type=Path)
    d.add_argument("--gen", action="append", required=True, help="label=file.npz from `run`; the first is the reference")
    d.add_argument("--out", required=True, type=Path)
    d.add_argument("--n", type=int, default=0, help="score only the first N clips (0 = all of the first --gen)")
    args = ap.parse_args()
    for k in ("clips", "real_emb", "pack", "captions") if args.cmd != "run" else ():                       # the model loader changes directory
        if getattr(args, k, None) is not None:
            setattr(args, k, getattr(args, k).resolve())
    if args.cmd in ("make-pack", "score", "run-torch", "to-joints", "make-calib"):
        args.out = args.out.resolve()
    if args.cmd in ("score", "to-joints"):
        args.gen = [g.split("=", 1)[0] + "=" + str(Path(g.split("=", 1)[1]).resolve()) for g in args.gen]
    {"real-emb": real_emb, "make-pack": make_pack, "run": run, "run-torch": run_torch, "to-joints": to_joints, "make-calib": make_calib, "score": score}[args.cmd](args)
