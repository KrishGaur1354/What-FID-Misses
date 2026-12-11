"""Full diffusion-specific PTQ baseline on Light-T2M: block reconstruction (BRECQ) as in Q-Diffusion, with
shortcut splitting for 8-bit activations, and the TFMQ-DM variant (``--time-table``).

The layer-wise baseline (``quantize_ckpt.py --method adaround``, job 431587) rounds each layer against its
own output error. Here the 12 blocks of the denoiser (per stage: LocalModule, MixedModule, LocalModule) are
reconstructed in order: each block's weights are rounded jointly against the FP32 block output, with the
block's input taken from the already quantized model (``haarq.brecq``). The layers outside the blocks
(input projections, ``time_emb``, output head) use the layer-wise AdaRound on the GPTQ statistics.

    # weights (W5, W4), seed 0
    python tools/brecq_quant.py --lt2m $LT2M --ckpt $LT2M/checkpoints/hml3d.ckpt \
        --calib $QDIR/calib_train_n512_s0.pt --seed 0 --bits 5 4 --out-dir $QDIR/brecq --tag brecq_s0
    # W4 + learned 8-bit activation steps (shortcut splitting on the 12 concatenated inputs):
    #   also writes <checkpoint>.act.json for eval_biomech.py --act LABEL=minmax:8 --act-calib LABEL=...
    ... --bits 4 --act-bits 8
    # TFMQ-DM variant: time_emb kept in full precision. With 10 sampler steps it sees 10 inputs, so this
    #   equals a 10-entry full-precision table (10 x 256 values) and the temporal feature is exact
    ... --time-table --tag tfmq_s0
    # timing only: 200 iterations on block 0 (LocalModule) and block 1 (MixedModule), nothing written
    #   except the timing JSON
    ... --bits 4 --time-blocks 0 1 --time-iters 200 --act-bits 8

Calibration uses the TRAIN split only, as ``tools/calibrate.py``: captions and lengths of ``--n-clips``
train clips, the model's own sampler from noise, and every denoiser call (10 steps, both guidance branches)
is kept as calibration input: 256 clips give 5,120 sequences, Q-Diffusion's calibration size. No test data
is loaded. Needs the GPU (Mamba's CUDA kernels): run inside a job (a GPU job (see the shell scripts at the repository root)).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parents[1]           # 
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from haarq import brecq, ptq                                     # noqa: E402
from haarq.act_quant import quant_points                         # noqa: E402
from haarq.ptq_calib import load_stats, slow_path                # noqa: E402

SPLIT = ("f_func", "fuse_fn", "final_fc")             # Linear(2D -> D) on a concatenation of two tensors


class _Stop(Exception):
    pass


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_dev(a, dev):
    if torch.is_tensor(a):
        return a.to(dev, non_blocking=True)
    if isinstance(a, dict):
        return {k: to_dev(v, dev) for k, v in a.items()}
    if isinstance(a, (tuple, list)):
        return type(a)(to_dev(v, dev) for v in a)
    return a


def to_cpu_clone(a):
    if torch.is_tensor(a):
        return a.detach().to("cpu", copy=True)
    if isinstance(a, dict):
        return {k: to_cpu_clone(v) for k, v in a.items()}
    return a


def block_names(den: nn.Module) -> list:
    return [f"layers.{i}.{s}" for i in range(len(den.layers)) for s in ("local_module1", "mixed_module", "local_module2")]


def run_block(blk, inp):
    x, xm, y, ym = inp
    return blk(x.clone(), xm, y.clone(), ym)[0]


@torch.no_grad()
def capture(den: nn.Module, name: str, calls: list, dev: str, what: str) -> list:
    """Inputs (``what='input'``: (x, x_mask, y, y_mask)) or outputs (``'output'``: x) of block ``name`` for
    every stored denoiser call; the forward stops at the block."""
    blk = dict(den.named_modules())[name]
    got = []

    def pre(m, args):
        got.append(tuple(a.detach().clone() if torch.is_tensor(a) else a for a in args))
        if what == "input":
            raise _Stop

    def post(m, args, out):
        got.append(out[0].detach().clone())
        raise _Stop

    h = blk.register_forward_pre_hook(pre) if what == "input" else blk.register_forward_hook(post)
    try:
        for c in calls:
            try:
                den(*to_dev(c, dev))
            except _Stop:
                pass
    finally:
        h.remove()
    return got


def block_data(q_den, fp_den, name, calls, dev, slow: bool) -> brecq.BlockData:
    ctx = slow_path(q_den) if slow else _null()
    with ctx:
        ins = capture(q_den, name, calls, dev, "input")
    outs = capture(fp_den, name, calls, dev, "output")
    return brecq.BlockData([(i, o, i[1]) for i, o in zip(ins, outs)])


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def act_points(den: nn.Module, prefix: str, under: str = "", outside_blocks: bool = False) -> list:
    """(key, module, splits) of the activation quantization points of ``den`` (as ``haarq.act_quant``), the
    ones under module path ``under`` or, with ``outside_blocks``, the ones outside ``layers.``."""
    pts = []
    for key, m in quant_points(den, prefix)[0]:
        rel = key[len(prefix):-len(".weight")]
        if outside_blocks and rel.startswith("layers."):
            continue
        if under and not rel.startswith(under + "."):
            continue
        splits = None
        if rel.split(".")[-1] in SPLIT and isinstance(m, nn.Linear) and m.in_features % 2 == 0:
            splits = [m.in_features // 2, m.in_features // 2]
        pts.append((key, m, splits))
    return pts


def act_json(ranges: dict, steps: int) -> dict:
    """Learned / initial ranges in the format of ``haarq.act_quant`` (one range on every step)."""
    out = {}
    for key, r in ranges.items():
        d = {f: [r["min"]] * steps for f in ("min", "lo999", "lo9999")}
        d.update({f: [r["max"]] * steps for f in ("max", "hi999", "hi9999")})
        if "parts" in r:
            d["parts"] = r["parts"]
        out[key] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lt2m", required=True, type=Path)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--calib", required=True, help="GPTQ statistics (tools/calibrate.py) for the layers outside the blocks")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--tag", default="brecq")
    ap.add_argument("--bits", type=int, nargs="+", default=[4])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clips", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64, help="clips per sampler run (each call has twice as many rows)")
    ap.add_argument("--iters", type=int, default=10_000, help="weight iterations per block")
    ap.add_argument("--rec-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--reg", type=float, default=None, help="rounding regulariser weight (default: brecq.reconstruct's)")
    ap.add_argument("--act-bits", type=int, default=0, help="8: also learn activation steps per block")
    ap.add_argument("--act-iters", type=int, default=2_000)
    ap.add_argument("--time-table", action="store_true", help="TFMQ-DM variant: time_emb stays full precision")
    ap.add_argument("--time-blocks", type=int, nargs="*", default=None, help="timing only: these block indices")
    ap.add_argument("--time-iters", type=int, default=200)
    ap.add_argument("--dataset", default="hml3d", choices=["hml3d", "kit"])
    args = ap.parse_args()
    if args.time_blocks is None and args.out_dir is None:
        sys.exit("--out-dir is needed unless --time-blocks is given")

    from calibrate import build_train, seed_all                 # tools/calibrate.py (train split only)
    t_start = time.time()
    lt2m = args.lt2m.resolve()
    ckpt_path = str(Path(args.ckpt).resolve())
    calib = str(Path(args.calib).resolve())
    out_dir = args.out_dir.resolve() if args.out_dir else None
    work = out_dir or (HERE.parent / "results" / "brecq_timing")
    work.mkdir(parents=True, exist_ok=True)
    dataset, model, cfg = build_train(lt2m, work, args.batch_size, dataset=args.dataset)
    if not getattr(dataset, "is_train", False):
        sys.exit("calibration must use the train split")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    for k in list(state):
        if "orig_mod." in k:
            state[k.replace("_orig_mod.", "")] = state.pop(k)
    model.load_state_dict(state, strict=False)
    dev = "cuda"
    model.to(dev).eval()
    ema = getattr(model, "ema_denoiser", None)
    den = ema.model if ema is not None else model.denoiser
    prefix = "ema_denoiser.model." if ema is not None else "denoiser."
    wl = brecq.weight_layers(den)
    missing = [n for n, _ in wl if f"{prefix}{n}.weight" not in state]
    if missing:
        sys.exit(f"weight layers without a state_dict key under {prefix!r}: {missing[:5]}")
    log(f"{len(wl)} weight layers in the denoiser; blocks: {len(block_names(den))}")

    # ---- denoiser calls of the FP32 sampler on train captions ----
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
            take = min(len(batch["text"]), args.n_clips - seen)
            length = batch["motion_len"][:take].to(dev)
            motion = batch["motion"][:take, :int(length.max())].to(dev)     # shape only: the sampler starts from noise
            model.sample_motion(motion, length, list(batch["text"][:take]))
            seen += take
    h.remove()
    steps = len(calls) * args.batch_size // max(seen, 1)
    rows = sum(int(c[0].shape[0]) for c in calls)
    log(f"calibration: {seen} train clips, {len(calls)} denoiser calls, {rows} sequences")
    fp_den = copy.deepcopy(den).eval()
    for p in fp_den.parameters():
        p.requires_grad_(False)
    stats, calib_meta = load_stats(calib)
    if calib_meta.get("split") not in ("train", "none"):
        sys.exit("GPTQ statistics are not from the train split")
    names = block_names(den)
    rec_kw = {} if args.reg is None else {"reg": args.reg}

    # ---- timing only ----
    if args.time_blocks is not None:
        res = {"bits": args.bits[0], "iters": args.time_iters, "rec_batch": args.rec_batch, "blocks": {},
               "gpu": torch.cuda.get_device_name(0), "calib_sequences": rows}
        q_den = copy.deepcopy(fp_den)
        for i in args.time_blocks:
            name = names[i]
            t0 = time.time()
            data = block_data(q_den, fp_den, name, calls, dev, slow=False)
            t_cap = time.time() - t0
            blk = dict(q_den.named_modules())[name]
            r = brecq.attach(blk, args.bits[0])
            tw = brecq.reconstruct(blk, r, run_block, data, iters=args.time_iters, batch=args.rec_batch,
                                   lr=args.lr, seed=args.seed, time_only=True, **rec_kw)
            brecq.detach(blk, r, "nearest")
            entry = {"capture_s": round(t_cap, 1), "weight_ms_per_iter": round(tw["ms_per_iter"], 2), "rounding_vars": tw["n_round"]}
            if args.act_bits:
                pts = act_points(q_den, prefix, under=name)
                with slow_path(blk):
                    init = brecq.input_ranges(pts, lambda: [run_block(blk, c[0]) for c in data.calls[:8]])
                hooks = brecq.ActHooks(pts, init, args.act_bits)
                with slow_path(blk), brecq.frozen(blk), hooks:
                    ta = brecq.reconstruct_act(blk, hooks, run_block, data, iters=args.time_iters, batch=args.rec_batch, seed=args.seed)
                entry["act_ms_per_iter"] = round(ta["ms_per_iter"], 2)
                entry["act_points"] = len(pts)
            res["blocks"][name] = entry
            log(f"{name}: capture {t_cap:.1f} s, weights {tw['ms_per_iter']:.2f} ms/iter"
                + (f", activations {entry['act_ms_per_iter']:.2f} ms/iter" if args.act_bits else ""))
        loc = [v for k, v in res["blocks"].items() if "local" in k]
        mix = [v for k, v in res["blocks"].items() if "mixed" in k]
        if loc and mix:
            per = lambda key: 4 * (2 * loc[0][key] + mix[0][key])           # ms per iteration summed over the 12 blocks
            res["estimate_min_per_reconstruction"] = {
                f"weights_{n}_iters": round(per("weight_ms_per_iter") * n / 60000, 1) for n in (10_000, 20_000)}
            if args.act_bits:
                res["estimate_min_per_reconstruction"]["act_2000_iters"] = round(per("act_ms_per_iter") * 2000 / 60000, 1)
            log(f"estimate per reconstruction (12 blocks): {res['estimate_min_per_reconstruction']}")
        out = work / f"brecq_timing_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
        out.write_text(json.dumps(res, indent=1))
        log(f"wrote {out} ({time.time() - t_start:.0f} s in all)")
        return

    # ---- full reconstruction ----
    outside = [(n, m) for n, m in wl if not n.startswith("layers.")]
    stem = Path(ckpt_path).stem
    manifest = {"source": ckpt_path, "method": "brecq", "tag": args.tag, "seed": args.seed, "calib_stats": calib,
                "calib_clips": seen, "calib_sequences": rows, "iters": args.iters, "rec_batch": args.rec_batch,
                "lr": args.lr, "reg": args.reg, "act_bits": args.act_bits, "act_iters": args.act_iters,
                "time_table": args.time_table, "job_id": os.environ.get("SLURM_JOB_ID", ""), "variants": []}
    for bits in args.bits:
        tb = time.time()
        q_den = copy.deepcopy(fp_den)
        qmods = dict(q_den.named_modules())
        kept_fp = []
        for n, _m in outside:                                   # layer-wise AdaRound outside the blocks
            m = qmods[n]
            key = f"{prefix}{n}.weight"
            if args.time_table and n.split(".")[0] == "time_emb":
                kept_fp.append(key)                               # = a 10-entry full-precision table
                continue
            w = m.weight.detach().float().cpu()
            if key in stats:
                try:
                    stats[key].check(w)
                    wq = ptq.quant_adaround(w, bits, stats[key])
                except ValueError:
                    wq = ptq.quant_mse_clip(w, bits)
            else:
                wq = ptq.quant_mse_clip(w, bits)
            with torch.no_grad():
                m.weight.copy_(wq.to(m.weight.device, m.weight.dtype))
        act_hooks, act_ranges = [], {}
        if args.act_bits:                                      # activation ranges outside the blocks: percentiles
            pts = act_points(q_den, prefix, outside_blocks=True)
            if args.time_table:
                pts = [p for p in pts if ".time_emb." not in p[0]]
            init = brecq.input_ranges(pts, lambda: [q_den(*to_dev(c, dev)) for c in calls[:16]])
            hk = brecq.ActHooks(pts, init, args.act_bits)
            hk.__enter__()
            act_hooks.append(hk)
            act_ranges.update(hk.ranges())
        blocks = []
        for bi, name in enumerate(names):
            t0 = time.time()
            data = block_data(q_den, fp_den, name, calls, dev, slow=bool(args.act_bits))
            blk = qmods[name]
            r = brecq.attach(blk, bits)
            res = brecq.reconstruct(blk, r, run_block, data, iters=args.iters, batch=args.rec_batch, lr=args.lr,
                                    seed=args.seed + bi, **rec_kw)
            brecq.detach(blk, r, res["chosen"])
            if args.act_bits:
                pts = act_points(q_den, prefix, under=name)
                with slow_path(blk):
                    init = brecq.input_ranges(pts, lambda: [run_block(blk, c[0]) for c in data.calls[:16]])
                hk = brecq.ActHooks(pts, init, args.act_bits)
                with slow_path(blk), brecq.frozen(blk), hk:
                    res["act"] = brecq.reconstruct_act(blk, hk, run_block, data, iters=args.act_iters, batch=args.rec_batch,
                                                       seed=args.seed + bi)
                hk.__enter__()                                  # stays on for the next blocks' inputs
                act_hooks.append(hk)
                act_ranges.update(hk.ranges())
            del data
            torch.cuda.empty_cache()
            res["seconds"] = round(time.time() - t0, 1)
            blocks.append({"block": name, **res})
            left = (time.time() - tb) / (bi + 1) * (len(names) - bi - 1)
            log(f"W{bits} block {bi + 1}/{len(names)} {name}: nearest {res['loss_nearest']:.3e} -> {res['chosen']} "
                f"{res['loss_hard']:.3e}, {res['flipped']:.1%} flipped, {res['seconds']:.0f} s; about {left / 60:.0f} min left")
        for hk in act_hooks:
            hk.__exit__(None, None, None)
        qstate = dict(state)
        for n, m in brecq.weight_layers(q_den):
            qstate[f"{prefix}{n}.weight"] = m.weight.detach().cpu().to(state[f"{prefix}{n}.weight"].dtype)
        qckpt = dict(ckpt)
        qckpt["state_dict"] = qstate
        path = out_dir / f"{stem}_{args.tag}_w{bits}.ckpt"
        torch.save(qckpt, path)
        variant = {"bits": bits, "path": str(path), "kept_fp32": kept_fp, "blocks": blocks, "seconds": round(time.time() - tb, 1)}
        if args.act_bits:
            apath = path.with_suffix(".act.json")
            apath.write_text(json.dumps({"meta": {"source": "brecq_quant.py", "bits": args.act_bits, "ckpt": str(path),
                                                  "split": "train", "note": "learned steps, one range on every step; "
                                                  "use mode minmax"}, "layers": act_json(act_ranges, steps)}, indent=1))
            variant["act_calib"] = str(apath)
        manifest["variants"].append(variant)
        log(f"W{bits}: wrote {path.name} ({variant['seconds'] / 60:.1f} min)")
    (out_dir / f"manifest_{args.tag}.json").write_text(json.dumps(manifest, indent=1))
    log(f"done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
