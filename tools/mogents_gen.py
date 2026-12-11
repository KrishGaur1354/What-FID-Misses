"""MoGenTS generation on the test split with saved joints, for the physics panel (second generator).

Runs inside the MoGenTS checkout (vendor/mogents, conda env `mogents`) and reuses its own loading
code (eval_res.py) and evaluation dataset, so captions, lengths and the evaluator are those of its
published protocol. Unlike its eval script, every draw is seeded per clip and per batch:
  - the dataset's caption choice, length rounding and crop use random / np.random seeded with
    seed + 1000003 * rep + clip index, before each item is read;
  - batches of 32 are drawn from a fixed random permutation of the split (seed), as the protocol's
    shuffled loader does: R-precision ranks a caption among its batch, so batches of the dataset's
    length-sorted order (similar clips together) would make it lower (0.428 against 0.512 top-1 in
    job 425713) while FID, computed over all clips, does not change;
  - generation uses torch's generator seeded with seed + 1000003 * rep + batch number,
so two model variants (FP32 and a quantized one) see the same clips, captions and sampling noise,
and per-clip differences between them are paired, as in eval_biomech.py.

Writes, per replication r < --save-reps:
  <out>/joints/<label>_rep<r>.npz      generated joints (sum of lengths, J, 3) float16, contacts
                                       (last four feature channels > 0.5), m_lens, names, captions:
                                       the format of eval_biomech.py, so the laptop tools read it
  <out>/joints_gt/real_rep<r>.npz      real motion of the same crops. Licensed HumanML3D data:
                                       never downloaded, never printed
Quantization (simulated, as for Light-T2M; CLIP's text encoder is never touched):
  --wbits B --wparts trans,vq   per-output-channel max-abs rounding of the weights of every Linear
                                (and the attention input projection) of the four transformers
                                ("trans") and every Linear / Conv of the VQ-VAE outside its encoder
                                and codebooks ("vq", the decoder path);
  --abits 8                     8-bit per-tensor asymmetric fake quantization of the inputs of those
                                layers, ranges the 0.01 / 99.99 percentiles recorded while generating
                                256 training captions (--act-calib reads or writes them; one range per
                                layer over all steps, unlike Light-T2M's per-step ranges);
  --gate-mask-last              guidance off on the last masked-generation step (both mask
                                transformers); --gate-res-last: off on the last residual layer.

and <out>/summary_<label>.json with FID, R-precision and matching score per replication (the
standard protocol: batches of 32, last partial batch dropped), parameter counts of the loaded
modules, and the means of the physics panel (KIT-ML with haarq's KIT skeleton and unit) for generated and real motion, plus
<out>/per_clip_<label>.csv (generated motion only).

    cd vendor/mogents && python ../../tools/mogents_gen.py --dataset humanml3d --label FP32 \
        --reps 1 --max-clips 64 --out ../../../results/mogents_gen/test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from os.path import join as pjoin
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

S2M = Path(__file__).resolve().parents[1]                  # 
MODELS = {"humanml3d": ("pretrain_mtrans", "pretrain_rtrans", 22, 20.0),
          "kit": ("pretrain_mtrans_kit", "pretrain_rtrans_kit", 21, 12.5)}


def count_params(module) -> dict:
    tot = clip = 0
    for n, p in module.named_parameters():
        tot += p.numel()
        if n.startswith("clip_model."):
            clip += p.numel()
    return {"without_clip_M": round((tot - clip) / 1e6, 3), "clip_M": round(clip / 1e6, 3)}


def fq_weight(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric max-abs rounding, one scale per output channel (dim 0)."""
    qmax = 2 ** (bits - 1) - 1
    s = w.abs().reshape(w.shape[0], -1).amax(1).clamp(min=1e-12) / qmax
    s = s.reshape(-1, *([1] * (w.dim() - 1)))
    return torch.round(w / s).clamp(-qmax, qmax) * s


def target_layers(mods: dict, parts: set):
    """(name, module) of the layers quantized: transformer Linears and attention, VQ decoder path.
    Parts: trans; vq (the decoder path), which is merge (linear_merge alone) plus vqrest (the rest)."""
    out = []
    for key, m in mods.items():
        if key != "vq" and "trans" not in parts:
            continue
        for n, sub in m.named_modules():
            if n.startswith("clip_model") or (key == "vq" and n.startswith(("encoder", "quantizer"))):
                continue
            if key == "vq" and not ("vq" in parts or ("merge" if n.startswith("linear_merge") else "vqrest") in parts):
                continue
            if isinstance(sub, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.MultiheadAttention)):
                out.append((f"{key}.{n}", sub))
    return out


def quantize_weights(layers, bits: int) -> int:
    count = 0
    with torch.no_grad():
        for _, sub in layers:
            if isinstance(sub, torch.nn.MultiheadAttention):
                if sub.in_proj_weight is not None:
                    sub.in_proj_weight.copy_(fq_weight(sub.in_proj_weight, bits))
                    count += 1
            else:
                sub.weight.copy_(fq_weight(sub.weight, bits))
                count += 1
    return count


def _tensor_args(args):
    return [i for i, a in enumerate(args) if torch.is_tensor(a) and a.is_floating_point()]


def record_ranges(layers, run, per_call: int = 2048) -> dict:
    """Run `run()` with hooks that sample each layer's input values; return 0.01 / 99.99 percentiles."""
    samples = {n: [] for n, _ in layers}
    hooks = []
    for name, sub in layers:
        def hook(mod, args, name=name):
            for i in _tensor_args(args)[:1]:
                x = args[i].detach().flatten()
                idx = torch.randint(0, x.numel(), (min(per_call, x.numel()),), device=x.device)
                samples[name].append(x[idx].float().cpu())
        hooks.append(sub.register_forward_pre_hook(hook))
    try:
        run()
    finally:
        for h in hooks:
            h.remove()
    ranges = {}
    for n, s in samples.items():
        if s:
            v = torch.cat(s).numpy()
            ranges[n] = [float(np.percentile(v, 0.01)), float(np.percentile(v, 99.99))]
    return ranges


def attach_act_quant(layers, ranges: dict, bits: int = 8) -> int:
    levels = 2 ** bits - 1
    count = 0
    for name, sub in layers:
        if name not in ranges:
            continue
        lo, hi = ranges[name]
        scale = max(hi - lo, 1e-8) / levels
        zero = round(-lo / scale)

        def hook(mod, args, scale=scale, zero=zero):
            args = list(args)
            for i in _tensor_args(args):
                q = torch.clamp(torch.round(args[i] / scale) + zero, 0, levels)
                args[i] = (q - zero) * scale
            return tuple(args)
        sub.register_forward_pre_hook(hook)
        count += 1
    return count


def gate_mask_last(m) -> None:
    """Guidance off (scale 1) on the last call of forward_with_cond_scale inside each generate()."""
    gen, fwd = m.generate, m.forward_with_cond_scale
    state = {"t": 0, "T": 0}

    def generate(*a, **k):
        state["t"], state["T"] = 0, (a[2] if len(a) > 2 else k["timesteps"])
        return gen(*a, **k)

    def forward_with_cond_scale(*a, **k):
        if state["t"] == state["T"] - 1:
            k["cond_scale"] = 1
        state["t"] += 1
        return fwd(*a, **k)
    m.generate, m.forward_with_cond_scale = generate, forward_with_cond_scale


def gate_res_last(m) -> None:
    """Guidance off on the last residual layer (q_id = num_quantizers - 1)."""
    fwd, last = m.forward_with_cond_scale, m.opt.num_quantizers - 1

    def forward_with_cond_scale(codes, q_id, *a, **k):
        if q_id == last:
            k["cond_scale"] = 1
        return fwd(codes, q_id, *a, **k)
    m.forward_with_cond_scale = forward_with_cond_scale


def generate(mods, caps, m_len, args, J=6):
    ids_aux = mods["mask_aux"].generate(caps, m_len // 4, args.time_steps, args.cond_scale,
                                        temperature=args.temperature, topk_filter_thres=args.topkr)
    ids_ts = mods["mask_ts"].generate(caps, m_len // 4, args.time_steps, args.cond_scale,
                                      temperature=args.temperature, topk_filter_thres=args.topkr, n_j=J)
    pred_aux = mods["res_aux"].generate(ids_aux, caps, m_len // 4, temperature=1, cond_scale=args.res_cond_scale)
    pred_ts = mods["res_ts"].generate(ids_ts, caps, m_len // 4, temperature=1, cond_scale=args.res_cond_scale)
    return mods["vq"].forward_decoder(pred_aux, pred_ts)[1]


def calibration_set(data_root: str, n: int, seed: int) -> tuple:
    """n training clips: first caption and length (40..196, multiple of 4); training split only."""
    names = [l.strip() for l in open(pjoin(data_root, "train.txt")) if l.strip()]
    rng = np.random.default_rng(seed)
    caps, lens = [], []
    for name in rng.permutation(names):
        try:
            T = np.load(pjoin(data_root, "new_joint_vecs", name + ".npy"), mmap_mode="r").shape[0]
            cap = open(pjoin(data_root, "texts", name + ".txt")).readline().split("#")[0].strip()
        except (OSError, IndexError):
            continue
        if T < 40 or not cap:
            continue
        caps.append(cap)
        lens.append(min(T, 196) // 4 * 4)
        if len(caps) == n:
            break
    return caps, lens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mogents", type=Path, default=S2M / "vendor" / "mogents")
    ap.add_argument("--dataset", choices=list(MODELS), default="humanml3d")
    ap.add_argument("--ckpt", default="net_best_fid.tar")
    ap.add_argument("--cond-scale", type=float, default=4.0)
    ap.add_argument("--res-cond-scale", type=float, default=5.0, help="eval_t2m_ddp's default")
    ap.add_argument("--time-steps", type=int, default=10)
    ap.add_argument("--topkr", type=float, default=0.9)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--save-reps", type=int, default=1)
    ap.add_argument("--save-feats", action="store_true", help="also the first 67 feature channels, for tools/mardm_fid.py")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--calib-seed", type=int, default=0, help="activation calibration: 0 reproduces the first runs")
    ap.add_argument("--batch", type=int, default=32, help="32 = the protocol's R-precision batch")
    ap.add_argument("--max-clips", type=int, default=0, help="timing runs: the first N clips")
    ap.add_argument("--label", default="FP32")
    ap.add_argument("--wbits", type=int, default=0, help="0 = FP32 weights")
    ap.add_argument("--wparts", default="trans,vq", help="trans, vq; or merge (linear_merge) and vqrest (rest of vq)")
    ap.add_argument("--vq-wbits", type=int, default=0, help="bits for the VQ part if different (0 = --wbits)")
    ap.add_argument("--aparts", default="", help="parts with 8-bit activations (default: --wparts)")
    ap.add_argument("--abits", type=int, default=0, help="0 = FP32 activations; 8 = simulated 8-bit")
    ap.add_argument("--act-calib", type=Path, default=None, help="ranges json: read if present, else written")
    ap.add_argument("--calib-clips", type=int, default=256)
    ap.add_argument("--gate-mask-last", action="store_true")
    ap.add_argument("--gate-res-last", action="store_true")
    ap.add_argument("--vq-half", default="", choices=["", "autocast", "half"],
                    help="run the VQ decoder path in FP16: autocast (FP16 matmuls and convs) or half (FP16 weights)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out = args.out.resolve()
    (args.out / "joints").mkdir(parents=True, exist_ok=True)
    (args.out / "joints_gt").mkdir(parents=True, exist_ok=True)

    os.chdir(args.mogents)
    sys.path[:0] = [str(args.mogents), str(S2M)]
    import eval_res as er
    from data.t2m_dataset import Text2MotionDatasetEval
    from models.t2m_eval_wrapper import EvaluatorModelWrapper
    from utils.get_opt import get_opt
    from utils.metrics import (calculate_activation_statistics, calculate_frechet_distance,
                               calculate_R_precision, euclidean_distance_matrix)
    from utils.motion_process import recover_from_ric
    from utils.word_vectorizer import WordVectorizer

    ds_name = args.dataset
    mtrans, rtrans, n_joints, fps = MODELS[ds_name]
    dev = torch.device("cuda")
    t0 = time.time()

    # ---- models, as eval_res.py's __main__ (its loaders read these module globals)
    er.opt = SimpleNamespace(device=dev, dataset_name=ds_name, nb_joints=n_joints)
    er.dim_pose = 251 if ds_name == "kit" else 263
    er.clip_version = "ViT-B/32"
    er.f = open(args.out / f"load_{args.label}.log", "a")
    model_opt = get_opt(pjoin("logs", ds_name, mtrans, "opt.txt"), device=dev)
    vq_opt = get_opt(pjoin("logs", ds_name, model_opt.vq_name, "opt.txt"), device=dev)
    vq_model, vq_opt = er.load_vq_model(vq_opt)
    er.vq_model, er.vq_opt = vq_model, vq_opt
    model_opt.num_tokens1d = vq_model.num_code1d
    model_opt.num_tokens2d = vq_model.num_code2d
    res_opt = get_opt(pjoin("logs", ds_name, rtrans, "opt.txt"), device=dev)
    res_opt.num_tokens2d = vq_model.num_code2d
    mods = {"mask_aux": er.load_trans_aux(model_opt, args.ckpt), "mask_ts": er.load_trans_ts(model_opt, args.ckpt),
            "res_aux": er.load_res_aux(res_opt, args.ckpt), "res_ts": er.load_res_ts(res_opt, args.ckpt),
            "vq": vq_model}
    for m in mods.values():
        m.eval().to(dev)
    params = {k: count_params(m) for k, m in mods.items()}
    params["vq_by_module"] = {n: round(sum(q.numel() for q in c.parameters()) / 1e6, 3)
                              for n, c in vq_model.named_children()}
    params["vq_decode_path_M"] = round(sum(v for n, v in params["vq_by_module"].items()
                                           if not n.startswith("encoder")), 3)
    print("parameters (M, CLIP text encoder counted separately):", json.dumps(params), flush=True)

    aparts = args.aparts or args.wparts
    quant = {"wbits": args.wbits, "wparts": args.wparts, "vq_wbits": args.vq_wbits, "aparts": aparts, "abits": args.abits,
             "gate_mask_last": args.gate_mask_last, "gate_res_last": args.gate_res_last}
    wparts = set(args.wparts.split(","))
    if args.wbits:
        vq_bits = args.vq_wbits or args.wbits
        bits_of = {"trans": args.wbits, "vq": vq_bits, "merge": vq_bits, "vqrest": vq_bits}
        quant["weights_quantized"] = sum(quantize_weights(target_layers(mods, {part}), bits_of[part])
                                         for part in sorted(wparts))
    layers = target_layers(mods, set(aparts.split(",")))          # activation targets
    if args.gate_mask_last:
        gate_mask_last(mods["mask_aux"])
        gate_mask_last(mods["mask_ts"])
    if args.vq_half:
        fd = vq_model.forward_decoder
        if args.vq_half == "half":
            for n, c in vq_model.named_children():
                if not n.startswith("encoder"):
                    c.half()

        def forward_decoder(*a, **k):
            with torch.autocast("cuda", dtype=torch.float16):
                out = fd(*a, **k)
            return tuple(o.float() if torch.is_tensor(o) else o for o in out)
        vq_model.forward_decoder = forward_decoder
    if args.gate_res_last:
        gate_res_last(mods["res_aux"])
        gate_res_last(mods["res_ts"])
    if args.abits:
        if args.act_calib and args.act_calib.exists():
            ranges = json.loads(args.act_calib.read_text())
        else:
            wp = pjoin("checkpoints", "kit" if ds_name == "kit" else "humanml3d", "Comp_v6_KLD005", "opt.txt")
            caps_c, lens_c = calibration_set(get_opt(wp, dev).data_root, args.calib_clips,
                                              args.seed + 7 + 1000 * args.calib_seed)

            def run():
                torch.manual_seed(args.seed + 7 + 1000 * args.calib_seed)
                with torch.no_grad():
                    for b in range(0, len(caps_c), args.batch):
                        generate(mods, caps_c[b:b + args.batch],
                                 torch.tensor(lens_c[b:b + args.batch], device=dev), args)
            tc = time.time()
            ranges = record_ranges(layers, run)
            print(f"activation ranges: {len(ranges)} of {len(layers)} layers seen, "
                  f"{len(caps_c)} training captions, {time.time() - tc:.0f}s", flush=True)
            if args.act_calib:
                args.act_calib.parent.mkdir(parents=True, exist_ok=True)
                args.act_calib.write_text(json.dumps(ranges))
        quant["act_layers_quantized"] = attach_act_quant(layers, ranges, args.abits)
        quant["act_layers_without_range"] = [n for n, _ in layers if n not in ranges]
    print("quantization:", json.dumps({k: v for k, v in quant.items() if k != "act_layers_without_range"}),
          "| layers without a range:", len(quant.get("act_layers_without_range", [])), flush=True)

    # ---- evaluator and dataset, as get_dataset_motion_loader (no DataLoader: items read in order)
    wpath = pjoin("checkpoints", "kit" if ds_name == "kit" else "humanml3d", "Comp_v6_KLD005", "opt.txt")
    eval_wrapper = EvaluatorModelWrapper(get_opt(wpath, dev))
    dopt = get_opt(wpath, dev)
    mean, std = np.load(pjoin(dopt.meta_dir, "mean.npy")), np.load(pjoin(dopt.meta_dir, "std.npy"))
    random.seed(args.seed)                              # sub-clip names use random letters
    np.random.seed(args.seed)
    dataset = Text2MotionDatasetEval(dopt, mean, std, pjoin(dopt.data_root, "test.txt"),
                                     WordVectorizer("./checkpoints/glove", "our_vab"))
    n = len(dataset) if not args.max_clips else min(args.max_clips, len(dataset))
    names_all = [dataset.name_list[dataset.pointer + i] for i in range(n)]
    order = np.random.default_rng(args.seed).permutation(n)     # fixed across reps and variants
    print(f"{n} test items ({len(dataset)} in the split); models loaded in {time.time() - t0:.0f}s", flush=True)

    summary = {"label": args.label, "dataset": ds_name, "items": n, "params_M": params, "quant": quant,
               "args": {k: str(v) for k, v in vars(args).items()}, "reps": []}
    for rep in range(args.reps):
        save = rep < args.save_reps
        kept = {"gen": [], "gt": [], "gen_c": [], "gt_c": [], "lens": [], "names": [], "caps": []}
        em_gen, em_gt = [], []
        r_sum, match_sum, n_r = np.zeros(3), 0.0, 0
        t_rep = time.time()
        for b0 in range(0, n, args.batch):
            items = []
            for i in order[b0:b0 + args.batch].tolist():
                s = args.seed + 1000003 * rep + i
                random.seed(s)
                np.random.seed(s % 2 ** 32)
                items.append((i,) + tuple(dataset[i]))
            items.sort(key=lambda x: x[4], reverse=True)      # the text encoder needs sorted lengths
            idx = [x[0] for x in items]
            word = torch.from_numpy(np.stack([x[1] for x in items])).float().to(dev)
            pos = torch.from_numpy(np.stack([x[2] for x in items])).float().to(dev)
            caps = [x[3] for x in items]
            sent_len = torch.tensor([x[4] for x in items])
            motion_gt = torch.from_numpy(np.stack([x[5] for x in items])).float().to(dev)
            m_len = torch.tensor([int(x[6]) for x in items], device=dev)

            torch.manual_seed(args.seed + 1000003 * rep + b0 // args.batch)
            with torch.no_grad():
                pred = generate(mods, caps, m_len, args)
                et_p, em_p = eval_wrapper.get_co_embeddings(word, pos, sent_len, pred.clone(), m_len)
                et_g, em_g = eval_wrapper.get_co_embeddings(word, pos, sent_len, motion_gt, m_len)
            if len(items) == args.batch:                       # the protocol drops the last batch
                em_gen.append(em_p.cpu().numpy())
                em_gt.append(em_g.cpu().numpy())
                ep, mp = et_p.cpu().numpy(), em_p.cpu().numpy()
                r_sum += calculate_R_precision(ep, mp, top_k=3, sum_all=True)
                match_sum += euclidean_distance_matrix(ep, mp).trace()
                n_r += len(items)

            if save:
                pred_np, gt_np = pred.cpu().numpy(), motion_gt.cpu().numpy()
                for k, i in enumerate(idx):
                    L = int(m_len[k])
                    for key, feats in (("gen", pred_np[k, :L]), ("gt", gt_np[k, :L])):
                        f = dataset.inv_transform(feats)
                        jt = recover_from_ric(torch.from_numpy(f).float(), n_joints).numpy()
                        kept[key].append(jt.astype(np.float16))
                        kept[key + "_c"].append(f[:, -4:] > 0.5)
                        if args.save_feats:
                            kept.setdefault(key + "_f", []).append(f[:, :67].astype(np.float32))
                    kept["lens"].append(L)
                    kept["names"].append(names_all[i])
                    kept["caps"].append(caps[k])
            done = min(b0 + args.batch, n)
            if (b0 // args.batch) % 20 == 0 or done == n:
                rate = (time.time() - t_rep) / done
                print(f"  rep {rep}: {done}/{n} items, {rate * 1e3:.0f} ms per item, "
                      f"about {rate * (n - done):.0f}s left in this replication", flush=True)

        row = {"rep": rep, "seconds": round(time.time() - t_rep, 1)}
        if em_gen:
            g, r = np.concatenate(em_gen), np.concatenate(em_gt)
            mu1, s1 = calculate_activation_statistics(g)
            mu2, s2 = calculate_activation_statistics(r)
            row.update(fid=float(calculate_frechet_distance(mu2, s2, mu1, s1)),
                       top123=(r_sum / n_r).round(4).tolist(), matching=round(match_sum / n_r, 4))
        print(f"[{args.label}] rep {rep}: {json.dumps(row)}", flush=True)
        summary["reps"].append(row)

        if save:
            common = dict(m_lens=np.asarray(kept["lens"], np.int16), names=np.asarray(kept["names"]),
                          captions=np.asarray(kept["caps"]))
            np.savez_compressed(args.out / "joints" / f"{args.label}_rep{rep}.npz",
                                joints=np.concatenate(kept["gen"]), contacts=np.concatenate(kept["gen_c"]), **common)
            gt = args.out / "joints_gt" / f"real_rep{rep}.npz"
            if not gt.exists():
                np.savez_compressed(gt, joints=np.concatenate(kept["gt"]), contacts=np.concatenate(kept["gt_c"]), **common)
            if args.save_feats:                                     # for tools/mardm_fid.py; real stays on the data server
                for sub, name, k in (("feats", f"{args.label}_rep{rep}.npz", "gen_f"), ("feats_gt", f"real_rep{rep}.npz", "gt_f")):
                    (args.out / sub).mkdir(exist_ok=True)
                    if not (args.out / sub / name).exists():
                        np.savez_compressed(args.out / sub / name, feats=np.concatenate(kept[k]), m_lens=common["m_lens"])
            from haarq.skeletons import KIT
            folder = args.out if rep == 0 else args.out / f"rep{rep}"       # paired_panel.py reads one folder
            folder.mkdir(exist_ok=True)
            summary[f"physics_rep{rep}"] = physics(kept, fps, folder / f"per_clip_{args.label}.csv",
                                                   spec=KIT if ds_name == "kit" else None)
            print(f"physics, rep {rep} (means over clips):", json.dumps(summary[f"physics_rep{rep}"]), flush=True)

    fids = [r["fid"] for r in summary["reps"] if "fid" in r]
    if fids:
        summary["fid_mean"] = float(np.mean(fids))
        summary["fid_conf95"] = float(np.std(fids) * 1.96 / np.sqrt(len(fids)))
    (args.out / f"summary_{args.label}.json").write_text(json.dumps(summary, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {args.out}", flush=True)


def physics(kept: dict, fps: float, csv_path: Path, spec=None) -> dict:
    """The panel (haarq.biomech, HumanML3D skeleton) on generated and real motion of one replication.
    Only generated rows go to the per-clip file; real motion is summarised as a mean."""
    from haarq.biomech import biomech_report
    out = {}
    for key in ("gen", "gt"):
        rows = []
        for jt, c in zip(kept[key], kept[key + "_c"]):
            r = biomech_report(jt.astype(np.float64), fps=fps, contacts=c, spec=spec)
            rows.append({k: float(v) for k, v in r.items() if np.isscalar(v)})
        cols = sorted(set().union(*rows))
        out[key] = {k: float(np.nanmean([r.get(k, np.nan) for r in rows])) for k in cols}
        if key == "gen":
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["name"] + cols)
                w.writeheader()
                for name, r in zip(kept["names"], rows):
                    w.writerow({"name": name, **r})
    return {"generated": out["gen"], "real": out["gt"]}


if __name__ == "__main__":
    main()
