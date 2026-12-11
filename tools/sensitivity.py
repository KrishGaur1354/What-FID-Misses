"""Phase C1: which layers, which activations and which sampler steps cause the damage.

Every configuration changes one thing in the FP32 Light-T2M denoiser, generates the full
HumanML3D test split with the seeds of ``eval_biomech.py`` (so configurations are paired
clip by clip) and records direct Guo metrics and the physics panel.

    weights   one weight tensor at a time to max-abs INT<bits> (default 4), rest FP32
    act       one activation quantization point at a time to A8 (per-step ranges)
    steps     A8 at every point, but only on some sampler steps (first half, second half,
              last step, first step, all but the last, all but the last two), plus all
              steps as the reference
    loo       leave-one-out under the real quantizer: every layer at GPTQ W<bits> except one
              at max-abs INT8, for the layers the weight screen ranks highest on physics
              damage (needs --loo-ckpt, a GPTQ checkpoint, and "weights" in the same run)
    grad      no generation: DA-PTQ-style gradient scores per layer on train captions
              (``haarq.sensitivity``), plus the GPTQ layer-output error if --calib is given

    python tools/sensitivity.py --lt2m $LT2M --hml $HML --ckpt $LT2M/checkpoints/hml3d.ckpt \
        --do grad weights act steps --act-calib .../act_train_n512_s0.json \
        --calib .../calib_train_n512_s0.pt --out results/c1/$SLURM_JOB_ID

Writes ``results.json`` after every configuration (a crash keeps what is done),
``per_clip.npz`` (configuration x clip means of the panel metrics, generated joints) and
``grad_scores.json``. Per-clip CSVs are not written: there are over a hundred configurations.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
import eval_biomech as eb                                         # noqa: E402
import quantize_ckpt as qc                                        # noqa: E402
from haarq import ptq                                             # noqa: E402
from haarq.act_quant import ActQuantizer, load_act_stats, quant_points  # noqa: E402
from haarq.analysis import layer_block, layer_group               # noqa: E402
from haarq.ptq_calib import slow_path                             # noqa: E402

PANEL = ("violation_index", "bls_violation_rate", "avg_jerk", "foot_sliding", "foot_sliding_h",
         "ground_penetration", "floating")
GUO = ("FID", "R_precision_top_1", "R_precision_top_3", "Matching_score", "Diversity")


class Collector:
    """Stands in for the CSV writer of ``evaluate_ckpt``: keeps per-clip sums only."""

    def __init__(self, n_clips: int, reps: int):
        self.val = {v: np.zeros((reps, n_clips, len(PANEL))) for v in ("gen", "bone")}

    def writerow(self, row: dict) -> None:
        v = row["variant"]
        if v in self.val:
            self.val[v][row["rep"], row["idx"]] = [row[k] for k in PANEL]

    def clip_means(self, variant: str = "gen", reps: int = None) -> np.ndarray:
        """Per-clip mean over the first ``reps`` replications (all by default)."""
        return self.val[variant][:reps].mean(axis=0).astype(np.float32)


def run_config(label, model, dataset, loader, pool, args, reps: int) -> tuple:
    col = Collector(len(dataset), reps)
    ns = argparse.Namespace(reps=reps, seed=args.seed, bio_reps=None, save_joints=False,
                            save_joints_reps=0, roundtrip=False, skel=None,
                            batch_size=args.batch_size, joints_dir=None, workers=args.workers)
    t0 = time.time()
    with torch.no_grad():
        fid, _ = eb.evaluate_ckpt(label, model, dataset, loader, pool, ns, col)
    direct = fid["direct"]
    res = {"label": label, "reps": reps, "seconds": round(time.time() - t0, 1),
           **{k: float(np.mean([r[k] for r in direct])) for k in GUO},
           "FID_by_rep": [r["FID"] for r in direct],
           **{f"gen_{k}": float(v) for k, v in zip(PANEL, col.clip_means("gen").mean(0))},
           **{f"bone_{k}": float(v) for k, v in zip(PANEL, col.clip_means("bone").mean(0))}}
    return res, col


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lt2m", required=True, type=Path)
    ap.add_argument("--hml", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, help="FP32 checkpoint")
    ap.add_argument("--do", nargs="+", default=["grad", "weights", "act", "steps"],
                    choices=["grad", "weights", "act", "steps", "loo"])
    ap.add_argument("--loo-ckpt", type=Path, help="GPTQ checkpoint for the leave-one-out test")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="split the configurations are generated and scored on")
    ap.add_argument("--loo-top", type=int, default=10)
    ap.add_argument("--screen-from", type=Path,
                    help="results.json of an earlier run whose weight screen ranks the layers for loo")
    ap.add_argument("--step-sets", nargs="+", default=[],
                    help="run only these step configurations (names as in the results, e.g. "
                         "all_but_last all_but_last_two); default: all of them")
    ap.add_argument("--reps-loo", type=int, default=2)
    ap.add_argument("--bits", type=int, default=4, help="weight bits of the one-layer test")
    ap.add_argument("--reps-weights", type=int, default=2)
    ap.add_argument("--reps-act", type=int, default=1)
    ap.add_argument("--reps-steps", type=int, default=3)
    ap.add_argument("--act-calib", type=Path)
    ap.add_argument("--act-mode", default="pct_step")
    ap.add_argument("--calib", type=Path, help="GPTQ statistics, for the layer output error")
    ap.add_argument("--grad-clips", type=int, default=32)
    ap.add_argument("--only", default="", help="regex: restrict weights / act to matching keys (smoke test)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--dataset", default="hml3d", choices=["hml3d", "kit"],
                    help="kit: KIT-ML (21 joints, 12.5 fps, KIT units; physics panel as eval_biomech --dataset kit); "
                         "--hml points to the KIT-ML directory")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    import re
    only = re.compile(args.only) if args.only else None

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lt2m, hml = args.lt2m.resolve(), args.hml.resolve()
    ckpt = str(Path(args.ckpt).resolve())
    act_calib = args.act_calib.resolve() if args.act_calib else None
    calib = args.calib.resolve() if args.calib else None

    spec = None
    if args.dataset != "hml3d":                         # eval_biomech's KIT path: skeleton, units, fps
        from haarq.skeletons import SPECS
        spec = eb._SPEC = SPECS[args.dataset]
        spec.require_units()
    dm, model = eb.build(lt2m, out, args.batch_size, args.dataset)
    dataset = dm.test_dataset
    if args.split == "val":
        # screen on the validation split, so that allocations derived from it are not tuned
        # on the test clips; the FID reference is then the validation motions themselves
        dm.val_dataloader()
        dataset = dm.val_dataset
    print(f"split: {args.split} ({len(dataset)} clips)", flush=True)
    from src.data.utils import gcn_collate
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                         num_workers=0, collate_fn=gcn_collate)
    eb.load_weights(model, ckpt)
    model.to("cuda").eval()
    ema = getattr(model, "ema_denoiser", None)
    net = ema.model if ema is not None else model.denoiser
    params = {"denoiser." + n: p for n, p in net.named_parameters()}
    keys = [k for k in qc.select_keys({k: p.detach() for k, p in params.items()}, "denoiser.", "embed")]
    fp = {k: params[k].detach().clone() for k in keys}
    info = {k: {"group": layer_group(k), "block": layer_block(k), "numel": fp[k].numel(),
                "shape": list(fp[k].shape)} for k in keys}
    print(f"{len(keys)} weight tensors; do: {args.do}", flush=True)

    # ---- gradient scores (train captions only; the test loader is not touched) --------
    if "grad" in args.do:
        from calibrate import seed_all
        from haarq.biomech import bone_edges
        from haarq.sensitivity import capture_calls, grad_scores
        from src.data.humanml.scripts.motion_process import recover_from_ric
        dm.setup("fit")
        dm.train_dataloader()
        train = dm.train_dataset
        if not getattr(train, "is_train", False):
            sys.exit("gradient scores must use the train split")
        seed_all(0)
        tl = torch.utils.data.DataLoader(train, batch_size=args.grad_clips, shuffle=True, drop_last=True,
                                         num_workers=0, collate_fn=gcn_collate,
                                         generator=torch.Generator().manual_seed(0))
        t0 = time.time()
        calls = capture_calls(model, net, tl, n_batches=1, max_clips=args.grad_clips)
        to_joints = lambda o: recover_from_ric(train.inv_transform(o).float(), eb.NJ())
        try:
            scores = grad_scores(net, calls, keys, args.bits, to_joints=to_joints, edges=bone_edges(spec))
        except Exception as exc:                       # the physics loss is the fragile part
            print(f"bone-loss gradients failed ({type(exc).__name__}: {exc}); output loss only", flush=True)
            scores = grad_scores(net, calls, keys, args.bits)
        extra = {}
        if calib:
            from haarq.ptq_calib import load_stats
            stats, _ = load_stats(calib)
            for k in keys:
                if k in stats:
                    w = fp[k].float().cpu()
                    extra[k] = ptq.output_error(w, ptq.quant_maxabs(w, args.bits), stats[k])
        for k in keys:
            w = fp[k].float()
            wq = ptq.quant_maxabs(w, args.bits)
            scores[k].update(info[k], weight_sq_error=float(((wq - w) ** 2).sum()),
                             rel_weight_mse=float(((wq - w) ** 2).sum() / (w ** 2).sum()),
                             output_error=extra.get(k))
        (out / "grad_scores.json").write_text(json.dumps(
            {"meta": {"split": "train", "clips": args.grad_clips, "denoiser_calls": len(calls),
                      "bits": args.bits, "seed": 0, "seconds": round(time.time() - t0, 1), "dataset": args.dataset,
                      "definition": "haarq.sensitivity.grad_scores"}, "layers": scores}, indent=1))
        print(f"gradient scores for {len(scores)} layers from {len(calls)} denoiser calls "
              f"({time.time() - t0:.0f}s)", flush=True)
        for k in keys:                                  # the scan left the weights restored; verify
            assert torch.equal(params[k], fp[k]), k

    if not ({"weights", "act", "steps", "loo"} & set(args.do)):
        return
    loo_ckpt = args.loo_ckpt.resolve() if args.loo_ckpt else None
    prior = json.loads(args.screen_from.resolve().read_text()) if args.screen_from else []
    if "loo" in args.do and (loo_ckpt is None or ("weights" not in args.do and not prior)):
        sys.exit("loo needs --loo-ckpt and a weight screen: 'weights' in the same run, or "
                 "--screen-from results.json of an earlier run")

    act_stats = {}
    if {"act", "steps"} & set(args.do):
        if not act_calib:
            sys.exit("act / steps need --act-calib")
        act_stats, act_meta = load_act_stats(act_calib)
        if act_meta.get("split") != "train":
            sys.exit("activation ranges must be calibrated on the train split")
    n_steps = len(next(iter(act_stats.values()))["min"]) if act_stats else 0

    ref_name = "000021" if spec is None else (hml / "train.txt").read_text().split()[0]
    ref_len = eb.reference_bone_lengths(np.load(hml / "new_joints" / f"{ref_name}.npy")[:, :eb.NJ()], spec=spec)
    results, clip_rows, clip_labels, baseline_by_reps = [], [], [], {}
    res_path = out / "results.json"

    def record(res, col, **meta):
        res.update(meta)
        results.append(res)
        clip_rows.append(col.clip_means("gen"))
        if meta.get("kind") == "baseline":            # baseline means over the first r replications,
            for r in range(1, res["reps"] + 1):       # to pair with configurations run with r
                baseline_by_reps[r] = col.clip_means("gen", r)
                res[f"FID_first_{r}"] = float(np.mean(res["FID_by_rep"][:r]))
                for k, v in zip(PANEL, baseline_by_reps[r].mean(0)):
                    res[f"gen_{k}_first_{r}"] = float(v)
        clip_labels.append(res["label"])
        res_path.write_text(json.dumps(results, indent=1))
        print(f"[{len(results)}] {res['label']}: FID {res['FID']:.4f}  bone {res['gen_bls_violation_rate']:.3f}  "
              f"jerk {res['gen_avg_jerk']:.1f}  slide {res['gen_foot_sliding']:.3f}  ({res['seconds']:.0f}s)",
              flush=True)

    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=eb._worker_init,
                             initargs=(str(lt2m), str(hml), ref_len, args.dataset)) as pool:
        wargs = argparse.Namespace(workers=args.workers, roundtrip=False, skel=None)
        with torch.no_grad():
            eb.warm_up(model, dataset, loader, pool, wargs)
        base_reps = max([args.reps_weights] * ("weights" in args.do) + [args.reps_act] * ("act" in args.do)
                        + [args.reps_steps] * ("steps" in args.do) + [args.reps_loo] * ("loo" in args.do))
        record(*run_config("FP32", model, dataset, loader, pool, args, base_reps), kind="baseline")

        if "weights" in args.do:
            for k in keys:
                if only and not only.search(k):
                    continue
                with torch.no_grad():
                    params[k].copy_(ptq.quant_maxabs(fp[k].float(), args.bits).to(fp[k].dtype))
                try:
                    res, clips = run_config(f"w{args.bits}:{k[9:]}", model, dataset, loader, pool, args,
                                            args.reps_weights)
                finally:
                    with torch.no_grad():
                        params[k].copy_(fp[k])
                bits_saved = (32 - args.bits) * info[k]["numel"]
                record(res, clips, kind="weight", key=k, bits=args.bits, bits_saved=bits_saved, **info[k])

        if "loo" in args.do:
            # rank the screened layers by physics damage: mean rank over four panel metrics
            # of the increase against FP32 on the same replications
            screened = [r for r in results if r.get("kind") == "weight"]
            base = results[0]
            if not screened:                          # screen taken from an earlier run
                screened = [r for r in prior if r.get("kind") == "weight"]
                base = prior[0]
            phys = ("bls_violation_rate", "foot_sliding", "ground_penetration", "avg_jerk")
            ranks = np.zeros(len(screened))
            for m in phys:
                d = np.array([r[f"gen_{m}"] - base[f"gen_{m}_first_{r['reps']}"] for r in screened])
                ranks += np.argsort(np.argsort(-d))
            top = [screened[i]["key"] for i in np.argsort(ranks)[:args.loo_top]]
            gq = torch.load(loo_ckpt, map_location="cpu", weights_only=False)["state_dict"]
            gq = {k: gq[k].to(fp[k]) for k in keys}
            try:
                with torch.no_grad():
                    for k in keys:
                        params[k].copy_(gq[k])
                res, col = run_config(f"gptq_w{args.bits}:all", model, dataset, loader, pool, args, args.reps_loo)
                record(res, col, kind="loo_base", ckpt=str(loo_ckpt))
                for rank, k in enumerate(top):
                    with torch.no_grad():
                        params[k].copy_(ptq.quant_maxabs(fp[k].float(), 8).to(fp[k].dtype))
                    try:
                        res, col = run_config(f"loo_w8:{k[9:]}", model, dataset, loader, pool, args, args.reps_loo)
                    finally:
                        with torch.no_grad():
                            params[k].copy_(gq[k])
                    record(res, col, kind="loo", key=k, screen_rank=rank, extra_bits=(8 - args.bits) * info[k]["numel"],
                           **info[k])
            finally:
                with torch.no_grad():
                    for k in keys:
                        params[k].copy_(fp[k])

        points, kept_fp = quant_points(net) if act_stats else ([], [])
        if "act" in args.do:
            for k, _ in points:
                if (only and not only.search(k)) or k not in act_stats:
                    continue
                with slow_path(net), contextlib.ExitStack() as stack:
                    aq = ActQuantizer(net, {k: act_stats[k]}, args.act_mode, 8)
                    stack.callback(aq.remove)
                    res, clips = run_config(f"a8:{k[9:]}", model, dataset, loader, pool, args, args.reps_act)
                record(res, clips, kind="activation", key=k, group=layer_group(k), block=layer_block(k),
                       mode=args.act_mode)

        if "steps" in args.do:
            half = n_steps // 2
            for name, steps in (("all", None), ("first_half", range(half)),
                                ("second_half", range(half, n_steps)), ("last", [n_steps - 1]),
                                ("first", [0]),
                                # the complements: do the last steps in FP recover the damage?
                                ("all_but_last", range(n_steps - 1)),
                                ("all_but_last_two", range(n_steps - 2))):
                if args.step_sets and name not in args.step_sets:
                    continue
                with slow_path(net), contextlib.ExitStack() as stack:
                    aq = ActQuantizer(net, act_stats, args.act_mode, 8, steps=steps)
                    stack.callback(aq.remove)
                    res, clips = run_config(f"a8_steps:{name}", model, dataset, loader, pool, args, args.reps_steps)
                record(res, clips, kind="steps", steps=None if steps is None else list(steps),
                       n_steps=n_steps, mode=args.act_mode)

    np.savez_compressed(out / "per_clip.npz", labels=np.asarray(clip_labels), metrics=np.asarray(PANEL),
                        values=np.stack(clip_rows),
                        **{f"fp32_first_{r}": v for r, v in baseline_by_reps.items()})
    print(f"wrote {res_path} and {out / 'per_clip.npz'}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
