"""Calibrate activation ranges of the Light-T2M denoiser for simulated W8A8 (Phase B3).

Runs the model's own sampler on captions and lengths of TRAIN clips (never test) and
records, for every quantization point (see ``haarq.act_quant``) and every sampler step,
the min / max and the 0.1 / 99.9 and 0.01 / 99.99 percentiles of the layer inputs.

    python tools/calibrate_act.py --lt2m $LT2M --ckpt $LT2M/checkpoints/hml3d.ckpt \
        --n-clips 512 --seed 0 --out $LT2M/checkpoints/quant/act_train_n512_s0.json

The output JSON holds the per-step ranges of every layer (it is the log of them) and a
manifest of what stays in floating point. Needs the GPU: run it inside a job.
``--mask-padding`` takes the ranges over the rows whose outputs are kept only
(``haarq.padding_rows``).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]           # 
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from calibrate import DATA_FILES, build_train, git_commit, seed_all          # noqa: E402
from haarq.act_quant import (STATIC_FP_OPS, ActCalibrator, fp_mac_fraction,  # noqa: E402
                             fp_modules, mac_counts, save_act_stats)
from haarq.padding_rows import PaddingRows                                   # noqa: E402
from haarq.ptq_calib import slow_path                                        # noqa: E402


def collect(model, denoiser, batches, n_clips: int, prefix: str = "denoiser.", mask_padding: bool = False, rotate: str = ""):
    """Run ``model.sample_motion`` on ``batches`` under the calibrator. -> (calibrator, clips)"""
    seen = 0
    cal = ActCalibrator(denoiser, prefix, padding=PaddingRows(denoiser, prefix) if mask_padding else None, rotate=rotate)
    with torch.no_grad(), slow_path(denoiser), cal:
        for batch in batches:
            if seen >= n_clips:
                break
            take = min(len(batch["text"]), n_clips - seen)
            length = batch["motion_len"][:take].to(model.device)
            motion = batch["motion"][:take, :int(length.max())].to(model.device)
            cal.new_sample()
            model.sample_motion(motion, length, list(batch["text"][:take]))
            seen += take
    return cal, seen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lt2m", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, help="checkpoint whose activations are calibrated")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-clips", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask-padding", action="store_true",
                    help="ranges over the rows whose outputs are kept (padded frames / patches left out)")
    ap.add_argument("--dataset", default="hml3d", choices=["hml3d", "kit"], help="hml3d (default) or kit: Light-T2M's KIT-ML data config (251 features, 21 joints); use the KIT checkpoint")
    ap.add_argument("--override", action="append", default=[], help="Hydra override of the model config, repeatable, e.g. model.step_num=20 or +model.sample_scheduler.lower_order_final=false")
    ap.add_argument("--rotate", default="", help="regex of points whose input is recorded after a Hadamard rotation "
                    "(simulated Quamba-style; evaluate with the act spec option rot=REGEX)")
    args = ap.parse_args()

    lt2m, out = args.lt2m.resolve(), args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = str(Path(args.ckpt).resolve())
    dataset, model, cfg = build_train(lt2m, out.parent, args.batch_size, extra=args.override,
                                      dataset=args.dataset)
    if not getattr(dataset, "is_train", False):
        sys.exit("calibration must use the train split; the dataset built is not the train set")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    for k in list(state):
        if "orig_mod." in k:
            state[k.replace("_orig_mod.", "")] = state.pop(k)
    model.load_state_dict(state, strict=False)
    model.to("cuda").eval()

    from src.data.utils import gcn_collate
    seed_all(args.seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0,
        collate_fn=gcn_collate, generator=torch.Generator().manual_seed(args.seed))
    ema = getattr(model, "ema_denoiser", None)
    denoiser = ema.model if ema is not None else model.denoiser

    t0 = time.time()
    cal, seen = collect(model, denoiser, loader, args.n_clips, mask_padding=args.mask_padding, rotate=args.rotate)
    stats = cal.result()
    steps = sorted(set(cal.steps_per_sample))
    if len(steps) != 1:
        sys.exit(f"sampling runs made different numbers of denoiser calls: {steps}")
    missing = [k for k, _ in cal.points if k not in stats]
    macs = mac_counts(denoiser, cal)
    meta = {
        "macs": macs,
        "fp_mac_fraction_default": fp_mac_fraction(macs, cal.skipped),
        "split": "train", "n_clips": seen, "seed": args.seed, "batch_size": args.batch_size,
        "source_ckpt": ckpt, "dataset": args.dataset, "data_file": DATA_FILES[args.dataset],
        "inputs": "denoiser layer inputs during the model's own sampling, every step, cond + uncond",
        "n_steps": steps[0], "guidance_scale": float(cfg.model.guidance_scale),
        "mask_padding": args.mask_padding, "overrides": args.override, "rotate": args.rotate,
        "rows_kept_share": cal.padding.summary() if args.mask_padding else None,
        "percentiles": "lo/hi999 = 0.1 / 99.9, lo/hi9999 = 0.01 / 99.99; mean over calls of a "
                       "per-call estimate on up to 200k elements",
        "quantized_points": [k for k, _ in cal.points], "points_missing": missing,
        "kept_fp_inputs": cal.skipped, "kept_fp_modules": fp_modules(denoiser),
        "kept_fp_ops": STATIC_FP_OPS,
        "git_commit": git_commit(HERE.parent), "job_id": os.environ.get("SLURM_JOB_ID", ""),
        "seconds": round(time.time() - t0, 1),
    }
    save_act_stats(out, stats, meta)
    print(f"{len(stats)} quantization points over {steps[0]} sampler steps from {seen} train clips; "
          f"missing: {missing}; inputs kept FP: {len(cal.skipped)}")
    print(f"weight-layer MACs with FP inputs (Mamba conv1d + dt_proj): "
          f"{100 * meta['fp_mac_fraction_default']:.2f}%")
    print("per-step range (99.99 percentile envelope |lo|..hi) of three layers:")
    for key in list(stats)[:1] + [k for k in stats if "in_proj" in k][:1] + list(stats)[-1:]:
        s = stats[key]
        print(f"  {key.replace('denoiser.', '')}: "
              + " ".join(f"{lo:.2f}..{hi:.2f}" for lo, hi in zip(s["lo9999"], s["hi9999"])))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
