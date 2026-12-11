"""Collect layer-input statistics of the Light-T2M denoiser for GPTQ / AWQ (Phase B1).

Calibration data comes from the TRAIN split only. For each training clip the script takes
its length and one of its captions and runs the model's own sampler (10 UniPC steps,
guidance 4), so the denoiser's layers see exactly the inputs they see at inference: noisy
motion at every step, conditional and unconditional. The test split is never loaded.

The sampler starts from noise, so the only things calibration takes from the data are
captions and clip lengths. ``--source`` tests how much even that matters:

    train    captions and lengths of train clips (default)
    prompts  captions from a text file (``configs/calib_prompts.txt``, written by hand, not
             taken from any dataset), lengths drawn uniformly from 40..196 frames
    empty    the empty caption for every clip (unconditional), lengths as for prompts

``prompts`` and ``empty`` load no dataset at all; their statistics are marked
``split: none`` (data-free).

``--mask-padding`` leaves out the rows whose outputs Light-T2M discards: padded frames of
m_input_proj, final_fc and m_output_proj, and padded patches of the Mamba blocks
(``haarq.padding_rows``; ``tools/check_padding_rows.py`` checks the rule on the model).

    python tools/calibrate.py --lt2m $LT2M --ckpt $LT2M/checkpoints/hml3d.ckpt \
        --n-clips 512 --seed 0 --out $LT2M/checkpoints/quant/calib_train.pt

Writes the statistics (``haarq.ptq_calib.save_stats``) and ``<out>.json`` with the
calibration details for the run manifests. Needs the GPU (Mamba's CUDA kernels), so it
runs inside a job: see a GPU job (see the shell scripts at the repository root).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]           # 
sys.path.insert(0, str(HERE))
from haarq.padding_rows import PaddingRows                          # noqa: E402
from haarq.ptq_calib import StatsCollector, save_stats, slow_path   # noqa: E402


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def synthetic_batches(source: str, prompts_file: Path, n_clips: int, batch_size: int, seed: int,
                      dim: int = 263, lo: int = 40, hi: int = 196):
    """Data-free calibration batches: captions from a file (or empty), random lengths.
    The motion tensor only gives the sampler its shape; its content is never used."""
    rng = random.Random(seed)
    prompts = [""]
    if source == "prompts":
        prompts = [ln.strip() for ln in prompts_file.read_text(encoding="utf-8").splitlines()
                   if ln.strip() and not ln.startswith("#")]
    for _ in range(-(-n_clips // batch_size)):
        lens = sorted((rng.randint(lo, hi) for _ in range(batch_size)), reverse=True)
        yield {"motion": torch.zeros(batch_size, lens[0], dim),
               "motion_len": torch.tensor(lens), "text": [rng.choice(prompts) for _ in lens]}


DATA_FILES = {"hml3d": "data/HumanML3D/data_train.npy", "kit": "data/KIT-ML/data_train.npy"}


def build_train(lt2m: Path, out_dir: Path, batch_size: int, with_data: bool = True, extra=(),
                dataset: str = "hml3d"):
    """Light-T2M model + TRAIN dataset through its Hydra configs (test set untouched).
    ``extra``: further Hydra overrides (sampler step count, scheduler options); ``dataset``:
    hml3d or kit (Light-T2M's ``<dataset>_light_final`` data config)."""
    os.environ.setdefault("PROJECT_ROOT", str(lt2m))
    os.chdir(lt2m)
    sys.path.insert(0, str(lt2m))
    import hydra
    from hydra import compose, initialize_config_dir

    overrides = [
        f"data={dataset}_light_final", "model=light_final", "model.guidance_scale=4",
        "model.noise_scheduler.prediction_type=sample", "model.denoiser.stage_dim=256*4",
        f"data.batch_size={batch_size}", "data.num_workers=0",
        f"paths.output_dir={out_dir}", f"paths.log_dir={out_dir}", "ckpt_path=unused",
        "hydra/job_logging=default", "hydra/hydra_logging=default", *extra,
    ]
    with initialize_config_dir(config_dir=str(lt2m / "configs"), version_base="1.3"):
        cfg = compose(config_name="eval.yaml", overrides=overrides)
    model = hydra.utils.instantiate(cfg.model)
    if not with_data:
        return None, model, cfg
    dm = hydra.utils.instantiate(cfg.data)
    dm.setup("fit")
    dm.train_dataloader()                              # builds dm.train_dataset
    return dm.train_dataset, model, cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lt2m", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, help="FP32 checkpoint the statistics are for")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-clips", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="denoiser.")
    ap.add_argument("--source", default="train", choices=["train", "prompts", "empty"])
    ap.add_argument("--prompts-file", type=Path, default=HERE / "configs" / "calib_prompts.txt")
    ap.add_argument("--mask-padding", action="store_true",
                    help="leave rows whose outputs are discarded (padded frames / patches) out of the statistics")
    ap.add_argument("--dataset", default="hml3d", choices=["hml3d", "kit"], help="hml3d (default) or kit: Light-T2M's KIT-ML data config (251 features, 21 joints); use the KIT checkpoint")
    args = ap.parse_args()

    lt2m, out = args.lt2m.resolve(), args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = str(Path(args.ckpt).resolve())
    prompts_file = args.prompts_file.resolve()
    dataset, model, cfg = build_train(lt2m, out.parent, args.batch_size, with_data=args.source == "train",
                                      dataset=args.dataset)
    if args.source == "train" and not getattr(dataset, "is_train", False):
        sys.exit("calibration must use the train split; the dataset built is not the train set")

    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    for k in list(state):
        if "orig_mod." in k:
            state[k.replace("_orig_mod.", "")] = state.pop(k)
    model.load_state_dict(state, strict=False)
    model.to("cuda").eval()

    seed_all(args.seed)
    if args.source == "train":
        from src.data.utils import gcn_collate
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0,
            collate_fn=gcn_collate, generator=torch.Generator().manual_seed(args.seed))
    else:
        loader = synthetic_batches(args.source, prompts_file, args.n_clips, args.batch_size, args.seed,
                                   dim=int(cfg.data.motion_dim))

    denoiser = model.ema_denoiser.model if getattr(model, "ema_denoiser", None) is not None else model.denoiser
    t0, seen, names, fast_vs_slow = time.time(), 0, [], None
    with torch.no_grad():
        for b, batch in enumerate(loader):
            if seen >= args.n_clips:
                break
            take = min(len(batch["text"]), args.n_clips - seen)       # honour n-clips below one batch
            length = batch["motion_len"][:take].to("cuda")
            motion = batch["motion"][:take, :int(length.max())].to("cuda")
            text = list(batch["text"][:take])
            if b == 0:
                # Mamba's fused kernel and its module-by-module path must agree, since the
                # statistics come from the latter and inference uses the former
                seed_all(args.seed + 1)
                fast = model.sample_motion(motion, length, text)
                with slow_path(denoiser):
                    seed_all(args.seed + 1)
                    slow = model.sample_motion(motion, length, text)
                fast_vs_slow = float((fast - slow).abs().max())
                print(f"fast vs slow Mamba path, max |difference| of the sampled motion: {fast_vs_slow:.3e}",
                      flush=True)
                seed_all(args.seed + 2)
                padding = PaddingRows(denoiser, prefix=args.prefix) if args.mask_padding else None
                collector = StatsCollector(denoiser, prefix=args.prefix, padding=padding)
            with slow_path(denoiser) as n_mamba, collector:
                model.sample_motion(motion, length, text)
            seen += motion.shape[0]
            print(f"batch {b}: {seen} clips ({time.time() - t0:.0f}s)", flush=True)

    stats = collector.result()
    quantizable = [k for k, v in state.items() if k.startswith(args.prefix) and k.endswith(".weight")
                   and v.dim() >= 2 and "embed" not in k]
    missing = [k for k in quantizable if k not in stats]
    bad_shape = []
    for k in quantizable:
        if k in stats:
            try:
                stats[k].check(state[k])
            except ValueError as exc:
                bad_shape.append(f"{k}: {exc}")
    meta = {
        "split": "train" if args.source == "train" else "none", "source": args.source,
        "n_clips": seen, "seed": args.seed, "batch_size": args.batch_size,
        "source_ckpt": ckpt,
        "dataset": args.dataset,
        "data_file": {"train": DATA_FILES[args.dataset], "prompts": str(prompts_file),
                      "empty": None}[args.source],
        "inputs": "denoiser inputs during the model's own sampling (all steps, cond + uncond)",
        "sampler_steps": int(cfg.model.get("step_num", -1)) if "step_num" in cfg.model else None,
        "guidance_scale": float(cfg.model.guidance_scale),
        "mamba_blocks_on_slow_path": n_mamba, "fast_vs_slow_max_abs_diff": fast_vs_slow,
        "layers_with_stats": len(stats), "layers_missing": missing, "shape_mismatches": bad_shape,
        "rows_per_layer": {k: s.n for k, s in stats.items()},
        "mask_padding": args.mask_padding,
        "rows_kept_share": padding.summary() if args.mask_padding else None,
        "git_commit": git_commit(HERE.parent), "job_id": os.environ.get("SLURM_JOB_ID", ""),
        "seconds": round(time.time() - t0, 1),
    }
    save_stats(out, stats, meta)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"{len(stats)} layers with statistics, {len(missing)} of {len(quantizable)} quantizable "
          f"weights missing: {missing}")
    if bad_shape:
        print("shape mismatches:", *bad_shape, sep="\n  ")
    print(f"wrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
