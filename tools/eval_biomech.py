"""Biomechanics and bone-projection evaluation of Light-T2M checkpoints on the
full HumanML3D test split.

Light-T2M's ``src/eval.py`` reports the Guo metrics only. This script adds the
other two axes of the study for every checkpoint (FP32, INT8 ... INT4):

* biomechanics of the generated joints (``haarq.biomech``), raw and after the
  projection family (``haarq.projections``: bone, and bone+foot+joint);
* Guo-evaluator FID / R-Precision / matching / diversity of the *projected*
  motions, which fills the "INT4 + bone projection: FID pending" cell.

Projected motions exist only as joints, so their FID needs a joints -> 263-d
features round trip (HumanML3D's ``process_file``). That round trip is itself
not lossless (it re-fits rotations and foot contacts), so it is measured, not
assumed: every run also scores the round trip of the *unprojected* generation
(``rt_raw``) and of the ground truth (``rt_gt``). The projection effect is
``rt_bone`` vs ``rt_raw``; ``direct`` (no round trip) is the standard protocol
and should match ``src/eval.py``.

Pairing: every checkpoint sees the same clips, captions, crops and diffusion
noise for a given replication (all RNGs reseeded per replication, sequential
loader, no workers), so per-clip differences between checkpoints are paired.
Per-clip rows are written for the paired statistics in the paper.

Run from anywhere on a GPU node (see a GPU job (see the shell scripts at the repository root)):

    python tools/eval_biomech.py --lt2m $LT2M --hml /work/$USER/HumanML3D/HumanML3D \
        --ckpt FP32=$LT2M/checkpoints/hml3d.ckpt \
        --ckpt INT4=$LT2M/checkpoints/quant/hml3d_int4.ckpt --reps 3 --out results/biomech
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import multiprocessing
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]           # 
sys.path.insert(0, str(HERE))
from haarq.biomech import BIOVAE_KEYS, biomech_report, biovae_metrics  # noqa: E402
from haarq.bioquant import project_bone_lengths, reference_bone_lengths  # noqa: E402
from haarq.projections import apply_projections              # noqa: E402
from haarq.stats import effect_vs_base, mean_ci              # noqa: E402

FPS = 20
_SPEC = None          # haarq.skeletons spec of the dataset; None = HumanML3D (the original path)
FEET_THRE = 0.002                      # value HumanML3D's own preprocessing uses
BIOMECH_KEYS = ("violation_index", "bls_cv_mean", "jlv_rate", "vel_viol_rate",
                "acc_viol_rate", "log_jerk_mean", "skate_ratio",
                # added 2026-10: the fourth term of the index, and the Phase A3 metrics.
                # Runs made before this have only the first seven columns; readers tolerate that.
                "bls_violation_rate", "floating", "ground_penetration", "foot_clipping",
                "avg_jerk", "foot_sliding", "foot_sliding_h",
                # added 2026-12-07: pieces of the two sliding measures, to normalise by contact time
                "fs_contact_disp", "fs_contact_steps", "fs_no_contact",
                "fsh_contact_disp", "fsh_contact_steps", "fsh_no_contact", "fs_all_steps",
                # BioVAE protocol (utils/metrics.py of BioVAE-release): bvm_ = clip cut to
                # its length (masked), bvu_ = the padded batch array as their code takes it
                # (only for gt and gen; NaN for the other variants)
                *[f"bvm_{k}" for k in BIOVAE_KEYS], *[f"bvu_{k}" for k in BIOVAE_KEYS])
JOINT_VARIANTS = ("gt", "gen", "bone", "all", "rot", "gt_rot")  # biomech is scored on each
FID_VARIANTS = ("direct", "rt_gt", "rt_raw", "rt_bone", "rt_all", "rt_rot", "rt_gt_rot")
# "gt_rot": real motion read through the same rotation-channel FK, the control that
# separates what the representation costs from what the model adds.
# "rot": joints from forward kinematics on the model's *rotation* channels (HumanML3D's
# recover_from_rot) instead of its position channels (recover_from_ric, "gen"). FK uses
# the template skeleton's offsets, so bone lengths are constant by construction: this is
# the baseline any bone-length repair has to be compared with.


# --------------------------------------------------------------------------- #
# Light-T2M setup
# --------------------------------------------------------------------------- #
def _setup_motion_process(lt2m: Path, hml: Path):
    """Set the module globals HumanML3D's ``process_file`` reads.

    Upstream defines them only under ``__main__``; the target skeleton comes from
    example clip 000021, as in the original preprocessing.
    """
    from src.data.humanml.common.skeleton import Skeleton
    from src.data.humanml.scripts import motion_process as mp
    from src.data.humanml.scripts.paramUtil import t2m_kinematic_chain, t2m_raw_offsets

    example = hml.parent / "joints" / "000021.npy"   # raw joints, as upstream
    if not example.exists():
        example = hml / "new_joints" / "000021.npy"
    raw = np.load(example)                          # joints/: (T, 52, 3) SMPL+H; new_joints/: (T, 22, 3)
    ex = torch.from_numpy(raw.reshape(len(raw), -1, 3)[:, :22].astype(np.float64))
    mp.l_idx1, mp.l_idx2 = 5, 8
    mp.fid_r, mp.fid_l = [8, 11], [7, 10]
    mp.face_joint_indx = [2, 1, 17, 16]
    mp.r_hip, mp.l_hip = 2, 1
    mp.joints_num = 22
    mp.n_raw_offsets = torch.from_numpy(t2m_raw_offsets)
    mp.kinematic_chain = t2m_kinematic_chain
    mp.tgt_offsets = Skeleton(mp.n_raw_offsets, mp.kinematic_chain, "cpu").get_offsets_joints(ex[0])
    return mp


def build(lt2m: Path, out_dir: Path, batch_size: int, dataset: str = "hml3d", extra=()):
    """Instantiate the Light-T2M datamodule and model through its Hydra configs; ``extra`` are
    further Hydra overrides (sampler step count, scheduler options)."""
    os.environ.setdefault("PROJECT_ROOT", str(lt2m))
    os.chdir(lt2m)                                    # evaluator uses ./deps/t2m_guo
    sys.path.insert(0, str(lt2m))
    import hydra
    from hydra import compose, initialize_config_dir

    overrides = [
        "data=hml3d_light_final" if dataset == "hml3d" else "data=kit_light_final",
        "model=light_final", "model.guidance_scale=4",
        "model.noise_scheduler.prediction_type=sample", "model.denoiser.stage_dim=256*4",
        f"data.test_batch_size={batch_size}", "data.num_workers=0",
        f"paths.output_dir={out_dir}", f"paths.log_dir={out_dir}", "ckpt_path=unused",
        "hydra/job_logging=default", "hydra/hydra_logging=default",  # no colorlog plugin needed
        *extra,
    ]
    with initialize_config_dir(config_dir=str(lt2m / "configs"), version_base="1.3"):
        cfg = compose(config_name="eval.yaml", overrides=overrides)
    dm = hydra.utils.instantiate(cfg.data)
    dm.setup("test")
    dm.test_dataloader()                              # builds dm.test_dataset
    model = hydra.utils.instantiate(cfg.model)
    return dm, model


def load_weights(model, ckpt: str) -> None:
    state = torch.load(ckpt, map_location="cpu")["state_dict"]
    for k in list(state):
        if "orig_mod." in k:
            state[k.replace("_orig_mod.", "")] = state.pop(k)
    model.load_state_dict(state, strict=False)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# per-clip CPU work (runs in worker processes)
# --------------------------------------------------------------------------- #
_MP = None
_REF_LEN = None


def _worker_init(lt2m: str, hml: str, ref_len: np.ndarray, dataset: str = "hml3d") -> None:
    global _MP, _REF_LEN, _SPEC
    sys.path.insert(0, lt2m)
    os.chdir(lt2m)
    if dataset == "hml3d":
        _MP = _setup_motion_process(Path(lt2m), Path(hml))
    else:
        from haarq.skeletons import SPECS
        _SPEC = SPECS[dataset]
    _REF_LEN = ref_len


def _roundtrip(joints: np.ndarray):
    """joints (T,22,3) -> HumanML3D features (T-1, 263), or None if it fails.

    HumanML3D's rotation fitting can divide by zero on a degenerate clip and return
    NaN instead of raising, so a non-finite result counts as a failure too.
    """
    try:
        feats = _MP.process_file(joints.astype(np.float64).copy(), FEET_THRE)[0]
    except Exception:
        return None
    return feats.astype(np.float32) if np.isfinite(feats).all() else None


def clip_work(gen: np.ndarray, gt: np.ndarray, roundtrip: bool,
              gen_contacts=None, gt_contacts=None, rot: np.ndarray = None,
              gt_rot: np.ndarray = None, gen_pad: np.ndarray = None,
              gt_pad: np.ndarray = None) -> dict:
    """Biomech rows for every joint variant, plus round-trip features.

    ``*_contacts``: (T, 4) foot-contact labels from the last four feature channels, used
    by foot sliding (CAI 2026 eq. 11). Projections move joints, not the model's contact
    labels, so the projected variants use the generated motion's labels.
    """
    fps = FPS if _SPEC is None else _SPEC.fps
    joints = {
        "gt": gt,
        "gen": gen,
        "bone": project_bone_lengths(gen.astype(np.float64), _REF_LEN, spec=_SPEC),
    }
    if _SPEC is None:                                   # the combined projections are HumanML3D-only
        joints["all"] = apply_projections(gen, ref_len=_REF_LEN, fps=FPS)
    if rot is not None:
        joints["rot"] = rot
    if gt_rot is not None:
        joints["gt_rot"] = gt_rot
    contacts = {"gt": gt_contacts, "gt_rot": gt_contacts}
    padded = {"gt": gt_pad, "gen": gen_pad}
    out = {"bio": {}}
    for v, j in joints.items():
        row = biomech_report(j, fps=fps, contacts=contacts.get(v, gen_contacts), spec=_SPEC)
        u = 1.0 if _SPEC is None else _SPEC.require_units()              # BioVAE metrics take metres
        row.update({f"bvm_{k}": val for k, val in biovae_metrics(j * u, fps=fps, spec=_SPEC).items()})
        pad = padded.get(v)
        unmasked = biovae_metrics(pad * u, fps=fps, spec=_SPEC) if pad is not None else {}
        row.update({f"bvu_{k}": unmasked.get(k, float("nan")) for k in BIOVAE_KEYS})
        out["bio"][v] = row
    if roundtrip:
        out["rt"] = {"rt_gt": _roundtrip(gt), "rt_raw": _roundtrip(gen),
                     "rt_bone": _roundtrip(joints["bone"]), "rt_all": _roundtrip(joints["all"])}
        if rot is not None:
            out["rt"]["rt_rot"] = _roundtrip(rot)
        if gt_rot is not None:
            out["rt"]["rt_gt_rot"] = _roundtrip(gt_rot)
    return out


# --------------------------------------------------------------------------- #
# evaluation of one checkpoint
# --------------------------------------------------------------------------- #
def _pad(feats, device):
    """List of (T_i, 263) arrays -> zero-padded (B, T_max, 263) tensor + lengths."""
    lens = [f.shape[0] for f in feats]
    batch = np.zeros((len(feats), max(lens), feats[0].shape[1]), np.float32)
    for i, f in enumerate(feats):
        batch[i, :lens[i]] = f
    return torch.from_numpy(batch).to(device), torch.tensor(lens, device=device)


def _update(metric, label, variant, text_emb, gen_emb, gt_emb, lengths) -> None:
    """Add a batch to a TM2T metric, dropping clips whose embeddings are not finite."""
    ok = torch.isfinite(gen_emb).all(dim=1) & torch.isfinite(gt_emb).all(dim=1)
    if not bool(ok.all()):
        print(f"  [{label}] {variant}: dropped {int((~ok).sum())} clip(s) with non-finite embeddings")
    if bool(ok.any()):
        metric.update(text_emb[ok], gen_emb[ok], gt_emb[ok], lengths[ok].tolist())


def build_fk_skeleton(lt2m: Path, hml: Path, device):
    """Template skeleton (offsets of example clip 000021) for rotation-channel FK."""
    from src.data.humanml.common.skeleton import Skeleton
    mp = _setup_motion_process(lt2m, hml)
    skel = Skeleton(mp.n_raw_offsets, mp.kinematic_chain, device)
    skel.set_offset(mp.tgt_offsets)
    return skel


def fk_joints(feats_un, lengths, skel) -> list:
    """Per clip: joints (T, 22, 3) by forward kinematics on the rotation channels."""
    from src.data.humanml.scripts.motion_process import recover_from_rot
    return [recover_from_rot(feats_un[i, :int(n)].float(), 22, skel).cpu().numpy()
            for i, n in enumerate(lengths)]


def warm_up(model, dataset, loader, pool, args, n_batches: int = 2) -> None:
    """Run the whole per-batch pipeline once, unseeded, and discard the results.

    Something that runs lazily on first use (kernel compilation, worker start-up, CLIP
    loading) drew from Python's random state during job 368211, so 40 captions of the
    first checkpoint's first replication differed from the other checkpoints'. Doing that
    first-use work here, before any seeded replication, keeps all checkpoints paired.
    """
    from src.data.humanml.scripts.motion_process import recover_from_ric
    evaluator = model.t2m_evaluator
    device = model.device
    for b, batch in enumerate(loader):
        if b >= n_batches:
            break
        motion, length = batch["motion"].to(device), batch["motion_len"].to(device)
        evaluator.extract_text_embedding(batch["word_embs"].to(device), batch["pos_ohot"].to(device),
                                         batch["text_len"].to(device), device)
        pred_un = dataset.inv_transform(model.sample_motion(motion, length, batch["text"]))
        evaluator.extract_motion_embedding(pred_un, length)
        gen_j = recover_from_ric(pred_un.float(), NJ()).cpu().numpy()
        if b == 0 and getattr(args, "skel", None) is not None:
            gt_un = dataset.inv_transform(motion)
            lens = length.tolist()
            gt_ric = recover_from_ric(gt_un.float(), NJ()).cpu().numpy()
            gt_rot = fk_joints(gt_un, lens, args.skel)
            gap = float(np.mean([np.linalg.norm(gt_rot[i] - gt_ric[i, :lens[i]], axis=-1).mean()
                                 for i in range(len(lens))]))
            print(f"real motion, FK(rotation channels) vs position channels: "
                  f"mean joint distance {1000 * gap:.1f} mm", flush=True)
        n = min(len(gen_j), args.workers)
        for j in [pool.submit(clip_work, gen_j[i, :int(length[i])], gen_j[i, :int(length[i])],
                              args.roundtrip) for i in range(n)]:
            j.result(timeout=600)


def NJ() -> int:
    return 22 if _SPEC is None else _SPEC.num_joints


def _save_joints(folder: Path, label: str, rep: int, kept: dict) -> None:
    """Generated joints of one replication: all clips concatenated along time as float16
    (sum of lengths, 22, 3), with ``m_lens`` to split them, clip names, captions and the
    model's foot-contact labels. Real motion (dataset ground truth, licensed AMASS data) is
    written once per replication to the sibling folder ``joints_gt/``, which never leaves
    the data server: only ``joints/`` (generated motion) is downloaded."""
    folder.mkdir(parents=True, exist_ok=True)
    common = dict(m_lens=np.asarray(kept["lens"], np.int16), names=np.asarray(kept["names"]),
                  captions=np.asarray(kept["caps"]))
    np.savez_compressed(folder / f"{label}_rep{rep}.npz", joints=np.concatenate(kept["gen"]),
                        contacts=np.concatenate(kept["gen_c"]), **common)
    gt_folder = folder.with_name(folder.name + "_gt")
    gt_folder.mkdir(parents=True, exist_ok=True)
    gt = gt_folder / f"real_rep{rep}.npz"
    if not gt.exists():
        np.savez_compressed(gt, joints=np.concatenate(kept["gt"]),
                            contacts=np.concatenate(kept["gt_c"]), **common)


def _save_feats(joints_dir: Path, label: str, rep: int, kept: dict) -> None:
    """First 67 feature channels for tools/mardm_fid.py: feats/ (generated), feats_gt/ (real, never downloaded)."""
    for folder, name, key in ((joints_dir.with_name("feats"), f"{label}_rep{rep}.npz", "gen_f"),
                              (joints_dir.with_name("feats_gt"), f"real_rep{rep}.npz", "gt_f")):
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / name).exists():
            np.savez_compressed(folder / name, feats=np.concatenate(kept[key]), m_lens=np.asarray(kept["lens"], np.int16))


def evaluate_ckpt(label, model, dataset, loader, pool, args, writer):
    from src.data.humanml.scripts.motion_process import recover_from_ric
    from src.models.metrics import TM2TMetrics

    device = model.device
    evaluator = model.t2m_evaluator
    fid_by_rep = {v: [] for v in FID_VARIANTS}
    per_clip = {}                                     # (idx) -> list of violation_index (gen)
    bio_reps = args.reps if args.bio_reps is None else min(args.bio_reps, args.reps)

    for rep in range(args.reps):
        seed_all(args.seed + rep)
        metrics = {v: TM2TMetrics(diversity_times=300 if _SPEC is None else 100).to(device) for v in FID_VARIANTS}
        t0 = time.time()
        do_bio = rep < bio_reps                       # later replications: Guo metrics only
        save = args.save_joints and rep < args.save_joints_reps
        kept = {"gen": [], "gt": [], "gen_c": [], "gt_c": [], "lens": [], "names": [], "caps": []}
        for b, batch in enumerate(loader):
            motion = batch["motion"].to(device)
            length = batch["motion_len"].to(device)
            text = batch["text"]
            text_emb = evaluator.extract_text_embedding(
                batch["word_embs"].to(device), batch["pos_ohot"].to(device),
                batch["text_len"].to(device), device)

            pred = model.sample_motion(motion, length, text)
            pred_un = dataset.inv_transform(pred)
            gt_un = dataset.inv_transform(motion)
            gt_emb = evaluator.extract_motion_embedding(gt_un, length)
            _update(metrics["direct"], label, "direct", text_emb,
                    evaluator.extract_motion_embedding(pred_un, length), gt_emb, length)

            if not (do_bio or save):
                continue
            gen_j = recover_from_ric(pred_un.float(), NJ()).cpu().numpy()
            gt_j = recover_from_ric(gt_un.float(), NJ()).cpu().numpy()
            gen_c = (pred_un[..., -4:] > 0.5).cpu().numpy()      # foot-contact channels
            gt_c = (gt_un[..., -4:] > 0.5).cpu().numpy()
            lens = length.tolist()
            if save:
                for i, n in enumerate(lens):
                    kept["gen"].append(gen_j[i, :n].astype(np.float16))
                    kept["gt"].append(gt_j[i, :n].astype(np.float16))
                    kept["gen_c"].append(gen_c[i, :n])
                    kept["gt_c"].append(gt_c[i, :n])
                    if args.save_feats:
                        kept.setdefault("gen_f", []).append(pred_un[i, :n, :67].float().cpu().numpy())
                        kept.setdefault("gt_f", []).append(gt_un[i, :n, :67].float().cpu().numpy())
                kept["lens"] += lens
                kept["names"] += [dataset.idx2name[b * args.batch_size + i] for i in range(len(lens))]
                kept["caps"] += list(text)
            if not do_bio:
                continue
            none = [None] * len(lens)
            rot_j = fk_joints(pred_un, lens, args.skel) if args.skel is not None else none
            gt_rot_j = fk_joints(gt_un, lens, args.skel) if args.skel is not None else none
            jobs = [pool.submit(clip_work, gen_j[i, :lens[i]], gt_j[i, :lens[i]], args.roundtrip,
                                gen_c[i, :lens[i]], gt_c[i, :lens[i]], rot_j[i], gt_rot_j[i],
                                gen_j[i], gt_j[i])
                    for i in range(len(lens))]
            # a worker crash must end the job, not leave it holding a GPU
            results = [j.result(timeout=600) for j in jobs]

            for i, res in enumerate(results):
                idx = b * args.batch_size + i
                for variant, row in res["bio"].items():
                    writer.writerow({"ckpt": label, "rep": rep, "idx": idx,
                                     "name": dataset.idx2name[idx], "length": lens[i],
                                     "caption": text[i], "variant": variant,
                                     **{k: row[k] for k in BIOMECH_KEYS}})
                per_clip.setdefault(idx, []).append(res["bio"]["gen"]["violation_index"])

            if args.roundtrip:
                for v in FID_VARIANTS[1:]:
                    if v not in results[0]["rt"]:
                        continue                      # rt_rot without --fk
                    ok = [i for i, r in enumerate(results) if r["rt"][v] is not None]
                    if len(ok) < len(results):
                        print(f"  [{label}] {v}: {len(results) - len(ok)} clip(s) failed the round trip")
                    if not ok:
                        continue
                    feats, rt_len = _pad([results[i]["rt"][v] for i in ok], device)
                    _update(metrics[v], label, v, text_emb[ok],
                            evaluator.extract_motion_embedding(feats, rt_len), gt_emb[ok], rt_len)
        if save:
            _save_joints(args.joints_dir, label, rep, kept)
            if args.save_feats:
                _save_feats(args.joints_dir, label, rep, kept)
        for v in FID_VARIANTS if (args.roundtrip and do_bio) else ("direct",):
            if v in ("rt_rot", "rt_gt_rot") and args.skel is None:
                continue
            keys = ("FID", "R_precision_top_1", "R_precision_top_2",
                    "R_precision_top_3", "Matching_score", "Diversity")
            try:
                m = metrics[v].compute(sanity_flag=False)
                fid_by_rep[v].append({k: float(m[k]) for k in keys})
            except Exception as exc:
                print(f"  [{label}] rep {rep} {v}: metrics failed ({exc}); recorded as NaN")
                fid_by_rep[v].append({k: float("nan") for k in keys})
        print(f"[{label}] rep {rep}: FID direct {fid_by_rep['direct'][-1]['FID']:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    return fid_by_rep, {k: float(np.mean(v)) for k, v in per_clip.items()}


# --------------------------------------------------------------------------- #
def per_clip_means(rows_csv: Path) -> dict:
    """{ckpt: {variant: {idx: {metric: mean over reps}}}} from ``per_clip.csv``.

    Clips are the statistical unit: each test clip's replications are averaged first.
    Uses only the csv module (the lt2m environment has no pandas).
    """
    acc: dict = {}
    with open(rows_csv, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        keys = [k for k in BIOMECH_KEYS if k in reader.fieldnames]    # older runs lack some
        for row in reader:
            cell = acc.setdefault(row["ckpt"], {}).setdefault(row["variant"], {}) \
                      .setdefault(int(row["idx"]), {k: [] for k in keys})
            for k in keys:
                cell[k].append(float(row[k]))
    return {ck: {var: {i: {k: float(np.mean(v)) for k, v in m.items()} for i, m in clips.items()}
                 for var, clips in by_var.items()} for ck, by_var in acc.items()}


def summarise(rows_csv: Path, fid: dict, labels: list) -> dict:
    """Mean ± 95% CI per (ckpt, variant, metric); paired tests vs the first ckpt."""
    means = per_clip_means(rows_csv)
    summary = {"biomech": {}, "guo": {}, "paired_vs_" + labels[0]: {}}
    for ck, by_var in means.items():
        summary["biomech"][ck] = {
            var: {k: asdict(mean_ci([m[k] for m in clips.values()]))
                  for k in next(iter(clips.values()))}
            for var, clips in by_var.items()}
    for ck, by_var in fid.items():
        summary["guo"][ck] = {v: {k: asdict(mean_ci([r[k] for r in reps])) for k in reps[0]}
                              for v, reps in by_var.items() if reps}
    base = means.get(labels[0], {}).get("gen", {})
    for ck in labels[1:]:
        other = means.get(ck, {}).get("gen", {})
        common = sorted(set(base) & set(other))
        if not common:
            continue
        e = effect_vs_base([base[i]["violation_index"] for i in common],
                           [other[i]["violation_index"] for i in common])
        summary["paired_vs_" + labels[0]][ck] = {"n_clips": len(common), **asdict(e)}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lt2m", required=True, type=Path, help="Light-T2M repo root")
    ap.add_argument("--hml", required=True, type=Path,
                    help="built HumanML3D dataset dir (contains new_joints/)")
    ap.add_argument("--ckpt", action="append", required=True,
                    help="LABEL=path, repeatable; the first is the paired baseline")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-roundtrip", dest="roundtrip", action="store_false",
                    help="skip the joints->features FIDs (biomech only, much faster)")
    ap.add_argument("--no-fk", dest="fk", action="store_false",
                    help="skip the rotation-channel FK variant ('rot')")
    ap.add_argument("--bio-reps", type=int, default=None,
                    help="per-clip biomechanics (and round trips) only for the first N "
                         "replications; the rest give the direct Guo metrics only")
    ap.add_argument("--save-joints", action="store_true",
                    help="save generated joints (float16 + m_lens) to <out>/joints")
    ap.add_argument("--save-joints-reps", type=int, default=1)
    ap.add_argument("--save-feats", action="store_true", help="also the first 67 feature channels, for tools/mardm_fid.py")
    ap.add_argument("--act", action="append", default=[],
                    help="LABEL=mode:bits[:skip-regex], fake-quantize activations of that "
                         "checkpoint (haarq.act_quant modes; e.g. W8A8=pct:8 or "
                         "W8A8=pct_step:8:out_proj to keep matching layer inputs FP)")
    ap.add_argument("--act-calib", action="append", default=[],
                    help="ranges from tools/calibrate_act.py: PATH for every --act checkpoint, and/or "
                         "LABEL=PATH for one of them (repeatable)")
    ap.add_argument("--override", action="append", default=[], help="Hydra override of the model config, repeatable, e.g. model.step_num=20 or +model.sample_scheduler.lower_order_final=false")
    ap.add_argument("--guidance", action="append", default=[],
                    help="LABEL=STEPS:SCALE, e.g. A8_g1last=9:1 : guidance scale on those sampler "
                         "steps (0 = first), the model's own scale elsewhere; scale 1 = guidance off")
    ap.add_argument("--half", action="append", default=[],
                    help="LABEL=STEPS[:MODE], e.g. A8_h9=9:autocast : the denoiser runs in half precision "
                         "on those sampler steps (haarq.half_steps; MODE autocast or half)")
    ap.add_argument("--text", action="append", default=[],
                    help="LABEL=SPEC, text-side variant (haarq.text_quant): rtn:B[:noemb][:cond] quantizes "
                         "the CLIP text encoder, noise:R[:both] adds noise of relative size R to text_emb")
    ap.add_argument("--text-calib", type=Path,
                    help="TRAIN-split captions, one per line, for --text gptq:... (calibration of the CLIP GPTQ)")
    ap.add_argument("--dataset", default="hml3d", choices=["hml3d", "kit"],
                    help="kit: Light-T2M's KIT-ML data config, 21 joints, 12.5 fps, KIT units converted "
                         "with haarq.skeletons.KIT.unit_to_m; needs --no-roundtrip --no-fk; --hml points "
                         "to the KIT-ML directory")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--summarise-only", action="store_true",
                    help="rebuild summary.json from per_clip.csv (+ guo_by_rep.json) in --out")
    args = ap.parse_args()

    if args.summarise_only:
        out = args.out.resolve()
        gpath = out / "guo_by_rep.json"
        fid = json.loads(gpath.read_text()) if gpath.exists() else {}
        labels = [c.split("=", 1)[0] for c in args.ckpt]
        summary = summarise(out / "per_clip.csv", fid, labels)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print_summary(summary, labels, bool(fid))
        return

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.joints_dir = out / "joints"
    lt2m, hml = args.lt2m.resolve(), args.hml.resolve()
    ckpts = [c.split("=", 1) for c in args.ckpt]
    labels = [c[0] for c in ckpts]
    acts = {a.split("=", 1)[0]: a.split("=", 1)[1].split(":") for a in args.act}
    from haarq.guidance import guidance_schedule, parse_guidance_spec
    guides = {g.split("=", 1)[0]: parse_guidance_spec(g.split("=", 1)[1]) for g in args.guidance}
    from haarq.half_steps import half_precision_steps
    halves = {}
    for h in args.half:
        lab, spec = h.split("=", 1)
        steps, _, mode = spec.partition(":")
        halves[lab] = (sorted(parse_guidance_spec(steps + ":0")), mode or "autocast")
    texts = {t.split("=", 1)[0]: t.split("=", 1)[1] for t in args.text}
    unknown = sorted((set(acts) | set(guides) | set(halves) | set(texts)) - set(labels))
    if unknown:
        sys.exit(f"--act / --guidance / --half / --text name checkpoints that are not in --ckpt: {unknown}")
    # activation ranges per checkpoint label: a bare path is the default for every --act label
    act_files = {}
    for a in args.act_calib:
        lab, sep, path = a.partition("=")
        act_files[lab if sep else None] = Path(path if sep else a).resolve()
    act_by_label = {}
    if acts:
        from haarq.act_quant import load_act_stats
        loaded = {}
        for lab in acts:
            f = act_files.get(lab, act_files.get(None))
            if f is None:
                sys.exit(f"--act {lab} has no --act-calib")
            if f not in loaded:
                loaded[f] = load_act_stats(f)
                if loaded[f][1].get("split") != "train":
                    sys.exit(f"activation ranges must be calibrated on the train split: {f}")
            act_by_label[lab] = (*loaded[f], f)
    stray = sorted(set(k for k in act_files if k is not None) - set(acts))
    if stray:
        sys.exit(f"--act-calib names labels without --act: {stray}")

    global _SPEC
    if args.dataset != "hml3d":
        if args.roundtrip or args.fk:
            sys.exit("--dataset kit needs --no-roundtrip --no-fk (both use HumanML3D's skeleton)")
        from haarq.skeletons import SPECS
        _SPEC = SPECS[args.dataset]
        _SPEC.require_units()
    dm, model = build(lt2m, out, args.batch_size, args.dataset, extra=args.override)
    dataset = dm.test_dataset
    from src.data.utils import gcn_collate
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                         num_workers=0, collate_fn=gcn_collate)
    if _SPEC is None:
        ref_name = "000021"
    else:                                                 # first train clip of the dataset
        ref_name = (hml / "train.txt").read_text().split()[0]
    ref_len = reference_bone_lengths(np.load(hml / "new_joints" / f"{ref_name}.npy")[:, :NJ()], spec=_SPEC)
    args.skel = build_fk_skeleton(lt2m, hml, "cuda") if args.fk else None
    print(f"test clips: {len(dataset)}  ckpts: {labels}  reps: {args.reps}  "
          f"roundtrip: {args.roundtrip}  workers: {args.workers}", flush=True)

    rows_csv = out / "per_clip.csv"
    fid, act_info, text_info = {}, {}, {}
    text_calib = None
    if any(v.startswith("gptq") for v in texts.values()):
        if not args.text_calib:
            sys.exit("--text gptq:... needs --text-calib (train captions)")
        text_calib = [c.strip() for c in args.text_calib.read_text(encoding="utf-8").splitlines() if c.strip()]
        print(f"CLIP GPTQ calibration: {len(text_calib)} train captions from {args.text_calib.name} (+ the empty caption)")
    with open(rows_csv, "w", newline="", encoding="utf-8") as fh, \
            ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                                initializer=_worker_init,
                                initargs=(str(lt2m), str(hml), ref_len, args.dataset)) as pool:
        # spawn, not fork: the parent holds a CUDA context the workers must not inherit
        writer = csv.DictWriter(fh, fieldnames=["ckpt", "rep", "idx", "name", "length",
                                                "caption", "variant", *BIOMECH_KEYS])
        writer.writeheader()
        for n, (label, path) in enumerate(ckpts):
            load_weights(model, path)
            model.to("cuda").eval()
            with torch.no_grad(), contextlib.ExitStack() as stack:
                if n == 0:
                    warm_up(model, dataset, loader, pool, args)
                ema = getattr(model, "ema_denoiser", None)
                net = ema.model if ema is not None else model.denoiser
                if label in halves:                      # before other hooks: a half copy does not carry them
                    stack.enter_context(half_precision_steps(model, net, *halves[label]))
                    print(f"[{label}] half precision ({halves[label][1]}) on sampler steps {halves[label][0]}", flush=True)
                if label in guides:
                    stack.enter_context(guidance_schedule(model, net, guides[label]))
                    print(f"[{label}] guidance scale per sampler step: {guides[label]} "
                          f"(other steps {float(model.hparams.guidance_scale)})", flush=True)
                if label in texts:
                    from haarq.text_quant import text_variant
                    text_info[label] = stack.enter_context(text_variant(model, texts[label], seed=args.seed,
                                                                        calib_captions=text_calib))
                    if text_calib:
                        text_info[label]["calib_file"] = str(args.text_calib)
                    print(f"[{label}] text side: {texts[label]} {text_info[label]}", flush=True)
                if label in acts:
                    from haarq.act_quant import ActQuantizer
                    from haarq.ptq_calib import slow_path
                    stack.enter_context(slow_path(net))      # hooks need Mamba's module path
                    from haarq.act_quant import parse_act_spec
                    spec = parse_act_spec(":".join(acts[label]))
                    mode, bits, skip = spec["mode"], spec["bits"], spec["skip"]
                    act_stats, act_meta, act_file = act_by_label[label]
                    aq = ActQuantizer(net, act_stats, mode, bits, skip=skip, steps=spec["steps"],
                                      fp16_steps=spec["fp16_steps"], rotate=spec.get("rotate", ""))
                    if spec.get("rotate"):
                        if not aq.rotated:
                            sys.exit(f"[{label}] rot={spec['rotate']} matched no Linear quantization point")
                        if act_meta.get("rotate") != spec["rotate"]:
                            sys.exit(f"[{label}] ranges in {act_file} were not recorded with rotate={spec['rotate']!r}")
                    n_s = aq.n_steps
                    q_steps = [s for s in (spec["steps"] if spec["steps"] is not None else range(n_s))
                               if s not in (spec["fp16_steps"] or [])]
                    stack.callback(aq.remove)
                    from haarq.act_quant import fp_mac_fraction
                    layer_frac = fp_mac_fraction(act_meta.get("macs", {}), aq.skipped + aq.missing)
                    # share of all weight-layer MACs of a sample that see non-8-bit inputs:
                    # every layer on the unquantized steps, the kept-FP layers on the others
                    fp_frac = 1.0 - (len(q_steps) / n_s) * (1.0 - layer_frac)
                    act_info[label] = {"mode": mode, "bits": bits, "kept_fp_regex": skip, "act_calib": str(act_file), "rotated": aq.rotated,
                                       "quantized_steps": q_steps, "fp16_steps": spec["fp16_steps"] or [],
                                       "fp_mac_fraction_layers_only": layer_frac,
                                       "points_quantized": len(aq.keys), "inputs_kept_fp": aq.skipped,
                                       "fp_mac_fraction": fp_frac}
                    print(f"[{label}] weight-layer MACs with FP inputs: {100 * fp_frac:.2f}% "
                          f"(A{bits} on steps {q_steps}, FP16 on {spec['fp16_steps'] or []})")
                    print(f"[{label}] activations: {mode}, {bits} bits at {len(aq.keys)} points; "
                          f"{len(aq.skipped)} layer inputs and the Mamba scan stay FP; "
                          f"points without ranges: {aq.missing}", flush=True)
                fid[label], _ = evaluate_ckpt(label, model, dataset, loader, pool, args, writer)
            fh.flush()
            # saved now, so a later failure cannot lose a finished checkpoint's FIDs
            (out / "guo_by_rep.json").write_text(json.dumps(fid, indent=2))

    summary = summarise(rows_csv, fid, labels)
    summary["config"] = {"activations": act_info, "text": text_info,
                         "guidance": {k: {str(s): v for s, v in g.items()} for k, g in guides.items()},
                         "half_precision": {k: {"steps": v[0], "mode": v[1]} for k, v in halves.items()},
                         "act_calib": args.act_calib or None, "overrides": args.override,
                         "bio_reps": args.bio_reps,
                         "ckpts": dict(ckpts), "reps": args.reps, "seed": args.seed,
                         "batch_size": args.batch_size, "roundtrip": args.roundtrip,
                         "n_test_clips": len(dataset), "ref_skeleton": f"new_joints/{ref_name}.npy", "dataset": args.dataset}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print_summary(summary, labels, args.roundtrip)
    print(f"wrote {rows_csv} and {out / 'summary.json'}")


def print_summary(summary: dict, labels: list, with_fid: bool) -> None:
    print("\nviolation index (gen -> bone-projected), mean over clips:")
    for ck in labels:
        b = summary["biomech"][ck]
        rot = f"  rot(FK) {b['rot']['violation_index']['mean']:.4f}" if "rot" in b else ""
        print(f"  {ck:6s} gen {b['gen']['violation_index']['mean']:.4f}  "
              f"bone {b['bone']['violation_index']['mean']:.4f}  "
              f"gt {b['gt']['violation_index']['mean']:.4f}{rot}")
    if with_fid and summary["guo"]:
        print("FID (direct / rt_raw / rt_bone / rt_rot / rt_gt / rt_gt_rot):")
        for ck in labels:
            g = summary["guo"].get(ck, {})
            print(f"  {ck:6s} " + " / ".join(
                f"{g[v]['FID']['mean']:.3f}" if v in g and g[v]['FID']['n'] else "-"
                for v in ("direct", "rt_raw", "rt_bone", "rt_rot", "rt_gt", "rt_gt_rot")))
    for ck, e in summary.get("paired_vs_" + labels[0], {}).items():
        print(f"  violation index, {ck} vs {labels[0]}: {e['pct']:+.1f}% "
              f"[{e['pct_lo']:+.1f}, {e['pct_hi']:+.1f}], Cliff's delta {e['delta']:+.2f} "
              f"({e['label']}), {e['n_clips']} clips")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)            # skip waiting on a broken worker pool at shutdown
