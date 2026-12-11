"""Phase B2 tables: stronger quantizers against max-abs and FP32 (no GPU).

    python tools/phase_b.py --ptq-dir results/372090 \
        --runs-dir results/runs --maxabs-eval results/368174 \
        --maxabs-biomech results/372037 --out results/phase_b

Inputs: a ``slurm_ptq.sbatch`` result folder (eval logs, manifests, ``biomech/``), the
downloaded ``logs/eval/runs`` folder with each run's ``metrics.json``, and the max-abs
reference runs (Guo sweep and biomech). Every Guo run uses seed 1234 and every biomech
run the same per-replication seeds, so replications and clips are paired across jobs.

Writes ``phase_b.md`` and ``phase_b.json``: Guo metrics per method x bit-width (mean ± 95%
CI over replications, change vs FP32 and vs max-abs at the same bits), the physics panel
(per-clip means, change vs FP32 and vs max-abs) and compression.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from haarq import analysis as an                      # noqa: E402
from haarq.analysis import md_table                   # noqa: E402
from haarq.stats import effect_vs_base, mean_ci       # noqa: E402

GUO = {"FID": "Metrics/FID", "Top-1": "Metrics/R_precision_top_1", "Top-3": "Metrics/R_precision_top_3",
       "MM-Dist": "Metrics/Matching_score", "Diversity": "Metrics/Diversity", "MModality": "MultiModality"}
PANEL = {"bls_violation_rate": ("Bone-length violation rate", 1.0, 3),
         "avg_jerk": ("Average jerk (m/s^3)", 1.0, 1),
         "foot_sliding": ("Foot sliding, CAI (m/s)", 1.0, 3),
         "foot_sliding_h": ("Foot sliding, height contact (m/s)", 1.0, 3),
         "ground_penetration": ("Ground penetration (mm)", 1000.0, 2),
         "floating": ("Floating (mm)", 1000.0, 1)}
METHOD_ORDER = ["maxabs", "mse_clip", "group128", "group64", "awq", "gptq"]


def metrics_of_log(log: Path, runs_dir: Path):
    hits = re.findall(r"saved to\s+(\S+?metrics\.json)", log.read_text(errors="replace"))
    if not hits:
        return None
    p = runs_dir / Path(hits[-1]).parent.name / "metrics.json"
    return an.load_metrics_json(p) if p.exists() else None


def ci(vals, scale=1.0, d=3):
    m = mean_ci([v * scale for v in vals])
    return f"{m.mean:.{d}f} ± {m.ci95:.{d}f}"


def pct(e, d=0):
    return an.fmt_pct(e.pct, e.pct_lo, e.pct_hi, d)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ptq-dir", required=True, type=Path)
    ap.add_argument("--runs-dir", required=True, type=Path)
    ap.add_argument("--maxabs-eval", required=True, type=Path, help="Guo sweep folder (eval_bits*.log)")
    ap.add_argument("--maxabs-biomech", required=True, type=Path, help="max-abs biomech folder (per_clip.csv)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- Guo metrics ---------------------------------------------------------------
    guo = {}                                              # (method, bits) -> per-rep lists
    for label, p in an.find_sweep_runs(args.maxabs_eval, args.runs_dir).items():
        guo[("fp32", 32) if label == "FP32" else ("maxabs", int(label[3:]))] = an.load_metrics_json(p)
    for log in sorted(args.ptq_dir.glob("eval_*_w*.log")):
        m = re.match(r"eval_(.+)_w(\d+)\.log", log.name)
        got = metrics_of_log(log, args.runs_dir)
        if got:
            guo[(m.group(1), int(m.group(2)))] = got
    if ("fp32", 32) not in guo:
        sys.exit("FP32 reference run not found (check --maxabs-eval and --runs-dir)")
    fp = guo[("fp32", 32)]
    bits_list = sorted({b for (m, b) in guo if m not in ("fp32", "maxabs")}, reverse=True)
    methods = [m for m in METHOD_ORDER if any((m, b) in guo for b in bits_list)]

    manifests = {}
    for f in args.ptq_dir.glob("quant_manifest_*.json"):
        man = json.loads(f.read_text())
        for v in man["variants"]:
            manifests[(man["tag"], v["bits"])] = {**v, "fallback": len(man["fallback_to_mse_clip"])}
    calib = next(iter(args.ptq_dir.glob("calib_*.json")), None)
    calib = json.loads(calib.read_text()) if calib else {}

    data = {"guo": [], "panel": [], "calibration": {k: calib.get(k) for k in (
        "split", "n_clips", "seed", "sampler_steps", "guidance_scale", "layers_with_stats",
        "layers_missing", "fast_vs_slow_max_abs_diff", "git_commit", "job_id")}}
    L = ["# Phase B2: stronger weight quantizers (Q1)", "",
         f"Guo metrics: official `src/eval.py`, mean ± 95% CI over {len(fp['Metrics/FID'])} replications, "
         "seed 1234 in every run, so replication k is paired across checkpoints. "
         "Calibration (GPTQ, AWQ): "
         f"{calib.get('n_clips')} clips of the {calib.get('split')} split, seed {calib.get('seed')}, "
         f"{calib.get('layers_with_stats')} of 60 layers with statistics.", "",
         f"FP32: FID {ci(fp[GUO['FID']], 1, 4)}, Top-1 {ci(fp[GUO['Top-1']])}, Top-3 {ci(fp[GUO['Top-3']])}, "
         f"MM-Dist {ci(fp[GUO['MM-Dist']])}, Diversity {ci(fp[GUO['Diversity']], 1, 2)}.", ""]

    for b in bits_list:
        rows = []
        for m in methods:
            if (m, b) not in guo:
                continue
            g = guo[(m, b)]
            e_fp = effect_vs_base(fp[GUO["FID"]], g[GUO["FID"]], n_boot=5000)
            row = {"method": m, "bits": b,
                   **{k: {"mean": float(np.mean(g[key])), "ci95": mean_ci(g[key]).ci95} for k, key in GUO.items() if key in g},
                   "fid_vs_fp32_pct": e_fp.pct, "fid_vs_fp32_delta": e_fp.delta}
            vs_max = ""
            if m != "maxabs" and ("maxabs", b) in guo:
                e = effect_vs_base(guo[("maxabs", b)][GUO["FID"]], g[GUO["FID"]], n_boot=5000)
                row.update(fid_vs_maxabs_pct=e.pct, fid_vs_maxabs_lo=e.pct_lo, fid_vs_maxabs_hi=e.pct_hi)
                vs_max = pct(e)
            man = manifests.get((m, b), {})
            row.update(compression=man.get("compression"), output_error_vs_maxabs=man.get("output_error_vs_maxabs"))
            data["guo"].append(row)
            comp = man.get("compression")
            rows.append([m, ci(g[GUO["FID"]], 1, 3), f"x{float(np.mean(g[GUO['FID']])) / float(np.mean(fp[GUO['FID']])):.1f}",
                         vs_max, ci(g[GUO["Top-1"]]), ci(g[GUO["Top-3"]]), ci(g[GUO["MM-Dist"]]),
                         ci(g[GUO["Diversity"]], 1, 2), f"{comp:.2f}x" if comp else ""])
        L += [f"## W{b}: Guo metrics", "",
              md_table(["method", "FID", "FID / FP32", "FID vs max-abs [95% CI]", "Top-1", "Top-3", "MM-Dist",
                        "Diversity", "compression"], rows), ""]

    # FID overview
    L += ["## FID overview (mean over replications)", "",
          md_table(["method", *[f"W{b}" for b in bits_list]],
                   [[m, *[f"{np.mean(guo[(m, b)][GUO['FID']]):.3f}" if (m, b) in guo else "" for b in bits_list]]
                    for m in methods]), ""]

    # ---- physics panel -----------------------------------------------------------------
    pc = an.read_per_clip(args.ptq_dir / "biomech" / "per_clip.csv")
    ref = an.read_per_clip(args.maxabs_biomech / "per_clip.csv")
    common = np.intersect1d(pc.key, ref.key)
    ia, ib = np.searchsorted(pc.key, common), np.searchsorted(ref.key, common)
    clips = pc.clip[ia]
    fp_gap = max(float(np.abs(pc.col("FP32", "gen", k)[ia] - ref.col("FP32", "gen", k)[ib]).max()) for k in PANEL)
    L += ["## Physics panel (generated joints, full test split)", "",
          f"{common.size} clip-replications, {np.unique(clips).size} clips, paired with the max-abs run "
          f"(largest FP32 difference between the two runs on any panel metric: {fp_gap:.2e}; 0 means the "
          f"generations are identical). Caption mismatches: {pc.caption_mismatch}. "
          "Change is against FP32, with a 95% interval over clips.", ""]
    real = {k: float(pc.col("FP32", "gt", k).mean()) for k in PANEL}
    for b in bits_list:
        hdr = ["method", *[PANEL[k][0] for k in PANEL]]
        rows = [["real motion", *[f"{real[k] * PANEL[k][1]:.{PANEL[k][2]}f}" for k in PANEL]],
                ["FP32", *[f"{pc.col('FP32', 'gen', k).mean() * PANEL[k][1]:.{PANEL[k][2]}f}" for k in PANEL]]]
        for m in methods:
            if m == "maxabs":
                lab = f"INT{b}"
                if lab not in ref.ckpts:
                    continue
                col = lambda k: ref.col(lab, "gen", k)[ib]
            else:
                lab = f"{m}_w{b}"
                if lab not in pc.ckpts:
                    continue
                col = lambda k: pc.col(lab, "gen", k)[ia]
            cells, rec = [], {"method": m, "bits": b}
            for k, (_, scale, d) in PANEL.items():
                e = effect_vs_base(pc.col("FP32", "gen", k)[ia], col(k), clusters=clips, n_boot=args.n_boot)
                rec[k] = {"mean": e.other_mean, "pct": e.pct, "pct_lo": e.pct_lo, "pct_hi": e.pct_hi, "delta": e.delta}
                cells.append(f"{e.other_mean * scale:.{d}f} ({e.pct:+.0f}%)")
            data["panel"].append(rec)
            rows.append([m, *cells])
        L += [f"### W{b}", "", md_table(hdr, rows), ""]

    (args.out / "phase_b.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (args.out / "phase_b.json").write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")
    print(f"wrote {args.out / 'phase_b.md'}")


if __name__ == "__main__":
    main()
