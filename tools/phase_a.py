"""Phase A analyses on finished runs (no GPU, no generation).

    python tools/phase_a.py a1 --eval-dir results/hml3d_eval/368174 --lt2m $LT2M --out OUT
    python tools/phase_a.py a2 a4 a5 --biomech-dir results/biomech/368211 --out OUT
    python tools/phase_a.py a6 --ckpt $LT2M/checkpoints/hml3d.ckpt --repo $LT2M --out OUT
    python tools/phase_a.py all ...        # every analysis whose inputs were given

    A1  paired INT-b vs FP32 test over the 20 replications of the official sweep
    A3  the new metrics (floating, penetration, clipping, jerk, foot sliding) on saved joints
    A2  violation index by caption group (locomotion / interaction / other) and by
        ground-truth jerk quartile, per bit-width
    A4  the four terms of the violation index per bit-width, raw and projected
    A5  round-trip control for the bone-projection FID gain
    A6  per-layer weight statistics and the INT5 -> INT4 outliers

Each writes ``<out>/a?_*.json`` and ``<out>/a?_*.md``; ``<out>/phase_a.md`` joins the
tables. Summaries report effect sizes (percent change with a bootstrap interval, Cliff's
delta), not p-values, except the A1 replication test, which the brief asks for.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]               # 
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))

from haarq import analysis as an                          # noqa: E402
from haarq.analysis import md_table  # noqa: E402


def _save(out: Path, stem: str, data: dict, md: str) -> str:
    (out / f"{stem}.json").write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")
    (out / f"{stem}.md").write_text(md + "\n", encoding="utf-8")
    print(f"wrote {out / stem}.json / .md")
    return md


def _f(x, d=4):
    return "n/a" if x != x else f"{x:.{d}f}"


# --------------------------------------------------------------------------- #
def run_a1(args, out: Path) -> str:
    runs_paths = {}
    for spec in args.metrics or []:
        label, path = spec.split("=", 1)
        runs_paths[label] = Path(path)
    if not runs_paths:
        runs_paths = an.find_sweep_runs(args.eval_dir, args.runs_dir or (args.lt2m / "logs/eval/runs" if args.lt2m else None))
    if args.base not in runs_paths or len(runs_paths) < 2:
        sys.exit(f"A1: need {args.base} and at least one other checkpoint; found {sorted(runs_paths)}. "
                 "Pass --metrics LABEL=path/to/metrics.json explicitly.")
    runs = {k: an.load_metrics_json(p) for k, p in runs_paths.items()}
    order = [k for k in ["FP32", "INT8", "INT7", "INT6", "INT5", "INT4"] if k in runs]
    runs = {k: runs[k] for k in order}
    rows = an.paired_sweep_table(runs, base=args.base, n_boot=10000)
    n_reps = {k: len(v["Metrics/FID"]) for k, v in runs.items()}

    lines = ["## A1. Paired comparison over replications (official Guo sweep)", "",
             f"Replication k of every checkpoint uses the same seed stream, so replications are paired. "
             f"Reps per checkpoint: {n_reps}. Source files: "
             + ", ".join(f"{k} = `{p}`" for k, p in runs_paths.items() if k in runs) + ".", "",
             "The unit is a replication: this tests the checkpoint effect against generation noise "
             "on one fixed test set. It says nothing about variation across prompts. "
             "Percent change is of the baseline mean, interval from 10,000 paired bootstrap resamples "
             "of replications; p-values are paired Wilcoxon (Holm-adjusted over the four metrics) and a "
             "paired t-test; r is the correlation of the two series across replications.", ""]
    head = args.headline
    sub = [r for r in rows if r["ckpt"] == head]
    if sub:
        lines += [f"### {head} vs {args.base} (headline)", "",
                  an.md_table(["metric", args.base, head, "change", "Cliff's delta", "Wilcoxon p (Holm)",
                               "paired t p", "r"],
                              [[r["metric"], _f(r["base_mean"], 4), _f(r["mean"], 4),
                                an.fmt_pct(r["pct"], r["pct_lo"], r["pct_hi"], 1),
                                f"{r['delta']:+.2f} ({r['effect']})", an.fmt_p(r["p_wilcoxon_holm"]),
                                an.fmt_p(r["p_ttest"]), _f(r["r_pair"], 2)] for r in sub]), ""]
    lines += ["### All checkpoints vs " + args.base, "",
              an.md_table(["ckpt", "metric", "change", "Cliff's delta", "Wilcoxon p (Holm)", "r"],
                          [[r["ckpt"], r["metric"], an.fmt_pct(r["pct"], r["pct_lo"], r["pct_hi"], 1),
                            f"{r['delta']:+.2f} ({r['effect']})", an.fmt_p(r["p_wilcoxon_holm"]),
                            _f(r["r_pair"], 2)] for r in rows])]
    return _save(out, "a1_paired", {"runs": {k: str(p) for k, p in runs_paths.items()},
                                    "n_reps": n_reps, "rows": rows}, "\n".join(lines))


# --------------------------------------------------------------------------- #
def _load_pc(args):
    return an.read_per_clip(Path(args.biomech_dir) / "per_clip.csv")


def run_a2(args, out: Path, pc=None) -> str:
    pc = pc or _load_pc(args)
    base = args.base
    groups = an.caption_groups(pc.caption)
    cks = [c for c in pc.ckpts if c != base]
    g_gen = an.group_effects(pc, groups, base, "gen", n_boot=args.n_boot)
    g_bone = an.group_effects(pc, groups, base, "bone", n_boot=args.n_boot) if "bone" in pc.variants else []
    quart = an.jerk_quartile_effects(pc, base, "gen", n_boot=args.n_boot)
    inten = an.group_intensity(pc, groups, base)
    both = an.both_match_count(pc.caption)

    def cell_table(rows, key):
        by = {(r["group"], r["ckpt"]): r for r in rows}
        return [[g, *[key(by[(g, c)]) if (g, c) in by else "" for c in pc.ckpts]]
                for g in an.GROUPS if (g, base) in by]

    lines = ["## A2. Violation index by action group", "",
             f"Groups follow the six action categories of the IEEE CAI 2026 comparative study, matched as "
             f"verbs in the caption: locomotion = walk, run, jump; interaction = pick up, throw, swing; other = "
             f"everything else. A caption with both kinds counts as interaction ({both} of {len(groups)} rows). "
             f"Rows are (clip, replication); resampling is by clip. "
             f"Caption differs between checkpoints on {pc.caption_mismatch} rows (should be 0: "
             f"paired seeds). {pc.n_dropped} rows were not present for every checkpoint and variant.", "",
             "Rows per group and mean ground-truth log-jerk of the clip:", "",
             an.md_table(["group", "rows", "clips", "GT log-jerk"],
                         [[g, r["n_rows"], len({int(c) for c in pc.clip[groups == g]}),
                           _f(r["gt_intensity_mean"], 2)] for g in an.GROUPS
                          for r in inten if r["group"] == g]), "",
             "### Violation index (generated joints), mean", "",
             an.md_table(["group", *pc.ckpts], cell_table(g_gen, lambda r: _f(r["mean"], 4))), ""]
    lines += [f"### Change vs {base}, % of the group's own {base} value [95% CI over clips]", "",
              an.md_table(["group", *cks],
                          [[g, *[an.fmt_pct(r["pct"], r["pct_lo"], r["pct_hi"]) + f", d {r['delta']:+.2f}"
                                 for c in cks for r in [next(x for x in g_gen if x["group"] == g and x["ckpt"] == c)]]]
                           for g in an.GROUPS if any(x["group"] == g for x in g_gen)]), ""]
    lines += [f"### Absolute increase vs {base} (violation index points)", "",
              an.md_table(["group", *cks],
                          [[g, *[f"{next(x for x in g_gen if x['group'] == g and x['ckpt'] == c)['diff']:+.4f}" for c in cks]]
                           for g in an.GROUPS if any(x["group"] == g for x in g_gen)]), ""]
    if g_bone:
        lines += ["### After bone projection, violation index", "",
                  an.md_table(["group", *pc.ckpts], cell_table(g_bone, lambda r: _f(r["mean"], 4))), ""]
    cat = an.category_effects(pc, base, "gen", n_boot=args.n_boot)
    lines += ["### Per CAI category (a row counts in every category its caption mentions)", "",
              an.md_table(["category", "clips", *[f"{c} mean" for c in pc.ckpts[:1]],
                           *[f"{c}: change [95% CI], d" for c in cks]],
                          [[a, next(r["n_clips"] for r in cat if r["category"] == a),
                            _f(next(r["mean"] for r in cat if r["category"] == a and r["ckpt"] == base), 4),
                            *[an.fmt_pct(r["pct"], r["pct_lo"], r["pct_hi"]) + f", d {r['delta']:+.2f}"
                              for c in cks for r in cat if r["category"] == a and r["ckpt"] == c]]
                           for a in an.ACTIONS if any(r["category"] == a for r in cat)]), ""]
    sp = quart["spearman"]
    lines += ["### By ground-truth jerk quartile (Q1 calmest, Q4 most intense)", "",
              f"Quartile edges of GT log-jerk: {[round(e, 2) for e in quart['edges']]}. "
              f"Cell: change vs {base} [95% CI], Cliff's delta.", "",
              an.md_table(["quartile", "GT log-jerk", *cks],
                          [[f"Q{q}", _f(next(r for r in quart['rows'] if r['quartile'] == q)["gt_intensity_mean"], 2),
                            *[an.fmt_pct(r["pct"], r["pct_lo"], r["pct_hi"]) + f", d {r['delta']:+.2f}"
                              for c in cks for r in [next(x for x in quart["rows"]
                                                          if x["quartile"] == q and x["ckpt"] == c)]]]
                           for q in range(1, 5)]), "",
              "Spearman correlation of GT log-jerk with the per-row damage (quantized minus FP32 violation index): "
              + ", ".join(f"{c} {sp[c]['intensity_vs_damage']:+.2f}" for c in cks)
              + (f". Correlation of GT log-jerk with the {base} violation index itself: "
                 f"{sp[cks[0]]['intensity_vs_baseline']:+.2f}." if cks else ".")]
    return _save(out, "a2_groups", {"groups": g_gen, "groups_bone": g_bone, "categories": cat, "intensity": inten,
                                    "quartiles": quart, "rows_matching_both": both,
                                    "caption_mismatch": pc.caption_mismatch}, "\n".join(lines))


# --------------------------------------------------------------------------- #
def run_a3(args, out: Path) -> str:
    """New metrics on saved generations: the only joints kept so far are the July run's
    24 clips (12 prompts x 2 seeds, FP32 / INT8 / INT4, ``bioquant_studio/data/paper_run.npz``).
    ``eval_biomech.py`` stores per-clip metrics, not joints, so full-test-split numbers for
    the new metrics need a regeneration run."""
    import numpy as np

    from haarq.biomech import biomech_report
    from haarq.bioquant import project_bone_lengths, reference_bone_lengths
    from haarq.stats import effect_vs_base

    z = np.load(args.gen_npz)
    bits = lambda t: int(re.search(r"(\d+)", t).group(1))                           # FP32 -> 32
    tags = sorted({k.split("/")[0] for k in z.keys()}, key=lambda t: -bits(t))      # FP32, INT8, INT4
    ids = sorted({k.split("/")[1] for k in z.keys()})
    prompt = np.array([i.split("_")[0] for i in ids])
    ref = reference_bone_lengths(np.load(args.ref_joints).astype(np.float64)[:, :22])
    keys = ["violation_index", "floating", "ground_penetration", "foot_clipping", "avg_jerk",
            "foot_sliding", "foot_sliding_h"]
    res = {}
    for t in tags:
        for var in ("gen", "bone"):
            rows = []
            for i in ids:
                j = z[f"{t}/{i}"].astype(np.float64)
                rows.append(biomech_report(project_bone_lengths(j, ref) if var == "bone" else j))
            res[(t, var)] = {k: np.array([r[k] for r in rows]) for k in keys}
    real = biomech_report(np.load(args.ref_joints).astype(np.float64)[:, :22])
    units = {"violation_index": "", "floating": "m", "ground_penetration": "m", "foot_clipping": "m",
             "avg_jerk": "m/s^3", "foot_sliding": "m/s", "foot_sliding_h": "m/s"}
    lines = ["## A3. New metrics on the saved July generations (24 clips)", "",
             f"Source `{args.gen_npz}`: {len(ids)} clips ({len(set(prompt))} prompts x 2 seeds), 120 frames each, "
             "real Light-T2M denoiser with weight-only max-abs PTQ. Not the test split: indicative only. "
             "Floating, penetration and clipping follow BioVAE / ReinDiffuse (distances in metres, ground at "
             "y = 0, HumanML3D is floor-aligned). Average jerk and foot sliding follow the IEEE CAI 2026 "
             "study, eq. 10 and 11. These clips were saved as joints only, so foot contact is detected with "
             "HumanML3D's own rule (foot moves under 4.5 cm to the next frame) instead of read from the model's "
             "contact channels. foot_sliding_h is the same formula with contact = foot joint below 5 cm. "
             "The real-motion row is one clip.", "",
             md_table(["", *[f"{k} ({units[k]})" if units[k] else k for k in keys]],
                      [["real clip", *[f"{real[k]:.4f}" for k in keys]]]
                      + [[f"{t} {var}", *[f"{res[(t, var)][k].mean():.4f}" for k in keys]] for (t, var) in res]), ""]
    for t in tags[1:]:
        body = []
        for k in keys:
            e = effect_vs_base(res[(tags[0], "gen")][k], res[(t, "gen")][k], clusters=prompt, n_boot=args.n_boot)
            body.append([k, f"{e.base_mean:.4f}", f"{e.other_mean:.4f}", f"{e.other_mean - e.base_mean:+.4f}",
                         an.fmt_pct(e.pct, e.pct_lo, e.pct_hi), f"{e.delta:+.2f} ({e.label})"])
        lines += [f"### {t} vs {tags[0]} (generated joints; CI resamples prompts)", "",
                  md_table(["metric", tags[0], t, "difference", "change [95% CI]", "Cliff's delta"], body), ""]
    lines += ["Percent changes on near-zero baselines (penetration, clipping) are unstable; read the "
              "difference column for those."]
    data = {f"{t}|{v}": {k: d[k].tolist() for k in keys} for (t, v), d in res.items()}
    return _save(out, "a3_saved_generations", {"clips": ids, "values": data,
                                               "real_clip": {k: real[k] for k in keys}}, "\n".join(lines))


def run_a4(args, out: Path, pc=None) -> str:
    pc = pc or _load_pc(args)
    base = args.base
    rows = an.term_table(pc, base, n_boot=args.n_boot)
    derived = an.vi_terms_derived(pc)
    by = {(r["ckpt"], r["variant"], r["term"]): r for r in rows}
    T = an.VI_TERMS

    def term_block(var, title):
        if var not in pc.variants:
            return []
        body = []
        for c in pc.ckpts:
            vi = sum(by[(c, var, t)]["mean"] for t in T) / 4.0
            body.append([c, _f(vi, 4), *[f"{by[(c, var, t)]['mean']:.4f} ({100 * by[(c, var, t)]['share']:.0f}%)"
                                         for t in T]])
        return [f"### {title}", "", an.md_table(["ckpt", "violation index", *[an.TERM_LABELS[t] + " (share)" for t in T]], body), ""]

    lines = ["## A4. Components of the violation index", "",
             "The index is the mean of four per-clip rates: fraction of frames with any bone more than 5% off "
             "its mean length, hinge angles outside the physiological range, joint speed above 10 m/s, joint "
             "acceleration above 200 m/s^2. Cell: mean over clips (share of the index). "
             + ("The bone-length term was not logged by this run and is recovered exactly as "
                "4 x index - (the other three terms)." if derived else "All four terms were logged by this run."), ""]
    lines += term_block("gt", "Real motion")
    lines += term_block("gen", "Generated joints")
    lines += term_block("bone", "After bone-length projection")
    if "all" in pc.variants:
        lines += term_block("all", "After the full projection family (bone + foot + joint limits)")
    if "bone" in pc.variants:
        lines += ["### What bone projection does not fix", "",
                  "Share of each term left after projection (bone-projected mean / unprojected mean; "
                  "1.00 = untouched, 0.00 = removed), with the change in percent [95% CI over clips].", "",
                  an.md_table(["ckpt", *[an.TERM_LABELS[t] for t in T]],
                              [[c, *[("n/a (term is 0)" if by[(c, 'bone', t)]['retained'] != by[(c, 'bone', t)]['retained'] else
                                      f"{by[(c, 'bone', t)]['retained']:.2f} "
                                      f"({an.fmt_pct(by[(c, 'bone', t)]['pct_vs_gen'], by[(c, 'bone', t)]['pct_vs_gen_lo'], by[(c, 'bone', t)]['pct_vs_gen_hi'])})")
                                     for t in T]] for c in pc.ckpts]), ""]
    cks = [c for c in pc.ckpts if c != base]
    lines += [f"### Growth of each term vs {base} (generated joints), % [95% CI over clips], Cliff's delta", "",
              an.md_table(["term", *cks],
                          [[an.TERM_LABELS[t], *[an.fmt_pct(by[(c, 'gen', t)]["pct_vs_base"], by[(c, 'gen', t)]["pct_vs_base_lo"],
                                                            by[(c, 'gen', t)]["pct_vs_base_hi"])
                                                 + f", d {by[(c, 'gen', t)]['delta_vs_base']:+.2f}" for c in cks]]
                           for t in T])]
    return _save(out, "a4_terms", {"bls_term_derived": derived, "rows": rows}, "\n".join(lines))


# --------------------------------------------------------------------------- #
def run_a5(args, out: Path) -> str:
    path = Path(args.biomech_dir) / "guo_by_rep.json"
    guo = json.loads(path.read_text(encoding="utf-8"))
    rows = an.roundtrip_control(guo)
    if not rows:
        sys.exit(f"A5: no checkpoint in {path} has direct, rt_raw and rt_bone")
    fid = lambda x: f"{x:.3f}"
    lines = ["## A5. Round-trip control for the projection's FID gain", "",
             "Projected motions exist only as joints, so their FID goes through a joints -> features round "
             "trip that is itself lossy. D = direct FID (standard protocol), R = round trip of the unprojected "
             "output, B = round trip of the bone-projected output, G = round trip of real motion. "
             "loss = R - D is what the round trip adds; gain = R - B is the projection's effect measured inside "
             "the round trip (the only fair comparison); recovered = gain / loss is the share of the round-trip "
             "loss the projection wins back. n = 3 replications, so intervals are wide.", "",
             an.md_table(["ckpt", "D direct", "R rt raw", "B rt bone", "G rt real", "loss R-D", "gain R-B",
                          "gain, % of R [95% CI]", "recovered", "B - D", "B < R in every rep"],
                         [[r["ckpt"], fid(r["direct"]), fid(r["rt_raw"]), fid(r["rt_bone"]),
                           fid(r["rt_gt"]) if "rt_gt" in r else "", f"{r['loss']:+.3f}", f"{r['gain']:+.3f}",
                           an.fmt_pct(-r["pct_bone_vs_raw"], -r["pct_bone_vs_raw_hi"], -r["pct_bone_vs_raw_lo"], 1),
                           ("n/a (loss <= 0)" if r["recovered"] != r["recovered"] else f"{100 * r['recovered']:.0f}%"),
                           f"{r['bone_minus_direct']:+.3f}", "yes" if r["bone_below_raw_in_every_rep"] else "no"]
                          for r in rows])]
    return _save(out, "a5_roundtrip", {"rows": rows}, "\n".join(lines))


# --------------------------------------------------------------------------- #
def run_a6(args, out: Path) -> str:
    import torch
    import quantize_ckpt as qc

    if args.repo:
        sys.path.insert(0, str(Path(args.repo).resolve()))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ck["state_dict"] if "state_dict" in ck else ck
    keys = qc.select_keys(state, args.prefix, args.exclude)
    per_layer = {k: an.weight_stats(state[k], bits=(8, 6, 5, 4, 3)) for k in keys}
    s = an.summarise_weight_stats(per_layer, lo=5, hi=4)
    rows = s["layers"]
    lines = ["## A6. Per-layer weight statistics and the INT5 -> INT4 cliff", "",
             f"{len(rows)} weight tensors ({sum(r['numel'] for r in rows) / 1e6:.3f}M parameters), per-output-channel "
             "symmetric max-abs quantization exactly as in `quantize_ckpt.py`. zero = share of non-zero weights "
             "rounded to integer 0; err = squared quantization error / weight energy; kurtosis is excess kurtosis; "
             f"crest = max|w| / std. Uniform rounding error predicts err(4)/err(5) = {s['expected_cliff_ratio']:.2f}; "
             "a larger ratio points at heavy tails.", "",
             "### By layer type (parameter-weighted)", "",
             an.md_table(["type", "layers", "params", "zero@5", "zero@4", "err@5", "err@4", "max kurtosis", "max crest"],
                         [[g, v["layers"], v["params"], _f(v["zero_frac_5"], 3), _f(v["zero_frac_4"], 3),
                           f"{v['rel_mse_5']:.2e}", f"{v['rel_mse_4']:.2e}", _f(v["kurtosis_max"], 1), _f(v["crest_max"], 1)]
                          for g, v in sorted(s["groups"].items(), key=lambda kv: -kv[1]["rel_mse_4"])]), ""]
    top = sorted(rows, key=lambda r: -r["rel_mse_4"])[:12]
    lines += ["### Twelve layers with the largest INT4 error", "",
              an.md_table(["layer", "type", "shape", "zero@4", "err@4", "err4/err5", "kurtosis", "crest", "z (err, zero, kurt)", "outlier"],
                          [[r["key"].replace("denoiser.", ""), r["group"], "x".join(map(str, r["shape"])),
                            _f(r["zero_frac_4"], 3), f"{r['rel_mse_4']:.2e}", _f(r["cliff_ratio"], 2),
                            _f(r["kurtosis"], 1), _f(r["crest"], 1),
                            f"{r['z_err']:.1f}, {r['z_zero']:.1f}, {r['z_kurtosis']:.1f}", "yes" if r["outlier"] else ""]
                           for r in top]), ""]
    flagged = [r for r in rows if r["outlier"]]
    lines += [f"Layers flagged as outliers (robust z > 3 on INT4 error, INT4 zero share or kurtosis): "
              f"{len(flagged)} of {len(rows)}"
              + (": " + ", ".join(r["key"].replace("denoiser.", "") for r in flagged) if flagged else "") + ".", "",
              "### Every layer", "",
              an.md_table(["layer", "type", "zero@5", "zero@4", "err@8", "err@6", "err@5", "err@4", "err@3", "kurtosis", "crest"],
                          [[r["key"].replace("denoiser.", ""), r["group"], _f(r["zero_frac_5"], 3), _f(r["zero_frac_4"], 3),
                            f"{r['rel_mse_8']:.1e}", f"{r['rel_mse_6']:.1e}", f"{r['rel_mse_5']:.1e}", f"{r['rel_mse_4']:.1e}",
                            f"{r['rel_mse_3']:.1e}", _f(r["kurtosis"], 1), _f(r["crest"], 1)] for r in rows])]
    return _save(out, "a6_weights", s, "\n".join(lines))


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["a1", "a2", "a3", "a4", "a5", "a6", "all"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", default="FP32", help="baseline checkpoint label")
    ap.add_argument("--eval-dir", type=Path, help="A1: results/hml3d_eval/<job> of the Guo sweep")
    ap.add_argument("--lt2m", type=Path, help="A1: Light-T2M repo; metrics.json under logs/eval/runs")
    ap.add_argument("--runs-dir", type=Path, help="A1: folder of eval run dirs (a downloaded logs/eval/runs)")
    ap.add_argument("--metrics", action="append", help="A1: LABEL=path/to/metrics.json (repeatable)")
    ap.add_argument("--headline", default="INT7", help="A1: checkpoint shown first")
    ap.add_argument("--biomech-dir", type=Path, help="A2/A4/A5: results/biomech/<job>")
    ap.add_argument("--gen-npz", type=Path, help="A3: saved generations, keys '<precision>/<clip>' -> (T,22,3)")
    ap.add_argument("--ref-joints", type=Path, help="A3: a real clip (T,22,3): bone reference + real-motion row")
    ap.add_argument("--ckpt", type=Path, help="A6: FP32 checkpoint")
    ap.add_argument("--repo", default="", help="A6: Light-T2M repo root (the ckpt pickles its src package)")
    ap.add_argument("--prefix", default="denoiser.")
    ap.add_argument("--exclude", default="embed")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for per-clip effects (A1 uses 10000)")
    args = ap.parse_args()
    steps = ["a1", "a2", "a3", "a4", "a5", "a6"] if "all" in args.steps else args.steps
    explicit = "all" not in args.steps
    args.out.mkdir(parents=True, exist_ok=True)

    have = {"a1": bool(args.eval_dir or args.metrics), "a2": bool(args.biomech_dir),
            "a3": bool(args.gen_npz and args.ref_joints),
            "a4": bool(args.biomech_dir), "a5": bool(args.biomech_dir), "a6": bool(args.ckpt)}
    parts, pc = [], None
    for s in steps:
        if not have[s]:
            if explicit:
                sys.exit(f"{s}: missing inputs (see --help)")
            print(f"skipping {s}: inputs not given")
            continue
        if s == "a1":
            parts.append(run_a1(args, args.out))
        elif s in ("a2", "a4"):
            pc = pc or _load_pc(args)
            parts.append((run_a2 if s == "a2" else run_a4)(args, args.out, pc))
        elif s == "a3":
            parts.append(run_a3(args, args.out))
        elif s == "a5":
            parts.append(run_a5(args, args.out))
        elif s == "a6":
            parts.append(run_a6(args, args.out))
    (args.out / "phase_a.md").write_text("# Phase A tables\n\n" + "\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'phase_a.md'}")


if __name__ == "__main__":
    main()
