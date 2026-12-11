"""Does FID order compressed configurations the way the physics panel does? Kendall's tau between the FID
of each configuration (as a ratio to the FP32 FID of the same run) and its change on each physics measure
(% against the FP32 of the same run, generated motion), with a bootstrap interval over configurations.

Reads only job summaries already on the laptop (statistics of generated motion; no motion, no ground truth):
    Light-T2M HumanML3D and KIT-ML: <job>/summary.json or eval_summary.json (tools/eval_biomech.py)
    MoGenTS: <job>/summary_<label>.json (tools/mogents_gen.py), FP32 from the same job

    python tools/fid_physics_agreement.py --results results --out results/agreement

Configurations: every quantized or reduced-precision configuration (weights, activations, half precision,
guidance schedules on quantized models, text encoder, allocations, calibration variants). Left out: FP32 rows
with only a different guidance schedule and the synthetic text-embedding noise rows (not compression).
A configuration that appears in several runs is kept once (first run in JOB order that has every measure).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
from pathlib import Path

from scipy.stats import kendalltau

MEASURES = {"bone": "bls_violation_rate", "jerk": "avg_jerk", "fs_contact": "foot_sliding",
            "fs_height": "foot_sliding_h", "penetration": "ground_penetration"}

# Light-T2M runs, in the order duplicates are resolved (newer metric sets first, older max-abs run last)
LT2M_HML = ["372037/summary.json", "372090/biomech/summary.json", "372486/biomech/summary.json",
            "372540/calib_biomech/summary.json", "374932/w8a8/summary.json", "375401/summary.json",
            "376134/summary.json", "376231/summary.json", "377376/summary.json", "377792/mixdq/summary.json",
            "377869/g9/summary.json", "385970/summary.json", "386160/s1/summary.json", "386160/s2/summary.json",
            "386224/summary.json", "387716/summary.json", "431587/summary.json"]
LT2M_KIT = ["415751/eval_summary.json", "416029/eval_summary.json"]
MOGENTS = {"humanml3d": ["431579", "425745", "425862", "425918/humanml3d"], "kit": ["425918/kit"]}
# same configuration under another label, or another calibration seed under the same label
ALIAS = {("376231", "W8A8"): "W8A8_step", ("386160/s1", None): "_s1", ("386160/s2", None): "_s2"}


def keep(label: str) -> bool:
    if label.startswith("FP32") and label not in ("FP32_half_all",):
        return False
    return not label.startswith("noise_")


def lt2m_rows(root: Path, files: list) -> dict:
    rows = {}
    for f in files:
        path = root / f
        if not path.exists():
            continue
        d = json.load(open(path))
        job = f.rsplit("/", 1)[0]
        base_fid = d["guo"]["FP32"]["direct"]["FID"]["mean"]
        base = d["biomech"]["FP32"]["gen"]
        for lab, b in d["biomech"].items():
            if not keep(lab) or lab not in d["guo"] or "direct" not in d["guo"][lab]:
                continue
            key = ALIAS.get((job, lab), lab)
            if (job, None) in ALIAS:
                key = lab + ALIAS[(job, None)]
            g = b["gen"]
            if key in rows or any(MEASURES[m] not in g or MEASURES[m] not in base for m in MEASURES):
                continue
            row = {"job": job, "label": lab, "fid": d["guo"][lab]["direct"]["FID"]["mean"], "fid_fp32": base_fid}
            row["fid_ratio"] = row["fid"] / base_fid
            for m, k in MEASURES.items():
                row[m] = 100 * (g[k]["mean"] / base[k]["mean"] - 1) if base[k]["mean"] else float("nan")
            rows[key] = row
    return rows


def mogents_rows(root: Path, jobs: list, drop=()) -> dict:
    rows = {}
    for job in jobs:
        fp = root / job / "summary_FP32.json"
        if not fp.exists():
            continue
        b = json.load(open(fp))
        base, base_fid = b["physics_rep0"]["generated"], b["fid_mean"]
        for f in sorted(glob.glob(str(root / job / "summary_*.json"))):
            lab = os.path.basename(f)[len("summary_"):-len(".json")]
            if not keep(lab) or lab in rows:
                continue
            s = json.load(open(f))
            g = s["physics_rep0"]["generated"]
            row = {"job": job, "label": lab, "fid": s["fid_mean"], "fid_fp32": base_fid, "fid_ratio": s["fid_mean"] / base_fid}
            for m, k in MEASURES.items():
                row[m] = float("nan") if m in drop else 100 * (g[k] / base[k] - 1)
            rows[lab] = row
    return rows


def tau_ci(x: list, y: list, n_boot: int = 2000, seed: int = 0) -> dict:
    pairs = [(a, b) for a, b in zip(x, y) if a == a and b == b]
    if len(pairs) < 4:
        return {"n": len(pairs)}
    xs, ys = zip(*pairs)
    t = kendalltau(xs, ys).statistic
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        idx = [rng.randrange(len(pairs)) for _ in pairs]
        bt = kendalltau([xs[i] for i in idx], [ys[i] for i in idx]).statistic
        if bt == bt:
            boots.append(bt)
    boots.sort()
    return {"n": len(pairs), "tau": t, "lo": boots[int(0.025 * len(boots))], "hi": boots[int(0.975 * len(boots)) - 1],
            "discordant": (1 - t) / 2}


def analyse(rows: dict) -> dict:
    keys = list(rows)
    out = {"n_configs": len(keys), "fid_vs": {}, "phys_vs_phys": {}}
    fid = [rows[k]["fid_ratio"] for k in keys]
    for m in MEASURES:
        out["fid_vs"][m] = tau_ci(fid, [rows[k][m] for k in keys])
    for a, b in (("bone", "penetration"), ("jerk", "fs_contact"), ("bone", "jerk"), ("fs_contact", "penetration")):
        out["phys_vs_phys"][f"{a}~{b}"] = tau_ci([rows[k][a] for k in keys], [rows[k][b] for k in keys])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/agreement"))
    args = ap.parse_args()
    sets = {"Light-T2M HumanML3D": lt2m_rows(args.results, LT2M_HML),
            "Light-T2M KIT-ML": lt2m_rows(args.results, LT2M_KIT),
            "MoGenTS HumanML3D": mogents_rows(args.results, MOGENTS["humanml3d"]),
            "MoGenTS KIT-ML": mogents_rows(args.results, MOGENTS["kit"], drop=("fs_contact",))}
    res = {name: {"analysis": analyse(rows), "configs": rows} for name, rows in sets.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "agreement.json").write_text(json.dumps(res, indent=1))
    for name, r in res.items():
        a = r["analysis"]
        print(f"\n{name}: {a['n_configs']} configurations")
        for m, v in a["fid_vs"].items():
            if "tau" in v:
                print(f"  FID ~ {m:12s} tau {v['tau']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]  discordant pairs {v['discordant']:.0%}  (n {v['n']})")
        for m, v in a["phys_vs_phys"].items():
            if "tau" in v:
                print(f"  {m:24s} tau {v['tau']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")


if __name__ == "__main__":
    main()
