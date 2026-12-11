"""Phase A analyses of finished runs (no GPU, no new generation).

Inputs are the files the the data server jobs already wrote:

* the official Guo sweep: ``logs/eval/runs/<time>/metrics.json`` of each checkpoint
  (per-replication lists under ``Metrics/<name>``), located through the eval logs;
* the biomechanics run: ``per_clip.csv`` (one row per checkpoint x replication x clip x
  joint variant), ``guo_by_rep.json`` (direct and round-trip Guo metrics per replication);
* the FP32 checkpoint, for per-layer weight statistics.

Everything here is a pure function over arrays or dicts so it can be tested on small
synthetic fixtures; ``tools/phase_a.py`` does the file handling and writes the tables.

Statistics follow the Phase A7 rule: report how large a change is (percent of the
baseline with a bootstrap interval, and Cliff's delta) rather than p-values, because
with thousands of clips every difference is "significant". The one place p-values stay
is the paired replication test of A1, which the brief asks for explicitly and where
n = 20 is small enough for them to mean something.
"""
from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .stats import (_rankdata, cliffs_delta, effect_label, effect_vs_base, holm_adjust,
                    wilcoxon_paired)

# --------------------------------------------------------------------------- #
# A1  paired comparison over the 20 replications of the official sweep
# --------------------------------------------------------------------------- #

SWEEP_METRICS = {                         # display name -> key in metrics.json
    "FID": "Metrics/FID",
    "Top-1": "Metrics/R_precision_top_1",
    "Top-3": "Metrics/R_precision_top_3",
    "MM-Dist": "Metrics/Matching_score",
}


def label_from_ckpt(path: str) -> str:
    """``.../hml3d.ckpt`` -> FP32, ``.../hml3d_int7.ckpt`` -> INT7."""
    m = re.search(r"_int(\d+)\.ckpt", str(path))
    return f"INT{m.group(1)}" if m else "FP32"


def load_metrics_json(path) -> Dict[str, List[float]]:
    """The per-replication lists of a Light-T2M ``metrics.json`` (``/mean`` keys dropped)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: [float(x) for x in v] for k, v in raw.items()
            if isinstance(v, list) and not k.endswith(("/mean", "/conf_interval"))}


def find_sweep_runs(eval_dir, runs_dir=None, bits_order=(32, 8, 7, 6, 5, 4)) -> Dict[str, Path]:
    """Map checkpoint label -> ``metrics.json`` for one sweep job.

    The sweep's ``eval_bits<b>.log`` files end with "the metrics are saved to <path>",
    which names the exact run directory. That path is tried as written, then as
    ``<runs_dir>/<run name>/metrics.json`` (a copy downloaded from the cluster; on the data server
    runs_dir is ``$LT2M/logs/eval/runs``). If no log has the line, the runs in
    ``runs_dir`` with 20+ replications are taken in time order and matched to
    ``bits_order`` (the order the sbatch evaluates them in).
    """
    eval_dir, found = Path(eval_dir), {}
    for log in sorted(eval_dir.glob("eval_bits*.log")):
        bits = int(re.search(r"eval_bits(\d+)\.log", log.name).group(1))
        hits = re.findall(r"saved to\s+(\S+metrics\.json)", log.read_text(errors="replace"))
        if not hits:
            continue
        p = Path(hits[-1])
        if not p.exists() and runs_dir:                      # downloaded copy
            p = Path(runs_dir) / Path(hits[-1].replace("\\", "/")).parent.name / "metrics.json"
        if p.exists():
            found["FP32" if bits == 32 else f"INT{bits}"] = p
    if found or not runs_dir:
        return found
    runs = sorted(Path(runs_dir).glob("*/metrics.json"), key=lambda p: p.parent.name)   # names are timestamps
    full = [p for p in runs if len(load_metrics_json(p).get("Metrics/FID", [])) >= 20]
    if len(full) >= len(bits_order):
        full = full[-len(bits_order):]
        return {("FP32" if b == 32 else f"INT{b}"): p for b, p in zip(bits_order, full)}
    return found


def _ttest_rel_p(a, b) -> float:
    try:
        from scipy.stats import ttest_rel
        return float(ttest_rel(b, a).pvalue)
    except Exception:
        return float("nan")


def paired_sweep_table(runs: Dict[str, Dict[str, List[float]]], base: str = "FP32",
                       metrics: Dict[str, str] = SWEEP_METRICS, n_boot: int = 10000,
                       seed: int = 0) -> List[dict]:
    """One row per (checkpoint, metric): effect of the checkpoint vs ``base`` over replications.

    Replication k of two checkpoints shares its random stream (same seed, same number of
    draws), so the replications are paired; ``r_pair`` is the correlation of the two
    series and shows whether that pairing is real (r near 1: the paired test is far
    more sensitive than an unpaired one). The unit is a replication, so this measures
    the effect against generation noise on one fixed test set, not across prompts.
    Holm correction is applied across the metrics of each checkpoint.
    """
    rows = []
    for label, vals in runs.items():
        if label == base:
            continue
        block = []
        for name, key in metrics.items():
            a, b = np.asarray(runs[base][key]), np.asarray(vals[key])
            if a.size != b.size:
                raise ValueError(f"{label} {name}: {b.size} replications vs {a.size} for {base}")
            e = effect_vs_base(a, b, n_boot=n_boot, seed=seed)
            w = wilcoxon_paired(b, a)
            r = float(np.corrcoef(a, b)[0, 1]) if a.size > 2 and a.std() > 0 and b.std() > 0 else float("nan")
            block.append({"ckpt": label, "metric": name, "n_reps": int(a.size),
                          "base_mean": e.base_mean, "mean": e.other_mean,
                          "diff": e.other_mean - e.base_mean, "pct": e.pct,
                          "pct_lo": e.pct_lo, "pct_hi": e.pct_hi,
                          "delta": e.delta, "effect": e.label,
                          "p_wilcoxon": w.p_value, "p_ttest": _ttest_rel_p(a, b), "r_pair": r})
        for row, p in zip(block, holm_adjust([r["p_wilcoxon"] for r in block])):
            row["p_wilcoxon_holm"] = p
        rows.extend(block)
    return rows


# --------------------------------------------------------------------------- #
# per-clip table (per_clip.csv)
# --------------------------------------------------------------------------- #

_KEY_BASE = 1_000_000                       # row key = rep * _KEY_BASE + clip idx


@dataclass
class PerClip:
    """``per_clip.csv`` as aligned arrays.

    ``table[(ckpt, variant)][metric]`` is an array over the rows common to every
    (checkpoint, variant), in ``key`` order, so row i is the same clip and replication
    in every table (paired). ``clip`` is the clip index, ``rep`` the replication.
    """

    ckpts: List[str]
    variants: List[str]
    metrics: List[str]
    key: np.ndarray
    clip: np.ndarray
    rep: np.ndarray
    caption: np.ndarray                      # caption of each row (from the first checkpoint)
    table: Dict[tuple, Dict[str, np.ndarray]]
    caption_mismatch: int                    # rows whose caption differs between checkpoints
    n_dropped: int                           # rows not present for every (ckpt, variant)

    def col(self, ckpt: str, variant: str, metric: str) -> np.ndarray:
        return self.table[(ckpt, variant)][metric]


_META = {"ckpt", "rep", "idx", "name", "length", "caption", "variant"}


def read_per_clip(path) -> PerClip:
    cols: Dict[tuple, Dict[str, list]] = {}
    keys: Dict[tuple, list] = {}
    caps: Dict[tuple, list] = {}
    order_ck: List[str] = []
    order_var: List[str] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        metrics = [c for c in reader.fieldnames if c not in _META]
        for row in reader:
            ck, var = row["ckpt"], row["variant"]
            if ck not in order_ck:
                order_ck.append(ck)
            if var not in order_var:
                order_var.append(var)
            t = (ck, var)
            if t not in cols:
                cols[t] = {m: [] for m in metrics}
                keys[t], caps[t] = [], []
            keys[t].append(int(row["rep"]) * _KEY_BASE + int(row["idx"]))
            caps[t].append(row["caption"])
            for m in metrics:
                cols[t][m].append(float(row[m]))

    arr_keys = {t: np.asarray(k, dtype=np.int64) for t, k in keys.items()}
    common = None
    for k in arr_keys.values():
        common = k if common is None else np.intersect1d(common, k)
    total = max(len(k) for k in arr_keys.values())
    table, cap_ref, mismatch = {}, None, 0
    for t, k in arr_keys.items():
        order = np.argsort(k, kind="stable")
        ks = k[order]
        sel = order[np.isin(ks, common)]
        table[t] = {m: np.asarray(v, dtype=np.float64)[sel] for m, v in cols[t].items()}
        c = np.asarray(caps[t], dtype=object)[sel]
        if t[1] == "gen":
            if cap_ref is None:
                cap_ref = c
            else:
                mismatch += int(np.sum(c != cap_ref))
    if cap_ref is None:                                   # no 'gen' variant: first table's captions
        t0 = next(iter(arr_keys))
        order = np.argsort(arr_keys[t0], kind="stable")
        cap_ref = np.asarray(caps[t0], dtype=object)[order][np.isin(arr_keys[t0][order], common)]
    return PerClip(order_ck, order_var, metrics, common, common % _KEY_BASE, common // _KEY_BASE,
                   cap_ref, table, mismatch, total - len(common))


# --------------------------------------------------------------------------- #
# A2  per-action breakdown by caption keywords
# --------------------------------------------------------------------------- #

# The six action categories of the IEEE CAI 2026 comparative study (Ozcetin et al.,
# sec. IV-A): locomotion = Walk, Run, Jump; object interaction = Pick Up, Throw, Swing.
# Matched as verbs in the caption with their inflections. "ran" is spelled out so that
# "range" does not match; "pick ... up" allows up to three words in between
# ("picks the box up").
ACTIONS = {
    "walk": re.compile(r"\bwalk(?:s|ed|ing)?\b", re.I),
    "run": re.compile(r"\b(?:run|runs|running|ran)\b", re.I),
    "jump": re.compile(r"\bjump(?:s|ed|ing)?\b", re.I),
    "pick up": re.compile(r"\bpick(?:s|ed|ing)?\b(?:\s+\w+){0,3}?\s+up\b|\bpickup\b", re.I),
    "throw": re.compile(r"\b(?:throw(?:s|ing|n)?|threw)\b", re.I),
    "swing": re.compile(r"\b(?:swing(?:s|ing)?|swung)\b", re.I),
}
LOCOMOTION = ("walk", "run", "jump")
INTERACTION = ("pick up", "throw", "swing")
GROUPS = ("locomotion", "interaction", "other")


def action_categories(text: str) -> List[str]:
    """Every CAI category the caption mentions (a caption can mention several)."""
    return [a for a, rx in ACTIONS.items() if rx.search(text)]


def classify_caption(text: str) -> str:
    """locomotion / interaction / other. A caption with both kinds of action is
    interaction (the more specific of the two: "walks over and picks up a box")."""
    acts = action_categories(text)
    if any(a in INTERACTION for a in acts):
        return "interaction"
    if any(a in LOCOMOTION for a in acts):
        return "locomotion"
    return "other"


def caption_groups(captions: Iterable[str]) -> np.ndarray:
    return np.asarray([classify_caption(c) for c in captions], dtype=object)


def both_match_count(captions: Iterable[str]) -> int:
    """Captions that mention a locomotion and an interaction category."""
    n = 0
    for c in captions:
        acts = action_categories(c)
        n += any(a in INTERACTION for a in acts) and any(a in LOCOMOTION for a in acts)
    return n


def category_effects(pc: "PerClip", base: str, variant: str = "gen",
                     metric: str = "violation_index", n_boot: int = 2000, seed: int = 0) -> List[dict]:
    """Violation index per CAI action category (a row counts in every category its
    caption mentions), per checkpoint, with the effect vs ``base``."""
    cats = [action_categories(c) for c in pc.caption]
    rows = []
    for a in ACTIONS:
        sel = np.array([a in cs for cs in cats])
        if not sel.any():
            continue
        b = pc.col(base, variant, metric)[sel]
        for ck in pc.ckpts:
            v = pc.col(ck, variant, metric)[sel]
            row = {"category": a, "ckpt": ck, "n_rows": int(sel.sum()),
                   "n_clips": int(np.unique(pc.clip[sel]).size), "mean": float(v.mean())}
            if ck != base:
                e = effect_vs_base(b, v, clusters=pc.clip[sel], n_boot=n_boot, seed=seed)
                row.update(pct=e.pct, pct_lo=e.pct_lo, pct_hi=e.pct_hi, delta=e.delta, effect=e.label)
            rows.append(row)
    return rows


def group_effects(pc: PerClip, groups: np.ndarray, base: str, variant: str = "gen",
                  metric: str = "violation_index", n_boot: int = 2000, seed: int = 0) -> List[dict]:
    """Violation index per caption group per checkpoint, with the effect vs ``base``."""
    rows = []
    for g in GROUPS:
        sel = groups == g
        if not sel.any():
            continue
        b = pc.col(base, variant, metric)[sel]
        for ck in pc.ckpts:
            v = pc.col(ck, variant, metric)[sel]
            row = {"group": g, "ckpt": ck, "n_rows": int(sel.sum()),
                   "n_clips": int(np.unique(pc.clip[sel]).size), "mean": float(v.mean())}
            if ck != base:
                e = effect_vs_base(b, v, clusters=pc.clip[sel], n_boot=n_boot, seed=seed)
                row.update(base_mean=e.base_mean, diff=e.other_mean - e.base_mean, pct=e.pct,
                           pct_lo=e.pct_lo, pct_hi=e.pct_hi, delta=e.delta, effect=e.label)
            rows.append(row)
    return rows


def spearman(x, y) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(_rankdata(x), _rankdata(y))[0, 1])


def jerk_quartile_effects(pc: PerClip, base: str, variant: str = "gen",
                          metric: str = "violation_index", intensity: str = "log_jerk_mean",
                          n_boot: int = 2000, seed: int = 0) -> dict:
    """Does the damage concentrate in fast / high-jerk motion?

    Rows are binned by the *ground-truth* motion's jerk (the ``gt`` variant of the same
    clip crop, identical for every checkpoint), so the bins describe the motion, not the
    quantized output. Returns per-quartile effects vs ``base`` and Spearman correlations
    between the intensity and the per-row damage (quantized minus baseline).
    """
    inten = pc.col(base, "gt", intensity)
    edges = np.quantile(inten, [0.25, 0.5, 0.75])
    quart = np.digitize(inten, edges)                       # 0 (calmest) .. 3 (most intense)
    b = pc.col(base, variant, metric)
    out = {"edges": [float(e) for e in edges], "rows": [], "spearman": {}}
    for ck in pc.ckpts:
        if ck == base:
            continue
        v = pc.col(ck, variant, metric)
        out["spearman"][ck] = {"intensity_vs_damage": spearman(inten, v - b),
                               "intensity_vs_baseline": spearman(inten, b)}
        for q in range(4):
            sel = quart == q
            e = effect_vs_base(b[sel], v[sel], clusters=pc.clip[sel], n_boot=n_boot, seed=seed)
            out["rows"].append({"quartile": q + 1, "ckpt": ck, "n_rows": int(sel.sum()),
                                "gt_intensity_mean": float(inten[sel].mean()),
                                "base_mean": e.base_mean, "mean": e.other_mean,
                                "diff": e.other_mean - e.base_mean, "pct": e.pct,
                                "pct_lo": e.pct_lo, "pct_hi": e.pct_hi,
                                "delta": e.delta, "effect": e.label})
    return out


def group_intensity(pc: PerClip, groups: np.ndarray, base: str,
                    intensity: str = "log_jerk_mean") -> List[dict]:
    """Mean ground-truth intensity per caption group (is "locomotion" the fast group?)."""
    inten = pc.col(base, "gt", intensity)
    return [{"group": g, "n_rows": int((groups == g).sum()),
             "gt_intensity_mean": float(inten[groups == g].mean())}
            for g in GROUPS if (groups == g).any()]


# --------------------------------------------------------------------------- #
# A4  components of the violation index
# --------------------------------------------------------------------------- #

VI_TERMS = ("bls_violation_rate", "jlv_rate", "vel_viol_rate", "acc_viol_rate")
TERM_LABELS = {"bls_violation_rate": "bone length", "jlv_rate": "joint limits",
               "vel_viol_rate": "velocity", "acc_viol_rate": "acceleration"}


def vi_terms(pc: PerClip, ckpt: str, variant: str) -> Dict[str, np.ndarray]:
    """The four terms of ``violation_index`` per row.

    The index is the mean of ``bls_violation_rate``, ``jlv_rate``, ``vel_viol_rate`` and
    ``acc_viol_rate``. Runs made before 2026-10 did not log the bone-length term, so it
    is recovered exactly as 4 * index - (the other three); check ``derived`` in the result.
    """
    t = pc.table[(ckpt, variant)]
    out = {k: t[k] for k in VI_TERMS if k in t}
    if "bls_violation_rate" not in out:
        derived = 4.0 * t["violation_index"] - t["jlv_rate"] - t["vel_viol_rate"] - t["acc_viol_rate"]
        out["bls_violation_rate"] = np.clip(derived, 0.0, None)     # float residue around 0
    return {k: out[k] for k in VI_TERMS}


def vi_terms_derived(pc: PerClip) -> bool:
    return "bls_violation_rate" not in pc.metrics


def term_table(pc: PerClip, base: str, n_boot: int = 2000, seed: int = 0) -> List[dict]:
    """Per checkpoint and joint variant: mean of each term, its share of the index, the
    change vs the baseline checkpoint (same variant), and for projected variants the
    change vs the unprojected output of the same checkpoint."""
    rows = []
    for ck in pc.ckpts:
        for var in pc.variants:
            terms = vi_terms(pc, ck, var)
            total = sum(float(v.mean()) for v in terms.values())
            for name, v in terms.items():
                row = {"ckpt": ck, "variant": var, "term": name, "mean": float(v.mean()),
                       "share": float(v.mean()) / total if total > 0 else float("nan")}
                if ck != base:
                    e = effect_vs_base(vi_terms(pc, base, var)[name], v, clusters=pc.clip,
                                       n_boot=n_boot, seed=seed)
                    row.update(pct_vs_base=e.pct, pct_vs_base_lo=e.pct_lo,
                               pct_vs_base_hi=e.pct_hi, delta_vs_base=e.delta)
                if var not in ("gen", "gt"):
                    e = effect_vs_base(vi_terms(pc, ck, "gen")[name], v, clusters=pc.clip,
                                       n_boot=n_boot, seed=seed)
                    row.update(pct_vs_gen=e.pct, pct_vs_gen_lo=e.pct_lo,
                               pct_vs_gen_hi=e.pct_hi, delta_vs_gen=e.delta)
                    g = float(vi_terms(pc, ck, "gen")[name].mean())
                    row["retained"] = float(v.mean()) / g if g > 0 else float("nan")
                rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# A5  round-trip control for the projection's FID gain
# --------------------------------------------------------------------------- #

def roundtrip_control(guo: Dict[str, Dict[str, List[dict]]], metric: str = "FID") -> List[dict]:
    """Separate what bone projection does from what the joints -> features round trip does.

    Per checkpoint (per-replication values, then averaged):
      D direct FID (the standard protocol)      R round trip of the unprojected output
      B round trip of the bone-projected output G round trip of the real motion
    ``loss = R - D`` is what the round trip itself adds to generated motion;
    ``gain = R - B`` is the projection's effect measured inside the round trip, the only
    fair comparison; ``recovered = gain / loss`` is the share of the round-trip loss that
    projection wins back (defined only when loss > 0). ``B - D`` says whether the
    projected motion ever beats the standard unprojected FID.
    """
    rows = []
    for ck, by_var in guo.items():
        if not all(v in by_var and by_var[v] for v in ("direct", "rt_raw", "rt_bone")):
            continue
        get = lambda v: np.asarray([r[metric] for r in by_var[v]], dtype=np.float64)
        D, R, B = get("direct"), get("rt_raw"), get("rt_bone")
        n = min(D.size, R.size, B.size)
        D, R, B = D[:n], R[:n], B[:n]
        row = {"ckpt": ck, "n_reps": int(n), "direct": float(D.mean()), "rt_raw": float(R.mean()),
               "rt_bone": float(B.mean())}
        for extra in ("rt_all", "rt_gt"):
            if by_var.get(extra):
                row[extra] = float(np.mean(get(extra)))
        loss, gain = R.mean() - D.mean(), R.mean() - B.mean()
        row.update(loss=float(loss), gain=float(gain),
                   gain_pct_of_rt_raw=float(100.0 * gain / R.mean()),
                   recovered=float(gain / loss) if loss > 0 else float("nan"),
                   bone_minus_direct=float(B.mean() - D.mean()))
        e = effect_vs_base(R, B, n_boot=0)
        pct_per_rep = 100.0 * (B - R) / R
        half = _t975(n - 1) * pct_per_rep.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
        row.update(pct_bone_vs_raw=float(pct_per_rep.mean()),
                   pct_bone_vs_raw_lo=float(pct_per_rep.mean() - half),
                   pct_bone_vs_raw_hi=float(pct_per_rep.mean() + half),
                   delta_bone_vs_raw=e.delta, effect_bone_vs_raw=e.label,
                   bone_below_raw_in_every_rep=bool(np.all(B < R)))
        rows.append(row)
    return rows


def _t975(df: int) -> float:
    from .stats import _t_crit
    return _t_crit(df)


# --------------------------------------------------------------------------- #
# A6  per-layer weight statistics
# --------------------------------------------------------------------------- #

def layer_group(key: str) -> str:
    """Layer type of a Light-T2M denoiser weight, in the groups of Phase C1."""
    rules = [("m_output_proj", "output head"), ("m_input_proj", "input projection"),
             ("t_input_proj", "text conditioning"), ("time_emb", "time embedding"),
             ("mixer.in_proj", "mamba in_proj"), ("mixer.out_proj", "mamba out_proj"),
             ("mixer.x_proj", "mamba x_proj"), ("mixer.dt_proj", "mamba dt_proj"),
             ("mixer.conv1d", "mamba conv1d"),
             ("local_conv.0", "local 1x1 conv"), (".conv.0.", "local 1x1 conv"),
             ("local_conv.2", "local depthwise conv"), (".conv.1.", "local depthwise conv"),
             ("final_fc", "fusion fc"), ("f_func", "fusion fc"), ("fuse_fn", "fusion fc")]
    for needle, name in rules:
        if needle in key:
            return name
    return "other"


def layer_block(key: str) -> str:
    m = re.search(r"layers\.(\d+)\.", key)
    return f"block {m.group(1)}" if m else "outside blocks"


def weight_stats(w, bits: Sequence[int] = (8, 6, 5, 4, 3)) -> dict:
    """Distribution and per-channel max-abs quantization statistics of one weight tensor.

    The channel axis is 0 (output channel), as in ``haarq.weight_quant.fake_quantize_tensor``,
    whose rounding this reproduces. ``zero_frac_b`` is the fraction of non-zero weights
    that round to the integer 0 at ``b`` bits; ``rel_mse_b`` is the squared quantization
    error relative to the weight energy.
    """
    import torch

    from .weight_quant import fake_quantize_tensor

    w = w.detach().float()
    flat = w.reshape(w.shape[0], -1)
    n = flat.numel()
    absmax_c = flat.abs().amax(dim=1)
    rms_c = flat.pow(2).mean(dim=1).sqrt().clamp_min(1e-12)
    std = float(flat.std())
    mean = float(flat.mean())
    kurt = float(((flat - mean) ** 4).mean() / max(std, 1e-12) ** 4 - 3.0)
    energy = float((flat ** 2).sum())
    nz = flat != 0
    out = {"shape": list(w.shape), "numel": n, "channels": int(flat.shape[0]),
           "per_channel": int(flat.shape[1]), "max_abs": float(flat.abs().max()), "std": std,
           "crest": float(flat.abs().max() / max(std, 1e-12)), "kurtosis": kurt,
           "channel_crest_mean": float((absmax_c / rms_c).mean()),
           "channel_scale_spread": float(absmax_c.max() / absmax_c.median().clamp_min(1e-12)),
           "exact_zero_frac": float(1.0 - nz.float().mean())}
    for b in bits:
        deq = fake_quantize_tensor(w, b).reshape(flat.shape)
        qmax = max(float((1 << (b - 1)) - 1), 1.0)
        scale = absmax_c / qmax
        q0 = (torch.round(flat / torch.where(scale > 0, scale, torch.ones_like(scale))[:, None]) == 0) & nz
        out[f"zero_frac_{b}"] = float(q0.sum() / max(int(nz.sum()), 1))
        out[f"rel_mse_{b}"] = float(((flat - deq) ** 2).sum() / max(energy, 1e-30))
    return out


def robust_z(x: Sequence[float]) -> np.ndarray:
    """(x - median) / (1.4826 MAD): large positive = outlier on the high side."""
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / mad if mad > 0 else np.zeros_like(x)


def summarise_weight_stats(per_layer: Dict[str, dict], lo: int = 5, hi: int = 4) -> dict:
    """Group-level aggregates and the outlier layers behind the ``lo`` -> ``hi`` bit cliff.

    The cliff is the jump in relative error / rounded-to-zero mass from ``lo`` to ``hi``
    bits. ``cliff_ratio`` is rel_mse_hi / rel_mse_lo; a uniform-error model predicts
    ((2^(lo-1)-1)/(2^(hi-1)-1))^2, so a larger ratio means heavy tails.
    """
    keys = list(per_layer)
    expected = ((2 ** (lo - 1) - 1) / (2 ** (hi - 1) - 1)) ** 2
    rows = []
    for k in keys:
        s = per_layer[k]
        rows.append({"key": k, "group": layer_group(k), "block": layer_block(k), **s,
                     "cliff_ratio": s[f"rel_mse_{hi}"] / max(s[f"rel_mse_{lo}"], 1e-30)})
    z_err = robust_z([math.log10(max(r[f"rel_mse_{hi}"], 1e-30)) for r in rows])
    z_zero = robust_z([r[f"zero_frac_{hi}"] for r in rows])
    z_kurt = robust_z([r["kurtosis"] for r in rows])
    for r, a, b, c in zip(rows, z_err, z_zero, z_kurt):
        r["z_err"], r["z_zero"], r["z_kurtosis"] = float(a), float(b), float(c)
        r["outlier"] = bool(max(a, b, c) > 3.0)

    groups: Dict[str, dict] = {}
    for g in sorted({r["group"] for r in rows}):
        sub = [r for r in rows if r["group"] == g]
        n = sum(r["numel"] for r in sub)
        wavg = lambda key: sum(r[key] * r["numel"] for r in sub) / n
        groups[g] = {"layers": len(sub), "params": n,
                     f"zero_frac_{lo}": wavg(f"zero_frac_{lo}"), f"zero_frac_{hi}": wavg(f"zero_frac_{hi}"),
                     f"rel_mse_{lo}": wavg(f"rel_mse_{lo}"), f"rel_mse_{hi}": wavg(f"rel_mse_{hi}"),
                     "kurtosis_max": max(r["kurtosis"] for r in sub),
                     "crest_max": max(r["crest"] for r in sub)}
    return {"lo": lo, "hi": hi, "expected_cliff_ratio": expected, "layers": rows, "groups": groups}


# --------------------------------------------------------------------------- #
# markdown helpers
# --------------------------------------------------------------------------- #

def md_table(headers: Sequence[str], rows: Iterable[Sequence]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt_pct(pct: float, lo: float, hi: float, digits: int = 0) -> str:
    if math.isnan(pct):
        return "n/a"
    f = f"{{:+.{digits}f}}"
    return f"{f.format(pct)}% [{f.format(lo)}, {f.format(hi)}]"


def fmt_p(p: float) -> str:
    if math.isnan(p):
        return "n/a"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"
