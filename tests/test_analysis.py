"""Phase A analysis code on small synthetic fixtures with known answers."""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from haarq import analysis as an
from haarq.stats import cliffs_delta, effect_vs_base, holm_adjust


# --- stats ---------------------------------------------------------------------- #

def test_cliffs_delta_matches_brute_force():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=80).round(1), rng.normal(0.3, 1, size=60).round(1)
    brute = sum(int(x > y) - int(x < y) for x in a for y in b) / (a.size * b.size)
    assert cliffs_delta(a, b) == pytest.approx(brute)
    assert cliffs_delta([2, 3], [0, 1]) == 1.0 and cliffs_delta([0, 0], [0, 0]) == 0.0


def test_effect_vs_base_percent_and_interval():
    rng = np.random.default_rng(1)
    base = rng.gamma(2.0, 1.0, size=400)
    e = effect_vs_base(base, 1.25 * base, clusters=np.repeat(np.arange(100), 4))
    assert e.pct == pytest.approx(25.0)
    assert e.pct_lo == pytest.approx(25.0) and e.pct_hi == pytest.approx(25.0)   # exact scaling: no spread
    assert e.n_clusters == 100 and e.delta > 0
    noisy = effect_vs_base(base, base * 1.25 + rng.normal(0, 0.3, base.size))
    assert noisy.pct_lo < 25.0 < noisy.pct_hi + 5 and noisy.pct_lo < noisy.pct < noisy.pct_hi


def test_holm():
    assert holm_adjust([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])


# --- A1 --------------------------------------------------------------------------- #

def _metrics_json(path, fid, top1, top3, mm):
    data = {"Metrics/FID": list(fid), "Metrics/R_precision_top_1": list(top1),
            "Metrics/R_precision_top_3": list(top3), "Metrics/Matching_score": list(mm),
            "Metrics/FID/mean": float(np.mean(fid)), "Metrics/FID/conf_interval": 0.0}
    path.write_text(json.dumps(data))
    return path


def test_paired_sweep_detects_a_shift_hidden_by_rep_noise(tmp_path):
    rng = np.random.default_rng(2)
    shared = rng.normal(0, 0.01, 20)                  # replication noise common to both checkpoints
    fp = 0.50 + shared
    q = fp - 0.004 + rng.normal(0, 0.0005, 20)        # small, consistent drop
    runs = {"FP32": an.load_metrics_json(_metrics_json(tmp_path / "a.json", fp + 0.04, fp, fp + 0.3, 3 - fp)),
            "INT7": an.load_metrics_json(_metrics_json(tmp_path / "b.json", q + 0.04, q, q + 0.3, 3 - q))}
    assert "Metrics/FID/mean" not in runs["FP32"]
    rows = {r["metric"]: r for r in an.paired_sweep_table(runs, n_boot=500)}
    top1 = rows["Top-1"]
    assert top1["pct"] < 0 and top1["pct_hi"] < 0              # interval excludes zero
    assert top1["p_wilcoxon"] < 1e-4 and top1["r_pair"] > 0.9
    assert top1["p_wilcoxon_holm"] >= top1["p_wilcoxon"]


def test_find_sweep_runs_from_logs(tmp_path):
    runs = tmp_path / "runs"
    for b, stamp in ((32, "t1"), (7, "t2")):
        d = runs / stamp
        d.mkdir(parents=True)
        _metrics_json(d / "metrics.json", [1.0] * 20, [0.5] * 20, [0.8] * 20, [3.0] * 20)
        (tmp_path / f"eval_bits{b}.log").write_text(
            f"... Testing done, the metrics are saved to /elsewhere/logs/eval/runs/{stamp}/metrics.json\n")
    found = an.find_sweep_runs(tmp_path, runs)
    assert set(found) == {"FP32", "INT7"} and found["INT7"].parent.name == "t2"


# --- per-clip fixtures (A2, A4) ----------------------------------------------------- #

CAPTIONS = ["a person walks forward", "someone picks up a box", "a man waves his hand",
            "a person runs and then jumps", "the person throws a ball", "a person sits down"]


def _write_per_clip(path, n_clips=60, reps=2):
    """FP32 and INT4; INT4 raises velocity violations only on locomotion clips, and the
    bone term is removed by the 'bone' variant. Columns as in pre-2026-10 runs
    (no bls_violation_rate), so the derived bone term is exercised."""
    fields = ["ckpt", "rep", "idx", "name", "length", "caption", "variant", "violation_index",
              "bls_cv_mean", "jlv_rate", "vel_viol_rate", "acc_viol_rate", "log_jerk_mean", "skate_ratio"]
    rng = np.random.default_rng(3)
    jerk = rng.normal(8, 1, n_clips)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for ck in ("FP32", "INT4"):
            for rep in range(reps):
                for i in range(n_clips):
                    cap = CAPTIONS[i % len(CAPTIONS)]
                    loco = an.classify_caption(cap) == "locomotion"
                    for var in ("gt", "gen", "bone"):
                        bls = {"gt": 0.0, "gen": 0.10, "bone": 0.0}[var]
                        vel = 0.02 + (0.08 if (ck == "INT4" and loco and var != "gt") else 0.0)
                        jlv, acc = 0.01, 0.0
                        w.writerow({"ckpt": ck, "rep": rep, "idx": i, "name": f"{i:06d}", "length": 60,
                                    "caption": cap, "variant": var,
                                    "violation_index": (bls + jlv + vel + acc) / 4,
                                    "bls_cv_mean": 0.0, "jlv_rate": jlv, "vel_viol_rate": vel,
                                    "acc_viol_rate": acc, "log_jerk_mean": jerk[i] if var == "gt" else 9.0,
                                    "skate_ratio": 0.1})
    return path


def test_classify_caption():
    assert an.classify_caption("a person walks in a circle") == "locomotion"
    assert an.classify_caption("he ran to the left") == "locomotion"
    assert an.classify_caption("a person walks over and picks up a cup") == "interaction"
    assert an.classify_caption("swings a golf club") == "interaction"
    assert an.classify_caption("a person waves") == "other"
    assert an.classify_caption("arms move in a wide range") == "other"       # 'range' is not 'ran'


def test_read_per_clip_is_paired(tmp_path):
    pc = an.read_per_clip(_write_per_clip(tmp_path / "pc.csv"))
    assert pc.ckpts == ["FP32", "INT4"] and pc.variants == ["gt", "gen", "bone"]
    assert pc.key.size == 120 and pc.caption_mismatch == 0 and pc.n_dropped == 0
    assert np.all(np.diff(pc.key) > 0)


def test_group_effects_put_damage_in_locomotion(tmp_path):
    pc = an.read_per_clip(_write_per_clip(tmp_path / "pc.csv"))
    rows = {(r["group"], r["ckpt"]): r for r in
            an.group_effects(pc, an.caption_groups(pc.caption), "FP32", n_boot=200)}
    assert rows[("locomotion", "INT4")]["diff"] == pytest.approx(0.02)
    assert rows[("interaction", "INT4")]["diff"] == pytest.approx(0.0)
    assert rows[("other", "INT4")]["diff"] == pytest.approx(0.0)


def test_vi_terms_recover_bone_term(tmp_path):
    pc = an.read_per_clip(_write_per_clip(tmp_path / "pc.csv"))
    assert an.vi_terms_derived(pc)
    t = an.vi_terms(pc, "FP32", "gen")
    assert t["bls_violation_rate"] == pytest.approx(np.full(120, 0.10))
    rows = {(r["ckpt"], r["variant"], r["term"]): r for r in an.term_table(pc, "FP32", n_boot=100)}
    assert rows[("INT4", "bone", "bls_violation_rate")]["retained"] == pytest.approx(0.0, abs=1e-12)
    assert rows[("INT4", "bone", "vel_viol_rate")]["retained"] == pytest.approx(1.0)   # projection leaves speed alone


# --- A5 --------------------------------------------------------------------------- #

def test_roundtrip_control():
    reps = lambda d, r, b, g: {"direct": [{"FID": d}] * 3, "rt_raw": [{"FID": r}] * 3,
                               "rt_bone": [{"FID": b}] * 3, "rt_gt": [{"FID": g}] * 3}
    rows = {r["ckpt"]: r for r in an.roundtrip_control({"FP32": reps(0.036, 0.105, 0.081, 0.004),
                                                        "INT4": reps(15.9, 19.4, 22.0, 0.004)})}
    fp = rows["FP32"]
    assert fp["loss"] == pytest.approx(0.069) and fp["gain"] == pytest.approx(0.024)
    assert fp["recovered"] == pytest.approx(0.024 / 0.069)
    assert fp["bone_minus_direct"] > 0                          # projected never beats the direct FID
    assert rows["INT4"]["gain"] < 0 and not rows["INT4"]["bone_below_raw_in_every_rep"]


# --- A6 --------------------------------------------------------------------------- #

def test_weight_stats_uniform_vs_heavy_tail():
    g = torch.Generator().manual_seed(0)
    gauss = torch.randn(64, 256, generator=g)
    heavy = gauss.clone()
    heavy[:, 0] *= 40.0                                           # one huge weight per channel
    sg, sh = an.weight_stats(gauss, bits=(5, 4)), an.weight_stats(heavy, bits=(5, 4))
    assert sh["kurtosis"] > 10 * max(sg["kurtosis"], 0.1)
    assert sh["zero_frac_4"] > 0.8 > sg["zero_frac_4"]           # the outlier sets the scale, the rest round to 0
    assert 3.5 < sg["rel_mse_4"] / sg["rel_mse_5"] < 5.5


def test_weight_stats_rounding_matches_fake_quant():
    from haarq.weight_quant import fake_quantize_tensor
    w = torch.randn(16, 32, generator=torch.Generator().manual_seed(1))
    s = an.weight_stats(w, bits=(4,))
    deq = fake_quantize_tensor(w, 4)
    assert s["zero_frac_4"] == pytest.approx(float(((deq == 0) & (w != 0)).float().mean()))
    assert s["rel_mse_4"] == pytest.approx(float(((w - deq) ** 2).sum() / (w ** 2).sum()), rel=1e-5)


def test_layer_group():
    assert an.layer_group("denoiser.layers.2.mixed_module.global_mamba.mixer.x_proj.weight") == "mamba x_proj"
    assert an.layer_group("denoiser.layers.0.local_module1.conv.1.weight") == "local depthwise conv"
    assert an.layer_group("denoiser.t_input_proj.weight") == "text conditioning"
    assert an.layer_group("denoiser.m_output_proj.weight") == "output head"


# --- CLI end to end ------------------------------------------------------------------ #

def test_phase_a_cli(tmp_path):
    bdir = tmp_path / "biomech"
    bdir.mkdir()
    _write_per_clip(bdir / "per_clip.csv")
    (bdir / "guo_by_rep.json").write_text(json.dumps(
        {ck: {v: [{"FID": f + 0.01 * k} for k in range(3)] for v, f in
              (("direct", d), ("rt_raw", d + 0.07), ("rt_bone", d + 0.05), ("rt_gt", 0.004))}
         for ck, d in (("FP32", 0.036), ("INT4", 15.9))}))
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "phase_a.py"), "a2", "a4", "a5",
                        "--biomech-dir", str(bdir), "--out", str(out), "--n-boot", "100"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = (out / "phase_a.md").read_text(encoding="utf-8")
    for heading in ("## A2.", "## A4.", "## A5."):
        assert heading in text
