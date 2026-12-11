"""Laptop check on the real Light-T2M denoiser (CPU, pure-PyTorch Mamba shim): activation
calibration and W8A8 hooks on a few prompts, per-layer activation sensitivity, and an ONNX
export of the denoiser compared with onnxruntime. Not a measurement: 4 calibration clips,
2 test clips of 32 frames. Needs checkpoints/hml3d.ckpt, deps/t2m_guo and CLIP weights."""
import os
import sys
import time
from pathlib import Path

S2M = Path(__file__).resolve().parents[1]
LT2M = Path(os.environ.get("LIGHT_T2M_DIR", S2M / "vendor" / "light-t2m"))
sys.path[:0] = [str(LT2M / "mamba"), str(LT2M), str(S2M), str(S2M / "tools")]
os.environ["PROJECT_ROOT"] = str(LT2M)
os.chdir(LT2M)
import cpu_compat  # noqa: F401,E402

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

torch.manual_seed(0)
deps = (S2M / "deps" / "t2m_guo").as_posix()
with initialize_config_dir(config_dir=str(LT2M / "configs"), version_base="1.3"):
    cfg = compose(config_name="eval.yaml", overrides=[
        "data=hml3d_light_final", "model=light_final", "model.guidance_scale=4",
        "model.noise_scheduler.prediction_type=sample", "model.denoiser.stage_dim=256*4",
        f"model.evaluator.T2M_dir={deps}", "paths.output_dir=.", "paths.log_dir=.", "ckpt_path=unused",
        "hydra/job_logging=default", "hydra/hydra_logging=default"])
model = hydra.utils.instantiate(cfg.model)
state = torch.load(S2M / "checkpoints" / "hml3d.ckpt", map_location="cpu", weights_only=False)["state_dict"]
print("load:", model.load_state_dict(state, strict=False).unexpected_keys[:3])
model.eval()
ema = getattr(model, "ema_denoiser", None)
den = ema.model if ema is not None else model.denoiser
print("ema denoiser:", ema is not None, "| step_num", model.hparams.step_num)

from calibrate_act import collect  # noqa: E402
from haarq import act_quant as AQm  # noqa: E402
from haarq.act_quant import ActQuantizer, fp_modules, quant_points  # noqa: E402
from haarq.ptq_calib import slow_path  # noqa: E402

texts = ["a person walks forward", "a person jumps up", "someone sits down", "a man waves"]


def batches(n):
    for i in range(n):
        yield {"motion": torch.zeros(2, 32, 263), "motion_len": torch.tensor([32, 24]),
               "text": texts[2 * i:2 * i + 2]}


pts, skipped = quant_points(den)
print(len(pts), "points;", len(skipped), "skipped:", [k.split(".")[-2] for k in skipped][:4])
print("fp modules:", len(fp_modules(den)), fp_modules(den)[:3])
t = time.time()
cal, seen = collect(model, den, batches(2), 4)
stats = cal.result()
print(f"calibrated {len(stats)} points, steps per sample {set(cal.steps_per_sample)}, {seen} clips, {time.time()-t:.0f}s")
print("missing:", [k for k, _ in pts if k not in stats])
macs = AQm.mac_counts(den, cal)
out_proj = [k for k in macs if "out_proj" in k]
print("FP-input MAC share: default %.2f%%, with out_proj inputs FP %.2f%%" % (
    100 * AQm.fp_mac_fraction(macs, cal.skipped), 100 * AQm.fp_mac_fraction(macs, cal.skipped + out_proj)))
k0 = "denoiser.m_input_proj.weight"
print("m_input_proj hi9999 per step:", np.round(stats[k0]["hi9999"], 2))


def sample(seed=1):
    torch.manual_seed(seed)
    b = next(batches(1))
    with torch.no_grad():
        return model.sample_motion(b["motion"], b["motion_len"], b["text"])


from haarq import act_quant as AQ
with slow_path(den):
    ref = sample()
    # chaos check: tiny perturbation of the first-layer input
    h = den.m_input_proj.register_forward_pre_hook(lambda m, i: (i[0] * (1 + 1e-5),))
    print("1e-5 relative input perturbation -> change", float((sample() - ref).norm() / ref.norm()))
    h.remove()
    for mode, bits in (("minmax", 16), ("minmax", 8), ("pct", 8), ("pct_step", 8)):
        aq = ActQuantizer(den, stats, mode, bits); out = sample(); aq.remove()
        print(f"A{bits} {mode:9s}: rel. change {float((out-ref).norm()/ref.norm()):.4f}")
    # one point at a time, A8 minmax
    res = []
    for key in stats:
        aq = ActQuantizer(den, {key: stats[key]}, "minmax", 8); out = sample(); aq.remove()
        lo, hi = AQ.ranges_for(stats[key], "minmax")
        res.append((float((out-ref).norm()/ref.norm()), key.replace("denoiser.", ""), lo[0], hi[0],
                    max(stats[key]["hi9999"]), min(stats[key]["lo9999"])))
    for r in sorted(res, reverse=True)[:12]:
        print("  %.4f %-58s minmax [%.1f, %.1f]  pct [%.2f, %.2f]" % (r[0], r[1], r[2], r[3], r[5], r[4]))
    print("  median single-point change %.5f" % sorted(res)[len(res)//2][0])
    again = sample()
# ---- ONNX export of the denoiser ---------------------------------------------------
B, L = 2, 32
x = torch.randn(B, L, 263)
mask = torch.ones(B, L, dtype=torch.bool)
ts = torch.tensor([500, 500])
with torch.no_grad():
    te = model.text_encoder(["a person walks", ""], "cpu")
print("text_embed type:", type(te), {k: tuple(v.shape) for k, v in te.items()} if isinstance(te, dict) else None)


class Wrap(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x, mask, ts, text_emb, hidden, tmask):
        return self.d(x, mask, ts, {"text_emb": text_emb, "hidden": hidden, "mask": tmask})


w = Wrap(den).eval()
args = (x, mask, ts, te["text_emb"].float(), te["hidden"].float(), te["mask"])
with torch.no_grad():
    y = w(*args)
onnx_path = Path(os.environ.get("TEMP", ".")) / "lt2m_denoiser.onnx"
try:
    t = time.time()
    torch.onnx.export(w, args, str(onnx_path), opset_version=17,
                      input_names=["x", "mask", "t", "text_emb", "hidden", "tmask"], output_names=["out"])
    import onnx
    m = onnx.load(str(onnx_path))
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"ONNX export OK in {time.time()-t:.0f}s: {len(m.graph.node)} nodes, {onnx_path.stat().st_size/1e6:.1f} MB")
    print("op counts:", dict(sorted(ops.items(), key=lambda kv: -kv[1])[:14]))
    print("has Loop/Scan:", ops.get("Loop", 0), ops.get("Scan", 0))
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {i.name: a.numpy() for i, a in zip(sess.get_inputs(), args)}
    print("ORT inputs:", [i.name for i in sess.get_inputs()])
    o = sess.run(None, feed)[0]
    print("ORT vs torch max abs diff:", float(np.abs(o - y.numpy()).max()))
    t = time.time()
    for _ in range(5):
        sess.run(None, feed)
    print(f"ORT CPU {1000*(time.time()-t)/5:.0f} ms per denoiser call (B={B}, L={L})")
    t = time.time()
    with torch.no_grad():
        for _ in range(5):
            w(*args)
    print(f"torch CPU (reference scan) {1000*(time.time()-t)/5:.0f} ms per call")
except Exception as exc:
    import traceback
    traceback.print_exc()
    print("ONNX export FAILED:", type(exc).__name__, str(exc)[:300])
