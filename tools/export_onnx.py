"""Export the Light-T2M denoiser to ONNX at a fixed length, for a TensorRT compatibility
check on the Jetson (Phase J). Runs on a laptop CPU with the pure-PyTorch Mamba shim.

    python tools/export_onnx.py --frames 196 --out denoiser_fixed.onnx

The graph takes one clip's sampler call: batch 2 (conditional + unconditional), ``frames``
frames, no padding (the mask is a constant of ones inside the graph), inputs ``x``
(2, frames, 263) float32, ``t`` (2,) int64, ``text_emb`` (2, 512) float32. The selective
scan is unrolled into plain operators. The export is checked against PyTorch with
onnxruntime. A compatibility artefact, not a deployment: FP32 weights, fixed length.
"""
import argparse
import os
import sys
import time
from pathlib import Path

S2M = Path(__file__).resolve().parents[1]
LT2M = Path(os.environ.get("LIGHT_T2M_DIR", S2M / "vendor" / "light-t2m"))
sys.path[:0] = [str(LT2M / "mamba"), str(LT2M), str(S2M)]
os.environ["PROJECT_ROOT"] = str(LT2M)

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--frames", type=int, default=196)
ap.add_argument("--out", type=Path, default=Path("denoiser_fixed.onnx"))
ap.add_argument("--ckpt", type=Path, default=S2M / "checkpoints" / "hml3d.ckpt")
ap.add_argument("--opset", type=int, default=17)
ap.add_argument("--scan", default="ref", choices=["ref", "lean", "chunked"],
                help="selective scan in the graph: mamba_ssm's reference loop, or an exact export-friendly "
                     "form from haarq.scan_export (fewer, larger operators; for CPU boards)")
ap.add_argument("--chunk", type=int, default=10, help="chunk length for --scan chunked")
args = ap.parse_args()
out = args.out.resolve()
os.chdir(LT2M)
import cpu_compat  # noqa: F401,E402  (CPU shims, before mamba is imported)

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

torch.manual_seed(0)
with initialize_config_dir(config_dir=str(LT2M / "configs"), version_base="1.3"):
    cfg = compose(config_name="eval.yaml", overrides=[
        "data=hml3d_light_final", "model=light_final", "model.guidance_scale=4",
        "model.noise_scheduler.prediction_type=sample", "model.denoiser.stage_dim=256*4",
        f"model.evaluator.T2M_dir={(S2M / 'deps' / 't2m_guo').as_posix()}",
        "paths.output_dir=.", "paths.log_dir=.", "ckpt_path=unused",
        "hydra/job_logging=default", "hydra/hydra_logging=default"])
model = hydra.utils.instantiate(cfg.model)
model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"], strict=False)
model.eval()
ema = getattr(model, "ema_denoiser", None)
den = ema.model if ema is not None else model.denoiser
L = args.frames


class Fixed(torch.nn.Module):
    """Denoiser with a constant all-valid mask and only the text input it uses."""

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.register_buffer("mask", torch.ones(2, L, dtype=torch.bool))
        self.register_buffer("hidden", torch.zeros(2, 1, 512))
        self.register_buffer("tmask", torch.ones(2, 1, dtype=torch.bool))

    def forward(self, x, t, text_emb):
        return self.d(x, self.mask, t, {"text_emb": text_emb, "hidden": self.hidden, "mask": self.tmask})


w = Fixed(den).eval()
with torch.no_grad():
    te = model.text_encoder(["a person walks forward", ""], "cpu")["text_emb"].float()
    inputs = (torch.randn(2, L, 263), torch.tensor([500, 500]), te)
    ref = w(*inputs)
if args.scan != "ref":
    import functools
    import mamba_ssm.modules.mamba_simple as ms
    from haarq.scan_export import SCANS
    fn = SCANS[args.scan]
    ms.selective_scan_fn = functools.partial(fn, chunk=args.chunk) if args.scan == "chunked" else fn
    with torch.no_grad():
        new = w(*inputs)
    print(f"scan {args.scan}: PyTorch output against the reference scan, max abs difference "
          f"{float((new - ref).abs().max()):.2e} (output range {float(ref.min()):.2f} .. {float(ref.max()):.2f})")
    ref = new
    # the denoiser must not depend on the text fields replaced by constants
    full = model.text_encoder(["a person walks forward", ""], "cpu")
    same = den(inputs[0], w.mask, inputs[1], full)
print("constant text fields change the output by", float((same - ref).abs().max()))

t0 = time.time()
torch.onnx.export(w, inputs, str(out), opset_version=args.opset, do_constant_folding=True,
                  input_names=["x", "t", "text_emb"], output_names=["out"])
import onnx  # noqa: E402

m = onnx.load(str(out))
onnx.checker.check_model(m)
ops = {}
for n in m.graph.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
print(f"exported {out} in {time.time() - t0:.0f}s: {len(m.graph.node)} nodes, {out.stat().st_size / 1e6:.1f} MB, opset {args.opset}")
print("operators:", dict(sorted(ops.items(), key=lambda kv: -kv[1])))
risky = [o for o in ("NonZero", "GatherND", "ScatterND", "Loop", "Scan", "If", "Where", "Einsum", "Range") if o in ops]
print("operators worth watching in TensorRT:", {o: ops[o] for o in risky})
for i in m.graph.input:
    print("input", i.name, [d.dim_value for d in i.type.tensor_type.shape.dim], i.type.tensor_type.elem_type)

import onnxruntime as ort  # noqa: E402

sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
feed = {i.name: a.numpy() for i, a in zip(sess.get_inputs(), inputs)}
got = sess.run(None, feed)[0]
print("onnxruntime vs PyTorch, max abs difference:", float(np.abs(got - ref.numpy()).max()),
      "| output range", float(ref.min()), float(ref.max()))

# ---- TensorRT-friendly copy -----------------------------------------------------------
# 1. constant folding (onnxruntime, basic level) removes the NonZero ops left by the mask;
# 2. TensorRT 10.3's parser rejects ScatterND nodes that carry a `reduction` attribute,
#    even with the default value "none": drop the attribute where it is "none".
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
folded = out.with_name(out.stem + "_folded.onnx")
so.optimized_model_filepath = str(folded)
ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])
m = onnx.load(str(folded))
stripped = 0
for n in m.graph.node:
    if n.op_type == "ScatterND":
        for a in list(n.attribute):
            if a.name == "reduction":
                if a.s.decode() != "none":
                    raise SystemExit(f"ScatterND {n.name} uses reduction={a.s.decode()}: cannot strip")
                n.attribute.remove(a)
                stripped += 1
onnx.checker.check_model(m)
trt = out.with_name(out.stem + "_trt.onnx")
onnx.save(m, str(trt))
ops = {}
for n in m.graph.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
got2 = ort.InferenceSession(str(trt), providers=["CPUExecutionProvider"]).run(None, feed)[0]
print(f"wrote {trt}: {len(m.graph.node)} nodes, {stripped} ScatterND 'reduction' attributes removed")
print("operators:", dict(sorted(ops.items(), key=lambda kv: -kv[1])))
print("TensorRT copy vs PyTorch, max abs difference:", float(np.abs(got2 - ref.numpy()).max()))
