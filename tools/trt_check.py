"""Does the TensorRT engine of the denoiser reproduce PyTorch over a full 10-step sample?

Two steps. Nothing here is a timing measurement.

1. Laptop (CPU, pure-PyTorch Mamba shim): record one full sampling run of the real model
   and check that this script's own sampling loop, driven by the exported ONNX graph,
   reproduces ``model.sample_motion``:

       python tools/trt_check.py make-pack --onnx results/onnx/denoiser_fixed_trt.onnx \
           --out results/onnx/trt_pack.npz

2. Jetson (inside the venv that has CUDA PyTorch), with the engine built by trtexec:

       python trt_check.py check --engine ~/onnx_test/denoiser_fp16.engine --pack ~/onnx_test/trt_pack.npz

   It reports (a) per sampler step, the engine's output against PyTorch's for the *same*
   input (teacher-forced), and (b) the final motion when the engine drives the whole loop
   (free-running, needs ``diffusers`` in the venv), i.e. how FP16 errors accumulate.

The pack holds one prompt at the engine's fixed length: start noise, text embedding,
timesteps, every denoiser input and output of the PyTorch run, the final sample, and the
scheduler configuration. Batch 2 = conditional + unconditional, as in the model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def run_loop(denoise, pack, torch, scales=None, denoisers=None):
    """The model's sampling loop (LightMotionGeneration.sample_motion, x0 prediction,
    classifier-free guidance) with ``denoise(x2, t2, text_emb) -> out2`` as the network.
    ``scales`` {step: guidance scale} and ``denoisers`` {step: network} override single
    sampler steps (0 = first); scale 1 uses the conditional prediction alone."""
    import diffusers
    cfg = json.loads(str(pack["scheduler_config"]))
    sched = getattr(diffusers, str(pack["scheduler_class"])).from_config(cfg)
    sched.set_timesteps(int(pack["step_num"]))
    g = float(pack["guidance_scale"])
    te = torch.from_numpy(pack["text_emb"])
    x = torch.from_numpy(pack["init"]).clone() * sched.init_noise_sigma
    for i, t in enumerate(sched.timesteps):
        g = float((scales or {}).get(i, pack["guidance_scale"]))
        out = (denoisers or {}).get(i, denoise)(x.repeat(2, 1, 1), t.repeat(2), te)
        cond, uncond = out.chunk(2)
        a = sched.alphas_cumprod[t]
        cond_eps = (x - a ** 0.5 * cond) / (1 - a) ** 0.5
        uncond_eps = (x - a ** 0.5 * uncond) / (1 - a) ** 0.5
        x = sched.step(uncond_eps + g * (cond_eps - uncond_eps), t, x).prev_sample.float()
    return x


class FixedUniPC:
    """The pack's sampler with its arithmetic precomputed (no scheduler object, no linear solve).

    With thresholding off, every UniPC step is linear in the scaled start noise ``x0`` and the
    guided noise predictions given so far, with coefficients that depend only on the fixed
    timestep schedule. They are measured once, in float64, by running the real scheduler on
    unit inputs, and then rewritten in terms of the guided *sample* predictions
    ``d_j = uncond_j + g_j * (cond_j - uncond_j)`` that the network returns:
        x_{k+1} = A[k + 1] * x0 + sum_{j <= k} G[k + 1, j] * d_j.
    In that form the coefficients are small and nothing cancels, so float32 sampling matches
    the scheduler to rounding; sampling is a few multiply-adds per step on the device holding x."""

    def __init__(self, pack):
        import diffusers
        import torch
        cfg = json.loads(str(pack["scheduler_config"]))
        if cfg.get("thresholding"):
            raise ValueError("thresholding makes the sampler nonlinear; use run_loop")
        n = int(pack["step_num"])

        def fresh():
            s = getattr(diffusers, str(pack["scheduler_class"])).from_config(cfg)
            s.set_timesteps(n)
            return s
        s = fresh()
        self.timesteps = s.timesteps.clone()
        self.init_sigma = float(s.init_noise_sigma)
        a = s.alphas_cumprod[self.timesteps].double().numpy()
        sa, s1 = np.sqrt(a), np.sqrt(1 - a)
        c = np.zeros((n, n + 1))                          # in the noise basis: x0, e_0 .. e_{n-1}
        for b in range(n + 1):
            s = fresh()
            x = torch.full((1, 1, 1), 1.0 if b == 0 else 0.0, dtype=torch.float64)   # (batch, frames, features)
            for k, t in enumerate(s.timesteps):
                e = torch.full((1, 1, 1), 1.0 if b == k + 1 else 0.0, dtype=torch.float64)
                x = s.step(e, t, x).prev_sample.double()
                c[k, b] = float(x.flatten()[0])
        if np.abs(np.triu(c[:, 2:])).max() > 0:            # step k may not use later predictions
            raise ValueError("the measured sampler is not causal")
        # e_j = (x_j - sa_j d_j) / s1_j with x_j = A[j] x0 + sum_i G[j, i] d_i: substitute, in float64
        A, G = np.zeros(n + 1), np.zeros((n + 1, n))
        A[0] = 1.0
        for k in range(n):
            A[k + 1] = c[k, 0]
            for j in range(k + 1):
                w = c[k, 1 + j] / s1[j]
                A[k + 1] += w * A[j]
                G[k + 1] += w * G[j]
                G[k + 1, j] -= w * sa[j]
        self.c, self.A, self.G = c, A, G

    def run(self, denoise, pack, torch, scales=None, denoisers=None, device=None):
        """Same interface and result as ``run_loop``."""
        dev = device or "cpu"
        te = torch.from_numpy(pack["text_emb"]).to(dev)
        x0 = torch.from_numpy(pack["init"]).to(dev) * self.init_sigma
        x, ds = x0, []
        for k, t in enumerate(self.timesteps):
            g = float((scales or {}).get(k, pack["guidance_scale"]))
            out = (denoisers or {}).get(k, denoise)(x.repeat(2, 1, 1), t.repeat(2).to(dev), te)
            cond, uncond = out.chunk(2)
            ds.append(uncond + g * (cond - uncond))
            x = float(self.A[k + 1]) * x0
            for j in range(k + 1):
                x = x + float(self.G[k + 1, j]) * ds[j]
        return x.float()


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def laptop_model():
    """The FP32 Light-T2M model on CPU (pure-PyTorch Mamba shim) and its denoiser."""
    s2m = Path(__file__).resolve().parents[1]
    lt2m = Path(os.environ.get("LIGHT_T2M_DIR", s2m / "vendor" / "light-t2m"))
    sys.path[:0] = [str(lt2m / "mamba"), str(lt2m), str(s2m)]
    os.environ["PROJECT_ROOT"] = str(lt2m)
    os.chdir(lt2m)
    import cpu_compat  # noqa: F401
    import hydra
    import torch
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(lt2m / "configs"), version_base="1.3"):
        cfg = compose(config_name="eval.yaml", overrides=[
            "data=hml3d_light_final", "model=light_final", "model.guidance_scale=4",
            "model.noise_scheduler.prediction_type=sample", "model.denoiser.stage_dim=256*4",
            f"model.evaluator.T2M_dir={(s2m / 'deps' / 't2m_guo').as_posix()}",
            "paths.output_dir=.", "paths.log_dir=.", "ckpt_path=unused",
            "hydra/job_logging=default", "hydra/hydra_logging=default"])
    model = hydra.utils.instantiate(cfg.model)
    model.load_state_dict(torch.load(s2m / "checkpoints" / "hml3d.ckpt", map_location="cpu",
                                     weights_only=False)["state_dict"], strict=False)
    model.eval()
    ema = getattr(model, "ema_denoiser", None)
    return model, (ema.model if ema is not None else model.denoiser)


def make_pack(args):
    onnx_path, out = args.onnx.resolve(), args.out.resolve()
    model, den = laptop_model()
    import torch
    L = args.frames
    calls, outs = [], []
    h1 = den.register_forward_pre_hook(lambda m, a: calls.append((a[0].clone(), a[2].clone(), a[3]["text_emb"].clone())))
    h2 = den.register_forward_hook(lambda m, a, o: outs.append(o.clone()))
    torch.manual_seed(args.seed)
    with torch.no_grad():
        final = model.sample_motion(torch.zeros(1, L, 263), torch.tensor([L]), [args.prompt])
    h1.remove()
    h2.remove()
    sched = model.sample_scheduler
    pack = dict(
        prompt=args.prompt, seed=args.seed, frames=L, step_num=int(model.hparams.step_num),
        guidance_scale=float(model.hparams.guidance_scale),
        scheduler_class=type(sched).__name__, scheduler_config=json.dumps(dict(sched.config)),
        init=(calls[0][0][:1] / sched.init_noise_sigma).numpy(), text_emb=calls[0][2].float().numpy(),
        timesteps=np.array([int(c[1][0]) for c in calls]),
        inputs=np.stack([c[0].numpy() for c in calls]), outputs=np.stack([o.numpy() for o in outs]),
        final=final.numpy())
    np.savez_compressed(out, **pack)
    print(f"recorded {len(calls)} denoiser calls, timesteps {pack['timesteps'].tolist()}, "
          f"scheduler {pack['scheduler_class']}; wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    # the standalone loop must reproduce the model's own sampler
    pk = np.load(out, allow_pickle=False)
    with torch.no_grad():
        mine = run_loop(lambda x, t, te: den(x, torch.ones(2, L, dtype=torch.bool), t,
                                             {"text_emb": te, "hidden": torch.zeros(2, 1, 512),
                                              "mask": torch.ones(2, 1, dtype=torch.bool)}), pk, torch)
    print(f"standalone loop with the PyTorch denoiser vs model.sample_motion: relative difference "
          f"{rel(mine.numpy(), pack['final']):.2e}")
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_den = lambda x, t, te: torch.from_numpy(sess.run(None, {"x": x.numpy(), "t": t.numpy().astype(np.int64),
                                                                "text_emb": te.numpy()})[0])
    tf = [rel(ort_den(torch.from_numpy(pk["inputs"][i]), torch.full((2,), int(pk["timesteps"][i])),
                      torch.from_numpy(pk["text_emb"])).numpy(), pk["outputs"][i]) for i in range(len(calls))]
    free = run_loop(ort_den, pk, torch)
    print(f"ONNX (onnxruntime, FP32): per-step relative difference max {max(tf):.2e}; "
          f"free-running final motion relative difference {rel(free.numpy(), pack['final']):.2e}")


def load_onnx(path, threads=0):
    """ONNX Runtime on the CPU (FP32 or a QDQ INT8 graph from ``ort_int8.py``); returns
    ``denoise(x, t, text_emb) -> out`` with the same interface as ``load_engine``."""
    import onnxruntime as ort
    import torch
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    sess = ort.InferenceSession(os.path.expanduser(str(path)), so, providers=["CPUExecutionProvider"])

    def denoise(x, t, te):
        feed = {"x": x.cpu().numpy().astype(np.float32), "t": t.cpu().numpy().astype(np.int64),
                "text_emb": te.cpu().numpy().astype(np.float32)}
        return torch.from_numpy(sess.run(None, feed)[0]).float()

    denoise.session = sess
    return denoise


def load_engine(path, keep_on_gpu=False, fast_io=False):
    """Deserialize a TensorRT engine; returns ``denoise(x, t, text_emb) -> out`` (float32, on
    the CPU, or left on the GPU with ``keep_on_gpu`` for timing loops). ``fast_io`` binds
    pre-allocated input buffers once and runs the engine on its own CUDA stream (for timing;
    the outputs are the same). An .onnx file runs through ONNX Runtime on the CPU instead
    (``load_onnx``)."""
    if str(path).endswith(".onnx"):
        return load_onnx(path)
    import torch
    try:
        import tensorrt as trt
    except ImportError:                                   # JetPack installs it for the system Python
        sys.path.append("/usr/lib/python3.10/dist-packages")
        import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    with open(os.path.expanduser(str(path)), "rb") as fh:
        engine = trt.Runtime(logger).deserialize_cuda_engine(fh.read())
    ctx = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    to_torch = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16,
                trt.DataType.INT32: torch.int32, trt.DataType.INT64: torch.int64}
    dtypes = {n: to_torch[engine.get_tensor_dtype(n)] for n in names}
    shapes = {n: tuple(engine.get_tensor_shape(n)) for n in names}
    out_name = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
    print("TensorRT", trt.__version__, "| engine tensors:", {n: (shapes[n], str(dtypes[n])) for n in names})
    dev = torch.device("cuda")
    out_buf = torch.empty(shapes[out_name], dtype=dtypes[out_name], device=dev)

    def denoise(x, t, te):
        feed = {"x": x, "t": t, "text_emb": te}
        bufs = {n: feed[n].to(dev, dtypes[n]).contiguous() for n in names if n != out_name}
        for n, b in bufs.items():
            if tuple(b.shape) != shapes[n]:
                raise SystemExit(f"input {n} has shape {tuple(b.shape)}, the engine expects {shapes[n]}")
            ctx.set_tensor_address(n, b.data_ptr())
        ctx.set_tensor_address(out_name, out_buf.data_ptr())
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise SystemExit("TensorRT execution failed")
        torch.cuda.synchronize()
        return out_buf.float().clone() if keep_on_gpu else out_buf.float().cpu().clone()

    if fast_io:
        in_bufs = {n: torch.empty(shapes[n], dtype=dtypes[n], device=dev) for n in names if n != out_name}
        for n, b in in_bufs.items():
            ctx.set_tensor_address(n, b.data_ptr())
        ctx.set_tensor_address(out_name, out_buf.data_ptr())
        stream = torch.cuda.Stream()

        def denoise(x, t, te):                            # noqa: F811
            for n, v in (("x", x), ("t", t), ("text_emb", te)):
                in_bufs[n].copy_(v)                       # converts device and dtype; raises on a wrong shape
            torch.cuda.current_stream().synchronize()     # inputs written before the engine reads them
            if not ctx.execute_async_v3(stream.cuda_stream):
                raise SystemExit("TensorRT execution failed")
            stream.synchronize()
            return out_buf.float().clone() if keep_on_gpu else out_buf.float().cpu().clone()

        denoise.buffers = (in_bufs, stream)
    denoise.engine, denoise.context = engine, ctx          # keep them alive with the closure
    return denoise


def check(args):
    import torch
    pk = np.load(os.path.expanduser(str(args.pack)), allow_pickle=False)
    denoise = load_engine(args.engine)

    te = torch.from_numpy(pk["text_emb"])
    print("teacher-forced (same input as PyTorch at every step): relative output difference")
    worst = 0.0
    for i, t in enumerate(pk["timesteps"]):
        o = denoise(torch.from_numpy(pk["inputs"][i]), torch.full((2,), int(t)), te).numpy()
        r = rel(o, pk["outputs"][i])
        worst = max(worst, r)
        print(f"  step {i} (t = {int(t)}): {r:.3e}   max abs {float(np.abs(o - pk['outputs'][i]).max()):.3e}"
              f"   finite: {bool(np.isfinite(o).all())}")
    try:
        final = run_loop(denoise, pk, torch).numpy()
    except ImportError:
        print("free-running check skipped: diffusers is not installed in this environment "
              "(pip install diffusers inside the venv, then rerun)")
        final = None
    if final is not None:
        d = final - pk["final"]
        print(f"free-running (engine drives all {int(pk['step_num'])} steps): final motion relative difference "
              f"{rel(final, pk['final']):.3e}, max abs {float(np.abs(d).max()):.3e} "
              f"(normalised feature units; output range {float(pk['final'].min()):.2f}..{float(pk['final'].max()):.2f})")
    print(f"worst teacher-forced step: {worst:.3e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make-pack")
    a.add_argument("--onnx", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--frames", type=int, default=196)
    a.add_argument("--prompt", default="a person walks forward, turns around and walks back")
    a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("check")
    b.add_argument("--engine", required=True)
    b.add_argument("--pack", required=True)
    args = ap.parse_args()
    make_pack(args) if args.cmd == "make-pack" else check(args)
