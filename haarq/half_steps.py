"""Run the denoiser in half precision on chosen sampler steps (a model of an FP16 engine).

Two emulations, both applied from outside the model:

    autocast   ``torch.autocast(float16)`` around the denoiser call. Linear / convolution /
               matmul run in half precision; PyTorch keeps normalisation, exp, softplus,
               cumulative sums and similar operations in single precision.
    half       a half-precision copy of the denoiser (weights and arithmetic in FP16,
               including normalisation and the state-space scan where the code allows);
               inputs of every weighted module are cast to the weight's precision.

Neither is TensorRT: check an emulation against outputs of the real FP16 engine before
relying on it (``tools/jetson_gen.py run-torch`` + ``score``).

``ActQuantizer.fp16_steps`` only rounds layer *inputs* to half precision; that turned
out to understate what FP16 arithmetic costs (the authors' research log 2026-10-08g).
"""
from __future__ import annotations

import contextlib
import copy

import torch

MODES = ("autocast", "half")


def _cast_inputs(module, args):
    w = getattr(module, "weight", None)
    if w is None or not torch.is_tensor(w) or not w.is_floating_point():
        return None
    return tuple(a.to(w.dtype) if torch.is_tensor(a) and a.is_floating_point() and a.dtype != w.dtype else a
                 for a in args)


def half_copy(net):
    """Half-precision deep copy of ``net``; weighted modules cast their inputs to FP16.
    Hooks already installed on ``net`` are not carried over."""
    h = copy.deepcopy(net)
    for m in h.modules():
        m._forward_pre_hooks.clear()
        m._forward_hooks.clear()
    h = h.half()
    for m in h.modules():
        if torch.is_tensor(getattr(m, "weight", None)):
            m.register_forward_pre_hook(_cast_inputs)
    return h


def _to_half(x):
    if torch.is_tensor(x):
        return x.half() if x.is_floating_point() else x
    if isinstance(x, dict):
        return {k: _to_half(v) for k, v in x.items()}
    return x


def run_half(net, mode, half_net, *args):
    """One denoiser call in half precision; returns single precision."""
    if mode == "autocast":
        with torch.autocast(device_type=args[0].device.type, dtype=torch.float16):
            return net(*args).float()
    return half_net(*[_to_half(a) for a in args]).float()


@contextlib.contextmanager
def half_precision_steps(model, net, steps, mode: str = "autocast"):
    """While active, the denoiser calls of sampler steps ``steps`` (0 = first) run in half
    precision. ``net`` is the denoiser ``sample_motion`` calls. With ``mode="half"`` the
    half copy is made at the first half-precision call, from the state ``net`` has then
    (e.g. Mamba's module path switched on); hooks installed on ``net`` are not copied."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    order = [int(t) for t in model.sample_scheduler.timesteps]
    steps = set(steps)
    unknown = [s for s in steps if not 0 <= s < len(order)]
    if unknown:
        raise ValueError(f"steps {unknown} outside the sampler's {len(order)} steps")
    cache = {}
    original = net.forward

    def forward(motion, mask, timestep, text):
        if order.index(int(timestep.reshape(-1)[0])) not in steps:
            return original(motion, mask, timestep, text)
        if mode == "autocast":
            with torch.autocast(device_type=motion.device.type, dtype=torch.float16):
                return original(motion, mask, timestep, text).float()
        if "net" not in cache:
            del net.forward                               # copy the module without this wrapper
            cache["net"] = half_copy(net)
            net.forward = forward
        return cache["net"](_to_half(motion), mask, timestep, _to_half(text)).float()

    net.forward = forward
    try:
        yield
    finally:
        del net.forward                                   # back to the class method
