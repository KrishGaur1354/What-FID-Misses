"""CPU compatibility shim for running Light-T2M's Mamba on a machine with no CUDA.

Import this module *before* anything imports `mamba_ssm`. It:
  1. registers empty fake `selective_scan_cuda` / `causal_conv1d_cuda` modules so
     the unguarded `import selective_scan_cuda` in selective_scan_interface.py
     succeeds (we never call the CUDA path);
  2. injects a pure-PyTorch replacement for `mamba_ssm.ops.triton.layer_norm`
     (RMSNorm + layer_norm_fn + rms_norm_fn) so no Triton/GPU is needed;
  3. after importing mamba_ssm, routes `selective_scan_fn` -> `selective_scan_ref`
     (the reference pure-PyTorch scan) so the manual Mamba path runs on CPU.

It is intentionally slow but correct: good enough to validate the real Light-T2M
weights locally and to generate clips when no GPU is available.
"""
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


def _install_fake_cuda_modules():
    for name in ("selective_scan_cuda", "causal_conv1d_cuda",
                 "selective_scan_cuda_oflex"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)


def _rms_norm(x, weight, eps):
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * weight.float()).to(dt)


def _layer_norm(x, weight, bias, eps):
    dt = x.dtype
    out = F.layer_norm(x.float(), (weight.shape[0],), weight.float(),   # static: ONNX-exportable
                       bias.float() if bias is not None else None, eps)
    return out.to(dt)


def _make_layer_norm_module():
    mod = types.ModuleType("mamba_ssm.ops.triton.layer_norm")

    class RMSNorm(nn.Module):
        def __init__(self, hidden_size, eps=1e-5, **kwargs):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.bias = None  # RMSNorm has no bias; blocks still read .bias

        def forward(self, x):
            return _rms_norm(x, self.weight, self.eps)

    def layer_norm_fn(x, weight, bias, residual=None, eps=1e-5, prenorm=False,
                      residual_in_fp32=False, is_rms_norm=False, **kwargs):
        # fused add + (RMS|Layer)Norm, matching the mamba_ssm Triton API surface
        if residual is not None:
            x = x + residual
        residual_out = x.to(torch.float32) if residual_in_fp32 else x
        if is_rms_norm:
            out = _rms_norm(x, weight, eps)
        else:
            out = _layer_norm(x, weight, bias, eps)
        return (out, residual_out) if prenorm else out

    def rms_norm_fn(x, weight, bias=None, residual=None, eps=1e-5, prenorm=False,
                    residual_in_fp32=False, **kwargs):
        return layer_norm_fn(x, weight, bias, residual=residual, eps=eps,
                             prenorm=prenorm, residual_in_fp32=residual_in_fp32,
                             is_rms_norm=True, **kwargs)

    mod.RMSNorm = RMSNorm
    mod.layer_norm_fn = layer_norm_fn
    mod.rms_norm_fn = rms_norm_fn
    return mod


def _install_triton_shims():
    # ensure parent packages resolve without importing real triton
    if "mamba_ssm.ops.triton" not in sys.modules:
        pkg = types.ModuleType("mamba_ssm.ops.triton")
        pkg.__path__ = []
        sys.modules["mamba_ssm.ops.triton"] = pkg
    sys.modules["mamba_ssm.ops.triton.layer_norm"] = _make_layer_norm_module()
    ssu = types.ModuleType("mamba_ssm.ops.triton.selective_state_update")
    ssu.selective_state_update = None
    sys.modules["mamba_ssm.ops.triton.selective_state_update"] = ssu


def _route_scan_to_reference():
    import mamba_ssm.ops.selective_scan_interface as ssi
    ref = ssi.selective_scan_ref
    ssi.selective_scan_fn = ref
    import mamba_ssm.modules.mamba_simple as ms
    ms.selective_scan_fn = ref          # forward() reads the module global
    ms.mamba_inner_fn = None            # force the manual (non-fused) path


def install():
    _install_fake_cuda_modules()
    _install_triton_shims()
    import mamba_ssm  # noqa: F401  (triggers module load with shims in place)
    _route_scan_to_reference()
    return True


# install on import
install()
