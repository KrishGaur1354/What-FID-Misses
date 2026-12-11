"""Layer sensitivity scores that need gradients (Phase C1 baselines).

``grad_scores`` is a DA-PTQ-style score (arXiv:2604.11572, sec. 3.4, adapted): with every
layer quantized, the gradient magnitude of a calibration loss with respect to each
layer's weight, averaged over calibration steps. DA-PTQ weights its loss by a robot's
drift Jacobian; here two losses are scored:

* ``output``: mean squared difference between the quantized and the full-precision
  denoiser output (the plain reconstruction loss);
* ``bone``: variance over time of the 21 bone lengths of the predicted motion, the
  biomechanical counterpart of DA-PTQ's drift term.

For each loss the function returns ``grad`` (mean |dL/dW|, DA-PTQ's score) and ``taylor``
(sum |dL/dW * (W_q - W)|, the first-order loss change attributed to the layer).
Calibration inputs are denoiser calls recorded while the model's own sampler runs on
train captions (``capture_calls``).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import torch

from .ptq import quant_maxabs


def capture_calls(model, denoiser, batches, n_batches: int = 1, max_clips: int = 32) -> List[tuple]:
    """Positional arguments of every denoiser call during sampling of ``n_batches``."""
    calls = []
    hook = denoiser.register_forward_pre_hook(
        lambda m, a: calls.append(tuple({k: v.detach().clone() for k, v in x.items()} if isinstance(x, dict)
                                        else x.detach().clone() for x in a)))
    try:
        with torch.no_grad():
            for b, batch in enumerate(batches):
                if b >= n_batches:
                    break
                n = min(max_clips, len(batch["text"]))
                length = batch["motion_len"][:n].to(model.device)
                motion = batch["motion"][:n, :int(length.max())].to(model.device)
                model.sample_motion(motion, length, list(batch["text"][:n]))
    finally:
        hook.remove()
    return calls


def bone_variance_loss(out: torch.Tensor, mask: torch.Tensor, to_joints: Callable, edges) -> torch.Tensor:
    """Mean over clips and bones of the variance over valid frames of each bone length."""
    j = to_joints(out)                                             # (B, T, 22, 3)
    par = torch.tensor([p for p, _ in edges], device=j.device)
    chi = torch.tensor([c for _, c in edges], device=j.device)
    length = (j[:, :, chi] - j[:, :, par]).norm(dim=-1)           # (B, T, 21)
    w = mask.to(length.dtype).unsqueeze(-1)
    n = w.sum(dim=1).clamp_min(1.0)
    mean = (length * w).sum(dim=1) / n
    return ((((length - mean.unsqueeze(1)) ** 2) * w).sum(dim=1) / n).mean()


def grad_scores(denoiser, calls: List[tuple], keys: List[str], bits: int = 4, prefix: str = "denoiser.",
                to_joints: Optional[Callable] = None, edges=None) -> Dict[str, dict]:
    """Per state_dict key: {"output": {"grad", "taylor"}, "bone": {...}} (see module docs).
    The denoiser's weights are restored before returning."""
    params = {prefix + n: p for n, p in denoiser.named_parameters()}
    missing = [k for k in keys if k not in params]
    if missing:
        raise KeyError(f"not parameters of the denoiser: {missing[:3]}")
    losses = ["output"] + (["bone"] if to_joints is not None else [])
    acc = {k: {l: {"grad": 0.0, "taylor": 0.0} for l in losses} for k in keys}
    was_grad = {k: params[k].requires_grad for k in keys}
    fp = {k: params[k].detach().clone() for k in keys}
    with torch.no_grad():
        refs = [denoiser(*c) for c in calls]
        delta = {}
        for k in keys:
            q = quant_maxabs(fp[k].float(), bits).to(fp[k].dtype)
            delta[k] = q - fp[k]
            params[k].copy_(q)
    try:
        for k in keys:
            params[k].requires_grad_(True)
        for c, ref in zip(calls, refs):
            mask = c[1]
            for name in losses:
                denoiser.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    out = denoiser(*c)
                    if name == "output":
                        loss = ((out - ref)[mask] ** 2).mean()
                    else:
                        loss = bone_variance_loss(out, mask, to_joints, edges)
                    loss.backward()
                for k in keys:
                    g = params[k].grad
                    if g is not None:
                        acc[k][name]["grad"] += float(g.abs().mean()) / len(calls)
                        acc[k][name]["taylor"] += float((g * delta[k]).abs().sum()) / len(calls)
    finally:
        denoiser.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k in keys:
                params[k].copy_(fp[k])
                params[k].requires_grad_(was_grad[k])
    return acc
