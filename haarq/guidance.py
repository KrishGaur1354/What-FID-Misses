"""Per-step classifier-free-guidance scale, set from outside the model.

Light-T2M's ``sample_motion`` reads ``self.hparams.guidance_scale`` at every sampler
step, after the denoiser call of that step. A forward pre-hook on the denoiser therefore
sees the timestep first and can set the scale used for the same step, with no change to
the model's code. Scale 1 means "guidance off": the conditional prediction alone.

Used for the test of DSAQuant's explanation (arXiv:2609.04031): in late steps the
conditional and unconditional predictions converge, so guidance mostly multiplies the
difference of their quantization errors.
"""
from __future__ import annotations

import contextlib
from typing import Dict


def parse_guidance_spec(spec: str) -> Dict[int, float]:
    """``"9:1"`` or ``"8-9:1.0"`` or ``"0-4:4,9:1"`` -> {step index: scale}."""
    out = {}
    for part in spec.split(","):
        steps, scale = part.split(":")
        a, _, b = steps.partition("-")
        for s in range(int(a), int(b or a) + 1):
            out[s] = float(scale)
    return out


@contextlib.contextmanager
def guidance_schedule(model, net, schedule: Dict[int, float]):
    """While active, sampler step ``i`` (0 = first, noisiest) uses ``schedule[i]`` as the
    guidance scale and every other step the model's own scale. ``net`` is the denoiser
    that ``sample_motion`` calls (the EMA copy if the model has one)."""
    base = float(model.hparams.guidance_scale)
    steps = [int(t) for t in model.sample_scheduler.timesteps]
    unknown = [s for s in schedule if not 0 <= s < len(steps)]
    if unknown:
        raise ValueError(f"guidance steps {unknown} outside the sampler's {len(steps)} steps")

    def hook(module, args):
        t = args[2]                                       # denoiser(motion, mask, timestep, text)
        model.hparams.guidance_scale = schedule.get(steps.index(int(t.reshape(-1)[0])), base)

    handle = net.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()
        model.hparams.guidance_scale = base
