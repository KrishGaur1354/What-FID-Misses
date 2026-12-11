"""The precomputed sampler (trt_check.FixedUniPC) must reproduce the diffusers UniPC loop."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import trt_check  # noqa: E402

# Light-T2M's sampler settings (the scheduler config stored in the Jetson packs)
CFG = {"num_train_timesteps": 1000, "beta_start": 0.0001, "beta_end": 0.02, "beta_schedule": "linear",
       "solver_order": 2, "prediction_type": "epsilon", "thresholding": False, "predict_x0": True,
       "solver_type": "bh2", "lower_order_final": True, "disable_corrector": [], "use_karras_sigmas": False,
       "timestep_spacing": "linspace", "steps_offset": 0, "final_sigmas_type": "zero"}


def pack(frames=12, feat=7, seed=0):
    rng = np.random.default_rng(seed)
    return {"scheduler_config": json.dumps(CFG), "scheduler_class": "UniPCMultistepScheduler", "step_num": 10,
            "guidance_scale": 4.0, "text_emb": rng.standard_normal((2, 16)).astype(np.float32),
            "init": rng.standard_normal((1, frames, feat)).astype(np.float32)}


def fake_net(feat):
    w = torch.randn(feat, feat, generator=torch.Generator().manual_seed(1)) / feat ** 0.5
    return lambda x, t, te: torch.tanh(x @ w) * (1 + t.float().view(-1, 1, 1) / 1000) + te[:, :feat].view(-1, 1, feat)


@pytest.mark.parametrize("scales", [None, {9: 1.0}, {8: 1.0, 9: 1.0}])
def test_matches_diffusers(scales):
    pk = pack()
    net = fake_net(7)
    ref = trt_check.run_loop(net, pk, torch, scales).numpy()
    new = trt_check.FixedUniPC(pk).run(net, pk, torch, scales).numpy()
    assert np.abs(new - ref).max() <= 1e-5 * max(1.0, np.abs(ref).max())


def test_last_step_returns_the_guided_prediction():
    fx = trt_check.FixedUniPC(pack())
    assert abs(fx.A[-1]) < 1e-6
    assert np.allclose(fx.G[-1], np.eye(10)[-1], atol=1e-6)   # x_out = uncond_9 + g * (cond_9 - uncond_9)


def test_rejects_thresholding():
    pk = pack()
    pk["scheduler_config"] = json.dumps({**CFG, "thresholding": True})
    with pytest.raises(ValueError):
        trt_check.FixedUniPC(pk)
