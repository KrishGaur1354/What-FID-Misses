import types

import pytest
import torch

from haarq.guidance import guidance_schedule, parse_guidance_spec


def test_parse_guidance_spec():
    assert parse_guidance_spec("9:1") == {9: 1.0}
    assert parse_guidance_spec("8-9:1.5") == {8: 1.5, 9: 1.5}
    assert parse_guidance_spec("0-1:4,9:1") == {0: 4.0, 1: 4.0, 9: 1.0}


class _Model:
    """Mimics the part of Light-T2M's sample_motion that reads the guidance scale."""

    def __init__(self):
        self.hparams = types.SimpleNamespace(guidance_scale=4.0)
        self.sample_scheduler = types.SimpleNamespace(timesteps=torch.tensor([999, 500, 100]))
        self.net = torch.nn.Identity()
        self.used = []

    def sample(self):
        self.used = []
        for t in self.sample_scheduler.timesteps:
            self.net.forward_calls = None
            self.net(torch.zeros(2, 3), None, t.repeat(2), {})
            self.used.append(self.hparams.guidance_scale)   # read after the denoiser call


class _Net(torch.nn.Module):
    def forward(self, motion, mask, timestep, text):
        return motion


def test_schedule_applies_per_step_and_restores():
    m = _Model()
    m.net = _Net()
    with guidance_schedule(m, m.net, {2: 1.0}):
        m.sample()
        assert m.used == [4.0, 4.0, 1.0]
        m.sample()                                         # a second sample starts from the base scale again
        assert m.used == [4.0, 4.0, 1.0]
    assert m.hparams.guidance_scale == 4.0
    m.sample()
    assert m.used == [4.0, 4.0, 4.0]


def test_schedule_rejects_unknown_step():
    m = _Model()
    m.net = _Net()
    with pytest.raises(ValueError):
        with guidance_schedule(m, m.net, {3: 1.0}):
            pass
