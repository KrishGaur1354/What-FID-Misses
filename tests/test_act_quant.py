"""Activation fake-quant hooks (Phase B3) on a toy net with Mamba's call pattern."""
import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from haarq import act_quant as aq
from haarq.ptq_calib import slow_path
from test_ptq_calib import BypassMamba

N_STEPS = 4


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(6, 8)
        self.norm = nn.LayerNorm(8)
        self.mixer = BypassMamba(d=8, d_inner=16)
        self.out = nn.Linear(8, 6)

    def forward(self, x, t):
        return self.out(self.mixer(self.norm(self.inp(x * (1.0 + t)))))


def sample(net, x):
    """A stand-in sampler: N_STEPS denoiser calls whose input scale shrinks per step."""
    for t in range(N_STEPS):
        x = 0.5 * x + 0.5 * net(x, float(N_STEPS - t))
    return x


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    net = Net().double().eval()
    xs = [torch.randn(4, 9, 6, dtype=torch.float64) for _ in range(6)]
    cal = aq.ActCalibrator(net, "denoiser.")
    with torch.no_grad(), slow_path(net), cal:
        for x in xs:
            cal.new_sample()
            sample(net, x)
    return net, xs, cal


def test_points_and_what_stays_fp(setup):
    net, _, cal = setup
    keys = [k for k, _ in cal.points]
    assert keys == ["denoiser.inp.weight", "denoiser.mixer.in_proj.weight",
                    "denoiser.mixer.x_proj.weight", "denoiser.mixer.out_proj.weight",
                    "denoiser.out.weight"]
    assert cal.skipped == ["denoiser.mixer.conv1d.weight", "denoiser.mixer.dt_proj.weight"]
    assert aq.fp_modules(net) == ["norm: LayerNorm"]


def test_calibration_is_per_step(setup):
    _, xs, cal = setup
    stats = cal.result()
    assert set(cal.steps_per_sample) == {N_STEPS} and cal.n_steps == N_STEPS
    s = stats["denoiser.inp.weight"]
    assert s["calls"] == [len(xs)] * N_STEPS
    assert s["max"][0] > s["max"][-1]                     # the first step sees the largest inputs
    assert all(a <= b <= c for a, b, c in zip(s["hi999"], s["hi9999"], s["max"]))
    lo, hi = aq.ranges_for(s, "minmax")
    assert len(set(hi)) == 1 and hi[0] == max(s["max"])    # static: envelope over steps
    lo_s, hi_s = aq.ranges_for(s, "pct_step")
    assert hi_s == [max(v, 0.0) for v in s["hi9999"]] and all(v <= 0 for v in lo_s)


def test_fake_quant_levels_and_zero():
    x = torch.linspace(-1.0, 3.0, 1001, dtype=torch.float64)
    q = aq.fake_quant(x, -1.0, 3.0, 8)
    assert q.unique().numel() <= 256 and float((q - x).abs().max()) <= 4.0 / 255 / 2 + 1e-12
    assert float(aq.fake_quant(torch.zeros(3), -0.37, 2.9, 8).abs().max()) == 0.0   # zero is exact
    assert float(aq.fake_quant(torch.tensor([9.0]), -1.0, 3.0, 8)) == pytest.approx(3.0, abs=4 / 255)


@pytest.mark.parametrize("mode", aq.MODES)
def test_hooks_quantize_and_remove_cleanly(setup, mode):
    net, xs, cal = setup
    stats = cal.result()
    with torch.no_grad(), slow_path(net):
        ref = sample(net, xs[0])
        err = {}
        for bits in (4, 8, 16):
            q = aq.ActQuantizer(net, stats, mode, bits)
            err[bits] = float((sample(net, xs[0]) - ref).norm() / ref.norm())
            assert q.calls == N_STEPS and not q.missing
            q.remove()
        assert torch.equal(sample(net, xs[0]), ref)       # floating-point model is back
    assert err[4] > err[8] > err[16] > 0
    if mode.startswith("minmax"):                      # percentile modes also clip
        assert err[16] < 1e-3


def test_skip_regex_keeps_points_fp(setup):
    net, xs, cal = setup
    q = aq.ActQuantizer(net, cal.result(), "pct", 8, skip="out_proj")
    assert "denoiser.mixer.out_proj.weight" in q.skipped and len(q.keys) == 4
    q.remove()


def test_mac_accounting(setup):
    net, xs, cal = setup
    macs = aq.mac_counts(net, cal)
    tokens = len(xs) * N_STEPS * 4 * 9                       # samples x steps x batch x length
    sd = net.state_dict()
    assert macs["denoiser.inp.weight"] == tokens * sd["inp.weight"].numel()
    assert macs["denoiser.mixer.conv1d.weight"] == tokens * sd["mixer.conv1d.weight"].numel()
    assert macs["denoiser.mixer.dt_proj.weight"] == tokens * sd["mixer.dt_proj.weight"].numel()
    base = aq.fp_mac_fraction(macs, cal.skipped)
    q = aq.ActQuantizer(net, cal.result(), "pct", 8, skip="out_proj")
    more = aq.fp_mac_fraction(macs, q.skipped)
    q.remove()
    assert 0 < base < more < 1
    assert more - base == pytest.approx(macs["denoiser.mixer.out_proj.weight"] / sum(macs.values()))


def test_stats_roundtrip(setup, tmp_path):
    _, _, cal = setup
    aq.save_act_stats(tmp_path / "a.json", cal.result(), {"split": "train", "n_steps": N_STEPS})
    stats, meta = aq.load_act_stats(tmp_path / "a.json")
    assert meta["split"] == "train" and stats == cal.result()
