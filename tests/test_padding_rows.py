"""Padding mask of the calibration collectors (haarq.padding_rows) on a toy with Light-T2M's
layout: frame layers, patches, and a causal scan over [patches flipped, patches]."""
import os
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from haarq.act_quant import ActCalibrator
from haarq.padding_rows import PaddingRows
from haarq.ptq_calib import StatsCollector, slow_path
from test_ptq_calib import BypassMamba

PATCH = 4


class ScanMamba(BypassMamba):
    """BypassMamba plus a causal recurrence, so state crosses from early to late positions
    as in the selective scan."""

    def forward(self, h):
        if self.use_fast_path:
            raise RuntimeError("fast path: modules are bypassed")
        L = h.shape[1]
        xz = h @ self.in_proj.weight.t() + self.in_proj.bias
        x = F.conv1d(xz.transpose(1, 2), self.conv1d.weight, self.conv1d.bias, padding=3,
                     groups=xz.shape[-1])[..., :L].transpose(1, 2)
        dbl = self.x_proj(x.reshape(-1, x.shape[-1]))
        u = x + (self.dt_proj.weight @ dbl[:, :self.dt_rank].t()).t().reshape(x.shape)
        ys, y = [], torch.zeros_like(u[:, 0])
        for t in range(L):
            y = 0.5 * y + u[:, t]
            ys.append(y)
        return self.out_proj(torch.stack(ys, 1))


class MiniLightT2M(nn.Module):
    """denoiser(motion, mask, timestep, text) with Light-T2M's padding behaviour."""

    def __init__(self, d=8):
        super().__init__()
        self.m_input_proj = nn.Linear(6, d)
        self.local = nn.Conv1d(d, d, 3, padding=1, groups=d)
        self.patch_conv = nn.Conv1d(d, d, PATCH, PATCH, groups=d)
        self.mixer = ScanMamba(d=d, d_inner=16)
        self.final_fc = nn.Linear(2 * d, d)
        self.m_output_proj = nn.Linear(d, 6)

    def forward(self, motion, mask, timestep, text):
        B, L, _ = motion.shape
        x = self.m_input_proj(motion) * mask[..., None]                  # modules zero padding
        x = x + self.local(x.transpose(1, 2)).transpose(1, 2).relu()     # padded rows computed
        x = x * mask[..., None]
        pad = (-L) % PATCH
        x1 = torch.cat([x, x.new_zeros(B, pad, x.shape[-1])], 1)
        p = self.patch_conv(x1.transpose(1, 2)).transpose(1, 2)          # (B, P, d)
        P = p.shape[1]
        y = self.mixer(torch.cat([p.flip(1), p], 1))[:, P:]
        y = y.repeat_interleave(PATCH, dim=1)
        out = self.final_fc(torch.cat([x1, y], -1))[:, :L]
        return self.m_output_proj(out)


def batch(seed=0, lengths=(13, 5, 9)):
    g = torch.Generator().manual_seed(seed)
    L = max(lengths)
    motion = torch.randn(len(lengths), L, 6, generator=g, dtype=torch.float64)
    mask = torch.arange(L)[None] < torch.tensor(lengths)[:, None]
    return motion, mask


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    m = MiniLightT2M().double()
    m.mixer.use_fast_path = False
    return m


def test_kinds_cover_the_masked_layers(net):
    pad = PaddingRows(net, prefix="d.", patch_size=PATCH)
    assert pad.kinds == {
        "d.m_input_proj.weight": "frame", "d.final_fc.weight": "frame", "d.m_output_proj.weight": "frame",
        "d.mixer.in_proj.weight": "mamba_in", "d.mixer.conv1d.weight": "mamba_in",
        "d.mixer.x_proj.weight": "mamba_in", "d.mixer.dt_proj.weight": "mamba_in",
        "d.mixer.out_proj.weight": "mamba_out"}


def test_keep_rules_on_known_lengths(net):
    pad = PaddingRows(net, patch_size=PATCH)
    pad.lengths = torch.tensor([13, 5])                                  # P = 4 patches; valid 4 and 2
    assert pad.keep("conv.weight", 10) is None                          # unmasked layer
    fr = pad.keep("final_fc.weight", 2 * 16).reshape(2, 16)
    assert fr.sum(1).tolist() == [13, 5] and fr[1, :5].all() and not fr[1, 5:].any()
    mi = pad.keep("mixer.x_proj.weight", 2 * 8).reshape(2, 8)
    assert mi.tolist() == [[True] * 8, [True] * 4 + [True, True, False, False]]
    mo = pad.keep("mixer.out_proj.weight", 2 * 8).reshape(2, 8)
    assert mo.tolist() == [[False] * 4 + [True] * 4, [False] * 4 + [True, True, False, False]]
    with pytest.raises(ValueError):
        pad.keep("mixer.out_proj.weight", 2 * 7)                         # not [flipped, forward]


def _output_grads(net, motion, mask):
    """Per-row |d valid outputs / d layer output| of every called layer."""
    outs = {}

    def grab(name):
        def hook(module, inputs, output):
            output.retain_grad()
            outs[name] = output
        return hook
    names = ["m_input_proj", "final_fc", "m_output_proj", "mixer.x_proj", "mixer.out_proj"]
    mods = dict(net.named_modules())
    hs = [mods[n].register_forward_hook(grab(n)) for n in names]
    try:
        y = net(motion, mask, None, None)
        g = torch.randn(y.shape, generator=torch.Generator().manual_seed(1), dtype=y.dtype)
        (y * g * mask[..., None]).sum().backward()                       # valid outputs only
    finally:
        for h in hs:
            h.remove()
    return {n: o.grad.reshape(-1, o.shape[-1]).abs().sum(-1) for n, o in outs.items()}


def test_dropped_rows_never_reach_a_valid_output_and_kept_rows_do(net):
    motion, mask = batch()
    grads = _output_grads(net, motion, mask)
    pad = PaddingRows(net, patch_size=PATCH)
    pad.lengths = mask.sum(1)
    for name, g in grads.items():
        keep = pad.keep(f"{name}.weight", g.shape[0])
        assert keep is not None, name
        assert (g[~keep] == 0).all(), f"{name}: a dropped row reaches a valid output"
        assert (g[keep] > 0).all(), f"{name}: a kept row does not reach any valid output"


def test_masked_frame_statistics_equal_statistics_of_unpadded_clips(net):
    motion, mask = batch()
    pad = PaddingRows(net, prefix="d.", patch_size=PATCH)
    with torch.no_grad(), slow_path(net), StatsCollector(net, "d.", padding=pad) as col:
        net(motion, mask, None, None)
    masked = col.result()
    # reference: each clip alone, cut to its length, through the frame-wise input layer
    rows = torch.cat([motion[i, :n] for i, n in enumerate(mask.sum(1).tolist())])
    H = rows.t() @ rows / rows.shape[0]
    assert masked["d.m_input_proj.weight"].n == int(mask.sum())
    assert torch.allclose(masked["d.m_input_proj.weight"].H[0], H)
    # unmasked layers keep every row; masked Mamba layers keep fewer
    with torch.no_grad(), slow_path(net), StatsCollector(net, "d.") as full:
        net(motion, mask, None, None)
    full = full.result()
    assert masked["d.local.weight"].n == full["d.local.weight"].n
    for k in ("d.mixer.in_proj.weight", "d.mixer.conv1d.weight", "d.mixer.x_proj.weight",
              "d.mixer.dt_proj.weight", "d.mixer.out_proj.weight", "d.final_fc.weight"):
        assert masked[k].n < full[k].n, k
    assert masked["d.mixer.out_proj.weight"].n < masked["d.mixer.x_proj.weight"].n
    assert pad._handle is None                                           # hook removed on exit
    assert set(pad.summary()) >= {"d.m_input_proj.weight", "d.mixer.out_proj.weight"}


def test_masked_activation_ranges_ignore_padded_rows(net):
    motion, mask = batch()
    motion = motion.clone()
    motion[~mask] = 50.0                                                 # padding far outside the data
    pad = PaddingRows(net, prefix="denoiser.", patch_size=PATCH)
    ranges = {}
    for name, p in (("full", None), ("masked", pad)):
        cal = ActCalibrator(net, "denoiser.", padding=p)
        with torch.no_grad(), slow_path(net), cal:
            cal.new_sample()
            net(motion, mask, None, None)
        ranges[name] = cal.result()["denoiser.m_input_proj.weight"]
    assert ranges["full"]["max"][0] == 50.0
    assert ranges["masked"]["max"][0] == pytest.approx(float(motion[mask].max()))
    assert cal.rows["denoiser.m_input_proj.weight"] == motion.shape[0] * motion.shape[1]  # MACs count all
