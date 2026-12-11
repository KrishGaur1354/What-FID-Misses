"""Simulated Hadamard rotation of quantized layer inputs (haarq.hadamard, act_quant rot= option)."""
import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from haarq.act_quant import ActCalibrator, ActQuantizer, fake_quant, parse_act_spec  # noqa: E402
from haarq.hadamard import hadamard, rotate  # noqa: E402


def test_hadamard_is_orthonormal_and_symmetric():
    H = hadamard(512, dtype=torch.float64)
    assert torch.allclose(H @ H.T, torch.eye(512, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(H, H.T)
    with pytest.raises(ValueError):
        hadamard(384)


def test_rotation_spreads_an_outlier_and_lowers_8bit_error():
    torch.manual_seed(0)
    x = torch.randn(4096, 512)
    x[:, 7] *= 60                                                    # one outlier channel, as at Mamba's out_proj
    def err(z):
        lo, hi = float(torch.quantile(z.flatten()[::7], 1e-4)), float(torch.quantile(z.flatten()[::7], 1 - 1e-4))
        return z, fake_quant(z, lo, hi, 8)
    z, q = err(x)
    e_plain = ((q - z) ** 2).mean()
    zr, qr = err(rotate(x))
    H = hadamard(512)
    e_rot = ((qr @ H.T - x) ** 2).mean()
    assert e_rot < 0.2 * e_plain, (float(e_rot), float(e_plain))


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(16, 16)
        self.out_proj = nn.Linear(16, 8)

    def forward(self, x):
        return self.out_proj(torch.relu(self.in_proj(x)))


def test_calibrator_records_rotated_ranges_and_quantizer_rotates_back():
    torch.manual_seed(1)
    net = _Toy()
    x = torch.randn(64, 16)
    x_mid = torch.relu(net.in_proj(x))
    with ActCalibrator(net, prefix="", rotate="out_proj") as cal:
        cal.new_sample()
        net(x)
    st = cal.result()
    r = rotate(x_mid)
    assert abs(st["out_proj.weight"]["max"][0] - float(r.max())) < 1e-5     # recorded in the rotated basis
    assert abs(st["in_proj.weight"]["max"][0] - float(x.max())) < 1e-5      # others unchanged
    y_fp = net(x)
    aq = ActQuantizer(net, st, "minmax", 16, prefix="", rotate="out_proj")
    assert aq.rotated == ["out_proj.weight"]
    y16 = net(x)                                                            # 16 bits: rotation is exact up to rounding
    aq.remove()
    assert torch.allclose(y16, y_fp, atol=1e-3)


def test_spec_parses_rotation_option():
    s = parse_act_spec("pct_step:8:rot=out_proj")
    assert s["rotate"] == "out_proj" and s["bits"] == 8
