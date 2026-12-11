"""Calibration statistics: the collected Hessians must predict real layer output errors."""
import os
import sys

import pytest
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from haarq import ptq
from haarq.ptq import output_error
from haarq.ptq_calib import StatsCollector, conv1d_rows, load_stats, save_stats, slow_path


class FakeMamba(nn.Module):
    """The call pattern of mamba_ssm's Mamba: fast path bypasses the modules; the slow
    path calls in_proj / conv1d / x_proj / out_proj and applies dt_proj.weight directly."""

    def __init__(self, d=8, d_inner=16, dt_rank=3, d_state=4):
        super().__init__()
        self.use_fast_path, self.dt_rank = True, dt_rank
        self.in_proj = nn.Linear(d, d_inner)
        self.conv1d = nn.Conv1d(d_inner, d_inner, 4, padding=3, groups=d_inner)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner)
        self.out_proj = nn.Linear(d_inner, d)

    def forward(self, h):                                   # (B, L, d)
        if self.use_fast_path:
            raise RuntimeError("fast path: modules are bypassed")
        x = self.in_proj(h).transpose(1, 2)
        x = self.conv1d(x)[..., :h.shape[1]].transpose(1, 2)
        dbl = self.x_proj(x.reshape(-1, x.shape[-1]))
        dt = (self.dt_proj.weight @ dbl[:, :self.dt_rank].t()).t().reshape(x.shape)
        return self.out_proj(x + dt)


class BypassMamba(FakeMamba):
    """What the real Mamba does on its slow path with causal-conv1d installed: in_proj's
    weight is applied by matmul and conv1d's weight goes to a kernel, so neither module
    is called. x_proj and out_proj are."""

    def forward(self, h):
        if self.use_fast_path:
            raise RuntimeError("fast path: modules are bypassed")
        xz = h @ self.in_proj.weight.t() + self.in_proj.bias
        x = xz.transpose(1, 2)
        x = torch.nn.functional.conv1d(x, self.conv1d.weight, self.conv1d.bias, padding=3,
                                       groups=x.shape[1])[..., :h.shape[1]].transpose(1, 2)
        dbl = self.x_proj(x.reshape(-1, x.shape[-1]))
        dt = (self.dt_proj.weight @ dbl[:, :self.dt_rank].t()).t().reshape(x.shape)
        return self.out_proj(x + dt)


def test_bypassed_mamba_layers_get_the_same_statistics_as_called_ones():
    # the real model: d_inner = 2 * d, and the conv sees the first half of in_proj's output
    torch.manual_seed(1)
    called = FakeMamba(d=8, d_inner=16).double()
    called.in_proj = nn.Linear(8, 32).double()               # xz = (x, z), as in Mamba

    class Called(FakeMamba):
        def forward(self, h):
            x = self.in_proj(h)[..., :16].transpose(1, 2)
            x = self.conv1d(x)[..., :h.shape[1]].transpose(1, 2)
            return self.out_proj(x)

    class Bypassed(FakeMamba):
        def forward(self, h):
            xz = h @ self.in_proj.weight.t() + self.in_proj.bias
            x = torch.nn.functional.conv1d(xz[..., :16].transpose(1, 2), self.conv1d.weight,
                                           self.conv1d.bias, padding=3, groups=16)
            return self.out_proj(x[..., :h.shape[1]].transpose(1, 2))

    a, b = Called(8, 16).double(), Bypassed(8, 16).double()
    a.in_proj = nn.Linear(8, 32).double()
    b.in_proj = nn.Linear(8, 32).double()
    b.load_state_dict(a.state_dict())
    h = torch.randn(3, 11, 8, dtype=torch.float64)
    out = {}
    for name, net in (("called", a), ("bypassed", b)):
        with StatsCollector(net, prefix="m.") as col:
            y = net(h)
        out[name] = (col.result(), y)
    assert torch.allclose(out["called"][1], out["bypassed"][1])
    sa, sb = out["called"][0]["m.in_proj.weight"], out["bypassed"][0]["m.in_proj.weight"]
    assert sa.n == sb.n == 3 * 11                             # a called layer is not counted twice
    assert torch.allclose(sa.H, sb.H) and torch.allclose(sa.mean_abs, sb.mean_abs)
    # conv1d: only the L output positions Mamba keeps count (the called variant's own hook
    # also sees the k - 1 trailing positions that are cut off)
    sc = out["bypassed"][0]["m.conv1d.weight"]
    assert sc.H.shape == (16, 4, 4) and sc.n == 3 * 11
    assert out["called"][0]["m.conv1d.weight"].n == 3 * (11 + 3)
    x = b.in_proj(h)[..., :16].transpose(1, 2)
    w = b.conv1d.weight.data.clone()
    w_q = ptq.quant_maxabs(w, 3).double()
    y = torch.nn.functional.conv1d(x, w, None, padding=3, groups=16)[..., :11]
    y_q = torch.nn.functional.conv1d(x, w_q, None, padding=3, groups=16)[..., :11]
    assert output_error(w, w_q, sc) == pytest.approx(float(((y_q - y) ** 2).sum() / (3 * 11)), rel=1e-8)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(6, 8)
        self.pw = nn.Conv1d(8, 8, 1)
        self.dw = nn.Conv1d(8, 8, 3, padding=1, groups=8)
        self.patch = nn.Conv1d(8, 8, 2, stride=2, groups=4)
        self.mixer = FakeMamba()

    def forward(self, x):                                   # (B, L, 6)
        h = self.inp(x).transpose(1, 2)
        h = self.dw(self.pw(h))
        p = self.patch(h)
        return self.mixer(h.transpose(1, 2)), p


@pytest.fixture(scope="module")
def calibrated():
    torch.manual_seed(0)
    net = Net().double()
    x = torch.randn(5, 12, 6, dtype=torch.float64)
    with slow_path(net) as n, StatsCollector(net, prefix="denoiser.") as col:
        assert n == 1
        net(x[:3])
        net(x[3:])                                          # accumulates over calls
    assert net.mixer.use_fast_path is True                  # restored
    return net, x, col.result()


def test_every_weight_gets_statistics(calibrated):
    net, _, stats = calibrated
    want = {f"denoiser.{k}" for k, v in net.state_dict().items() if k.endswith(".weight") and v.dim() >= 2}
    assert set(stats) == want
    assert stats["denoiser.dw.weight"].H.shape == (8, 3, 3)             # depthwise: per channel
    assert stats["denoiser.patch.weight"].H.shape == (4, 4, 4)          # 4 groups of 2 ch x 2 taps
    assert stats["denoiser.mixer.dt_proj.weight"].H.shape == (1, 3, 3)  # from x_proj's output
    assert stats["denoiser.inp.weight"].n == 5 * 12


def _layer_io(net, x, name):
    """Input and output of one submodule for the full batch."""
    grabbed = {}
    mod = dict(net.named_modules())[name]
    h = mod.register_forward_hook(lambda m, i, o: grabbed.update(x=i[0].clone(), y=o.clone()))
    with slow_path(net):
        net(x)
    h.remove()
    return mod, grabbed["x"], grabbed["y"]


@pytest.mark.parametrize("name", ["inp", "pw", "dw", "patch", "mixer.conv1d", "mixer.out_proj"])
def test_hessian_predicts_the_real_output_error(calibrated, name):
    net, x, stats = calibrated
    mod, xin, y = _layer_io(net, x, name)
    w = mod.weight.data.clone()
    w_q = ptq.quant_maxabs(w, 3).double()
    mod.weight.data = w_q
    try:
        y_q = mod(xin)
    finally:
        mod.weight.data = w
    rows = y.numel() / y.shape[1] if isinstance(mod, nn.Conv1d) else y.numel() / y.shape[-1]
    actual = float(((y_q - y) ** 2).sum() / rows)           # per input row, summed over outputs
    assert output_error(w, w_q, stats[f"denoiser.{name}.weight"]) == pytest.approx(actual, rel=1e-8)


def test_dt_proj_statistics_match_its_real_input(calibrated):
    net, x, stats = calibrated
    _, _, dbl = _layer_io(net, x, "mixer.x_proj")
    dt_in = dbl[:, :3]
    st = stats["denoiser.mixer.dt_proj.weight"]
    assert torch.allclose(st.H[0], dt_in.T @ dt_in / len(dt_in))
    assert torch.allclose(st.mean_abs[0], dt_in.abs().mean(0))


def test_conv_rows_follow_weight_layout():
    conv = nn.Conv1d(6, 4, 3, padding=1, groups=2, bias=False).double()
    x = torch.randn(2, 6, 7, dtype=torch.float64)
    rows = conv1d_rows(x, conv)                              # (2, 14, 9)
    w = conv.weight.reshape(2, 2, 9)                         # (G, out/G, in/G * k)
    y = torch.einsum("gnd,god->gno", rows, w).reshape(2, 2, 7, 2).permute(1, 0, 3, 2).reshape(2, 4, 7)
    assert torch.allclose(y, conv(x))


def test_calibrated_methods_run_on_collected_stats_and_roundtrip_to_disk(calibrated, tmp_path):
    net, _, stats = calibrated
    save_stats(tmp_path / "calib.pt", stats, {"split": "train", "n_clips": 5, "seed": 0})
    loaded, meta = load_stats(tmp_path / "calib.pt")
    assert meta["split"] == "train" and set(loaded) == set(stats)
    for key, st in loaded.items():
        w = net.state_dict()[key[len("denoiser."):]].float()
        e_max = output_error(w, ptq.quant_maxabs(w, 3), st)
        for method in ("gptq", "awq"):
            q = ptq.quantize_weight(w, 3, method, stats=st)
            assert torch.isfinite(q).all()
            if method == "awq":
                assert output_error(w, q, st) <= e_max * (1 + 1e-6), key
