"""Block reconstruction (haarq.brecq) on synthetic blocks; the settings used on Light-T2M are fixed here."""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from haarq import brecq, ptq  # noqa: E402


def _mix(d=32):
    """Correlated inputs with a few large channels: with isotropic inputs nearest rounding is already optimal."""
    torch.manual_seed(5)
    m = torch.randn(d, d) / d ** 0.5 + 0.8 * torch.eye(d)
    m[:, :4] *= 4
    return m


def _data(block, n_calls=16, rows=64, d=32, seed=7):
    g = torch.Generator().manual_seed(seed)
    mix = _mix(d)
    calls = []
    for _ in range(n_calls):
        x = torch.randn(rows, 8, d, generator=g) @ mix
        with torch.no_grad():
            calls.append(((x,), block(x).detach(), None))
    return brecq.BlockData(calls)


RUN = lambda blk, inp: blk(*inp)


def _layerwise(block, data, bits):
    """Layer-wise AdaRound of every Linear, each on its own input statistics (the existing baseline)."""
    q = {}
    lins = [m for m in block.modules() if isinstance(m, nn.Linear)]
    for lin in lins:
        xs = []
        h = lin.register_forward_pre_hook(lambda m, i: xs.append(i[0].reshape(-1, i[0].shape[-1])))
        with torch.no_grad():
            for inp, _t, _m in data.calls:
                block(*inp)
        h.remove()
        x = torch.cat(xs).double()
        st = ptq.LayerStats(H=(x.T @ x / x.shape[0]).unsqueeze(0).float(), mean_abs=x.abs().mean(0).unsqueeze(0).float(), n=x.shape[0])
        q[lin] = ptq.quant_adaround(lin.weight.detach(), bits, st, iters=1500, device="cpu")
    out = _clone(block)
    for (a, b) in zip([m for m in out.modules() if isinstance(m, nn.Linear)], lins):
        a.weight.data.copy_(q[b])
    return out


def _clone(m):
    import copy
    return copy.deepcopy(m)


def _nearest(block, bits):
    out = _clone(block)
    for m in out.modules():
        if isinstance(m, nn.Linear):
            flat = m.weight.detach().float()
            s = ptq.mse_scales(flat, bits)
            m.weight.data.copy_(torch.clamp(torch.round(flat / s), -ptq.qmax_of(bits), ptq.qmax_of(bits)) * s)
    return out


def _brecq(block, data, bits, iters=2000):
    out = _clone(block)
    r = brecq.attach(out, bits)
    res = brecq.reconstruct(out, r, RUN, data, iters=iters, batch=32, seed=0)
    brecq.detach(out, r, res["chosen"])
    return out, res


def test_softround_starts_at_the_weight_and_bakes():
    torch.manual_seed(0)
    lin = nn.Linear(16, 8)
    w0 = lin.weight.detach().clone()
    r = brecq.attach(lin, 8)
    sr = r[""]
    s = sr.s
    inside = (w0 / s).abs() < sr.qmax - 1
    assert torch.allclose(lin.weight[inside], w0[inside], atol=1e-5)          # soft start = original
    brecq.set_mode(r, "nearest")
    near = torch.clamp(torch.round(w0 / s), -sr.qmax, sr.qmax) * s
    assert torch.allclose(lin.weight, near)
    brecq.detach(lin, r, "nearest")
    assert not parametrize_present(lin) and torch.allclose(lin.weight, near)


def parametrize_present(m):
    from torch.nn.utils import parametrize
    return parametrize.is_parametrized(m)


def test_one_layer_block_matches_layerwise_adaround():
    torch.manual_seed(1)
    block = nn.Sequential(nn.Linear(32, 32))
    data = _data(block)
    near = brecq.block_loss(_nearest(block, 4), RUN, data)
    lw = brecq.block_loss(_layerwise(block, data, 4), RUN, data)
    br, res = _brecq(block, data, 4)
    e = brecq.block_loss(br, RUN, data)
    assert e < near * 0.8, (e, near)
    assert e < lw * 1.05, (e, lw)                                    # same objective, sampled instead of exact


def test_two_layer_block_beats_layerwise():
    torch.manual_seed(2)
    block = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32))
    data = _data(block)
    near = brecq.block_loss(_nearest(block, 4), RUN, data)
    lw = brecq.block_loss(_layerwise(block, data, 4), RUN, data)
    br, res = _brecq(block, data, 4)
    e = brecq.block_loss(br, RUN, data)
    assert lw < near
    assert e < 0.85 * lw, (e, lw, near)                              # joint rounding compensates across layers


def test_lsq_learns_a_better_step_than_minmax():
    torch.manual_seed(3)
    block = nn.Sequential(nn.Linear(32, 32))
    x = torch.randn(16, 64, 8, 32)
    spikes = torch.rand(x.shape) < 2e-4                              # rare spikes stretch the min-max range
    x[spikes] *= 40
    calls = [((xi,), block(xi).detach(), None) for xi in x]
    data = brecq.BlockData(calls)
    lin = block[0]
    pts = [("lin", lin, None)]
    init = {"lin": [(float(x.min()), float(x.max()))]}
    hooks = brecq.ActHooks(pts, init, bits=4)
    with brecq.frozen(block), hooks:
        res = brecq.reconstruct_act(block, hooks, RUN, data, iters=600, lr=1e-2)
    assert res["kept"] == "learned" and res["loss_learned"] < 0.9 * res["loss_init"], res


def test_split_quantizer_beats_one_range_on_a_concatenation():
    torch.manual_seed(4)
    a, b = torch.randn(4096, 16), 50 * torch.randn(4096, 16)
    x = torch.cat([a, b], dim=-1)
    one = brecq.LSQ(float(x.min()), float(x.max()), 8)
    parts = [brecq.LSQ(float(a.min()), float(a.max()), 8), brecq.LSQ(float(b.min()), float(b.max()), 8)]
    e_one = ((one(x) - x)[:, :16] ** 2).mean()
    e_split = ((parts[0](a) - a) ** 2).mean()
    assert e_split < 0.05 * e_one
    lin = nn.Linear(32, 4)
    hooks = brecq.ActHooks([("lin", lin, [16, 16])], {"lin": [(float(a.min()), float(a.max())), (float(b.min()), float(b.max()))]})
    rg = hooks.ranges()["lin"]
    assert [p["width"] for p in rg["parts"]] == [16, 16] and rg["min"] <= rg["parts"][1]["min"] + 1e-6


def test_input_ranges_envelope_and_parts():
    lin = nn.Linear(4, 2)
    xs = [torch.tensor([[0.0, 1.0, -5.0, 2.0]]), torch.tensor([[3.0, -1.0, 0.0, 9.0]])]
    r = brecq.input_ranges([("k", lin, [2, 2])], lambda: [lin(x) for x in xs], q=(0.0, 1.0))
    assert r["k"][0] == (-1.0, 3.0) and r["k"][1] == (-5.0, 9.0)
