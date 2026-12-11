"""Phase B1 quantizers: reconstruction error against max-abs on random and real layers."""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from haarq import ptq
from haarq.ptq import LayerStats, output_error
from haarq.weight_quant import fake_quantize_tensor

CKPT = os.path.join(HERE, "checkpoints", "hml3d.ckpt")
BITS = (6, 5, 4, 3)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def heavy_tailed(rows=64, cols=256, seed=0):
    g = gen(seed)
    w = torch.randn(rows, cols, generator=g) * 0.05
    w[torch.rand(rows, cols, generator=g) < 0.01] *= 8.0          # a few large weights per row
    return w


def stats_for(d, n=4096, seed=1, groups=1, uneven=True):
    """Correlated inputs with very different magnitudes per column."""
    g = gen(seed)
    H, m = [], []
    for _ in range(groups):
        mix = torch.randn(d, d, generator=g, dtype=torch.float64) * 0.3 + torch.eye(d, dtype=torch.float64)
        x = torch.randn(n, d, generator=g, dtype=torch.float64) @ mix
        if uneven:
            x = x * torch.logspace(-1.5, 1.0, d, dtype=torch.float64)
        H.append(x.T @ x / n)
        m.append(x.abs().mean(0))
    return LayerStats(torch.stack(H), torch.stack(m), n)


def mse(w, q):
    return float(((w - q) ** 2).sum())


def on_grid(q, bits, scale):
    """Every dequantized value is an integer multiple of its scale, inside the grid."""
    k = q.double() / scale.double()
    return bool(torch.allclose(k, k.round(), atol=1e-3) and k.abs().max() <= ptq.qmax_of(bits) + 1e-3)


# --- data-free --------------------------------------------------------------------- #

@pytest.mark.parametrize("bits", BITS + (8,))
def test_maxabs_is_the_existing_quantizer(bits):
    for w in (heavy_tailed(), torch.randn(32, 1, 3, generator=gen(2))):
        assert torch.equal(ptq.quant_maxabs(w, bits), fake_quantize_tensor(w, bits))


@pytest.mark.parametrize("bits", BITS)
def test_mse_clip_never_worse_and_better_on_heavy_tails(bits):
    w = heavy_tailed()
    base, q = ptq.quant_maxabs(w, bits), ptq.quant_mse_clip(w, bits)
    per_row = lambda x: ((w - x) ** 2).sum(1)
    assert bool((per_row(q) <= per_row(base) + 1e-9).all())       # ratio 1.0 is on the grid
    # clipping pays off as the grid gets coarser: ~3% at 6 bits, ~45% at 3 bits here
    assert mse(w, q) < {6: 1.0, 5: 0.95, 4: 0.8, 3: 0.6}[bits] * mse(w, base)
    assert on_grid(q, bits, ptq.mse_scales(w, bits))


@pytest.mark.parametrize("bits", BITS)
def test_group_scales_reduce_error(bits):
    w = heavy_tailed()
    base = mse(w, ptq.quant_maxabs(w, bits))
    e128, e64 = mse(w, ptq.quant_group(w, bits, 128)), mse(w, ptq.quant_group(w, bits, 64))
    assert e64 < e128 < base
    assert torch.equal(ptq.quant_group(w, bits, 10_000), ptq.quant_maxabs(w, bits))   # one group per row


def test_group_handles_ragged_rows_and_short_kernels():
    w = torch.randn(8, 263, generator=gen(3))
    assert ptq.quant_group(w, 4, 64).shape == w.shape and ptq.n_groups(w, 64) == 8 * 5
    dw = torch.randn(16, 1, 3, generator=gen(4))                  # shorter than a group: max-abs
    assert torch.equal(ptq.quant_group(dw, 4, 64), ptq.quant_maxabs(dw, 4))


# --- calibrated ---------------------------------------------------------------------- #

@pytest.mark.parametrize("bits", BITS)
def test_gptq_lowers_output_error(bits):
    w = heavy_tailed(48, 96)
    st = stats_for(96)
    e_max = output_error(w, ptq.quant_maxabs(w, bits), st)
    e_mse = output_error(w, ptq.quant_mse_clip(w, bits), st)
    q = ptq.quant_gptq(w, bits, st)
    assert output_error(w, q, st) < 0.7 * min(e_max, e_mse)
    assert on_grid(q, bits, ptq.mse_scales(w, bits))               # still on the per-row grid


def test_hessian_error_matches_pushing_samples_through_the_layer():
    g = gen(5)
    x = torch.randn(2000, 40, generator=g, dtype=torch.float64) @ torch.randn(40, 40, generator=g, dtype=torch.float64)
    st = LayerStats((x.T @ x / len(x)).unsqueeze(0), x.abs().mean(0).unsqueeze(0), len(x))
    w = heavy_tailed(16, 40, seed=6)
    direct = lambda q: float((((q.double() - w.double()) @ x.T) ** 2).sum() / len(x))
    q = ptq.quant_gptq(w, 4, st)
    assert output_error(w, q, st) == pytest.approx(direct(q), rel=1e-6)
    assert direct(q) < direct(ptq.quant_maxabs(w, 4))


def test_gptq_survives_dead_inputs_and_rank_deficiency():
    st = stats_for(32, n=8)                                        # 8 samples, 32 inputs: singular H
    st.H[:, 5, :] = 0
    st.H[:, :, 5] = 0
    q = ptq.quant_gptq(heavy_tailed(8, 32), 4, st)
    assert torch.isfinite(q).all()


@pytest.mark.parametrize("bits", BITS)
def test_awq_never_worse_than_maxabs_and_better_with_uneven_inputs(bits):
    w = heavy_tailed(48, 96)
    st = stats_for(96)
    q, info = ptq.quant_awq(w, bits, st, return_info=True)
    e_max = output_error(w, ptq.quant_maxabs(w, bits), st)
    assert info.error_maxabs == pytest.approx(e_max, rel=1e-6)
    assert info.error <= e_max and info.error < 0.8 * e_max
    assert info.alpha > 0 and info.scales.shape == (1, 96)
    # simulated form: W_q * s lies on a uniform per-row grid
    scale = (w * info.scales).abs().amax(1, keepdim=True) * info.clip / ptq.qmax_of(bits)
    assert on_grid(q * info.scales, bits, scale)


@pytest.mark.parametrize("bits", (6, 4))
def test_adaround_never_worse_than_nearest_rounding(bits):
    w, st = heavy_tailed(rows=16, cols=64), stats_for(64)
    q = ptq.quant_adaround(w, bits, st, iters=3000, device="cpu")
    nearest = ptq.quant_mse_clip(w, bits)
    assert output_error(w, q, st) <= output_error(w, nearest, st) * (1 + 1e-6)
    assert output_error(w, q, st) < output_error(w, nearest, st) * 0.9           # it really learns
    assert on_grid(q, bits, ptq.mse_scales(ptq._rows(w), bits).reshape(16, 1))


def test_adaround_grouped_and_dispatch():
    w, st = heavy_tailed(rows=8, cols=32), stats_for(32, groups=2)
    q = ptq.quant_adaround(w, 5, st, iters=50, device="cpu")
    assert q.shape == w.shape and torch.isfinite(q).all()
    with pytest.raises(ValueError):
        ptq.quantize_weight(w, 5, "adaround")


def test_adaround_many_groups_is_batched():
    # a Mamba conv1d has one group per channel: groups must not multiply the iterations
    import time
    w, st = heavy_tailed(rows=96, cols=4), stats_for(4, groups=96)
    t0 = time.time()
    ptq.quant_adaround(w, 5, st, iters=200, device="cpu")
    assert time.time() - t0 < 5.0


def test_grouped_conv_stats():
    w = torch.randn(32, 1, 4, generator=gen(7)) * 0.1              # depthwise conv, 32 groups
    st = stats_for(4, groups=32)
    for method in ("gptq", "awq"):
        q = ptq.quantize_weight(w, 4, method, stats=st)
        assert q.shape == w.shape and torch.isfinite(q).all()
    assert output_error(w, ptq.quant_gptq(w, 4, st), st) <= output_error(w, ptq.quant_mse_clip(w, 4), st) * 1.05
    _, info = ptq.quant_awq(w, 4, st, return_info=True)
    assert info.alpha == 0.0                                       # clip search only for grouped layers
    with pytest.raises(ValueError):
        ptq.quant_gptq(torch.randn(32, 1, 3), 4, st)               # wrong kernel size


def test_dispatch_and_size_accounting():
    w = torch.randn(256, 512, generator=gen(8))
    assert ptq.quantize_weight(w, 32, "gptq") is w
    with pytest.raises(ValueError):
        ptq.quantize_weight(w, 4, "awq")                           # calibrated without stats
    with pytest.raises(ValueError):
        ptq.quantize_weight(w, 4, "nope")
    n = w.numel()
    assert ptq.weight_bytes(w, 4, "maxabs") == n / 2 + 2 * 256
    assert ptq.weight_bytes(w, 4, "group", 64) == n / 2 + 2 * 256 * 8
    assert ptq.weight_bytes(w, 4, "awq") == n / 2 + 2 * (256 + 512)
    dw = torch.randn(256, 1, 3)
    assert ptq.weight_bytes(dw, 4, "awq", conv_groups=256) == dw.numel() / 2 + 2 * 256


# --- real layers ----------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def real_layers():
    if not os.path.exists(CKPT):
        pytest.skip("hml3d.ckpt not available")
    sys.path.insert(0, os.path.join(HERE, "vendor", "light-t2m"))
    state = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
    keys = ["denoiser.m_output_proj.weight",
            "denoiser.layers.3.mixed_module.global_mamba.mixer.out_proj.weight",
            "denoiser.layers.0.mixed_module.global_mamba.mixer.in_proj.weight",
            "denoiser.layers.1.local_module1.conv.0.weight",
            "denoiser.layers.0.mixed_module.global_mamba.mixer.conv1d.weight"]
    return {k: state[k].float() for k in keys}


@pytest.mark.parametrize("bits", (5, 4))
def test_real_layers_weight_error(real_layers, bits):
    for k, w in real_layers.items():
        base = mse(w, ptq.quant_maxabs(w, bits))
        assert mse(w, ptq.quant_mse_clip(w, bits)) <= base + 1e-12, k
        assert mse(w, ptq.quant_group(w, bits, 64)) <= base * 1.001, k
    w = real_layers["denoiser.m_output_proj.weight"]               # the heavy-tailed output head
    assert mse(w, ptq.quant_mse_clip(w, 4)) < 0.9 * mse(w, ptq.quant_maxabs(w, 4))


def test_real_layers_output_error(real_layers):
    for k in ("denoiser.m_output_proj.weight",
              "denoiser.layers.3.mixed_module.global_mamba.mixer.out_proj.weight"):
        w = real_layers[k]
        st = stats_for(w.shape[1], n=2048)
        e_max = output_error(w, ptq.quant_maxabs(w, 4), st)
        assert output_error(w, ptq.quant_gptq(w, 4, st), st) < e_max, k
        assert output_error(w, ptq.quant_awq(w, 4, st), st) <= e_max, k
