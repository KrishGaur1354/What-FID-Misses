"""The export-friendly scans equal mamba_ssm's reference scan."""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from haarq.scan_export import scan_chunked, scan_lean  # noqa: E402


def reference(u, delta, A, B, C, D, z, delta_bias):
    """mamba_ssm.selective_scan_ref for real A and B, C of shape (batch, state, length)."""
    delta = torch.nn.functional.softplus(delta + delta_bias[..., None])
    x = torch.zeros(u.shape[0], A.shape[0], A.shape[1], dtype=u.dtype)
    dA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    dBu = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    ys = []
    for i in range(u.shape[2]):
        x = dA[:, :, i] * x + dBu[:, :, i]
        ys.append(torch.einsum("bdn,bn->bd", x, C[:, :, i]))
    y = torch.stack(ys, dim=2) + u * D[:, None]
    return y * torch.nn.functional.silu(z), x


@pytest.fixture(scope="module")
def inputs():
    g = torch.Generator().manual_seed(0)
    b, d, n, L = 2, 24, 16, 50
    u = torch.randn(b, d, L, generator=g, dtype=torch.float64)
    delta = torch.randn(b, d, L, generator=g, dtype=torch.float64)
    A = -torch.exp(torch.randn(d, n, generator=g, dtype=torch.float64) + 1.5)    # down to about -40
    B = torch.randn(b, n, L, generator=g, dtype=torch.float64)
    C = torch.randn(b, n, L, generator=g, dtype=torch.float64)
    D = torch.randn(d, generator=g, dtype=torch.float64)
    z = torch.randn(b, d, L, generator=g, dtype=torch.float64)
    bias = torch.randn(d, generator=g, dtype=torch.float64)
    return u, delta, A, B, C, D, z, bias


@pytest.mark.parametrize("scan,kw", [(scan_lean, {}), (scan_chunked, {"chunk": 10}),
                                     (scan_chunked, {"chunk": 5}), (scan_chunked, {"chunk": 7})])
def test_equals_reference(inputs, scan, kw):
    u, delta, A, B, C, D, z, bias = inputs
    want, last = reference(u, delta, A, B, C, D, z, bias)
    got, got_last = scan(u, delta, A, B, C, D, z=z, delta_bias=bias, delta_softplus=True,
                         return_last_state=True, **kw)
    # the scans compute in float32, as mamba_ssm's reference does: compare at float32 precision
    assert (got.double() - want).abs().max() <= 1e-5 * want.abs().max()
    assert (got_last.double() - last).abs().max() <= 1e-5 * last.abs().max()


def test_chunked_has_no_overflow_with_long_chunks_and_large_A(inputs):
    u, delta, A, B, C, D, z, bias = inputs
    got = scan_chunked(u.float(), (delta * 3).float(), (A * 4).float(), B.float(), C.float(), D.float(),
                       z=z.float(), delta_bias=bias.float(), delta_softplus=True, chunk=50)
    assert torch.isfinite(got).all()
