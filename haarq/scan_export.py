"""Exact reformulations of Mamba's selective scan for export to ONNX (CPU edge boards).

``mamba_ssm.ops.selective_scan_interface.selective_scan_ref`` runs the recurrence
x_i = exp(delta_i A) x_{i-1} + delta_i B_i u_i, y_i = C_i . x_i as a Python loop with a slice
and an einsum per position; exported, that is hundreds of small operators per call, and on a
Raspberry Pi it takes about 80% of the denoiser's time. Two drop-in replacements, same inputs
and outputs (real A, B and C of shape (batch, state, length), as Light-T2M uses):

``lean``     the same loop, but the inputs are split once, each step is one multiply-add,
             and the contraction with C happens once after the loop.
``chunked``  the sequence in chunks of ``chunk`` positions. Inside a chunk the recurrence is a
             small quadratic form: x_i = sum_{s<=i} exp(A (S_i - S_s)) delta_s B_s u_s, with S
             the cumulative delta inside the chunk, computed with the exponent masked to 0
             above the diagonal before exp (no overflow); across chunks a short recurrence
             carries the state. Exact up to float rounding.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _prep(u, delta, A, B, C, delta_bias, delta_softplus):
    if B.dim() != 3 or C.dim() != 3 or A.is_complex():
        raise NotImplementedError("only real A and B, C of shape (batch, state, length)")
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    return u, delta, A.float(), B.float(), C.float()


def _finish(y, u, D, z, dtype):
    out = y if D is None else y + u * D[:, None]
    if z is not None:
        out = out * F.silu(z)
    return out.to(dtype)


def scan_lean(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
              return_last_state=False):
    dtype = u.dtype
    u, delta, A, B, C = _prep(u, delta, A, B, C, delta_bias, delta_softplus)
    L = u.shape[2]
    dA = torch.exp(delta.unsqueeze(-1) * A[:, None, :])                       # (b, d, L, n)
    dBu = (delta * u).unsqueeze(-1) * B.transpose(1, 2).unsqueeze(1)          # (b, d, L, n)
    a_steps, b_steps = dA.unbind(2), dBu.unbind(2)                            # one Split each
    x = b_steps[0]
    xs = [x]
    for i in range(1, L):
        x = a_steps[i] * x + b_steps[i]
        xs.append(x)
    X = torch.stack(xs, dim=2)                                                # (b, d, L, n)
    y = (X * C.transpose(1, 2).unsqueeze(1)).sum(-1)                          # (b, d, L)
    out = _finish(y, u, D, z, dtype)
    return (out, x) if return_last_state else out


def scan_chunked(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                 return_last_state=False, chunk: int = 10):
    dtype = u.dtype
    u, delta, A, B, C = _prep(u, delta, A, B, C, delta_bias, delta_softplus)
    b, d, L = u.shape
    n = A.shape[1]
    c = chunk if L % chunk == 0 else L
    K = L // c
    dl = delta.reshape(b, d, K, c)
    S = torch.cumsum(dl, dim=-1)                                              # (b, d, K, c)
    du = (dl * u.reshape(b, d, K, c))                                         # delta * u
    Bc, Cc = B.reshape(b, n, K, c), C.reshape(b, n, K, c)
    tri = torch.tril(torch.ones(c, c, dtype=torch.bool, device=u.device))      # i >= s
    diff = (S.unsqueeze(-1) - S.unsqueeze(-2)).masked_fill(~tri, 0.0)         # (b, d, K, i, s)
    W = torch.exp(diff.unsqueeze(2) * A[None, :, :, None, None, None]) * tri  # (b, d, n, K, i, s)
    # states inside each chunk from the chunk's own inputs: (b, d, n, K, i)
    T = torch.einsum("bdnkis,bdks,bnks->bdnki", W, du, Bc)
    # carry the state across chunks
    decay_in = torch.exp(S.unsqueeze(2) * A[None, :, :, None, None])          # (b, d, n, K, c)
    h = torch.zeros(b, d, n, device=u.device)
    carried = []
    for k in range(K):
        carried.append(h)                                                     # state entering chunk k
        h = decay_in[:, :, :, k, -1] * h + T[:, :, :, k, -1]
    H = torch.stack(carried, dim=3)                                           # (b, d, n, K)
    X = T + decay_in * H.unsqueeze(-1)                                        # (b, d, n, K, c)
    y = torch.einsum("bdnki,bnki->bdki", X, Cc).reshape(b, d, L)
    out = _finish(y, u, D, z, dtype)
    return (out, h) if return_last_state else out


SCANS = {"lean": scan_lean, "chunked": scan_chunked}
