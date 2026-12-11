"""A self-contained, CPU-runnable neural motion generator for the weight-quant C2.

The go/no-go experiment needs a real ``nn.Module`` generator to weight-quantize
and re-run. The *real* target is Light-T2M / MoMask, but those need CUDA kernels,
131 MB checkpoints and the HumanML3D pipeline — unavailable on a Windows-CPU dev
box and in CI. This module is a faithful **stand-in generator** that makes the
full harness — ``quantize(network) → generate → score`` — runnable everywhere,
and swaps out for the real backbone via the same interface (``generate``).

Honesty (mirrors the README's stance on ``fid_lite``): this is a *stand-in*, not
Light-T2M. Its job is to exercise and validate the weight-quantization machinery
and the statistics, not to produce paper-grade FID numbers. The paper-grade run
replaces it with the real generator on the GPU cloud path — the sweep code
(`c2_weight_quant.py`) does not change.

Design so the physics matters:
  * The network is fit (a few hundred Adam steps, ~1 s) to reconstruct a
    *plausible* reference clip, so at **FP32** its output is biomechanically clean.
  * The per-joint local offsets are produced **entirely through two ``nn.Linear``
    layers** — the quantizable part — so weight-quantizing them genuinely warps
    bone lengths / injects jerk, while the pose distribution barely moves (small
    FID). That is the blindness effect, produced by real weight quantization of a
    real network, not by adding noise to the signal.
"""
from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .skeleton import NUM_JOINTS


def _text_embedding(caption: str, dim: int = 16) -> np.ndarray:
    """A cheap, deterministic hashed bag-of-words embedding for a caption.

    Not semantic — just a stable per-caption vector so different prompts get
    different features (and the fitted net encodes that clip). The real generator
    replaces this with CLIP; here it only needs to be deterministic.
    """
    vec = np.zeros(dim, dtype=np.float64)
    for tok in caption.lower().split():
        h = int(hashlib.sha1(tok.encode("utf-8")).hexdigest()[:8], 16)
        vec[h % dim] += 1.0
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec


class NeuralMotionGenerator(nn.Module):
    """Two-layer MLP decoder: (phase + text) features → per-frame local offsets.

    Buffers (``feats``, ``root``, ``ref``) carry the deterministic per-run context
    so ``forward()`` returns a full ``(T,22,3)`` clip with no external input — this
    lets the weight-quantizer deep-copy the whole object and call it directly.
    Only ``fc1``/``fc2`` are parameters, so only they are weight-quantized.
    """

    def __init__(self, feat_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(feat_dim, hidden)
        self.fc2 = nn.Linear(hidden, (NUM_JOINTS - 1) * 3)
        self.act = nn.GELU()
        # context buffers (set by build_generator); placeholders keep shapes valid
        self.register_buffer("feats", torch.zeros(1, feat_dim))
        self.register_buffer("root", torch.zeros(1, 3))
        self.register_buffer("ref", torch.zeros(1, NUM_JOINTS, 3))

    def forward(self) -> torch.Tensor:
        T = self.feats.shape[0]
        off = self.fc2(self.act(self.fc1(self.feats)))       # (T, 63)
        local = off.reshape(T, NUM_JOINTS - 1, 3)
        pelvis = torch.zeros(T, 1, 3, dtype=local.dtype, device=local.device)
        local = torch.cat([pelvis, local], dim=1)            # (T,22,3) pelvis-local
        return local + self.root[:, None, :]

    def generate(self) -> np.ndarray:
        """Run the (possibly quantized) decoder → ``(T,22,3)`` float64 motion."""
        self.eval()
        with torch.no_grad():
            return self.forward().to(torch.float64).cpu().numpy()

    @property
    def reference_motion(self) -> np.ndarray:
        """The clean clip the FP32 net was fit to (for bone-length projection)."""
        return self.ref.to(torch.float64).cpu().numpy()


def _phase_features(T: int, n_harm: int, text: np.ndarray) -> np.ndarray:
    """Per-frame features: harmonics of the phase + the (broadcast) text vector."""
    phase = np.linspace(0.0, 1.0, T, endpoint=False)
    harm = []
    for k in range(1, n_harm + 1):
        harm.append(np.sin(2 * np.pi * k * phase))
        harm.append(np.cos(2 * np.pi * k * phase))
    feats = np.stack(harm, axis=1)                            # (T, 2*n_harm)
    text_tile = np.tile(text[None, :], (T, 1))                # (T, text_dim)
    return np.concatenate([feats, text_tile], axis=1).astype(np.float32)


def build_generator(target_motion: np.ndarray, caption: str = "", seed: int = 0,
                    hidden: int = 128, n_harm: int = 6, text_dim: int = 16,
                    steps: int = 300, lr: float = 5e-3) -> NeuralMotionGenerator:
    """Fit a :class:`NeuralMotionGenerator` to reproduce ``target_motion`` at FP32.

    The fit is deterministic (seeded) and fast (~300 Adam steps on a tiny net).
    After it, ``gen.generate()`` at FP32 ≈ the plausible target; weight-quantizing
    ``gen`` and calling ``generate()`` again produces the compressed generation.
    """
    torch.manual_seed(seed)
    target = np.asarray(target_motion, dtype=np.float64)
    T = target.shape[0]
    root = target[:, 0, :].copy()                             # pelvis trajectory
    local = target - root[:, None, :]                         # pelvis-local
    tgt_off = local[:, 1:, :].reshape(T, -1)                  # (T,63)

    text = _text_embedding(caption, text_dim)
    feats = _phase_features(T, n_harm, text)                  # (T,F)

    gen = NeuralMotionGenerator(feat_dim=feats.shape[1], hidden=hidden)
    gen.feats = torch.tensor(feats, dtype=torch.float32)
    gen.root = torch.tensor(root, dtype=torch.float32)
    gen.ref = torch.tensor(target, dtype=torch.float32)

    tgt = torch.tensor(tgt_off, dtype=torch.float32)
    opt = torch.optim.Adam([p for p in gen.parameters()], lr=lr)
    gen.train()
    for _ in range(steps):
        opt.zero_grad()
        off = gen.fc2(gen.act(gen.fc1(gen.feats)))
        loss = torch.mean((off - tgt) ** 2)
        loss.backward()
        opt.step()
    gen.eval()
    return gen
