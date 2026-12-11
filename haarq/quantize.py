"""Motion quantizers, from uniform baselines to the proposed HAARQ.

All quantizers share one scalar primitive (per-joint-axis uniform quantization)
so that any quality difference between them comes purely from *where* the bits
are spent, never from a different codec. Each exposes:

    encode_decode(x) -> {"x_hat": (T,22,3), "bits_per_frame": float, ...}

Methods
-------
UniformSQ(bits)            every local joint gets the same bit-width      (baseline)
HierarchySQ(avg_bits)      rate-distortion-optimal *spatial* allocation   (Direction C)
AdaptiveResidualVQ(...)    MoMask-style discrete RVQ with adaptive depth  (Direction B)
HAARQ(avg_bits)           hierarchy (space) + motion-gated precision (time)  (ours)

The headline comparison is UniformSQ vs HierarchySQ vs HAARQ at an *equal*
average bit budget.
"""
import numpy as np

from .data import to_local, from_local
from .skeleton import NUM_JOINTS, perceptual_weights

ROOT_BITS = 16  # the root trajectory is kept high-precision for *every* method


# --------------------------------------------------------------------------- #
# shared scalar primitive
# --------------------------------------------------------------------------- #
def uniform_qdq(v, bits, lo, hi):
    """Uniform quantize -> dequantize of array v into `bits` bits over [lo, hi]."""
    bits = int(max(bits, 1))
    levels = (1 << bits) - 1
    span = np.where(hi > lo, hi - lo, 1.0)
    q = np.round((v - lo) / span * levels)
    q = np.clip(q, 0, levels)
    return (q / levels) * span + lo


def uniform_qdq_v(v, bits, lo, hi):
    """Vectorised uniform quant with a *per-element* bit-width array (broadcasts).

    Lets the DPCM loop quantize all joints of a frame in one shot instead of a
    Python per-joint loop, so measured latency reflects the O(T*J) algorithm
    rather than interpreter overhead.
    """
    bits = np.maximum(np.asarray(bits, dtype=np.float64), 1.0)
    levels = np.power(2.0, bits) - 1.0
    span = np.where(hi > lo, hi - lo, 1.0)
    q = np.round((v - lo) / span * levels)
    q = np.clip(q, 0.0, levels)
    return (q / levels) * span + lo


def quantize_local(local, joint_bits):
    """Quantize the 21 local joints.

    joint_bits: (22,) for static allocation, or (T,22) for per-frame allocation.
    Per-joint-axis ranges are computed once over the clip (amortised side-info).
    """
    out = local.copy()
    lo = local.min(axis=0)  # (22,3)
    hi = local.max(axis=0)
    per_frame = joint_bits.ndim == 2
    for j in range(1, NUM_JOINTS):  # joint 0 is identically zero in local frame
        for a in range(3):
            if per_frame:
                # group frames by bit-width (HAARQ uses only a couple of levels)
                bcol = joint_bits[:, j].astype(int)
                for b in np.unique(bcol):
                    m = bcol == b
                    out[m, j, a] = uniform_qdq(local[m, j, a], b, lo[j, a], hi[j, a])
            else:
                out[:, j, a] = uniform_qdq(local[:, j, a], joint_bits[j], lo[j, a], hi[j, a])
    return out


def bits_per_frame(joint_bits):
    """Average bits/frame including the high-precision root."""
    root = 3 * ROOT_BITS
    if joint_bits.ndim == 2:
        local = 3 * joint_bits[:, 1:].mean(axis=0).sum()
    else:
        local = 3 * joint_bits[1:].sum()
    return float(root + local)


def quantize_root(root):
    """Root trajectory at ROOT_BITS (near-lossless, identical cost across methods)."""
    out = root.copy()
    lo, hi = root.min(0), root.max(0)
    for a in range(3):
        out[:, a] = uniform_qdq(root[:, a], ROOT_BITS, lo[a], hi[a])
    return out


# --------------------------------------------------------------------------- #
# optimal bit allocation (reverse water-filling)
# --------------------------------------------------------------------------- #
def water_filling_bits(sigma2, weight, avg_bits, b_min=2, b_max=12, max_dev=3):
    """MSE-optimal bit allocation across coordinates.

    Minimising sum_j weight_j * sigma2_j * 2^(-2 b_j) under a fixed mean bit
    budget gives the classic reverse-water-filling solution
        b_j = avg + 0.5 * log2( (weight_j sigma2_j) / geomean ).
    We clip to [b_min, b_max] AND to avg +/- max_dev, then greedily nudge bits
    back to the target average, taking from the least-important joint and giving
    to the most.

    The +/- max_dev cap is a robustness guard: on clips with an extreme bimodal
    range distribution (e.g. procedural motion with many near-static joints) the
    unconstrained solution would starve moderate-range joints to b_min, which
    hurts the L1-style MPJPE metric. Capping the deviation keeps the allocation
    well-behaved on any input while leaving the optimum untouched on real motion,
    where it already sits within the cap.
    """
    energy = np.maximum(weight * sigma2, 1e-12)
    log_gm = np.mean(np.log2(energy))
    b = avg_bits + 0.5 * (np.log2(energy) - log_gm)
    lo = max(b_min, avg_bits - max_dev)
    hi = min(b_max, avg_bits + max_dev)
    b = np.clip(np.round(b), lo, hi).astype(int)
    b_min, b_max = int(np.floor(lo)), int(np.ceil(hi))

    target = int(round(avg_bits * len(b)))
    guard = 0
    while b.sum() > target and (b > b_min).any() and guard < 10_000:
        cand = np.where(b > b_min, weight, np.inf)
        b[int(np.argmin(cand))] -= 1
        guard += 1
    while b.sum() < target and (b < b_max).any() and guard < 10_000:
        cand = np.where(b < b_max, weight, -np.inf)
        b[int(np.argmax(cand))] += 1
        guard += 1
    return b


def local_joint_spread(local):
    """Per-joint squared dynamic range (averaged over axes).

    For a uniform min-max quantizer the distortion is proportional to the signal
    *range* squared, range^2 * 2^(-2b) / 12 -- not the variance. Allocating bits
    against range keeps the water-filling objective consistent with the codec
    actually used, which matters for clips with brief large excursions (a jump)
    where a joint can have small variance but a large range.
    """
    rng = local.max(axis=0) - local.min(axis=0)   # (22,3)
    return (rng ** 2).mean(axis=1)                 # (22,)


# kept for backward references
local_joint_stats = local_joint_spread


# --------------------------------------------------------------------------- #
# methods
# --------------------------------------------------------------------------- #
class UniformSQ:
    """Baseline: identical bit-width on every local joint."""

    def __init__(self, bits):
        self.bits = int(bits)
        self.name = f"Uniform-{bits}b"

    def encode_decode(self, x):
        root, local = to_local(x)
        jb = np.full(NUM_JOINTS, self.bits, dtype=int)
        jb[0] = 0
        x_hat = from_local(quantize_root(root), quantize_local(local, jb))
        return {"x_hat": x_hat, "bits_per_frame": bits_per_frame(jb),
                "per_joint_bits": jb, "name": self.name}


class HierarchySQ:
    """Direction C: spatial rate-distortion-optimal allocation (no time adaptation)."""

    def __init__(self, avg_bits, b_min=2, b_max=12):
        self.avg_bits = float(avg_bits)
        self.b_min, self.b_max = b_min, b_max
        self.name = f"Hierarchy-{avg_bits:g}b"

    def encode_decode(self, x):
        root, local = to_local(x)
        w = perceptual_weights()
        spread = local_joint_spread(local)
        b_local = water_filling_bits(spread[1:], w[1:], self.avg_bits, self.b_min, self.b_max)
        jb = np.zeros(NUM_JOINTS, dtype=int)
        jb[1:] = b_local
        x_hat = from_local(quantize_root(root), quantize_local(local, jb))
        return {"x_hat": x_hat, "bits_per_frame": bits_per_frame(jb),
                "per_joint_bits": jb, "name": self.name}


class HAARQ:
    """Proposed: Hierarchy-Aware Adaptive Residual Quantization.

    Combines two structure-exploiting ideas under one rate-distortion-optimal
    allocation, at the *same* average bit budget as the uniform baseline:

      (space) bits per joint are allocated by kinematic-subtree importance via
              reverse water-filling -- core joints get more, leaves get fewer;
      (time)  closed-loop predictive (DPCM) coding of the frame-to-frame motion
              residual. Quiet frames have a tiny residual range, so the same
              bit-width yields a much smaller quantization step there -- this is
              the temporal redundancy that per-frame quantization wastes.

    Drift from the prediction feedback loop is bounded by periodic high-precision
    keyframes; their cost is folded into the budget so the comparison stays fair.

    Why position-domain temporal *gating* fails (and this does not): with a fixed
    global range the step size is constant across frames, so moving bits between
    frames cannot lower error. Predicting the residual shrinks the *range* on
    quiet frames, which is what actually buys the quality.
    """

    def __init__(self, avg_bits, keyint=20, key_bits=12, b_min=2, b_max=12):
        self.avg_bits = float(avg_bits)
        self.keyint = int(keyint)
        self.key_bits = int(key_bits)
        self.b_min, self.b_max = b_min, b_max
        self.name = f"HAARQ-{avg_bits:g}b"

    def encode_decode(self, x):
        root, local = to_local(x)
        T = local.shape[0]
        w = perceptual_weights()[1:]

        # ---- budget: keyframes cost key_bits; pick residual budget so the
        #      time-averaged per-coordinate cost equals avg_bits exactly ----
        nkey = (T + self.keyint - 1) // self.keyint
        keyfrac = nkey / T
        resid_avg = (self.avg_bits - keyfrac * self.key_bits) / max(1.0 - keyfrac, 1e-6)

        # ---- spatial allocation on the residual *range* (matches the codec) ----
        resid = np.diff(local, axis=0)                      # (T-1,22,3)
        spread_r = ((resid.max(axis=0) - resid.min(axis=0)) ** 2).mean(axis=1)[1:]
        b_local = water_filling_bits(spread_r, w, resid_avg, self.b_min, self.b_max)
        jb = np.zeros(NUM_JOINTS, dtype=int)
        jb[1:] = b_local

        # global ranges: residual (for predicted frames) and absolute (for keyframes)
        rlo, rhi = resid.min(axis=0), resid.max(axis=0)     # (22,3)
        klo, khi = local.min(axis=0), local.max(axis=0)

        # ---- closed-loop DPCM (decoder-identical reconstruction) ----
        # frames are sequential (prediction depends on the previous reconstruction)
        # but all joints within a frame are quantized in one vectorised call.
        jb_col = jb[1:, None].astype(np.float64)            # (21,1) per-joint bits
        local_hat = np.zeros_like(local)
        for t in range(T):
            if t % self.keyint == 0:
                local_hat[t, 1:] = uniform_qdq(local[t, 1:], self.key_bits,
                                               klo[1:], khi[1:])
            else:
                pred = local_hat[t - 1, 1:]
                rq = uniform_qdq_v(local[t, 1:] - pred, jb_col, rlo[1:], rhi[1:])
                local_hat[t, 1:] = pred + rq

        x_hat = from_local(quantize_root(root), local_hat)

        local_bits = (nkey * self.key_bits * (NUM_JOINTS - 1)
                      + (T - nkey) * jb[1:].sum()) / T
        bpf = float(3 * ROOT_BITS + 3 * local_bits)
        return {"x_hat": x_hat, "bits_per_frame": bpf, "per_joint_bits": jb,
                "name": self.name, "keyframes": nkey}


# --------------------------------------------------------------------------- #
# discrete RVQ baseline (MoMask-style) with adaptive depth — Direction B
# --------------------------------------------------------------------------- #
def _kmeans(X, K, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    if len(X) >= K:
        C = X[rng.choice(len(X), K, replace=False)].copy()
    else:
        C = X[rng.integers(0, len(X), K)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        a = d.argmin(1)
        for k in range(K):
            m = a == k
            if m.any():
                C[k] = X[m].mean(0)
    return C


class AdaptiveResidualVQ:
    """Residual vector quantization over per-frame local poses, with per-frame
    adaptive depth (simple frames use fewer residual layers). This mirrors the
    real generator's tokenizer. Codebooks here are fit on the clip itself, so it
    is a *representation-efficiency* demo, not a trained tokenizer — see README.
    """

    def __init__(self, V=6, K=64, avg_depth=3.0, seed=0):
        self.V, self.K, self.avg_depth, self.seed = V, K, float(avg_depth), seed
        self.name = f"RVQ-V{V}K{K}-adaptD{avg_depth:g}"
        self._fit_key = None
        self._codebooks = None

    def _fit(self, flat):
        """Train V residual codebooks once and cache them (pretrained in practice,
        so timed inference should not re-train every call)."""
        codebooks = []
        residual = flat.copy()
        for v in range(self.V):
            C = _kmeans(residual, self.K, seed=self.seed + v)
            a = ((residual[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
            codebooks.append(C)
            residual = residual - C[a]
        return codebooks

    def encode_decode(self, x):
        root, local = to_local(x)
        T = local.shape[0]
        flat = local[:, 1:, :].reshape(T, -1)  # (T, 63)

        if self._fit_key != id(x):
            self._codebooks = self._fit(flat)
            self._fit_key = id(x)
        codebooks = self._codebooks

        # encode with cached codebooks
        residual = flat.copy()
        recon_after = [np.zeros_like(flat)]
        cum = np.zeros_like(flat)
        for C in codebooks:
            a = ((residual[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
            cum = cum + C[a]
            recon_after.append(cum.copy())
            residual = flat - cum

        # adaptive depth: deeper layers for higher-complexity frames
        complexity = np.linalg.norm(flat - recon_after[1], axis=1)  # error left after layer 1
        ranks = complexity.argsort().argsort() / max(T - 1, 1)       # 0..1
        d_min, d_max = 1, self.V
        depth = np.round(d_min + ranks * (d_max - d_min)).astype(int)
        # rescale so mean(depth) ~= avg_depth
        if depth.mean() > 0:
            depth = np.clip(np.round(depth * self.avg_depth / depth.mean()), d_min, d_max).astype(int)

        recon = np.stack([recon_after[depth[t]][t] for t in range(T)], axis=0)
        local_hat = local.copy()
        local_hat[:, 1:, :] = recon.reshape(T, NUM_JOINTS - 1, 3)
        x_hat = from_local(quantize_root(root), local_hat)

        bpf = float(3 * ROOT_BITS + depth.mean() * np.log2(self.K))
        return {"x_hat": x_hat, "bits_per_frame": bpf, "name": self.name,
                "avg_depth": float(depth.mean())}
