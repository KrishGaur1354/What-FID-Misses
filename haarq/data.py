"""Load real motion (.npy, shape (T,22,3)) or generate procedural motion.

Every quantizer in this package works on a root/local decomposition:
  * root trajectory  x[:, 0, :]        -> kept at a fixed high bit-width
  * local offsets    x - x[:, 0:1, :]  -> the part we actually compress

Rationale: the root is a single joint, but its error translates the whole body,
so spending a few extra bits there is cheap and high-value. The compression
study is therefore an honest comparison over the 21 *local* joints.
"""
import numpy as np

from .skeleton import NUM_JOINTS, KINEMATIC_CHAINS


def load_motion(path):
    x = np.load(path).astype(np.float32)
    if x.ndim != 3 or x.shape[1:] != (NUM_JOINTS, 3):
        raise ValueError(f"expected motion of shape (T, 22, 3), got {x.shape}")
    return x


def to_local(x):
    """(T,22,3) -> (root (T,3), local (T,22,3)) with local[:,0]==0."""
    root = x[:, 0, :].copy()
    local = x - x[:, 0:1, :]
    return root, local


def from_local(root, local):
    """Inverse of to_local."""
    return local + root[:, None, :]


def synthetic_motion(T=100, fps=20, seed=0):
    """Procedural walk + mid-clip jump, with realistic temporal smoothness.

    Real mocap at 20 fps moves only a little between consecutive frames; we match
    that here (low-frequency, ~1 Hz gait; small amplitudes) so the fallback clip
    exercises the same temporal redundancy real motion has. This lets the whole
    benchmark run with zero downloads when no real .npy is available, while
    staying representative rather than adversarial.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fps
    x = np.zeros((T, NUM_JOINTS, 3), np.float32)

    # rest-pose heights spread along the body
    base_y = np.linspace(0.95, 1.6, NUM_JOINTS).astype(np.float32)
    x[:, :, 1] = base_y[None, :]

    # forward translation: the whole body drifts in +z (cancels in the local
    # frame, but keeps the absolute trajectory plausible)
    x[:, :, 2] += (0.6 * t)[:, None]

    # smooth ~1 Hz gait: amplitude grows toward the leaves of each chain
    gait = np.sin(2 * np.pi * 1.0 * t).astype(np.float32)
    breathe = np.sin(2 * np.pi * 1.0 * t).astype(np.float32)
    for chain in KINEMATIC_CHAINS:
        for k, j in enumerate(chain):
            x[:, j, 0] += (0.03 * k) * gait * (1.0 if j % 2 else -1.0)
            x[:, j, 1] += (0.008 * k) * breathe

    # a jump: a smooth Gaussian bump in the middle lifts the whole body
    jump = np.exp(-((t - t.mean()) ** 2) / (2 * 0.35 ** 2)).astype(np.float32)
    x[:, :, 1] += 0.4 * jump[:, None]

    # very light sensor-style noise (well below inter-frame motion)
    x += (0.0005 * rng.standard_normal(x.shape)).astype(np.float32)
    return x.astype(np.float32)


def frame_motion_energy(local):
    """Per-frame motion energy = mean joint speed (used by adaptive methods)."""
    vel = np.diff(local, axis=0, prepend=local[:1])      # (T,22,3)
    speed = np.linalg.norm(vel, axis=2).mean(axis=1)     # (T,)
    return speed.astype(np.float32)
