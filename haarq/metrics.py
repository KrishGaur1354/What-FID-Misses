"""Motion-quality metrics.

All are computed locally with no pretrained network, so the whole benchmark is
self-contained. Two of them are standard in the motion literature (MPJPE,
velocity error); `fid_lite` is an explicitly-labelled geometric stand-in for the
official HumanML3D FID (which needs the pretrained motion encoder). See README
for how to swap in the real FID/CLaM evaluator for a journal table.
"""
import numpy as np

from .skeleton import perceptual_weights


def mpjpe(a, b):
    """Mean Per-Joint Position Error (meters). Standard motion-reconstruction metric."""
    return float(np.linalg.norm(a - b, axis=-1).mean())


def weighted_mpjpe(a, b, weights=None):
    """Perceptual MPJPE: per-joint error weighted by kinematic-subtree importance.

    This is the metric the hierarchy-aware allocator optimises for, and the one
    where protecting core joints should pay off most.
    """
    if weights is None:
        weights = perceptual_weights()
    err = np.linalg.norm(a - b, axis=-1)          # (T, 22)
    w = weights[None, :]
    return float((err * w).sum() / (w.sum() * err.shape[0]))


def velocity_error(a, b):
    """MPJPE on first differences: penalises jitter / temporal artefacts."""
    va = np.diff(a, axis=0)
    vb = np.diff(b, axis=0)
    return float(np.linalg.norm(va - vb, axis=-1).mean())


def _frame_features(x):
    """Per-frame geometric feature: flattened positions + velocities."""
    T = x.shape[0]
    pos = x.reshape(T, -1)
    vel = np.diff(x, axis=0, prepend=x[:1]).reshape(T, -1)
    return np.concatenate([pos, vel], axis=1)


def fid_lite(real, fake, eps=1e-6):
    """Geometric FID-lite: Frechet distance between Gaussians fit to frame features.

    NOT the official HumanML3D FID (no learned motion encoder). It is a fast,
    reproducible distribution distance useful for *relative* comparison of
    quantizers on the same clip. Lower is better.
    """
    fr = _frame_features(real)
    ff = _frame_features(fake)
    mu_r, mu_f = fr.mean(0), ff.mean(0)
    cov_r = np.cov(fr, rowvar=False) + eps * np.eye(fr.shape[1])
    cov_f = np.cov(ff, rowvar=False) + eps * np.eye(ff.shape[1])

    diff = mu_r - mu_f
    # sqrt of product of covariances via eigen-decomposition (symmetric PSD)
    from scipy.linalg import sqrtm
    covmean = sqrtm(cov_r @ cov_f)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(cov_r + cov_f - 2.0 * covmean))


def all_metrics(real, fake):
    return {
        "mpjpe_mm": mpjpe(real, fake) * 1000.0,
        "w_mpjpe_mm": weighted_mpjpe(real, fake) * 1000.0,
        "vel_err_mm": velocity_error(real, fake) * 1000.0,
        "fid_lite": fid_lite(real, fake),
    }
