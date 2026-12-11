"""Physics-aware dequantization — a *family* of near-free geometric projections.

C3 shipped one projection (bone-length rescaling). The real-model results show why
one is not enough: at INT4 the dominant biomechanical artifact is **foot-slide**
(~0.31), which bone-length projection cannot touch (it is a rigid-bone fix, so it
drives bone-length CV -> 0 but leaves feet skating). Each physical failure mode
needs its own cheap post-hoc corrector. This module is that toolkit:

  * ``project_bone_lengths``  (re-exported)  -> bone-length CV        (rigid skeleton)
  * ``project_foot_contact``                 -> foot-slide            (planted feet)
  * ``project_joint_limits``                 -> joint-limit violation (hinge clamp)

All are O(T * joints), operate purely on ``(T, 22, 3)`` positions (no model, no
mesh), and compose. ``apply_projections`` chains a chosen subset and
``projection_report`` scores each biomech metric before/after so a paper table can
show *which projection fixes which failure* — the principled version of "our
method wins". Everything here runs on a CPU laptop against the downloaded real
clips; only the numbers on the real generator need the pod.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .skeleton import NUM_JOINTS, build_parents
from .biomech import biomech_report, _HINGES, _HINGE_LIMITS, _angle
from .bioquant import project_bone_lengths, reference_bone_lengths  # re-export

_L_FOOT, _R_FOOT = 10, 11


# --------------------------------------------------------------------------- #
# tree helpers
# --------------------------------------------------------------------------- #
def _children_of(parents: np.ndarray) -> Dict[int, List[int]]:
    ch: Dict[int, List[int]] = {j: [] for j in range(NUM_JOINTS)}
    for j, p in enumerate(parents):
        if p >= 0:
            ch[int(p)].append(j)
    return ch


def _descendants(parents: np.ndarray, root: int) -> List[int]:
    """All joints in ``root``'s subtree, excluding root itself (BFS order)."""
    ch = _children_of(parents)
    out, q = [], list(ch[root])
    while q:
        j = q.pop(0)
        out.append(j)
        q.extend(ch[j])
    return out


# --------------------------------------------------------------------------- #
# (foot-slide) contact anchoring
# --------------------------------------------------------------------------- #
def project_foot_contact(joints: np.ndarray, fps: int = 20,
                         contact_h: float = 0.05) -> np.ndarray:
    """Cancel horizontal sliding of the planted foot by a *cumulative* whole-body
    correction — the classic footskate-cleanup, done without IK.

    Each frame, the more-grounded foot (height < ``contact_h`` above the clip
    floor) is the support foot; its per-frame horizontal displacement is removed
    from the whole skeleton and *accumulated*, so the planted foot stays put while
    the global trajectory remains continuous (no per-frame jitter). Airborne
    frames hold the accumulated offset. Preserves all bone lengths (it is a rigid
    per-frame translation), so it composes cleanly with bone-length projection.
    """
    orig = np.asarray(joints, dtype=np.float64)     # read from the untouched clip
    out = orig.copy()
    T = out.shape[0]
    if T < 2:
        return out
    floor = orig[:, [_L_FOOT, _R_FOOT], 1].min()
    running = np.zeros(2)          # cumulative (x,z) correction applied so far
    prev_planted: set = set()
    for t in range(1, T):
        h = {_L_FOOT: orig[t, _L_FOOT, 1] - floor,
             _R_FOOT: orig[t, _R_FOOT, 1] - floor}
        planted = {j for j in (_L_FOOT, _R_FOOT) if h[j] < contact_h}
        # cancel the *common-mode* horizontal slide of feet in continuous contact.
        # Slides are read from the ORIGINAL positions (no feedback); subtracting the
        # mean reduces every planted foot's in-contact speed and never amplifies one.
        cont = planted & prev_planted
        if cont:
            slides = [orig[t, j][[0, 2]] - orig[t - 1, j][[0, 2]] for j in cont]
            running = running - np.mean(slides, axis=0)
        out[t, :, 0] += running[0]
        out[t, :, 2] += running[1]
        prev_planted = planted
    return out


# --------------------------------------------------------------------------- #
# (joint-limit) hinge clamping
# --------------------------------------------------------------------------- #
def _rodrigues(v: np.ndarray, axis: np.ndarray, theta: float) -> np.ndarray:
    """Rotate vector ``v`` about unit ``axis`` by ``theta`` radians."""
    n = np.linalg.norm(axis)
    if n < 1e-9:
        return v
    k = axis / n
    return (v * np.cos(theta)
            + np.cross(k, v) * np.sin(theta)
            + k * (k @ v) * (1.0 - np.cos(theta)))


def project_joint_limits(joints: np.ndarray) -> np.ndarray:
    """Clamp knee/elbow interior angles into physiological ranges by rotating the
    distal segment (and its subtree) rigidly about the hinge — preserves bone
    lengths, only removes hyperextension / over-flexion frames."""
    out = np.array(joints, dtype=np.float64, copy=True)
    parents = build_parents()
    T = out.shape[0]
    for name, (a, b, c) in _HINGES.items():
        lo, hi = _HINGE_LIMITS[name]
        subtree = [c] + _descendants(parents, c)      # move c and everything below it
        for t in range(T):
            v1 = out[t, a] - out[t, b]
            v2 = out[t, c] - out[t, b]
            ang = float(_angle(out[t, a][None], out[t, b][None], out[t, c][None])[0])
            if lo <= ang <= hi:
                continue
            target = min(max(ang, lo), hi)
            delta = np.radians(target - ang)
            axis = np.cross(v1, v2)
            if np.linalg.norm(axis) < 1e-9:           # degenerate (collinear) → any perp
                axis = np.cross(v1, np.array([1.0, 0.0, 0.0]))
                if np.linalg.norm(axis) < 1e-9:
                    axis = np.cross(v1, np.array([0.0, 1.0, 0.0]))
            # rotate the whole distal subtree about b; pick the sign that best hits target
            best = None
            for s in (delta, -delta):
                R_pivot = out[t, b]
                cand = out[t].copy()
                for j in subtree:
                    cand[j] = R_pivot + _rodrigues(out[t, j] - R_pivot, axis, s)
                new_ang = float(_angle(cand[a][None], cand[b][None], cand[c][None])[0])
                score = abs(new_ang - target)
                if best is None or score < best[0]:
                    best = (score, cand)
            out[t] = best[1]
    return out


# --------------------------------------------------------------------------- #
# orchestrator + report
# --------------------------------------------------------------------------- #
# name -> (callable, the biomech metric key it primarily targets)
_PROJECTORS = {
    "bone": ("bone-length CV", "bls_cv_mean"),
    "foot": ("foot-slide", "skate_ratio"),
    "joint": ("joint-limit", "jlv_rate"),
}


def apply_projections(joints: np.ndarray, which: Iterable[str] = ("bone", "foot", "joint"),
                      ref_len: Optional[np.ndarray] = None, fps: int = 20) -> np.ndarray:
    """Chain the requested projections. ``bone`` uses ``ref_len`` (defaults to the
    clip's own mean bone lengths). Order: bone -> foot -> joint (each corrector's
    output is a valid skeleton for the next)."""
    out = np.asarray(joints, dtype=np.float64)
    which = list(which)
    if "bone" in which:
        rl = ref_len if ref_len is not None else reference_bone_lengths(out)
        out = project_bone_lengths(out, rl)
    if "foot" in which:
        out = project_foot_contact(out, fps=fps)
    if "joint" in which:
        out = project_joint_limits(out)
    return out


def projection_report(joints: np.ndarray, ref_len: Optional[np.ndarray] = None,
                      fps: int = 20) -> Dict[str, dict]:
    """Score each biomech metric on the raw clip and after *each individual*
    projection, so a paper table can attribute every fix to a failure mode.

    Returns ``{"raw": <biomech_report>, "bone": {...}, "foot": {...},
    "joint": {...}, "all": {...}}`` — each value a full biomech report.
    """
    joints = np.asarray(joints, dtype=np.float64)
    rl = ref_len if ref_len is not None else reference_bone_lengths(joints)
    rep = {"raw": biomech_report(joints, fps=fps)}
    rep["bone"] = biomech_report(project_bone_lengths(joints, rl), fps=fps)
    rep["foot"] = biomech_report(project_foot_contact(joints, fps=fps), fps=fps)
    rep["joint"] = biomech_report(project_joint_limits(joints), fps=fps)
    rep["all"] = biomech_report(apply_projections(joints, ref_len=rl, fps=fps), fps=fps)
    return rep
