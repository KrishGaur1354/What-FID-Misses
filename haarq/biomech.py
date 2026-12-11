"""Biomechanics-aware plausibility metrics (edge-motion-bench §8.5).

Re-implemented from the HumanScore paper (arXiv:2604.20157) description, adapted
to the 22-joint HumanML3D skeleton. These operate purely on (T, 22, 3) joint
positions plus the kinematic tree -- no mesh, no learned network -- so they are
fully reproducible and self-contained.

The point they exist to make (contribution C2): quantizing a motion generator
leaves distribution/FID-style quality nearly untouched while these physical
plausibility scores degrade sharply. FID is blind to what compression breaks.

Paper grounding (kept faithful to the sources, not invented):
  * HumanScore (arXiv:2604.20157) -- video-level violation aggregation is not a
    bare frequency (mean of a binary flag). Each metric folds three aspects:
    frequency r, severity s, and persistence p (longest consecutive violated
    run), combined as D = alpha*r + beta*s + gamma*p with alpha,beta,gamma =
    0.5,0.3,0.2, then Score = 100*(1-D). `aggregate_violations` implements that
    triplet so our rates match the paper's definition, not an approximation.
  * BioVAE (arXiv:2503.06151) -- introduces two frequency-domain physical
    metrics, Velocity Consistency (VC) and Acceleration Consistency (AC), that
    read the balance of low-frequency (stable torso) vs high-frequency (agile
    limb) spectral energy. Quantization jitter injects high-frequency energy, so
    VC/AC shift measurably even when position error stays small -- exactly the
    kind of physical signal FID cannot see. `spectral_consistency` implements
    BioVAE eq. (12).

Every function takes `joints`: (T, 22, 3) float array, fps default 20 (HumanML3D).
Each returns a small dict; `biomech_report` flattens them into one row.
"""
import numpy as np

from .skeleton import NUM_JOINTS, build_parents, KINEMATIC_CHAINS
from .skeletons import HML3D

# --------------------------------------------------------------------------- #
# skeleton derivatives
# --------------------------------------------------------------------------- #

def bone_edges(spec=None):
    """The (parent, child) bone edges: 21 for HumanML3D (default), 20 for KIT-ML."""
    if spec is not None and spec is not HML3D:
        return spec.bone_edges()
    parents = build_parents()
    return [(int(p), int(j)) for j, p in enumerate(parents) if p >= 0]


# interior hinge joints we check flexion limits on, as (parent, joint, child).
# Angles are the interior angle of the two adjacent bones at `joint`; a fully
# straight limb reads ~180 deg, a flexed one reads smaller.
_HINGES = {
    "l_knee": (1, 4, 7),      # l_hip - l_knee - l_ankle
    "r_knee": (2, 5, 8),      # r_hip - r_knee - r_ankle
    "l_elbow": (16, 18, 20),  # l_shoulder - l_elbow - l_wrist
    "r_elbow": (17, 19, 21),  # r_shoulder - r_elbow - r_wrist
}

# physiological flexion range for the interior bone angle, in degrees.
# knees/elbows cannot straighten past ~180 (hyperextension) nor flex past a
# floor; anything outside is anatomically implausible. Ranges are deliberately
# generous so GT motion sits comfortably inside and only real violations trip.
_HINGE_LIMITS = {
    "l_knee": (25.0, 181.0),
    "r_knee": (25.0, 181.0),
    "l_elbow": (20.0, 181.0),
    "r_elbow": (20.0, 181.0),
}


def _angle(a, b, c):
    """Interior angle at b for the triple a-b-c, per frame, in degrees. (T,)"""
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    cos = (v1 * v2).sum(-1) / np.maximum(n1 * n2, 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


# --------------------------------------------------------------------------- #
# HumanScore video-level aggregation (arXiv:2604.20157, supp. F.1)
# --------------------------------------------------------------------------- #

# weights on (frequency, severity, persistence); the paper's shared defaults.
_RSP_ALPHA, _RSP_BETA, _RSP_GAMMA = 0.5, 0.3, 0.2


def _longest_run(flags):
    """Length of the longest consecutive True segment in a 1-D bool array."""
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def aggregate_violations(flags, severity=None):
    """HumanScore frequency/severity/persistence aggregation for a per-frame
    (or per-frame-per-joint) violation signal.

    ``flags``    -- bool array, True where a frame violates the constraint.
    ``severity`` -- optional float array in [0, 1], how bad each violating frame
                    is; defaults to the flags themselves (binary severity).

    Returns r (frequency = mean flag), s (severity conditioned on violations),
    p (persistence = longest violated run / T), the combined distortion D, and a
    0..100 Score (higher = more plausible), matching HumanScore's definition.
    """
    flags = np.asarray(flags).reshape(-1).astype(bool)
    T = max(flags.size, 1)
    sev = flags.astype(float) if severity is None else np.asarray(severity).reshape(-1)
    r = float(flags.mean())
    denom = max(int(flags.sum()), 1)
    s = float(sev[flags].sum() / denom) if flags.any() else 0.0
    p = float(_longest_run(flags) / T)
    D = _RSP_ALPHA * r + _RSP_BETA * s + _RSP_GAMMA * p
    return {"r": r, "s": s, "p": p, "D": float(D),
            "score": float(100.0 * (1.0 - min(max(D, 0.0), 1.0)))}


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #

def bone_length_stability(joints, tau_bl=0.05, spec=None):
    """A rigid skeleton has constant bone lengths; quantization warps them.

    Returns per-bone coefficient of variation (std/mean over time) and the
    fraction of (frame, bone) pairs whose length deviates from the bone's mean
    by more than `tau_bl` (default 5%).
    """
    edges = bone_edges(spec)
    lengths = np.stack(
        [np.linalg.norm(joints[:, c] - joints[:, p], axis=-1) for p, c in edges],
        axis=1,
    )  # (T, 21)
    mean = lengths.mean(0)
    cv = lengths.std(0) / np.maximum(mean, 1e-8)
    rel_dev = np.abs(lengths - mean[None]) / np.maximum(mean[None], 1e-8)
    # HumanScore-style: a frame violates if any bone deviates > tau_bl; severity
    # is the worst relative deviation that frame, saturated at 1.
    frame_flags = (rel_dev > tau_bl).any(axis=1)
    frame_sev = np.minimum(rel_dev.max(axis=1) / max(tau_bl, 1e-8) - 1.0, 1.0)
    frame_sev = np.clip(frame_sev, 0.0, 1.0)
    agg = aggregate_violations(frame_flags, frame_sev)
    return {
        "bls_cv_mean": float(cv.mean()),
        "bls_cv_per_bone": cv,
        "violation_rate": float((rel_dev > tau_bl).mean()),
        "score": agg["score"],
        "rsp": (agg["r"], agg["s"], agg["p"]),
    }


def joint_limit_violation(joints, spec=None):
    """Flag hinge-joint angles outside physiological flexion ranges."""
    hinges, limits = (_HINGES, _HINGE_LIMITS) if spec is None else (spec.hinges, spec.hinge_limits)
    per_joint = {}
    viol = []
    for name, (a, b, c) in hinges.items():
        ang = _angle(joints[:, a], joints[:, b], joints[:, c])
        lo, hi = limits[name]
        rate = float(((ang < lo) | (ang > hi)).mean())
        per_joint[name] = rate
        viol.append(rate)
    return {"jlv_rate": float(np.mean(viol)), "per_joint_rate": per_joint}


def kinematic_extremes(joints, fps=20, tau_v=10.0, tau_a=200.0):
    """Per-joint linear velocity / acceleration; flag biomechanical extremes.

    tau_v in m/s (world-class sprint hand speed ~ a few m/s; >10 is implausible),
    tau_a in m/s^2. Both rise under quantization jitter.
    """
    vel = np.diff(joints, axis=0) * fps            # (T-1, 22, 3)
    acc = np.diff(vel, axis=0) * fps               # (T-2, 22, 3)
    speed = np.linalg.norm(vel, axis=-1)
    accel = np.linalg.norm(acc, axis=-1)
    return {
        "vel_viol_rate": float((speed > tau_v).mean()),
        "acc_viol_rate": float((accel > tau_a).mean()),
        "max_vel": float(speed.max()),
        "max_acc": float(accel.max()),
    }


def motion_smoothness(joints, fps=20):
    """Mean squared jerk -> dimensionless log-jerk. Higher = jittery."""
    jerk = np.diff(joints, n=3, axis=0) * (fps ** 3)   # (T-3, 22, 3)
    msj = float((jerk ** 2).sum(-1).mean())
    return {"log_jerk_mean": float(np.log(msj + 1e-8)), "mean_sq_jerk": msj}


def foot_skate(joints, fps=20, contact_h=0.05, spec=None):
    """Horizontal foot sliding while the foot is near the ground.

    Foot joints are l_foot=10, r_foot=11. Height is the y axis. During ground
    contact (y < contact_h above the clip's floor) a physical foot is planted;
    horizontal drift there is skate.
    """
    feet = _FEET if spec is None else spec.feet
    floor = joints[:, list(feet), 1].min()
    skate = []
    for j in feet:
        h = joints[:, j, 1] - floor
        horiz = np.linalg.norm(np.diff(joints[:, j, [0, 2]], axis=0), axis=-1) * fps
        contact = (h[:-1] < contact_h)
        if contact.any():
            skate.append(float(horiz[contact].mean()))
    return {"skate_ratio": float(np.mean(skate)) if skate else 0.0}


# --------------------------------------------------------------------------- #
# Phase A3: ground-contact metrics (BioVAE / ReinDiffuse) and the two CAI-study metrics
# --------------------------------------------------------------------------- #
#
# HumanML3D joints are floor-aligned (the lowest joint of the source clip sits at
# y = 0) and recover_from_ric keeps that frame, so the ground plane is y = 0 here,
# not the per-clip minimum that `foot_skate` uses.
#
# HumanML3D's 263-d features end with 4 foot-contact labels, for joints
# (7 l_ankle, 10 l_foot, 8 r_ankle, 11 r_foot) in that order. They are set from foot
# speed alone: squared displacement to the next frame below 0.002 m^2 (feet_thre).

_ROOT = 0
_FEET = (10, 11)                               # left / right foot (toe) joints
CONTACT_JOINTS = (7, 10, 8, 11)                # order of feature channels 259:263
FEET_THRE = 0.002                              # HumanML3D foot_detect threshold, m^2/frame


def ground_contact_metrics(joints, ground=0.0, float_tau=0.05, clip_tau=0.05, spec=None):
    """Floating, ground penetration and foot clipping in metres, mean over frames.

    BioVAE (IEEE TMM 2026, eq. 14-16) takes these from ReinDiffuse (arXiv:2410.07296,
    sec. 5.1), whose evaluation reports the distances themselves. With h_t the height
    of the lowest joint at frame t and d_t the distance between the two foot joints:

      * floating           = mean_t (h_t - 0.05) * [h_t > 0.05]
      * ground_penetration = mean_t (0 - h_t)    * [h_t < 0]
      * foot_clipping      = mean_t d_t          * [d_t < 0.05]

    BioVAE's text says the clipping flag is 1 when the feet are *farther* than 5 cm
    apart; its own real-motion value (0.000) only fits ReinDiffuse's "closer than 5 cm",
    which is used here. As defined, clipping is 0 both for feet apart and for feet
    exactly on top of each other, so read it together with the other metrics. BioVAE
    reports all of these as "closer to real motion is better", not "smaller is better".
    """
    h = joints[..., 1].min(axis=1) - ground                       # (T,)
    feet = _FEET if spec is None else spec.feet
    d = np.linalg.norm(joints[:, feet[0]] - joints[:, feet[1]], axis=-1)
    return {
        "floating": float(np.where(h > float_tau, h - float_tau, 0.0).mean()),
        "ground_penetration": float(np.where(h < 0.0, -h, 0.0).mean()),
        "foot_clipping": float(np.where(d < clip_tau, d, 0.0).mean()),
    }


def average_jerk(joints, fps=20, root=_ROOT):
    """Average jerk in m/s^3, IEEE CAI 2026 comparative study (Ozcetin et al.), eq. 10.

    J = 1/(M (T-3)) sum_m sum_k ||r_m[k]||, with r_m[k] the third finite difference of
    joint m's position relative to the root, scaled by fps^3, and M all joints of the
    skeleton (the root's own relative jerk is 0 but it is counted, as in the formula).
    The study's eq. 10 then averages this per-clip value over clips.
    """
    rel = joints - joints[:, root:root + 1]
    jerk = np.diff(rel, n=3, axis=0) * float(fps) ** 3            # (T-3, M, 3)
    return float(np.linalg.norm(jerk, axis=-1).mean())


def detect_contacts(joints, thres=FEET_THRE, spec=None):
    """HumanML3D's foot_detect on joint positions: (T-1, 4) contact flags for
    CONTACT_JOINTS, 1 where the joint moves less than sqrt(thres) to the next frame."""
    p = joints[:, list(CONTACT_JOINTS if spec is None else spec.contact_joints)]
    return ((np.diff(p, axis=0) ** 2).sum(-1) < thres).astype(np.float64)


def foot_sliding(joints, fps=20, contacts=None, spec=None):
    """Foot sliding in m/s, IEEE CAI 2026 comparative study, eq. 11.

    FS = 1/T sum_{t=1}^{T-1} sum_{j in feet} c_{t,j} ||p^xz_{t+1,j} - p^xz_{t,j}||,
    the horizontal foot displacement during ground contact, summed over the foot joints
    and averaged over all T frames (not only contact frames). The formula is in metres
    per frame; the study reports m/s, so the result is multiplied by fps.

    ``contacts``: (>= T-1, 4) labels for CONTACT_JOINTS, e.g. the last four channels of
    the HumanML3D features the joints were recovered from (thresholded at 0.5 for
    generated motion). Without them they are detected from the joints with HumanML3D's
    own rule (``detect_contacts``), which is how the ground-truth labels were made.
    """
    T = joints.shape[0]
    if T < 2:
        return 0.0
    cj = CONTACT_JOINTS if spec is None else spec.contact_joints
    c = detect_contacts(joints, spec=spec) if contacts is None else np.asarray(contacts, dtype=np.float64)[:T - 1]
    p = joints[:, list(cj)][:, :, [0, 2]]                         # (T, 4, 2)
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1)            # (T-1, 4)
    return float((c[:T - 1] * step).sum() / T * fps)


def foot_sliding_height(joints, fps=20, ground=0.0, contact_h=0.05, spec=None):
    """``foot_sliding`` with contact defined by height instead of speed.

    Same formula (CAI eq. 11), but a foot joint is in contact over a frame step when it
    is below ``contact_h`` (5 cm, the GMD / ReinDiffuse convention) at both ends.
    HumanML3D's speed-based labels cannot see a planted foot that slides fast, because
    fast movement is exactly what makes them read "no contact"; this variant can.
    """
    T = joints.shape[0]
    if T < 2:
        return 0.0
    p = joints[:, list(CONTACT_JOINTS if spec is None else spec.contact_joints)]
    low = (p[..., 1] - ground) < contact_h
    c = (low[:-1] & low[1:]).astype(np.float64)
    step = np.linalg.norm(np.diff(p[..., [0, 2]], axis=0), axis=-1)
    return float((c * step).sum() / T * fps)


def foot_contact_terms(joints, contacts=None, ground=0.0, contact_h=0.05, spec=None):
    """Per-clip pieces of the two foot-sliding measures, so sliding can be normalised by
    contact time (review of 7 Dec 2026; protocol in the authors' research log 2026-12-07e).

    ``foot_sliding`` (CAI eq. 11) divides the contact-weighted horizontal displacement by
    all T frames, so it mixes how fast a planted foot slides with how often a foot is in
    contact. These terms separate the two. For each contact definition (``fs``: the model's
    contact labels as in ``foot_sliding``; ``fsh``: height below ``contact_h`` at both ends
    of a step, as in ``foot_sliding_height``):

      * ``<p>_contact_disp``  sum over contact (step, foot joint) pairs of the horizontal
                              displacement, metres (``foot_sliding`` = disp / T * fps)
      * ``<p>_contact_steps`` number of contact (step, foot joint) pairs
      * ``<p>_no_contact``    1.0 if the clip has no contact pair, else 0.0
      * ``fs_all_steps``      (T - 1) x number of foot joints, the denominator of a contact rate

    All are finite, so means over clips aggregate them: pooled sliding speed while in contact
    = mean(disp) / mean(steps) * fps, contact rate = mean(steps) / mean(all_steps). Clips
    without contact add nothing to either sum and are counted by ``<p>_no_contact``.
    """
    T = joints.shape[0]
    cj = list(CONTACT_JOINTS if spec is None else spec.contact_joints)
    n_steps = max(T - 1, 0)
    out = {"fs_all_steps": float(n_steps * len(cj))}
    if T < 2:
        for p in ("fs", "fsh"):
            out.update({f"{p}_contact_disp": 0.0, f"{p}_contact_steps": 0.0, f"{p}_no_contact": 1.0})
        return out
    p = joints[:, cj]
    step = np.linalg.norm(np.diff(p[..., [0, 2]], axis=0), axis=-1)            # (T-1, J)
    c = detect_contacts(joints, spec=spec) if contacts is None else np.asarray(contacts, dtype=np.float64)[:T - 1]
    low = (p[..., 1] - ground) < contact_h
    ch = (low[:-1] & low[1:]).astype(np.float64)
    for name, cc in (("fs", c[:T - 1]), ("fsh", ch)):
        n = float(cc.sum())
        out.update({f"{name}_contact_disp": float((cc * step).sum()),
                    f"{name}_contact_steps": n, f"{name}_no_contact": float(n == 0.0)})
    return out


def biomech_report(joints, fps=None, contacts=None, spec=None):
    """Run every metric and flatten to one row the benchmark can aggregate.

    ``contacts``: optional (T-1, 4) foot-contact labels for ``foot_sliding``.
    ``spec``: a ``haarq.skeletons.SkeletonSpec`` (default HumanML3D). Joints are converted
    to metres with ``spec.unit_to_m`` and ``fps`` defaults to ``spec.fps``.
    """
    joints = np.asarray(joints, dtype=np.float64)
    if spec is not None and spec is not HML3D:
        joints = joints * spec.require_units()
    fps = (spec.fps if spec is not None else 20) if fps is None else fps
    sk = None if spec is None or spec is HML3D else spec
    bls = bone_length_stability(joints, spec=sk)
    jlv = joint_limit_violation(joints, spec=sk)
    kin = kinematic_extremes(joints, fps=fps)
    sm = motion_smoothness(joints, fps=fps)
    fs = foot_skate(joints, fps=fps, spec=sk)
    gc = ground_contact_metrics(joints, spec=sk)
    row = {
        "bls_cv_mean": bls["bls_cv_mean"],
        "bls_violation_rate": bls["violation_rate"],
        "jlv_rate": jlv["jlv_rate"],
        "vel_viol_rate": kin["vel_viol_rate"],
        "acc_viol_rate": kin["acc_viol_rate"],
        "max_vel": kin["max_vel"],
        "max_acc": kin["max_acc"],
        "log_jerk_mean": sm["log_jerk_mean"],
        "skate_ratio": fs["skate_ratio"],
        **gc,
        "avg_jerk": average_jerk(joints, fps=fps, root=_ROOT if sk is None else sk.root),
        "foot_sliding": foot_sliding(joints, fps=fps, contacts=contacts, spec=sk),
        "foot_sliding_h": foot_sliding_height(joints, fps=fps, spec=sk),
        **foot_contact_terms(joints, contacts=contacts, spec=sk),       # added 2026-12-07
    }
    # a single 0..1-ish plausibility-violation index for headline plots: the mean
    # of the four violation-rate style signals (bone, joint-limit, vel, acc). The
    # Phase A3 metrics above are reported alongside it and are NOT part of the index,
    # so every earlier number stays comparable.
    row["violation_index"] = float(np.mean([
        row["bls_violation_rate"], row["jlv_rate"],
        row["vel_viol_rate"], row["acc_viol_rate"],
    ]))
    return row


# --------------------------------------------------------------------------- #
# BioVAE protocol (IEEE TMM 2026), ported from BioVAE-release utils/metrics.py
# --------------------------------------------------------------------------- #

BIOVAE_KEYS = ("skating", "floating", "penetration", "clipping", "speed", "smoothness")


def biovae_metrics(joints, fps=20.0, spec=None):
    """BioVAE's physical metrics for one clip (T, 22, 3), with their constants and
    formulas: ``calculate_skating_ratio``, ``calculate_floating_and_penetration``,
    ``calculate_foot_clipping`` and ``calculate_speed_smoothness``.

    * skating: fraction of frame steps where a foot joint (10 or 11) is below 0.05 m at
      both ends, moves faster than 0.50 m/s horizontally, and its 5-frame mean speed
      (zero-padded window) is also above 0.50 m/s; either foot counts.
    * floating / penetration: L2 norm over frames of the lowest joint's height above
      0.05 m / below 0 m (floor at raw y = 0). clipping: L2 norm over frames of the
      foot-to-foot distance on frames where it is under 0.05 m. Being L2 norms over time,
      all three grow with the number of frames.
    * speed: mean joint speed (m/s). smoothness: 1 / (mean |third difference| per axis,
      summed over x, y, z, divided by dt^3).

    BioVAE applies these to whole padded batches. Pass a clip cut to its length for the
    masked value, or the padded array for the value "as written".
    """
    from scipy.ndimage import uniform_filter1d

    x = np.asarray(joints, dtype=np.float64)
    T = x.shape[0]
    out = {k: float("nan") for k in BIOVAE_KEYS}
    if T < 4:
        return out
    fa, fb = _FEET if spec is None else spec.feet
    feet = x[:, [fa, fb]]                                            # (T, 2, 3)
    vel = np.linalg.norm(np.diff(feet[..., [0, 2]], axis=0), axis=-1) * fps      # (T-1, 2)
    vel_avg = uniform_filter1d(vel, axis=0, size=5, mode="constant", origin=0)
    h = feet[..., 1]
    contact = (h[:-1] < 0.05) & (h[1:] < 0.05)
    skating = contact & (vel > 0.50) & (vel_avg > 0.50)
    out["skating"] = float((skating[:, 0] | skating[:, 1]).sum() / (T - 1))

    lowest = x[..., 1].min(axis=1)
    out["floating"] = float(np.linalg.norm((lowest - 0.05) * (lowest > 0.05)))
    out["penetration"] = float(np.linalg.norm((0.0 - lowest) * (lowest < 0.0)))
    d = np.linalg.norm(x[:, fa] - x[:, fb], axis=-1)
    out["clipping"] = float(np.linalg.norm(d * (d < 0.05)))

    dt = 1.0 / fps
    out["speed"] = float((np.linalg.norm(np.diff(x, axis=0), axis=-1) / dt).mean())
    jerk = np.abs(-x[3:] + 3 * x[2:-1] - 3 * x[1:-2] + x[:-3])      # (T-3, 22, 3)
    j = float((jerk.mean(axis=(0, 1)) / dt ** 3).sum())
    out["smoothness"] = 1.0 / j if j > 0 else float("inf")
    return out
