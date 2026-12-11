"""Phase A3 metrics: ground contact (BioVAE), average jerk and foot sliding.

Each metric is checked against a case with a known closed-form answer, then against a
real clip and progressively corrupted versions of it.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from haarq.biomech import (average_jerk, biomech_report, detect_contacts, foot_sliding,
                           foot_sliding_height, ground_contact_metrics)

_REAL = os.path.join(os.path.dirname(__file__), "..", "..", "a_person_walks_forward_then_jumps.npy")
FPS = 20


@pytest.fixture(scope="module")
def clip():
    if not os.path.exists(_REAL):
        pytest.skip("real motion clip not available")
    return np.load(_REAL).astype(np.float64)


@pytest.fixture
def standing(clip):
    """60 frames of the first pose, lowest joint exactly on the ground plane."""
    pose = clip[0].copy()
    pose[:, 1] -= pose[:, 1].min()
    return np.repeat(pose[None], 60, axis=0)


# --- closed-form cases -------------------------------------------------------- #

def test_static_pose_has_no_jerk_or_sliding(standing):
    assert average_jerk(standing) == pytest.approx(0.0, abs=1e-9)
    assert foot_sliding(standing) == pytest.approx(0.0, abs=1e-9)
    g = ground_contact_metrics(standing)
    assert g["floating"] == 0.0 and g["ground_penetration"] == 0.0


def test_average_jerk_is_root_relative(standing):
    t = np.arange(len(standing)) / FPS
    walk = standing + (1.5 * t ** 3 / 6.0)[:, None, None] * np.array([1.0, 0.0, 0.0])
    assert average_jerk(walk) == pytest.approx(0.0, abs=1e-6)       # whole-body cubic: no relative jerk


def test_average_jerk_value_and_units(standing):
    # one joint follows x = J t^3 / 6, so its jerk is exactly J m/s^3; CAI eq. 10 averages
    # over all M = 22 joints (the root's relative jerk is 0 but counted)
    J = 12.0
    t = np.arange(len(standing)) / FPS
    x = standing.copy()
    x[:, 20, 0] += J * t ** 3 / 6.0
    assert average_jerk(x, fps=FPS) == pytest.approx(J / 22.0, rel=1e-6)


def test_floating_and_penetration(standing):
    up = standing.copy()
    up[:, :, 1] += 0.30
    g = ground_contact_metrics(up)
    assert g["floating"] == pytest.approx(0.25) and g["ground_penetration"] == 0.0
    down = standing.copy()
    down[:, :, 1] -= 0.10
    g = ground_contact_metrics(down)
    assert g["ground_penetration"] == pytest.approx(0.10) and g["floating"] == 0.0
    inside = standing.copy()
    inside[:, :, 1] += 0.03                                         # inside the 5 cm dead zone
    assert ground_contact_metrics(inside)["floating"] == 0.0


def test_floating_counts_only_frames_that_float(standing):
    x = standing.copy()
    x[30:, :, 1] += 0.25                                            # second half airborne
    assert ground_contact_metrics(x)["floating"] == pytest.approx(0.5 * 0.20)


def test_foot_clipping(standing):
    assert ground_contact_metrics(standing)["foot_clipping"] == 0.0  # feet apart: no clipping
    x = standing.copy()
    x[:, 11] = x[:, 10] + np.array([0.02, 0.0, 0.0])
    assert ground_contact_metrics(x)["foot_clipping"] == pytest.approx(0.02)   # the distance itself
    x[:30, 11] = x[:30, 10] + np.array([0.20, 0.0, 0.0])                       # apart half the time
    assert ground_contact_metrics(x)["foot_clipping"] == pytest.approx(0.01)


def test_foot_sliding_matches_cai_eq11(standing):
    T = len(standing)
    x = standing.copy()
    x[:, [10, 11], 0] += (0.5 / FPS) * np.arange(T)[:, None]      # toes slide at 0.5 m/s
    # 2.5 cm/frame is under HumanML3D's contact threshold (4.5 cm), so the toes count as
    # in contact; the ankles are in contact but still. Sum over feet, divide by T, x fps.
    assert foot_sliding(x, fps=FPS) == pytest.approx(2 * 0.5 * (T - 1) / T)
    assert foot_sliding(x, fps=FPS, contacts=np.zeros((T - 1, 4))) == 0.0
    only_left_toe = np.zeros((T - 1, 4))
    only_left_toe[:, 1] = 1.0
    assert foot_sliding(x, fps=FPS, contacts=only_left_toe) == pytest.approx(0.5 * (T - 1) / T)


def test_fast_planted_slide_is_missed_by_speed_contacts_but_not_by_height(standing):
    T = len(standing)
    x = standing.copy()
    x[:, [7, 8], 1] = 0.08                                        # ankles off the ground
    x[:, [10, 11], 1] = 0.01                                      # toes on the ground ...
    x[:, [10, 11], 0] += (1.0 / FPS) * np.arange(T)[:, None]      # ... sliding at 1 m/s (5 cm/frame)
    assert foot_sliding(x, fps=FPS) == pytest.approx(0.0)         # too fast to count as contact
    assert foot_sliding_height(x, fps=FPS) == pytest.approx(2 * 1.0 * (T - 1) / T)
    x[:, [10, 11], 1] = 0.20                                      # same slide in the air
    assert foot_sliding_height(x, fps=FPS) == 0.0


def test_detect_contacts_follows_humanml3d_threshold(standing):
    x = standing.copy()
    x[:, 10, 0] += 0.04 * np.arange(len(x))                       # 4 cm/frame: contact
    x[:, 11, 0] += 0.05 * np.arange(len(x))                       # 5 cm/frame: no contact
    c = detect_contacts(x)
    assert c.shape == (len(x) - 1, 4)
    assert c[:, 1].all() and not c[:, 3].any() and c[:, 0].all() and c[:, 2].all()


def test_foot_sliding_ignores_vertical_motion(standing):
    x = standing.copy()
    x[:, [10, 11], 1] = 0.01 + 0.02 * np.sin(np.arange(len(x)))[:, None]
    assert foot_sliding(x, fps=FPS) == pytest.approx(0.0, abs=1e-9)


# --- real motion ---------------------------------------------------------------- #

def test_real_clip_is_physical(clip):
    g = ground_contact_metrics(clip)
    assert g["ground_penetration"] == 0.0 and g["foot_clipping"] == 0.0
    assert 0.0 < average_jerk(clip) < 500.0                          # m/s^3, plausible human scale
    assert 0.0 <= foot_sliding(clip) < 1.0


def test_report_carries_new_keys_and_keeps_violation_index(clip):
    r = biomech_report(clip)
    for k in ("floating", "ground_penetration", "foot_clipping", "avg_jerk", "foot_sliding",
              "foot_sliding_h"):
        assert k in r and np.isfinite(r[k])
    assert r["violation_index"] == pytest.approx(np.mean(
        [r["bls_violation_rate"], r["jlv_rate"], r["vel_viol_rate"], r["acc_viol_rate"]]))


# --- synthetically corrupted motion --------------------------------------------- #

def test_jerk_rises_with_jitter(clip):
    rng = np.random.default_rng(0)
    vals = [average_jerk(clip + s * rng.standard_normal(clip.shape)) for s in (0.0, 0.002, 0.01, 0.03)]
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_foot_sliding_rises_when_planted_feet_drift(clip):
    # contact labels fixed from the clean clip, as when they come from the model's features
    rng = np.random.default_rng(1)
    labels = detect_contacts(clip)
    vals = []
    for sd in (0.0, 0.003, 0.01, 0.03):
        x = clip.copy()
        for j in (7, 10, 8, 11):
            x[:, j, [0, 2]] += np.cumsum(sd * rng.standard_normal((len(x), 2)), axis=0)
        vals.append(foot_sliding(x, contacts=labels))
    assert vals[0] == pytest.approx(foot_sliding(clip))
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_ground_metrics_rise_when_motion_sinks_or_lifts(clip):
    def shifted(dy):
        x = clip.copy()
        x[:, :, 1] += dy
        return ground_contact_metrics(x)

    pen = [shifted(-d)["ground_penetration"] for d in (0.0, 0.02, 0.05, 0.10)]
    flo = [shifted(d)["floating"] for d in (0.0, 0.05, 0.10, 0.20)]
    assert pen[0] == 0.0 and all(b > a for a, b in zip(pen, pen[1:]))   # the clip leaves the ground mid-jump
    assert all(b > a for a, b in zip(flo, flo[1:]))
