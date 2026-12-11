"""Acceptance tests for the biomechanics core (edge-motion-bench §8.5, §8.7).

Two properties reviewers will demand of a re-implemented metric:
  1. sensitivity: metrics rise monotonically as motion is corrupted;
  2. clean GT scores low.
Plus the C3 method must actually recover physics at equal bits.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from haarq.data import load_motion
from haarq.biomech import biomech_report, bone_length_stability
from haarq.bioquant import BioAwareSQ, project_bone_lengths, reference_bone_lengths
from haarq.quantize import UniformSQ

_REAL = os.path.join(os.path.dirname(__file__), "..", "..",
                     "a_person_walks_forward_then_jumps.npy")


@pytest.fixture
def motion():
    # Acceptance criteria (GT scores low, monotone corruption) are defined on
    # *real* mocap; synthetic fallback is not an anatomically valid skeleton.
    if not os.path.exists(_REAL):
        pytest.skip("real motion clip not available")
    return load_motion(_REAL).astype(np.float64)


def test_gt_scores_low(motion):
    r = biomech_report(motion)
    assert r["bls_cv_mean"] < 0.05
    assert r["violation_index"] < 0.05


def test_corruption_monotonic(motion):
    # test on unbounded continuous scores that don't saturate like a rate.
    rng = np.random.default_rng(0)
    prev_bls = prev_jerk = -1.0
    for s in (0.0, 0.005, 0.01, 0.02, 0.04):
        xc = motion + s * rng.standard_normal(motion.shape)
        r = biomech_report(xc)
        assert r["bls_cv_mean"] >= prev_bls - 1e-9
        assert r["log_jerk_mean"] >= prev_jerk - 1e-9
        prev_bls, prev_jerk = r["bls_cv_mean"], r["log_jerk_mean"]


def test_projection_restores_bone_length(motion):
    x_hat = UniformSQ(3).encode_decode(motion)["x_hat"].astype(np.float64)
    ref = reference_bone_lengths(motion)
    proj = project_bone_lengths(x_hat, ref)
    assert bone_length_stability(proj)["bls_cv_mean"] < \
        1.2 * bone_length_stability(motion)["bls_cv_mean"] + 1e-6


def test_bioaware_beats_uniform_at_equal_bits(motion):
    for b in (4, 3):
        uni = UniformSQ(b).encode_decode(motion)
        bio = BioAwareSQ(b, project=True).encode_decode(motion)
        # equal average bit budget
        assert abs(uni["bits_per_frame"] - bio["bits_per_frame"]) < 1e-6
        vu = biomech_report(uni["x_hat"].astype(np.float64))["violation_index"]
        vb = biomech_report(bio["x_hat"].astype(np.float64))["violation_index"]
        assert vb < vu, f"INT{b}: bio {vb} not < uniform {vu}"
