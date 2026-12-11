"""Sanity + core-claim tests. Run: python -m pytest -q  (from )"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from haarq.data import synthetic_motion
from haarq.metrics import weighted_mpjpe, mpjpe
from haarq.quantize import UniformSQ, HierarchySQ, HAARQ, bits_per_frame, ROOT_BITS
from haarq.skeleton import subtree_sizes, perceptual_weights, NUM_JOINTS


def test_skeleton_weights():
    s = subtree_sizes()
    assert s[0] == NUM_JOINTS               # the root's subtree is the whole body
    w = perceptual_weights()
    assert np.isclose(w[0], 1.0)            # root normalised to 1
    assert w[20] < w[0] and w[21] < w[0]    # wrists are far less important


def test_more_bits_lower_error():
    x = synthetic_motion(T=100)
    e_lo = mpjpe(x, UniformSQ(3).encode_decode(x)["x_hat"])
    e_hi = mpjpe(x, UniformSQ(10).encode_decode(x)["x_hat"])
    assert e_hi < e_lo                      # finer quantization reconstructs better


def test_equal_budget():
    """Hierarchy and HAARQ must spend (about) the same average bits as Uniform."""
    x = synthetic_motion(T=100)
    for b in (4, 6, 8):
        bu = UniformSQ(b).encode_decode(x)["bits_per_frame"]
        bh = HierarchySQ(b).encode_decode(x)["bits_per_frame"]
        ba = HAARQ(b).encode_decode(x)["bits_per_frame"]
        assert abs(bu - bh) < 1e-6
        assert abs(bu - ba) < 0.5 * 3       # within ~half a bit/coord of target


def test_core_claim_hierarchy_beats_uniform():
    """The headline: at equal budget, importance-aware allocation lowers
    perceptual error vs uniform."""
    x = synthetic_motion(T=100)
    wins = 0
    for b in (4, 6, 8):
        u = weighted_mpjpe(x, UniformSQ(b).encode_decode(x)["x_hat"])
        a = weighted_mpjpe(x, HAARQ(b).encode_decode(x)["x_hat"])
        wins += a < u
    assert wins == 3                        # HAARQ wins at every budget


if __name__ == "__main__":
    test_skeleton_weights()
    test_more_bits_lower_error()
    test_equal_budget()
    test_core_claim_hierarchy_beats_uniform()
    print("all tests passed")
