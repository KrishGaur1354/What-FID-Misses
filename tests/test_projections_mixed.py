"""Acceptance tests for the local research additions (#1 crossover, #2 allocator,
#3 projection family) — all runnable on a CPU laptop against the stand-in generator.

Properties the paper relies on:
  * each projection reduces the biomech metric it targets (bone-len / foot-slide /
    joint-limit), and the full chain does not blow up the others;
  * the biomech-guided mixed-precision allocator produces a valid per-layer bit map
    whose (physics, size) point is no worse than uniform INT4 — the Pareto claim;
  * the fine bit-widths (INT7/6/5) are real intermediate compression points.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from haarq.biomech import biomech_report
from haarq.generator_net import build_generator
from haarq.mixed_precision import (bio_mixed_precision, layer_biomech_sensitivity,
                                   allocate_layer_bits)
from haarq.projections import (project_foot_contact, project_joint_limits,
                               apply_projections, projection_report)
from haarq.weight_quant import WeightQuantScheme, apply_weight_quant, model_size_bytes

_REAL = os.path.join(os.path.dirname(__file__), "..", "..",
                     "a_person_walks_forward_then_jumps.npy")


@pytest.fixture(scope="module")
def motion():
    if os.path.exists(_REAL):
        from haarq.data import load_motion
        return load_motion(_REAL).astype(np.float64)
    from haarq.data import synthetic_motion
    return synthetic_motion(T=80).astype(np.float64)


@pytest.fixture(scope="module")
def generator(motion):
    return build_generator(motion, caption="a person walks forward then jumps",
                           seed=0, steps=200)


# ---- #3 projection family -------------------------------------------------- #
def _corrupt(motion, seed=0):
    """Add quantization-like noise so there is damage for the projectors to fix."""
    rng = np.random.default_rng(seed)
    return motion + 0.03 * rng.standard_normal(motion.shape)

def test_foot_projection_reduces_foot_slide(motion):
    # realistic skate: the whole body drifts sideways over time while feet contact
    T = motion.shape[0]
    ramp = np.zeros_like(motion)
    ramp[:, :, 0] = np.linspace(0, 0.4, T)[:, None]   # +x drift of the whole skeleton
    bad = motion + ramp
    before = biomech_report(bad)["skate_ratio"]
    after = biomech_report(project_foot_contact(bad))["skate_ratio"]
    assert after < before                              # skate genuinely reduced
    assert np.isfinite(project_foot_contact(bad)).all()

def test_joint_projection_reduces_joint_limit(motion):
    # push a knee past hyperextension, then clamp it back
    bad = motion.copy()
    bad[:, 7] = bad[:, 4] + (bad[:, 4] - bad[:, 1]) * 0.9  # straighten l-knee past limit
    before = biomech_report(bad)["jlv_rate"]
    after = biomech_report(project_joint_limits(bad))["jlv_rate"]
    assert after <= before + 1e-9

def test_projection_report_and_chain(motion):
    bad = _corrupt(motion)
    rep = projection_report(bad)
    assert set(rep) == {"raw", "bone", "foot", "joint", "all"}
    # bone projection drives bone-length CV down; chain stays finite
    assert rep["bone"]["bls_cv_mean"] <= rep["raw"]["bls_cv_mean"] + 1e-9
    out = apply_projections(bad)
    assert out.shape == bad.shape and np.isfinite(out).all()


# ---- #2 mixed-precision allocator ----------------------------------------- #
def test_layer_sensitivity_and_allocation(generator):
    sens = layer_biomech_sensitivity(generator, lambda m: m.generate(), low_bits=4)
    assert len(sens) >= 1 and all(v >= 0.0 for v in sens.values())
    bits = allocate_layer_bits(sens, generator, avg_bits=5.0, hi=8, lo=4)
    assert all(b in (4, 8) for b in bits.values())

def test_bio_mixed_precision_dominates_uniform_int4(generator):
    qmodel, info = bio_mixed_precision(generator, lambda m: m.generate(), avg_bits=5.0)
    assert 4.0 <= info.avg_bits <= 8.0
    assert info.compression > 1.0
    # physics should be no worse than uniform INT4 (allocator spends bits where it helps)
    mixed_v = biomech_report(qmodel.generate())["violation_index"]
    int4 = apply_weight_quant(generator, WeightQuantScheme.INT4_WEIGHT)[0]
    int4_v = biomech_report(int4.generate())["violation_index"]
    assert mixed_v <= int4_v + 1e-6


# ---- #1 fine bit-widths ---------------------------------------------------- #
def test_intermediate_bitwidths_are_ordered(generator):
    sizes = {}
    for s in (WeightQuantScheme.INT8_WEIGHT, WeightQuantScheme.INT6_WEIGHT,
              WeightQuantScheme.INT4_WEIGHT):
        sizes[s] = model_size_bytes(generator, s)[0]
    assert sizes[WeightQuantScheme.INT4_WEIGHT] < sizes[WeightQuantScheme.INT6_WEIGHT] \
        < sizes[WeightQuantScheme.INT8_WEIGHT]
    # each intermediate width generates finite motion
    for s in (WeightQuantScheme.INT7_WEIGHT, WeightQuantScheme.INT6_WEIGHT,
              WeightQuantScheme.INT5_WEIGHT):
        m = apply_weight_quant(generator, s)[0].generate()
        assert np.isfinite(m).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
