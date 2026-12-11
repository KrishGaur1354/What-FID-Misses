"""Acceptance tests for the real weight-quantization path (plan §16, C2 go/no-go).

Properties reviewers (and the paper) rely on:
  1. weight quantization genuinely shrinks the model (INT4 < INT8 < FP32 bytes);
  2. the FP32 network reconstructs a plausible clip (low biomech violation);
  3. quantizing the WEIGHTS raises biomechanical violation while FID stays small
     — the "FID is blind to weight quantization" effect, on a real network;
  4. bone-length projection recovers physics under weight-quant;
  5. the paired-stats helpers behave (CI shrinks with n; Wilcoxon flags a shift).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from haarq.biomech import biomech_report
from haarq.bioquant import project_bone_lengths, reference_bone_lengths
from haarq.generator_net import build_generator
from haarq.metrics import fid_lite
from haarq.stats import mean_ci, wilcoxon_paired
from haarq.weight_quant import (WeightQuantScheme, apply_weight_quant,
                                model_size_bytes, fake_quantize_tensor)

_REAL = os.path.join(os.path.dirname(__file__), "..", "..",
                     "a_person_walks_forward_then_jumps.npy")


@pytest.fixture(scope="module")
def base_motion():
    if os.path.exists(_REAL):
        from haarq.data import load_motion
        return load_motion(_REAL).astype(np.float64)
    from haarq.data import synthetic_motion
    return synthetic_motion(T=80).astype(np.float64)


@pytest.fixture(scope="module")
def generator(base_motion):
    return build_generator(base_motion, caption="a person walks forward then jumps",
                           seed=0, steps=250)


def test_fake_quant_reduces_precision():
    w = np.random.default_rng(0).standard_normal((16, 32)).astype(np.float32)
    import torch
    t = torch.tensor(w)
    q8 = fake_quantize_tensor(t, 8)
    q4 = fake_quantize_tensor(t, 4)
    # dequantized values take a limited number of levels; INT4 coarser than INT8
    assert len(np.unique(np.round(q4.numpy(), 5))) < len(np.unique(np.round(q8.numpy(), 5)))
    # and both approximate the original
    assert np.abs(q8.numpy() - w).mean() < np.abs(q4.numpy() - w).mean()


def test_model_size_monotonic(generator):
    b_fp32, _ = model_size_bytes(generator, WeightQuantScheme.FP32)
    b_int8, _ = model_size_bytes(generator, WeightQuantScheme.INT8_WEIGHT)
    b_int4, _ = model_size_bytes(generator, WeightQuantScheme.INT4_WEIGHT)
    assert b_int4 < b_int8 < b_fp32


def test_fp32_generation_is_plausible(generator):
    m = apply_weight_quant(generator, WeightQuantScheme.FP32)[0].generate()
    r = biomech_report(m)
    # the fit reproduces the (plausible) reference clip
    assert np.isfinite(m).all()
    assert r["bls_cv_mean"] < 0.12


def test_weight_quant_blindness(generator):
    """FID stays small while biomech violation rises FP32 -> INT4-weight."""
    fp32 = apply_weight_quant(generator, WeightQuantScheme.FP32)[0].generate()
    int4_model, info = apply_weight_quant(generator, WeightQuantScheme.INT4_WEIGHT)
    int4 = int4_model.generate()

    assert info.compression > 3.0          # real network shrinks
    fid = fid_lite(fp32, int4)
    assert fid < 0.05                       # FID within inter-model spread ("blind")
    v0 = biomech_report(fp32)["violation_index"]
    v1 = biomech_report(int4)["violation_index"]
    assert v1 > v0 * 1.3                    # physics visibly degrades


def test_bone_projection_recovers(generator):
    int4 = apply_weight_quant(generator, WeightQuantScheme.INT4_WEIGHT)[0].generate()
    ref_len = reference_bone_lengths(generator.reference_motion)
    proj = project_bone_lengths(int4, ref_len)
    assert biomech_report(proj)["bls_cv_mean"] < biomech_report(int4)["bls_cv_mean"]


def test_int8_dynamic_runs(generator):
    qmodel, info = apply_weight_quant(generator, WeightQuantScheme.INT8_DYNAMIC)
    m = qmodel.generate()
    assert np.isfinite(m).all() and m.shape == generator.reference_motion.shape
    assert info.layers_quantized >= 1


def test_stats_ci_and_wilcoxon():
    tight = mean_ci([1.0, 1.0, 1.0, 1.0])
    assert tight.ci95 == 0.0 and tight.mean == 1.0
    spread = mean_ci([0.0, 1.0, 2.0, 3.0, 4.0])
    assert spread.ci95 > 0.0
    # a clear paired shift is flagged significant
    a = [0.20, 0.22, 0.19, 0.25, 0.21, 0.23, 0.24, 0.20]
    b = [0.05, 0.06, 0.04, 0.05, 0.06, 0.05, 0.07, 0.05]
    assert wilcoxon_paired(a, b).significant


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
