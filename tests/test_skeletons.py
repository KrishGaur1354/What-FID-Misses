"""Skeleton specs for the physics panel: HumanML3D unchanged, KIT-ML usable once its unit is set."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from haarq import biomech  # noqa: E402
from haarq.skeletons import HML3D, KIT  # noqa: E402


def walk(spec, T=40, scale=1.0, seed=0):
    """A rigid synthetic skeleton translating forward, feet on the floor (y = 0), in metres x scale."""
    rng = np.random.default_rng(seed)
    pos = np.zeros((spec.num_joints, 3))
    for j, p in enumerate(spec.parents()):
        if p >= 0:
            pos[j] = pos[p] + rng.normal(0, 0.15, 3)
    pos[:, 1] -= pos[list(spec.feet), 1].min()
    pos[:, 1] = np.maximum(pos[:, 1], 0.0)
    t = np.arange(T)[:, None, None]
    return (pos[None] + t * np.array([0.01, 0.0, 0.0])) * scale


def test_hml3d_spec_matches_module_defaults():
    j = walk(HML3D)
    assert biomech.biomech_report(j) == biomech.biomech_report(j, spec=HML3D)
    assert biomech.bone_edges(HML3D) == biomech.bone_edges()


def test_kit_tree():
    assert len(KIT.bone_edges()) == 20
    assert sorted(set(sum(KIT.chains, []))) == list(range(21))


def test_kit_needs_a_measured_unit():
    kit = dataclasses.replace(KIT, unit_to_m=None)
    with pytest.raises(ValueError):
        biomech.biomech_report(walk(kit), spec=kit)


def test_kit_unit_conversion():
    kit_m = dataclasses.replace(KIT, unit_to_m=1.0)
    kit_mm = dataclasses.replace(KIT, unit_to_m=0.001)
    a = biomech.biomech_report(walk(KIT), spec=kit_m)
    b = biomech.biomech_report(walk(KIT, scale=1000.0), spec=kit_mm)
    assert all(np.isclose(a[k], b[k]) for k in a)
    assert a["bls_violation_rate"] == 0.0                      # rigid skeleton
