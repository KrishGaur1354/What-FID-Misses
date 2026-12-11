"""MixDQ-style integer-programming allocation (Phase C2 baseline, 2026-10-09). No torch needed."""
import itertools
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from haarq import mixed_alloc as ma

SHAPES = {"a": (1000, 10), "b": (4000, 20), "c": (2000, 10), "head": (500, 5), "first": (500, 5)}
FID = {"a": 0.02, "b": 0.001, "c": 0.05, "head": 1.1, "first": -0.003}
PHYS = {"a": 0.3, "b": 0.02, "c": 0.01, "head": 2.4, "first": 0.05}


def _objective(bits, scores, weights):
    tot = {m: sum(max(v, 0.0) for v in s.values()) for m, s in scores.items()}
    return sum(weights[m] * max(scores[m][k], 0.0) / tot[m] * ma._r(bits[k])
               for m in scores for k in SHAPES)


def _brute(scores, weights, budget):
    keys = list(SHAPES)
    best = None
    for combo in itertools.product(ma.LADDER, repeat=len(keys)):
        bits = dict(zip(keys, combo))
        if ma.total_bytes(SHAPES, bits) <= budget + 1e-9:
            v = _objective(bits, scores, weights)
            best = v if best is None else min(best, v)
    return best


@pytest.mark.parametrize("w", [0.0, 0.5, 1.0])
def test_ip_is_optimal_against_brute_force(w):
    scores, weights = {"fid": FID, "phys": PHYS}, {"fid": w, "phys": 1.0 - w}
    budget = ma.uniform_budget(SHAPES, 5)
    bits = ma.allocate_ip(SHAPES, scores, budget, weights=weights)
    assert ma.total_bytes(SHAPES, bits) <= budget + 1e-9
    assert _objective(bits, scores, weights) == pytest.approx(_brute(scores, weights, budget), rel=1e-6)


def test_single_score_ip_is_at_least_as_good_as_the_greedy_ladder():
    budget = ma.uniform_budget(SHAPES, 5)
    for s in (FID, PHYS):
        ip = ma.allocate_ip(SHAPES, {"x": s}, budget)
        greedy = ma.allocate_ladder(SHAPES, s, budget)
        assert _objective(ip, {"x": s}, {"x": 1.0}) <= _objective(greedy, {"x": s}, {"x": 1.0}) + 1e-12


def test_budget_extremes_and_infeasible():
    scores = {"fid": FID, "phys": PHYS}
    low = ma.allocate_ip(SHAPES, scores, ma.uniform_budget(SHAPES, 4))
    assert set(low.values()) == {4}
    high = ma.allocate_ip(SHAPES, scores, ma.uniform_budget(SHAPES, 8))
    assert set(high.values()) == {8}
    with pytest.raises(ValueError):
        ma.allocate_ip(SHAPES, scores, ma.uniform_budget(SHAPES, 4) - 1)


def test_decoupled_and_sensitive_layer():
    budget = ma.uniform_budget(SHAPES, 5)
    for dec in (False, True):
        bits = ma.allocate_ip(SHAPES, {"fid": FID, "phys": PHYS}, budget, decoupled=dec)
        assert set(bits.values()) <= set(ma.LADDER)
        assert bits["head"] == max(bits.values())
        assert ma.total_bytes(SHAPES, bits) <= budget + 1e-9
