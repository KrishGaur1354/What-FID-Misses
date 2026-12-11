"""Range scaling and the greedy factor search of tools/calibrate_act_guided.py."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from calibrate_act_guided import greedy_factors, scaled  # noqa: E402


def test_scaled_keeps_zero_inside():
    layer = {"min": [-2.0, 0.5], "max": [4.0, 3.0], "lo999": [-1.0, 0.2], "hi999": [2.0, 1.0],
             "lo9999": [-1.5, 0.3], "hi9999": [3.0, 2.0]}
    out = scaled(layer, 0.5)
    assert out["lo9999"] == [-0.75, 0.0] and out["hi9999"] == [1.5, 1.0]
    assert out["min"][1] == 0.0 and out["max"] == [2.0, 1.5]


def test_greedy_finds_separable_minimum():
    target = {"a": 0.7, "b": 1.0, "c": 0.5}
    loss = lambda f: sum((f[k] - v) ** 2 for k, v in target.items())
    fac, l0, l1 = greedy_factors(list(target), loss)
    assert fac == target and l1 == 0.0 and l0 > 0
