"""Fixed-budget bit allocation (Phase C2)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from haarq import act_quant as aq
from haarq import mixed_alloc as ma

SHAPES = {"a": (1000, 10), "b": (4000, 20), "c": (2000, 10), "head": (500, 5), "first": (500, 5)}


def test_budget_is_respected_and_used():
    budget = ma.uniform_budget(SHAPES, 5)
    scores = {"a": 0.1, "b": 0.0, "c": 0.5, "head": 3.0, "first": 0.01}
    for bits in (ma.allocate_ladder(SHAPES, scores, budget), ma.allocate_topk(SHAPES, scores, budget)):
        assert set(bits.values()) <= set(ma.LADDER)
        used = ma.total_bytes(SHAPES, bits)
        assert used <= budget + 1e-9
        assert budget - used < 500 / 8 + 1e-9             # no affordable upgrade left unused
    assert ma.describe(SHAPES, {k: 5 for k in SHAPES}, budget)["fill"] == pytest.approx(1.0)


def test_ladder_follows_the_scores():
    budget = ma.uniform_budget(SHAPES, 5)
    bits = ma.allocate_ladder(SHAPES, {"a": 0.0, "b": 0.0, "c": 0.0, "head": 5.0, "first": 0.0}, budget)
    assert bits["head"] == 8                               # the only sensitive layer goes to the top
    flat = ma.allocate_ladder(SHAPES, {k: n for k, (n, _) in SHAPES.items()}, budget)
    assert set(flat.values()) == {5}                       # score proportional to size: uniform


def test_topk_and_pinned():
    budget = ma.uniform_budget(SHAPES, 5)
    bits = ma.allocate_topk(SHAPES, {"a": 1, "b": 2, "c": 3, "head": 5, "first": 4}, budget)
    assert bits["head"] == 8 and bits["first"] == 8 and bits["b"] == 4     # b is too large to raise
    order = ["a", "c", "b", "first", "head"]                               # e.g. smallest weight error first
    pinned = ma.allocate_pinned(SHAPES, ["first", "head"], budget, order)
    assert pinned == {"first": 8, "head": 8, "a": 4, "c": 4, "b": 5}        # lowered only until it fits
    assert ma.total_bytes(SHAPES, pinned) <= budget
    assert ma.allocate_pinned(SHAPES, ["first", "head"], budget, ["b", "a", "c"])["a"] == 5
    with pytest.raises(ValueError):
        ma.allocate_pinned(SHAPES, list(SHAPES), ma.uniform_budget(SHAPES, 4), order)


def test_act_spec_and_fp16_steps():
    s = aq.parse_act_spec("pct_step:8:steps=0-7:fp16=8-9")
    assert s["steps"] == list(range(8)) and s["fp16_steps"] == [8, 9] and s["skip"] == ""
    assert aq.parse_act_spec("pct:8:out_proj")["skip"] == "out_proj"
    assert aq.parse_act_spec(r"pct_step:8:skip=layers\.3\.|m_output_proj")["skip"] == r"layers\.3\.|m_output_proj"
    # hooks: quantized on listed steps, half precision on fp16 steps, untouched otherwise
    net = torch.nn.Sequential(torch.nn.Linear(4, 4)).double()
    stats = {"denoiser.0.weight": {k: [v] * 3 for k, v in
                                   dict(min=-2.0, max=2.0, lo999=-2.0, lo9999=-2.0, hi999=2.0, hi9999=2.0).items()}}
    seen = []
    q = aq.ActQuantizer(net, stats, "minmax", 4, steps=[0], fp16_steps=[1])
    net[0].register_forward_pre_hook(lambda m, i: seen.append(i[0].clone()))   # after the quantizer
    x = torch.randn(5, 4, dtype=torch.float64)
    for _ in range(3):
        net(x)
    q.remove()
    assert seen[0].unique().numel() <= 16 and not torch.equal(seen[0], x)
    assert torch.equal(seen[1], x.half().double()) and not torch.equal(seen[1], x)
    assert torch.equal(seen[2], x)
