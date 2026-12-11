"""Mixed-precision bit allocation at a fixed size budget (Phase C2).

Every allocation gives each weight tensor a bit-width from ``LADDER`` and must fit the
same number of bytes (integer weights plus FP16 per-channel scales), by default the size
of uniform W5. All start from the lowest rung and spend the remaining bytes differently:

    ladder    greedy by benefit per byte, benefit = score x (r(b) - r(b')), r(b) = 4^-(b-4)
              (rounding-error power falls 4x per bit). ``score`` is a per-layer
              sensitivity: measured damage, or a gradient score.
    topk      DA-PTQ style: the most sensitive layers go straight to the top rung, in
              order of score, while they fit; what is left is spent one rung at a time in
              the same order.
    pinned    "standard practice": named layers (first and last) at the top rung, the rest
              at the budget's uniform bit-width, lowered to the bottom rung in a given
              order (smallest weight error first) until the budget is met.
    ip        MixDQ style: an exact integer program (multiple-choice knapsack) over
              several sensitivity scores at once, each normalised to sum to 1 over
              layers and combined with weights; same r(b) damage model as ``ladder``.
"""
from __future__ import annotations

import random
from typing import Dict, Iterable, List

LADDER = (4, 5, 6, 8)


def layer_bytes(numel: int, rows: int, bits: int) -> float:
    """Integer weights plus one FP16 scale per output channel."""
    return numel * bits / 8.0 + 2.0 * rows


def total_bytes(shapes: Dict[str, tuple], bits: Dict[str, int]) -> float:
    return sum(layer_bytes(n, r, bits[k]) for k, (n, r) in shapes.items())


def uniform_budget(shapes: Dict[str, tuple], bits: int = 5) -> float:
    return total_bytes(shapes, {k: bits for k in shapes})


def _r(b: int) -> float:
    return 4.0 ** -(b - LADDER[0])


def _next(b: int):
    i = LADDER.index(b)
    return LADDER[i + 1] if i + 1 < len(LADDER) else None


def allocate_ladder(shapes: Dict[str, tuple], scores: Dict[str, float], budget: float) -> Dict[str, int]:
    bits = {k: LADDER[0] for k in shapes}
    left = budget - total_bytes(shapes, bits)
    s = {k: max(float(scores.get(k, 0.0)), 0.0) for k in shapes}
    floor = 1e-9 * (max(s.values()) or 1.0)             # zero-score layers still absorb leftovers
    while True:
        best, best_ratio = None, 0.0
        for k, (n, _) in shapes.items():
            nb = _next(bits[k])
            if nb is None:
                continue
            cost = n * (nb - bits[k]) / 8.0
            if cost > left + 1e-9:
                continue
            ratio = (s[k] + floor) * (_r(bits[k]) - _r(nb)) / cost
            if ratio > best_ratio:
                best, best_ratio = k, ratio
        if best is None:
            return bits
        nb = _next(bits[best])
        left -= shapes[best][0] * (nb - bits[best]) / 8.0
        bits[best] = nb


def _spend_in_order(shapes, bits, order: Iterable[str], budget: float) -> Dict[str, int]:
    """Raise layers one rung at a time, cycling through ``order``, while the budget allows."""
    left = budget - total_bytes(shapes, bits)
    order = list(order)
    progress = True
    while progress:
        progress = False
        for k in order:
            nb = _next(bits[k])
            if nb is None:
                continue
            cost = shapes[k][0] * (nb - bits[k]) / 8.0
            if cost <= left + 1e-9:
                bits[k], left, progress = nb, left - cost, True
    return bits


def allocate_topk(shapes: Dict[str, tuple], scores: Dict[str, float], budget: float) -> Dict[str, int]:
    bits = {k: LADDER[0] for k in shapes}
    order = sorted(shapes, key=lambda k: -float(scores.get(k, 0.0)))
    left = budget - total_bytes(shapes, bits)
    for k in order:
        cost = shapes[k][0] * (LADDER[-1] - LADDER[0]) / 8.0
        if cost <= left + 1e-9:
            bits[k], left = LADDER[-1], left - cost
    return _spend_in_order(shapes, bits, order, budget)


def allocate_pinned(shapes: Dict[str, tuple], pinned: List[str], budget: float,
                    lower_order: List[str], base_bits: int = 5) -> Dict[str, int]:
    """Pinned layers at the top rung, every other layer at ``base_bits``; then the other
    layers are lowered to the bottom rung one by one, in ``lower_order`` (e.g. smallest
    weight error first), until the budget is met. Deterministic."""
    bits = {k: (LADDER[-1] if k in pinned else base_bits) for k in shapes}
    for k in lower_order:
        if total_bytes(shapes, bits) <= budget + 1e-9:
            break
        if k not in pinned:
            bits[k] = LADDER[0]
    if total_bytes(shapes, bits) > budget + 1e-9:
        raise ValueError("the budget cannot be met with the pinned layers at the top rung")
    return bits


def allocate_ip(shapes: Dict[str, tuple], scores: Dict[str, Dict[str, float]], budget: float,
                weights: Dict[str, float] | None = None, decoupled: bool = False) -> Dict[str, int]:
    """Exact allocation by integer programming over several scores (MixDQ style).

    MixDQ (Zhao et al., ECCV 2024) scores layers with more than one metric and picks
    per-layer bit-widths by integer programming under a memory budget. Here every metric's
    scores (negatives clipped to 0) are normalised to sum to 1 over layers, so the metrics
    weigh as ``weights`` says (equal by default), and the damage of layer k at b bits is
    modelled as  sum_m w_m * s_m[k] * r(b),  the same r(b) = 4^-(b-4) as ``allocate_ladder``.
    ``decoupled=True`` scores each layer by the one metric it is relatively most sensitive
    to (MixDQ assigns one metric per layer group). The program is solved exactly with
    scipy's HiGHS; with a single score it is the optimum of the objective the greedy
    ``ladder`` approximates.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    keys = list(shapes)
    metrics = list(scores)
    if not metrics:
        raise ValueError("need at least one score")
    weights = weights or {m: 1.0 / len(metrics) for m in metrics}
    norm = {}
    for m in metrics:
        v = [max(float(scores[m].get(k, 0.0)), 0.0) for k in keys]
        tot = sum(v) or 1.0
        norm[m] = [x / tot for x in v]
    if decoupled:
        cost = [max(norm[m][i] for m in metrics) for i in range(len(keys))]
    else:
        cost = [sum(weights[m] * norm[m][i] for m in metrics) for i in range(len(keys))]
    floor = 1e-9 * (max(cost) or 1.0)                  # zero-score layers still absorb leftovers
    nb = len(LADDER)
    c = [(cost[i] + floor) * _r(b) for i in range(len(keys)) for b in LADDER]
    size = [layer_bytes(*shapes[k], b) for k in keys for b in LADDER]
    if sum(layer_bytes(*shapes[k], LADDER[0]) for k in keys) > budget + 1e-9:
        raise ValueError("budget below the all-lowest-rung size")
    one = [[1.0 if j // nb == i else 0.0 for j in range(len(c))] for i in range(len(keys))]
    res = milp(c, integrality=[1] * len(c), bounds=Bounds(0, 1),
               constraints=[LinearConstraint(one, 1, 1), LinearConstraint([size], -float("inf"), budget)])
    if not res.success:
        raise RuntimeError(f"integer program failed: {res.message}")
    x = [round(v) for v in res.x]
    return {k: LADDER[max(range(nb), key=lambda j: x[i * nb + j])] for i, k in enumerate(keys)}


def describe(shapes: Dict[str, tuple], bits: Dict[str, int], budget: float) -> dict:
    used = total_bytes(shapes, bits)
    n = sum(v[0] for v in shapes.values())
    hist = {b: sum(1 for k in shapes if bits[k] == b) for b in sorted(set(bits.values()))}
    return {"bytes": used, "budget": budget, "fill": used / budget,
            "mean_bits": sum(shapes[k][0] * bits[k] for k in shapes) / n,
            "layers_per_bits": hist,
            "params_per_bits": {b: sum(shapes[k][0] for k in shapes if bits[k] == b) for b in hist}}
