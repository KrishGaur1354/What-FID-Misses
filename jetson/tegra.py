"""Parse `tegrastats` output and integrate board power into energy (Phase J1).

A line of tegrastats on JetPack 6 looks like

    10-08-2026 14:02:15 RAM 3012/7620MB (lfb 2x4MB) SWAP 0/3810MB (cached 0MB)
    CPU [2%@1510,0%@1510,off,off,1%@729,0%@729] GR3D_FREQ 37% cpu@45.5C soc2@44C
    tj@46.2C VDD_IN 5120mW/4980mW VDD_CPU_GPU_CV 480mW/470mW VDD_SOC 1440mW/1430mW

``VDD_IN`` is the power drawn by the whole module (instantaneous / running average, mW).
tegrastats prints one line per interval and no sub-second timestamp, so sample times are
taken as line index x interval from the first line.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

_RAIL = re.compile(r"(\w+) (\d+)mW/(\d+)mW")
_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_GR3D = re.compile(r"GR3D_FREQ (\d+)%")
_TEMP = re.compile(r"(\w+)@(-?\d+(?:\.\d+)?)C")
_CPU = re.compile(r"CPU \[([^\]]*)\]")


def parse_line(line: str) -> Optional[Dict]:
    """One tegrastats line -> {ram_mb, gr3d, cpu, temps, rails}, or None if it has no power rail."""
    rails = {m.group(1): float(m.group(2)) for m in _RAIL.finditer(line)}
    if not rails:
        return None
    ram = _RAM.search(line)
    gr3d = _GR3D.search(line)
    cpu = _CPU.search(line)
    loads = [float(c.split("%")[0]) for c in cpu.group(1).split(",") if "%" in c] if cpu else []
    return {"ram_mb": float(ram.group(1)) if ram else None,
            "gr3d": float(gr3d.group(1)) if gr3d else None,
            "cpu": sum(loads) / len(loads) if loads else None,
            "temps": {m.group(1): float(m.group(2)) for m in _TEMP.finditer(line)},
            "rails": rails}


def parse_log(text: str) -> List[Dict]:
    return [s for s in (parse_line(l) for l in text.splitlines()) if s is not None]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarise(samples: List[Dict], interval_s: float, start_s: float = 0.0, end_s: Optional[float] = None,
              rail: str = "VDD_IN", idle_mw: Optional[float] = None) -> Dict:
    """Mean power and energy of ``rail`` over [start_s, end_s] (seconds from the first sample).

    Energy is mean power x duration, with the duration given by the caller (the wall time
    of the measured command), so the coarse sample grid does not set the time base.
    ``idle_mw`` gives the energy above the idle baseline as well."""
    end_s = len(samples) * interval_s if end_s is None else end_s
    win = [s for i, s in enumerate(samples) if start_s <= i * interval_s <= end_s and rail in s["rails"]]
    if not win:
        raise ValueError(f"no {rail} samples between {start_s:.2f} s and {end_s:.2f} s")
    power = [s["rails"][rail] for s in win]
    mean_mw, dur = sum(power) / len(power), end_s - start_s
    out = {"rail": rail, "samples": len(win), "duration_s": dur, "mean_mw": mean_mw,
           "min_mw": min(power), "max_mw": max(power), "energy_j": mean_mw / 1000.0 * dur,
           "ram_mb_max": max((s["ram_mb"] for s in win if s["ram_mb"] is not None), default=None),
           "gr3d_mean": _mean([s["gr3d"] for s in win]), "cpu_mean": _mean([s["cpu"] for s in win]),
           "temp_max_c": max((t for s in win for t in s["temps"].values()), default=None)}
    if idle_mw is not None:
        out["idle_mw"] = idle_mw
        out["energy_above_idle_j"] = (mean_mw - idle_mw) / 1000.0 * dur
    return out
