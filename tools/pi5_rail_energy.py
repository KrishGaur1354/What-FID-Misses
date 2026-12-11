"""Energy per motion from a Pi 5 PMIC rail log (sum of V x I over the rails vcgencmd pmic_read_adc reports).

On-board rail lower bound: no 5 V input conversion losses, no external loads. Idle power = mean over the last 50 s
of each run's 60 s idle baseline; energy of the timed round = mean rail power x the round's duration; above idle = round energy minus
idle power x round duration; per motion = / motions in the round.

    python pi5_rail_energy.py <run dir> <json glob> [<json glob> ...]

Checked 20 Nov 2026: reproduces UPDATES 2026-11-18g (lean 4.04, recipe 4.63, reference 6.07 J above idle; idle 1.63 W).
"""
import glob
import json
import os
import re
import statistics
import sys

import numpy as np

D = sys.argv[1]
pat = re.compile(r"(\S+)_([AV]) (?:current|volt)\(\d+\)=([0-9.]+)[AV]")
T, P = [], []
with open(os.path.join(D, "pmic.log")) as f:                 # read once
    for line in f:
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            t = float(parts[0])
        except ValueError:
            continue
        a, v = {}, {}
        for name, kind, val in pat.findall(parts[1]):
            (a if kind == "A" else v)[name] = float(val)
        rails = set(a) & set(v)
        if len(rails) < 8:
            continue
        T.append(t)
        P.append(sum(a[r] * v[r] for r in rails))
T, P = np.array(T), np.array(P)
print(f"{len(T)} PMIC samples, median interval {np.median(np.diff(T)):.2f} s")


def energy(t0, t1):
    m = (T >= t0) & (T <= t1)
    return float(P[m].mean() * (t1 - t0)), int(m.sum())


for g in sys.argv[2:]:
    rows = []
    for fn in sorted(glob.glob(os.path.join(D, g))):
        r = json.load(open(fn))
        ph, rd = r["phases"], r["rounds"][0]
        idle = P[(T >= ph["idle_end"] - 50) & (T <= ph["idle_end"])].mean()
        e, n = energy(rd["start"], rd["end"])
        dur = rd["end"] - rd["start"]
        k = len(rd["ms_per_motion"])
        rows.append((os.path.basename(fn), idle, e / k, (e - idle * dur) / k, e / dur, n))
    print(g)
    for name, idle, tot, above, pw, n in rows:
        print(f"  {name}: idle {idle:.2f} W, round {pw:.2f} W ({n} samples), per motion {tot:.2f} J total, {above:.2f} J above idle")
    ab = [x[3] for x in rows]
    print(f"  median above idle {statistics.median(ab):.2f} J (range {min(ab):.2f}-{max(ab):.2f}); "
          f"median total {statistics.median(x[2] for x in rows):.2f} J; idle median {statistics.median(x[1] for x in rows):.2f} W")
