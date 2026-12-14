# -*- coding: utf-8 -*-
"""Draw Point (user 2026-12-14): a mid RCA traced only ~20 mm distally from
one click and to its end from another. The click was a bright (calcified,
~950 HU) spot: the vein check took its first steps as the line's lumen and
an ordinary dim stretch further on (240 / 214 HU, 400+ HU right after) for
a vein. Now:

- every point is first moved to its lumen centre (Center Correction);
  the centred points are in the result
- 150 HU (bg 50 + contrast 100) or more is ALWAYS lumen: never cut as
  a vein, whatever the line's lumen before it (user 2026-12-14)
- a short dim stretch (< 150 HU) with lumen right after it does not
  end the line
- a real dark continuation (< 150 HU: a vein met) still ends it
- a seed beside a bright calcified spot still traces the whole vessel
Synthetic CT, no patient data.

    python tools/test_seed_trace_centre.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


H = 0.4
N = (80, 80, 300)                                     # z, y, x
dims = (H, H, H)
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in N), indexing="ij")
Y0, Z0 = 16.0, 16.0
r2 = (yy - Y0) ** 2 + (zz - Z0) ** 2
vol = np.full(N, 0.0, np.float32)
X1 = 110.0                                            # the vessel: x 5 … X1
vol[(r2 <= 1.6 ** 2) & (xx >= 5.0) & (xx <= X1)] = 420.0
# a calcified spot on the wall near the seed (bright, off the axis)
vol[((yy - (Y0 + 1.3)) ** 2 + (zz - Z0) ** 2 + (xx - 30.0) ** 2) <= 0.6 ** 2] \
    = 950.0
# a short dim stretch (a narrowing) at x 60 … 64
vol[(r2 <= 1.6 ** 2) & (xx >= 60.0) & (xx <= 64.0)] = 230.0
V = st.ax._Vol(vol, dims)

# ---- Center Correction of the point --------------------------------------
P_off = np.array([40.0, Y0 + 1.0, Z0 + 0.6])          # on the lumen, off-axis
Q = st.centre_seed(vol, dims, P_off)
off0 = float(np.hypot(P_off[1] - Y0, P_off[2] - Z0))
off1 = float(np.hypot(Q[1] - Y0, Q[2] - Z0))
check("centre_seed: an off-axis point goes to the lumen centre",
      off1 < 0.35 and off1 < off0, (off0, off1))
check("centre_seed: it moves across the vessel, not along it",
      abs(Q[0] - P_off[0]) < 0.5, Q)
check("centre_seed: never more than 2 mm", float(np.linalg.norm(Q - P_off))
      <= 2.0 + 1e-6)
P_bg = np.array([40.0, Y0 + 8.0, Z0])                 # no lumen there
check("centre_seed: a point with no lumen stays",
      np.allclose(st.centre_seed(vol, dims, P_bg), P_bg))

# ---- the vein check: a dim stretch with lumen after it goes on ------------
prm = st.SeedTraceParams()


def line(x0, x1, step=3.0):
    return [np.array([x, Y0, Z0]) for x in np.arange(x0, x1, step)]


state = {"ref": 420.0}
new = line(45.0, 90.0)                                # through x 60 … 64
keep, dk = st._cut_dark(vol, dims, [], new, prm, state)
check("dim stretch, lumen after it: not cut", not dk and len(keep) == len(new),
      (dk, len(keep), len(new)))
# ≥ 150 HU is lumen, always: a long 230 HU stretch after a 950 HU start
# (the line's lumen far brighter) — never cut, even with no recovery
vol2 = vol.copy()
vol2[(r2 <= 1.6 ** 2) & (xx >= 58.0)] = 230.0
for nm, pr in (("", prm), (" (no recovery look-ahead)",
                             st.SeedTraceParams(dark_recover=0))):
    k2, d2 = st._cut_dark(vol2, dims, [], line(45.0, 100.0), pr,
                          {"ref": 950.0})
    check("≥ 150 HU after a far brighter lumen: never cut" + nm,
          not d2 and len(k2) == len(line(45.0, 100.0)), (d2, len(k2)))
vol2b = vol.copy()
vol2b[(r2 <= 1.6 ** 2) & (xx >= 58.0)] = 151.0
k2b, d2b = st._cut_dark(vol2b, dims, [], line(45.0, 100.0), prm,
                        {"ref": 420.0})
check("just above 150 HU: still lumen", not d2b, (d2b, len(k2b)))
# a dim (< 150 HU) stretch of 3 points with lumen right after: the
# old rule cut it, now not
vol4 = vol.copy()
vol4[(r2 <= 1.6 ** 2) & (xx >= 58.0) & (xx <= 66.5)] = 120.0
keep_new, dk_new = st._cut_dark(vol4, dims, [], new, prm, {"ref": 420.0})
keep_old, dk_old = st._cut_dark(vol4, dims, [], new,
                                st.SeedTraceParams(dark_recover=0),
                                {"ref": 420.0})
check("3 dim points (< 150), lumen right after: the old rule cut it",
      dk_old)
check("3 dim points (< 150), lumen right after: now not cut",
      not dk_new and len(keep_new) == len(new), (dk_new, len(keep_new)))
# a real dark continuation (the vessel ends; a vein-like 120 HU goes on)
vol3 = vol.copy()
vol3[(r2 <= 1.6 ** 2) & (xx >= 70.0)] = 120.0
keep3, dk3 = st._cut_dark(vol3, dims, [], line(45.0, 100.0), prm,
                          {"ref": 420.0})
check("a dark continuation (a vein met): still cut", dk3)
check("… before the dark points",
      all(q[0] < 70.0 for q in keep3) and len(keep3) >= 6,
      [round(q[0], 1) for q in keep3])
st3 = {"ref": 420.0}
st._cut_dark(vol3, dims, [], line(45.0, 100.0), prm, st3)
c = st3.get("cut") or {}
check("the cut's numbers are kept for the log (ref / lim / hu)",
      {"ref", "lim", "hu"} <= set(c) and len(c.get("hu", [])) == 3, c)

# ---- the whole run: a seed on the calcified spot traces the vessel --------
P_calc = np.array([30.0, Y0 + 1.2, Z0])               # the brightest spot
r = st.trace_from_seeds(vol, dims, [P_calc])
check("a run gives the centred points", len(r.centred) == 1)
ln = r.lines[0].ctrl if r.lines else np.zeros((0, 3))
xs = ln[:, 0] if len(ln) else np.array([0.0])
check("seed on a calcified spot: the line reaches the distal end",
      xs.max() >= X1 - 6.0, round(float(xs.max()), 1))
check("… and the proximal end", xs.min() <= 5.0 + 6.0,
      round(float(xs.min()), 1))
check("… through the dim stretch", bool(np.any((xs > 64.0))))
off = np.hypot(ln[:, 1] - Y0, ln[:, 2] - Z0) if len(ln) else np.array([9.0])
check("… on the lumen", float(np.median(off)) < 0.8, float(np.median(off)))
d = r.log[0]["detail"] if r.log else []
check("the log keeps a detail per end", len(d) == 2, d)

print("OK" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
