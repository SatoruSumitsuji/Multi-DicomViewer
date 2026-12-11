# -*- coding: utf-8 -*-
"""Draw Point engine (core.coronary_seedtrace, user 2026-12-11) on a
synthetic CT: a curved trunk (r 1.6 mm) leaving a big 'aorta' ball, a
branch off it, contrast 400 HU on 0 HU.

- points are run nearest the AoRoute点 first, whatever order they were set
- two points on the trunk → ONE line (it goes through the second point,
  which is not grown from again)
- the branch point's line ends ON the trunk (never a 2nd line in its lumen)
- the trunk's proximal end stops at the aorta, not inside it
- a point already on a line is skipped; a point with no lumen is refused
- an existing tree line stops the growth (ends on it)

    python tools/test_seed_trace.py
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


H = 0.5
N = (140, 160, 160)                                   # z, y, x
dims = (H, H, H)
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in N), indexing="ij")
vol = np.zeros(N, np.float32)


def tube(P, r, hu=400.0):
    """Paint a tube along polyline P (world mm, x y z)."""
    P = np.asarray(P, float)
    for a, b in zip(P[:-1], P[1:]):
        lo = np.minimum(a, b) - r - 1
        hi = np.maximum(a, b) + r + 1
        sl = tuple(slice(max(0, int(lo[k] / H)), int(hi[k] / H) + 2)
                   for k in (2, 1, 0))
        X, Y, Z = xx[sl], yy[sl], zz[sl]
        Q = np.stack([X, Y, Z], -1)
        ab = b - a
        tt = np.clip(((Q - a) @ ab) / float(ab @ ab), 0, 1)
        d = np.linalg.norm(Q - (a + tt[..., None] * ab), axis=-1)
        v = vol[sl]
        v[d <= r] = hu


# the aorta: a big ball at (20, 40, 35)
AO = np.array([20.0, 40.0, 35.0])
vol[np.linalg.norm(np.stack([xx, yy, zz], -1) - AO, axis=-1) <= 12.0] = 400.0
# trunk: from the aorta wall, curving down 60 mm
s = np.linspace(0, 1, 40)
trunk = np.stack([30.0 + 40 * s, 40.0 + 10 * np.sin(np.pi * s),
                  35.0 + 25 * s], -1)
tube(trunk, 1.6)
# branch leaving the trunk at s=0.45
j = trunk[18]
br = np.stack([j[0] + np.linspace(0, 6, 20), j[1] + np.linspace(0, 25, 20),
               j[2] - np.linspace(0, 4, 20)], -1)
tube(br, 1.1)

seeds = [trunk[30], br[12], trunk[8]]                 # set in any order
t0 = time.time()
res = st.trace_from_seeds(vol, dims, seeds, ao_root=AO)
dt = time.time() - t0
print(f"{dt:.1f} s; order {res.order}; lines "
      f"{[(len(L.ctrl), L.seeds, L.stops) for L in res.lines]}; "
      f"skipped {res.skipped}")
check("run order = nearest the AoRoute点 first", res.order == [2, 1, 0]
      or res.order[0] == 2, str(res.order))
check("two lines: the trunk (through both of its points) + the branch",
      len(res.lines) == 2, str([L.seeds for L in res.lines]))
tr = next((L for L in res.lines if 2 in L.seeds), None)
check("the trunk line went through its 2nd point (one line, not two)",
      tr is not None and sorted(tr.seeds) == [0, 2], str(tr and tr.seeds))


def dist_to(P, L):
    return float(np.linalg.norm(np.asarray(L) - np.asarray(P), axis=1).min())


if tr is not None:
    c = tr.ctrl
    check("trunk: first point is its proximal end (nearer the aorta)",
          np.linalg.norm(c[0] - AO) < np.linalg.norm(c[-1] - AO))
    check("trunk: the proximal end stopped at the aorta, not inside it",
          np.linalg.norm(c[0] - AO) >= 9.0
          and np.linalg.norm(c[0] - AO) <= 20.0,
          f"{np.linalg.norm(c[0] - AO):.1f} mm from the aorta centre; "
          f"stops {tr.stops}")
    check("trunk: reaches near the distal end of the vessel",
          np.linalg.norm(c[-1] - trunk[-1]) <= 6.0,
          f"{np.linalg.norm(c[-1] - trunk[-1]):.1f} mm")
    on = max(dist_to(q, trunk) for q in c[1:-1])
    check("trunk: stays on the vessel centre", on <= 1.2, f"{on:.2f} mm")
bl = next((L for L in res.lines if 1 in L.seeds), None)
if bl is not None and tr is not None:
    ends = [bl.ctrl[0], bl.ctrl[-1]]
    dmin = min(dist_to(e, tr.ctrl) for e in ends)
    check("branch: one end ON the trunk line (stopped there)", dmin <= 1.0,
          f"{dmin:.2f} mm, stops {bl.stops}")
    # nothing of the branch runs inside the trunk's lumen
    inside = [q for q in bl.ctrl if dist_to(q, trunk) < 1.0
              and dist_to(q, br) > 1.5]
    check("branch: no second centreline inside the trunk", len(inside) <= 1,
          str(len(inside)))

# a point on an existing line is skipped; one in the fat is refused
res2 = st.trace_from_seeds(vol, dims, [trunk[20], np.array([70.0, 10.0,
                                                            10.0])],
                           ao_root=AO, lines=[trunk])
check("a point already on a line: skipped, nothing drawn",
      (0, "on-line") in res2.skipped and not res2.lines, str(res2.skipped))
check("a point with no lumen: refused", (1, "no-lumen") in res2.skipped)
check("has_lumen: vessel yes, fat no",
      st.has_lumen(vol, dims, trunk[15])
      and not st.has_lumen(vol, dims, np.array([70.0, 10.0, 10.0])))
# an existing tree line (the distal trunk) stops the growth on it
res3 = st.trace_from_seeds(vol, dims, [trunk[8]], ao_root=AO,
                           lines=[trunk[22:]])
L3 = res3.lines[0] if res3.lines else None
check("an existing line stops the growth (ends ON it)",
      L3 is not None and dist_to(L3.ctrl[-1], trunk[22:]) <= 1.0
      and "existing" in L3.stops, str(L3 and L3.stops))
# cancel
res4 = st.trace_from_seeds(vol, dims, seeds, ao_root=AO,
                           cancel=lambda: True)
check("cancel stops at once", res4.stop == "cancel" and not res4.lines)
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
