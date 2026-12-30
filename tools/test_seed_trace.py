# -*- coding: utf-8 -*-
"""Draw Point engine (core.coronary_seedtrace, user 2026-12-11) on a
synthetic CT: a curved trunk (r 1.6 mm) leaving a big 'aorta' ball, a
branch off it, contrast 400 HU on 0 HU.

- points are run in the order they were set (user 2026-12-13)
- two points on the trunk → TWO lines joined at the second point (user
  2026-12-15): the first point's line stops ON it, the second grows its
  own line on from there (away from the first), never two in one lumen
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
check("run order = the order the points were set", res.order == [0, 1, 2],
      str(res.order))
check("three lines: the trunk in two (joined at its 2nd point) + the "
      "branch", len(res.lines) == 3, str([L.seeds for L in res.lines]))
ta = next((L for L in res.lines if L.seeds == [0]), None)
tb = next((L for L in res.lines if L.seeds == [2]), None)
P2 = res.centred[2]
check("the 1st point's line stopped ON the 2nd point (stop 'point')",
      ta is not None and "point" in ta.stops
      and min(np.linalg.norm(ta.ctrl[0] - P2),
              np.linalg.norm(ta.ctrl[-1] - P2)) < 0.01,
      str(ta and ta.stops))
check("the 2nd point's own line starts ON it, one way only ('joined')",
      tb is not None and "joined" in tb.stops
      and min(np.linalg.norm(tb.ctrl[0] - P2),
              np.linalg.norm(tb.ctrl[-1] - P2)) < 0.01,
      str(tb and tb.stops))
if ta is not None and tb is not None:
    # not two lines in one lumen: tb's points (but the joint) off ta
    dup = [q for q in tb.ctrl if np.linalg.norm(q - P2) > 1.0
           and float(np.linalg.norm(ta.ctrl - q, axis=1).min()) < 1.0]
    check("… the two do not overlap (only the joint shared)", not dup,
          str(len(dup)))
tr = None
if ta is not None and tb is not None:
    tr = type(ta)(ctrl=np.vstack([tb.ctrl, ta.ctrl[1:]]), seeds=[2, 0],
                  stops=(tb.stops[0], ta.stops[1]))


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

# a FAINT vessel (160 HU: 150-170, user 2026-12-11): Draw Point takes a
# lumen from 150 HU — and 自動延長 too since 2026-12-12
from multi_dicomviewer.core import cpr_autoextend as ax  # noqa: E402

vol[:] = 0.0
faint = np.stack([20.0 + 40 * s, 40.0 + 6 * np.sin(np.pi * s),
                  35.0 + 10 * s], -1)
tube(faint, 1.6, hu=160.0)
prm = st.SeedTraceParams()
check("Draw Point and 自動延長: the same lumen floor, 150 HU (bg 50 + 100)",
      prm.bg_hu + prm.min_contrast_hu == 150.0
      and ax.ExtendParams().bg_hu + ax.ExtendParams().min_contrast_hu
      == 150.0)
E = ax.ExtendParams()
check("Auto-Track: section disc 5 mm, no ×1.7 jump, max r 5 mm (12-14), "
      "chamber r 5 mm / π·5², thin r 0.5 mm (peak too)",
      E.search_mm == 5.0 and not hasattr(E, "radius_jump") and E.max_radius_mm == 5.0
      and E.chamber_radius_mm == 5.0
      and abs(E.chamber_area_mm2 - np.pi * 25) < 1e-6
      and E.min_radius_mm == 0.5 and E.peak_min_radius_mm == 0.5)
r5 = st.trace_from_seeds(vol, dims, [faint[20]])
ln = r5.lines[0] if r5.lines else None
span = (float(np.linalg.norm(ln.ctrl[0] - ln.ctrl[-1])) if ln is not None
        else 0.0)
check("a 160 HU vessel: the point used and a line grown both ways",
      not r5.skipped and ln is not None and span > 25.0,
      (r5.skipped, span, ln.stops if ln is not None else None))
r6 = st.trace_from_seeds(vol, dims, [faint[20]],
                         prm=st.SeedTraceParams(min_contrast_hu=120.0))
check("… (at the old 170 HU it was refused as no lumen)",
      (0, "no-lumen") in r6.skipped and not r6.lines, r6.skipped)
# ---- the click (user 2026-12-12): the highest HU of the r 0.5 mm cylinder
# as deep as the slab; below 150 HU taken; fat refused; no chamber check
vol[:] = -50.0
nrm = np.array([0.0, 0.0, 1.0])
C0 = np.array([40.0, 40.0, 30.0])
vol[int(30 / H), int(40 / H), 81] = 120.0             # x 40.5: 0.5 mm
vol[int(30 / H), int(40 / H), 83] = 300.0             # x 41.5: 1.5 mm
q = st.pick_lumen(vol, dims, C0, nrm, radius_mm=0.5, depth_mm=0.5)
check("click: the highest HU within r 0.5 mm (a 120 HU point taken; the "
      "300 HU 1 mm away is outside)",
      q is not None and abs(q[0] - 40.5) < 0.15 and abs(q[1] - 40.0) < 0.15,
      q)
vol[int(32 / H), int(40 / H), int(40 / H)] = 250.0     # 2 mm deep
q1 = st.pick_lumen(vol, dims, C0, nrm, radius_mm=0.5, depth_mm=0.5)
q2 = st.pick_lumen(vol, dims, C0, nrm, radius_mm=0.5, depth_mm=2.5)
check("… as deep as the slab: thin misses the point 2 mm deep, a 5 mm "
      "slab (±2.5) takes it",
      q1 is not None and abs(q1[2] - 30.0) < 0.6
      and q2 is not None and abs(q2[2] - 32.0) < 0.3, (q1, q2))
vol[:] = -50.0
check("… fat only (≤ 50 HU): None",
      st.pick_lumen(vol, dims, C0, nrm) is None)
vol[:] = 400.0
check("… inside a big bright space: taken (no chamber check any more)",
      st.pick_lumen(vol, dims, C0, nrm) is not None)

# ---- a THICK curved vessel (r 2.8 mm, oblique cuts reach the old 5 mm disc
# edge as a 'chamber'): Draw Point follows it (user 2026-12-12 RCA)
vol[:] = -50.0
thick = np.stack([15.0 + 45 * s, 30.0 + 22 * np.sin(np.pi * s),
                  20.0 + 25 * s], -1)
tube(thick, 2.8, hu=380.0)
tg = thick[21] - thick[19]
tg /= np.linalg.norm(tg)
offs = []
for kk in (10, 20, 30):
    dd = st.seed_direction(vol, dims, thick[kk])
    t2 = thick[kk + 1] - thick[kk - 1]
    t2 /= np.linalg.norm(t2)
    offs.append(np.degrees(np.arccos(min(1.0, abs(float(dd @ t2))))))
check("the course at a thick vessel's point: along it (±1…6 mm; ±1…3 mm "
      "took it ~50° off)", max(offs) < 30.0, offs)
r7 = st.trace_from_seeds(vol, dims, [thick[20]])
L7 = r7.lines[0] if r7.lines else None
span7 = (float(np.linalg.norm(L7.ctrl[0] - L7.ctrl[-1])) if L7 is not None
         else 0.0)
check("a thick curved vessel (Ø 5.6 mm): grown both ways, not stopped as "
      "'widening'", L7 is not None and span7 > 40.0
      and "widening" not in L7.stops,
      (span7, L7.stops if L7 is not None else None))
det = [e for e in r7.log if "detail" in e]
check("… the log tells each end's stop in numbers (detail per end)",
      det and len(det[0]["detail"]) == 2
      and all("steps" in x for x in det[0]["detail"]), det[:1])

# ---- a point set NEAR a line (user 2026-12-30: was refused within 2.5 mm) --
# a trunk Ø 3.2 mm with its line, a branch Ø 2 mm leaving it at 45°
_sp = 0.4
_v = np.full((90, 120, 160), -50, np.int16)
_z, _y, _x = np.mgrid[0:90, 0:120, 0:160].astype(np.float32) * _sp


def _tube(a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t_ = np.clip(((_x - a[0]) * ab[0] + (_y - a[1]) * ab[1]
                  + (_z - a[2]) * ab[2]) / (ab @ ab), 0, 1)
    _v[((_x - a[0] - t_ * ab[0]) ** 2 + (_y - a[1] - t_ * ab[1]) ** 2
        + (_z - a[2] - t_ * ab[2]) ** 2) <= r * r] = 400


_J = np.array([24.0, 20.0, 18.0])
_tube([4, 20, 18], [60, 20, 18], 1.6)
_u = np.array([np.cos(np.radians(45)), np.sin(np.radians(45)), 0.0])
_tube(_J, _J + 24 * _u, 1.0)
_trunk = np.array([[x, 20.0, 18.0] for x in np.arange(4, 60.1, 0.5)])
check("on-line 0.5 mm; a line still stops within 2.5 mm (meet_mm)",
      st.ON_LINE_MM == 0.5 and st.SeedTraceParams().meet_mm == 2.5)
for _cc in (True, False):
    _P = _J + (1.7 / np.sin(np.radians(45))) * _u        # 1.7 mm off
    _r = st.trace_from_seeds(_v, (_sp,) * 3, [_P], ao_root=(0.0, 20.0, 18.0),
                             lines=[_trunk],
                             prm=st.SeedTraceParams(centre=_cc))
    _L = _r.lines[0] if _r.lines else None
    _ok = _L is not None
    if _ok:
        _C = _L.ctrl
        _d = np.linalg.norm(_trunk[None] - _C[:, None], axis=2).min(axis=1)
        _cos = abs(float(np.dot((_C[-1] - _C[0])
                                / np.linalg.norm(_C[-1] - _C[0]), _u)))
        _ok = (_L.stops[0] == "existing" and _d[0] <= 0.5
               and st._arc(_C) > 15.0 and _cos > 0.95
               and int((_d <= 1.6).sum()) <= 1)
    check(f"a point 1.7 mm off a line (Center Correction {_cc}): the way to "
          "the line stops ON it (joined), the other way grows along the "
          "branch", _ok, (_r.skipped, _L and _L.stops))
_r = st.trace_from_seeds(_v, (_sp,) * 3,
                         [_J + (1.0 / np.sin(np.radians(45))) * _u],
                         ao_root=(0.0, 20.0, 18.0), lines=[_trunk])
check("a point in the line's own lumen (1.0 mm): no stub, skipped in-line",
      not _r.lines and (0, "in-line") in _r.skipped
      and any(e.get("skipped") == "in-line" for e in _r.log), _r.skipped)
_r = st.trace_from_seeds(_v, (_sp,) * 3, [_trunk[50] + [0, 0.3, 0]],
                         ao_root=(0.0, 20.0, 18.0), lines=[_trunk])
check("a point ON the line (0.3 mm): skipped on-line", not _r.lines
      and (0, "on-line") in _r.skipped, _r.skipped)
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
