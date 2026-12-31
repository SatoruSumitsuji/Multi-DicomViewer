"""Epi AutoTrack 大外れ防止 (user 2026-12-31): the Epi範囲極限 is no longer
set; each AutoTrack run gets the plane's predicted Epi line
(core.lv_epi_guide: the template sized by the population / the finished
planes, refitted to the trace) and does not take a candidate grossly off it
(> 12 mm, or turning > 35°) — 「予想形状から大きく外れるため停止」. Hand
points are trusted: the line is resized through them. The usual tracking is
unchanged.

Core only (pure numpy) on synthetic data; no Qt.

    python tools/test_lv_epi_guide.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from multi_dicomviewer.core import lv_epi_guide as eg  # noqa: E402
from multi_dicomviewer.core import lv_epi_template as tp  # noqa: E402
from multi_dicomviewer.core import lv_epi_track as et  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


tpl = tp.load_template()
check("the template loads", tpl is not None)

# ---------------------------------------------------------------- the line
L = 100.0
g = eg.make_guide(tpl, L, 0.0, 0.0, None)
w1 = tp.template_at(tpl, 0.0)
check("first plane: the population size (POP_K · ratio · L)",
      abs(g.rk[1] - eg.POP_K * float(w1["rel"]) * L) < 1e-6, g.rk)
u = 0.5
r = float(g.radius(1, u))
on = np.array([u * L, r])
check("a point on the line: taken", g.check(on, [1.0, 0.0]) == ""
      or g.check(on, [-1.0, 0.0]) == "")
_d, tg = g.nearest(on)
check("… along the line's direction: taken", g.check(on, tg) == "")
nrm = np.array([-tg[1], tg[0]])
far = on + 13.0 * nrm * (1 if (on + 13 * nrm)[1] > on[1] else -1)
check("13 mm off the line: 'far'", g.check(far, tg) == "far",
      g.nearest(far)[0])
near = on + np.sign(on[1]) * 10.0 * np.array([0.0, 1.0])
check("10 mm off: taken (only gross misses)",
      g.check(near, tg) == "", g.nearest(near)[0])
c40 = math.cos(math.radians(40))
d40 = c40 * tg + math.sin(math.radians(40)) * nrm
check("turning 40° from the line (mid wall): 'turn'",
      g.check(on, d40) == "turn")
d30 = math.cos(math.radians(30)) * tg + math.sin(math.radians(30)) * nrm
check("turning 30°: taken", g.check(on, d30) == "")
ub = 0.8
rb = float(g.radius(1, ub))
_d, tgb = g.nearest(np.array([ub * L, rb]))
nb = np.array([-tgb[1], tgb[0]])
d40b = c40 * tgb + math.sin(math.radians(40)) * nb
check("basal (u > 0.7): 40° taken (35 + 10)",
      g.check(np.array([ub * L, rb]), d40b) == "")
check("by the apex: no direction test",
      g.check(np.array([3.0, 2.0]), [0.0, 1.0]) == "")

# ------------------------------------------------- from the finished planes
apex = np.zeros(3)
axis = np.array([0.0, 0.0, 1.0])


def mer(phi):
    a = math.radians(phi)
    return np.array([math.cos(a), math.sin(a), 0.0])


def plane_pts(phi, scale):
    """A finished plane: the template walls ×scale, MV → wall → apex →
    wall → MV."""
    uu = np.linspace(0.05, 0.9, 12)
    out = []
    for side, th in ((-1, phi + 180.0), (1, phi)):
        w = tp.template_at(tpl, th)
        rr = tp.wall_profile(tpl, w, w["uk"], scale * eg.POP_K * w["rel"] * L,
                             uu)
        seq = list(zip(uu, rr))
        if side < 0:
            seq = seq[::-1]
        for uq, rq in seq:
            out.append(apex + uq * L * axis + side * rq * mer(phi))
        if side < 0:
            out.append(apex.copy())
    return np.array(out)


done_planes = {30.0: plane_pts(30.0, 1.2), 60.0: plane_pts(60.0, 1.2),
               90.0: plane_pts(90.0, 1.2)}
done = eg.widest_of(done_planes, apex, axis, mer, L, 0.0)
check("the finished planes' walls: their widest points (6)", len(done) == 6,
      done)
g2 = eg.make_guide(tpl, L, 0.0, 0.0, done)
check("a later plane sized from them (×1.2 → larger than the population)",
      g2.rk[1] > 1.1 * g.rk[1] and g2.rk[-1] > 1.1 * g.rk[-1],
      (g2.rk, g.rk))

# ------------------------------------------------------------- refit, trust
g3 = eg.make_guide(tpl, L, 0.0, 0.0, None)
big = np.array([[a, 2.0 * g3.hi[1] * float(g3.radius(1, a / L, 1.0))]
                for a in np.linspace(40, 70, 7)])
g3.fit(big)
check("refit to a trace: kept within the population range",
      g3.rk[1] <= g3.hi[1] + 1e-6, (g3.rk[1], g3.hi[1]))
g4 = eg.make_guide(tpl, L, 0.0, 0.0, None)
hand = np.array([55.0, float(g4.radius(1, 0.55)) + 10.0])
g4.fit(hand[None, :], trusted=hand[None, :])
check("a hand point 10 mm off: the line resized through it",
      g4.nearest(hand)[0] < 0.5 or abs(float(g4.radius(1, 0.55))
                                       - hand[1]) < 0.5,
      (g4.nearest(hand)[0], float(g4.radius(1, 0.55)), hand))
check("… and a candidate there is taken", g4.check(hand, [1.0, 0.0]) == ""
      or g4.check(hand, [-1.0, 0.0]) == "")

# ------------------------------------------------- the track on a phantom
R, LL, WALL = 30.0, 80.0, 8.0
APEX = np.array([60.0, 60.0, 20.0])
AX = np.array([0.0, 0.0, 1.0])
ES = np.array([1.0, 0.0, 0.0])
MVP = APEX + LL * AX


def r_epi(a):
    a = np.clip(a, 0.0, LL)
    return R * np.sqrt(np.clip(1.0 - ((LL - a) / LL) ** 2, 0.0, 1.0))


def phantom(band):
    zz, yy, xx = np.mgrid[0:120, 0:120, 0:140].astype(np.float32)
    a = zz - APEX[2]
    rr = np.hypot(xx - 60.0, yy - 60.0)
    re = r_epi(a)
    inside = (a >= 0) & (a <= LL)
    vol = np.full(zz.shape, -100.0, np.float32)
    vol[inside & (rr <= re)] = 110.0
    vol[inside & (rr <= re - WALL)] = 320.0
    if band:
        # myocardium-like tissue touching the lateral wall at along 40-56,
        # running outward and down (a liver / a vessel against the heart)
        xo = xx - 60.0
        a_top = 56.0 - 0.9 * np.clip(xo - r_epi(56.0), 0, None)
        m = ((xo > 20.0) & (xo < 78.0) & (a <= a_top) & (a >= a_top - 12.0)
             & (np.abs(yy - 60.0) < 12.0))
        vol[m] = 110.0
    rng = np.random.default_rng(5)
    vol += rng.normal(0, 10, vol.shape).astype(np.float32)
    return vol


def epi_pt(side, along):
    return APEX + along * AX + side * float(r_epi(along)) * ES


def rad(P):
    return float((np.asarray(P, float) - APEX) @ ES)


seeds = [epi_pt(1, 74.0), epi_pt(1, 64.0)]
stops = [APEX, MVP] + seeds
for band in (False, True):
    vol = phantom(band)
    free = et.track_epi(vol, (1.0, 1.0, 1.0), APEX, AX, ES, LL, seeds,
                        stops=stops)
    gd = eg.make_guide(tpl, LL, 0.0, 0.0, None)
    grd = et.track_epi(vol, (1.0, 1.0, 1.0), APEX, AX, ES, LL, seeds,
                       stops=stops, guide=gd)
    mx_free = max((rad(P) for P in free.points), default=0)
    mx_grd = max((rad(P) for P in grd.points), default=0)
    if not band:
        same = (len(free.points) == len(grd.points) and all(
            float(np.linalg.norm(np.asarray(a) - np.asarray(b))) < 1e-6
            for a, b in zip(free.points, grd.points)))
        check("a plain wall: the guard changes nothing (same points, same "
              "stop)", same and free.reason == grd.reason,
              (len(free.points), len(grd.points), free.reason, grd.reason))
    else:
        check("the band: without the guard the track runs out along it "
              "(> R + 15 mm)", mx_free > R + 15.0,
              (round(mx_free, 1), free.reason))
        check("… with it: stopped — 'guide'", grd.reason == "guide",
              grd.reason)
        dmax = max((gd.nearest(np.array([float((np.asarray(P) - APEX) @ AX),
                                         rad(P)]))[0] for P in grd.points),
                   default=0.0)
        check("… no point grossly off the predicted line (≤ 12 mm + the "
              "inward step)", dmax <= eg.TOL_MM + 1.0, round(dmax, 1))
        check("… far short of where it ran without (≥ 10 mm less out)",
              mx_grd <= mx_free - 10.0, (round(mx_grd, 1), round(mx_free, 1)))
        check("… the candidates refused counted in the diag",
              (grd.diag or {}).get("guide", 0) > 0, grd.diag)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
