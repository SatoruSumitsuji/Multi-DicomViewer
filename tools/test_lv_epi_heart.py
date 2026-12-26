"""Epi AutoTrack — 心臓の連続領域 (user 2026-12-26): on the long-axis plane the
CT values above 0 HU (fat / lung below), with everything past the MV-AoV
point's line across the long axis (the side away from the apex) cleared,
are split into connected regions; the one holding the seed edge's inside is
the heart and a candidate counts only while its inside lies in it — a lung
vessel apart from the heart (by lung or fat) is never followed.

Core only (pure numpy / scipy) on synthetic planes: a lung vessel in line
with the lateral wall below a thin gap (followed without the check, never
with it), a vessel joined to the heart only past the MV line (the LA / a
pulmonary vein: not the heart), no harm on the usual LV, the check off when
asked or when the seed edge is not in tissue, the status-line count.
Synthetic data, fake HOME, no dialogs.
"""
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_epiheart_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from multi_dicomviewer.core import lv_epi_track as et  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# ---- a thin slab of a cylinder LV at 0.5 mm voxels (as cardiac CT) --------
H = 0.5
R, L, W = 30.0, 80.0, 8.0
XC, YC = 45.0, 5.0
APEX = np.array([XC, YC, 4.0])
AX = np.array([0.0, 0.0, 1.0])
ES = np.array([1.0, 0.0, 0.0])        # the plane y = YC: +x = lateral wall
MVP = APEX + L * AX
SEEDS = [APEX + 74 * AX + R * ES, APEX + 64 * AX + R * ES]
zz, yy, xx = (np.mgrid[0:200, 0:20, 0:200].astype(np.float32) * H)
al = zz - APEX[2]
rr = np.hypot(xx - XC, yy - YC)
s_ = xx - XC
NOISE = np.random.default_rng(3).normal(0, 15, zz.shape).astype(np.float32)


def inline_vessel(a_g, gap, gap_hu=-850.0):
    """The LV wall ends (flat) at a_g; a lung vessel in line with the
    lateral wall goes on below a gap of *gap* mm (lung / fat)."""
    v = np.full(zz.shape, -850.0, np.float32)                 # lung
    v[(al <= L) & (rr <= R + 1.5) & (al >= -2)] = -90.0       # fat
    v[(al >= a_g) & (al <= L) & (rr <= R)] = 120.0            # LV wall
    v[(al >= a_g + W) & (al <= L) & (rr <= R - W)] = 420.0    # LV blood
    v[(al < a_g) & (al >= a_g - gap) & (s_ > R - 7)] = gap_hu
    v[(al < a_g - gap) & (al >= 0) & (np.abs(yy - YC) <= 4)
      & (s_ >= R - 6) & (s_ <= R)] = 125.0                    # the vessel
    return v + NOISE


def run(v, prm=None, s_limit=None):
    prm = prm or et.EpiTrackParams(inward_mm=0.0)
    return et.track_epi(v, (H, H, H), APEX, AX, ES, L, SEEDS,
                        stops=[APEX, MVP] + SEEDS, prm=prm, s_limit=s_limit)


def lowest(r):
    return min(float((P - APEX) @ AX) for P in r.points) if r.points else 99.0


check("core: on by default at 0 HU", et.EpiTrackParams().heart_hu == 0.0)
for gap, ghu in ((1.0, -850.0), (1.5, -850.0), (1.5, -90.0), (2.0, -90.0)):
    v = inline_vessel(40.0, gap, ghu)
    off = run(v, et.EpiTrackParams(inward_mm=0.0, heart_hu=None))
    on = run(v)
    what = "lung" if ghu < -500 else "fat"
    check(f"core: a lung vessel {gap} mm below the wall's end ({what}) — "
          "without the check the track runs on along it",
          not off.heart and lowest(off) < 20.0, (off.reason, lowest(off)))
    check(f"core: … with the check it stays on the heart (never below its "
          f"end, {gap} mm / {what})",
          on.heart and lowest(on) >= 38.0 and len(on.points) >= 3,
          (on.reason, lowest(on), len(on.points)))
    if on.reason == "weak":
        check(f"core: … stopped there: candidates counted 「心臓の外」 "
              f"({gap} mm / {what})", (on.diag or {}).get("heart", 0) > 0,
              on.diag)

# the MV line: a pulmonary vein beside the lateral wall, joined to the LA
# above the MV-AoV point only → not the heart
v = np.full(zz.shape, -850.0, np.float32)
v[(al <= L) & (rr <= R + 1.5) & (al >= 0)] = -90.0
v[(al >= 0) & (al <= L) & (rr <= R)] = 120.0
v[(al >= W) & (al <= L) & (rr <= R - W)] = 420.0
v[(al > L) & (al <= L + 15) & (rr <= R + 10)] = 300.0         # the LA
v[(al >= 30) & (al <= L + 10) & (s_ >= R + 4) & (s_ <= R + 9)] = 300.0  # PV
v += NOISE
prm = et.EpiTrackParams()
pl = et._Plane(v, (H, H, H), APEX, AX, ES, prm)
wall_in = [np.array([a, R - 2.0]) for a in (50.0, 60.0)]
pv = np.array([[50.0, R + 6.5], [60.0, R + 6.5]])
hc = et._Heart(pl, (H, H, H), L, {}, prm)
check("core: _Heart finds the heart at the wall's inside", hc.choose(wall_in))
check("core: a vessel joined to the heart only past the MV line (the LA) "
      "is not the heart", hc.frac(pv) == 0.0 and hc.frac(wall_in) == 1.0,
      (hc.frac(pv), hc.frac(wall_in)))
h2 = et._Heart(pl, (H, H, H), L + 20.0, {}, prm)
h2.choose(wall_in)
check("core: … (with the line farther up it would be: the cut does it)",
      h2.frac(pv) == 1.0, h2.frac(pv))
check("core: nothing past the MV line is the heart",
      hc.frac(np.array([[L + 3.0, 10.0]])) == 0.0)
check("core: the grid is the CT's voxel size (0.5 mm here)",
      abs(hc.h - 0.5) < 1e-9)
check("core: the box follows the Epi範囲極限 (+ 5 mm)",
      abs(et._Heart(pl, (H, H, H), L, {1: 33.0, -1: 20.0}, prm).s0 + 25.0)
      < 1e-9)

# no harm on the usual LV (the test_lv_epi_track phantom)
Rr, Lr, Wr = 30.0, 80.0, 8.0
A2 = np.array([60.0, 60.0, 20.0])


def r_epi(a):
    a = np.clip(a, 0.0, Lr)
    return Rr * np.sqrt(np.clip(1.0 - ((Lr - a) / Lr) ** 2, 0.0, 1.0))


z2, y2, x2 = np.mgrid[0:120, 0:120, 0:120].astype(np.float32)
a2 = z2 - A2[2]
r2 = np.hypot(x2 - 60.0, y2 - 60.0)
re2 = r_epi(a2)
in2 = (a2 >= 0) & (a2 <= Lr)
v2 = np.full(z2.shape, -100.0, np.float32)
v2[in2 & (r2 <= re2)] = 110.0
v2[in2 & (r2 <= re2 - Wr)] = 320.0
v2[(x2 > 60 + re2 + 6) & in2] = -800.0
v2[(x2 < 60 - re2) & (x2 > 60 - re2 - 14) & in2 & (a2 > 25)] = 300.0
v2 += np.random.default_rng(3).normal(0, 12, v2.shape).astype(np.float32)
MV2 = A2 + Lr * AX
for name, sd in (("lateral, base → apex",
                  [A2 + 74 * AX + r_epi(74) * ES, A2 + 64 * AX + r_epi(64) * ES]),
                 ("lateral, apex → base",
                  [A2 + 30 * AX + r_epi(30) * ES, A2 + 40 * AX + r_epi(40) * ES]),
                 ("septal, below the RV",
                  [A2 + 6 * AX - r_epi(6) * ES, A2 + 14 * AX - r_epi(14) * ES])):
    ra = et.track_epi(v2, (1, 1, 1), A2, AX, ES, Lr, sd, stops=[A2, MV2] + sd)
    rb = et.track_epi(v2, (1, 1, 1), A2, AX, ES, Lr, sd, stops=[A2, MV2] + sd,
                      prm=et.EpiTrackParams(heart_hu=None))
    same = (ra.reason == rb.reason and len(ra.points) == len(rb.points)
            and all(np.allclose(p, q) for p, q in zip(ra.points, rb.points)))
    check(f"core: the usual LV ({name}) — the same points with the check",
          ra.heart and same, (ra.reason, rb.reason, len(ra.points),
                              len(rb.points)))

# the check off: asked, or the seed edge not in tissue
v = inline_vessel(40.0, 1.5)
check("core: heart_hu None → no check",
      not run(v, et.EpiTrackParams(heart_hu=None)).heart)
check("core: seed edge's inside not above the threshold → no check",
      not run(v, et.EpiTrackParams(heart_hu=1000.0)).heart)

# the status line counts them
from multi_dicomviewer.viewers import lv_epi_track_mixin as mx  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402


class _Host:
    _lv_at_mm_text = staticmethod(mx.LVEpiTrackMixin._lv_at_mm_text)


on = run(inline_vessel(40.0, 1.0))
txt = mx.LVEpiTrackMixin._lv_at_diag_text(_Host(), on, et.EpiTrackParams())
k5 = (on.diag or {}).get("heart", 0)
check("status line: 「心臓の外 n」 among the stop's candidates",
      on.reason == "weak" and k5 > 0
      and (f"心臓の外 {k5}" in txt or f"outside the heart {k5}" in txt),
      (on.reason, txt))
check("i18n: the line's key with 心臓の外 is translated",
      "{k5}" in t("／止まった所の候補 {n}：差が小さい {k1}・内側の値が違う {k2}"
                  "・外側が明るい {k3}・範囲外 {k4}・心臓の外 {k5}（候補の内側 "
                  "{a} HU・外側 {b} HU）"))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
