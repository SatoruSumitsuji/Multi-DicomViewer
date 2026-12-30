"""Draw Line/Point core (user 2026-12-16): a series of points set with
Shift on one image → its line (the points + a lumen point every 3 mm in the
5 mm band, a gap point where the band holds no lumen), grown on from both
ends outward with the single points' stops (core.coronary_drawline,
coronary_seedtrace.trace_from_seeds(series=…)).

    python tools/test_draw_line_point_core.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from multi_dicomviewer.core import coronary_drawline as dl  # noqa: E402
from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.core import cpr_autoextend as ax  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


h = 0.5
dims = (h, h, h)

# ---- 1. the band: a curved vessel, a neighbour, calcium, an occlusion -------
nz, ny, nx = 60, 140, 160
zz, yy, xx = np.meshgrid(np.arange(nz) * h, np.arange(ny) * h,
                         np.arange(nx) * h, indexing="ij")
XYZ = np.stack([xx, yy, zz], -1)
th = np.linspace(-1.2, 1.2, 400)
axis = np.stack([40 + 30 * np.cos(th), 35 + 30 * np.sin(th),
                 15 + 1.0 * np.sin(2 * th)], 1)
kd = cKDTree(axis)
dist, idx = kd.query(XYZ.reshape(-1, 3))
dist = dist.reshape(XYZ.shape[:3])
v = np.full(dist.shape, 30.0, np.float32)
v[dist < 1.6] = 400.0
d2, _ = cKDTree(np.stack([40 + 34.5 * np.cos(th), 35 + 34.5 * np.sin(th),
                          15 + 0 * th], 1)).query(XYZ.reshape(-1, 3))
v[d2.reshape(dist.shape) < 1.0] = 380.0          # a neighbour 4.5 mm out
c = np.array([40 + 28.7 * np.cos(0.3), 35 + 28.7 * np.sin(0.3), 15.0])
v[np.linalg.norm(XYZ - c, axis=-1) < 0.9] = 1000.0   # calcium on the wall
occ = np.abs(th[idx.reshape(dist.shape)] + 0.6) < 0.06
v[(dist < 1.6) & occ] = 60.0                         # an occlusion
vol = (ndimage.gaussian_filter(v, 0.5 / h)
       + np.random.default_rng(0).normal(0, 12, v.shape)).astype(np.float32)
pl = dl.Plane.make([0, 0, 15.0], [0, 0, 1], 5.0)
check("Plane: half the slab, the normal unit", abs(pl.half - 2.5) < 1e-9
      and abs(np.linalg.norm(pl.normal) - 1) < 1e-9)
ks = [-1.1, -0.55, 0.0, 0.5, 1.05]
clicks = [np.array([40 + 30.8 * np.cos(k), 35 + 30.8 * np.sin(k), 15.0])
          for k in ks]                       # 0.8 mm off the axis (+ depth)
sl = dl.series_line(vol, dims, clicks, pl, 3.0)
dd, _ = kd.query(sl.ctrl)
inner = [i for i in range(len(sl.ctrl))
         if i not in sl.click_idx and i not in sl.gap_idx]
check("series: the clicks kept as they are, in order",
      all(np.allclose(sl.ctrl[j], clicks[k])
          for k, j in enumerate(sl.click_idx)))
gaps_ok = np.diff(np.r_[0, np.cumsum(np.linalg.norm(np.diff(sl.ctrl, axis=0),
                                                    axis=1))])
check("series: points every ≤ 3 mm (+ the centring)",
      float(np.linalg.norm(np.diff(sl.ctrl, axis=0), axis=1).max()) < 3.6,
      np.round(np.linalg.norm(np.diff(sl.ctrl, axis=0), axis=1), 2))
check("series: the 3 mm points on the lumen centre (mean ≤ 0.3, max ≤ 1.0 "
      "mm; the neighbour 4.5 mm away / the calcium not taken)",
      float(dd[inner].mean()) <= 0.3 and float(dd[inner].max()) <= 1.0,
      (round(float(dd[inner].mean()), 2), round(float(dd[inner].max()), 2)))
check("series: the occlusion → ONE gap point, on the spline (the line made)",
      len(sl.gap_idx) == 1 and len(sl.gaps) == 1
      and abs(float(np.arctan2(sl.gaps[0][1] - 35, sl.gaps[0][0] - 40))
              + 0.6) < 0.1, (sl.gap_idx, sl.gaps))
check("series_has_gap: True here", dl.series_has_gap(vol, dims, clicks, pl))
check("… False without the occluded stretch",
      not dl.series_has_gap(vol, dims, clicks[2:], pl))
P, L, Rr = dl.band_edges(clicks, pl)
w_ = np.linalg.norm(L - Rr, axis=1)
check("band_edges: 5 mm wide, in the image plane",
      len(P) > 10 and np.allclose(w_, 5.0, atol=1e-6)
      and np.allclose(L[:, 2], 15.0) and np.allclose(Rr[:, 2], 15.0))
check("insert_index: between the two points it lies between / onto an end",
      dl.insert_index(clicks, (clicks[1] + clicks[2]) / 2) == 2
      and dl.insert_index(clicks, 2 * clicks[0] - clicks[1]) == 0
      and dl.insert_index(clicks, 2 * clicks[-1] - clicks[-2]) == len(clicks))
sp, arc, kn = dl.spline(clicks)
check("spline: through every click", all(
    float(np.linalg.norm(sp - c_, axis=1).min()) < 1e-6 for c_ in clicks))

# ---- 2. trace_from_seeds with a series: aorta, LM, LAD, LCX ---------------
nz, ny, nx = 80, 120, 180
zz, yy, xx = np.meshgrid(np.arange(nz) * h, np.arange(ny) * h,
                         np.arange(nx) * h, indexing="ij")
XYZ = np.stack([xx, yy, zz], -1)


def tube(p0, p1, r):
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = p1 - p0
    Ln = float(np.linalg.norm(d))
    d /= Ln
    tt = np.clip((XYZ - p0) @ d, 0, Ln)
    return np.linalg.norm(XYZ - (p0 + tt[..., None] * d), axis=-1) < r


v0 = np.full((nz, ny, nx), 20.0, np.float32)
v0[np.hypot(xx - 20, yy - 30) < 13] = 420.0      # aorta
v0[tube((30, 30, 20), (45, 30, 20), 2.2)] = 420.0          # LM
LAD0, LAD1 = np.array([45.0, 30, 20]), np.array([80.0, 52, 20])
v0[tube(LAD0, LAD1, 1.8)] = 420.0                          # LAD
v0[tube((45, 30, 20), (75, 6, 20), 1.8)] = 420.0           # LCX
vol0 = (ndimage.gaussian_filter(v0, 0.55 / h)
        + np.random.default_rng(1).normal(0, 15, v0.shape)).astype(np.float32)
LMEND = np.array([45.0, 30.0, 20.0])
AOR = np.array([20.0, 30.0, 20.0])
ax.set_landmarks(vol0, {"LM": LMEND})
u = (LAD1 - LAD0) / np.linalg.norm(LAD1 - LAD0)
ser_pts = [LAD0 + f * (LAD1 - LAD0) + np.array([0.6, -0.5, 0.0])
           for f in (0.35, 0.5, 0.65)]
plane = (np.array([0.0, 0, 20.0]), np.array([0.0, 0, 1.0]), 5.0)
res = st.trace_from_seeds(vol0, dims, ser_pts, ao_root=AOR,
                          groups=["LAD"] * 3,
                          series=[{"idx": [0, 1, 2], "plane": plane}])
check("a series → ONE line, its 3 points on it", len(res.lines) == 1
      and res.lines[0].seeds == [0, 1, 2] and not res.skipped,
      (len(res.lines), res.skipped))
ln = res.lines[0].ctrl if res.lines else np.zeros((0, 3))
t_ = (ln - LAD0) @ u if len(ln) else np.zeros(0)
check("… grown on proximally to the LMend (its own ostium) and distally "
      "to the vessel's end", len(ln) and np.linalg.norm(ln[0] - LMEND) < 1.6
      and t_.max() > 0.85 * np.linalg.norm(LAD1 - LAD0),
      (None if not len(ln) else (np.round(ln[0], 1), round(float(t_.max()), 1),
                                  res.lines[0].stops)))
off = np.linalg.norm((ln - LAD0) - np.outer(t_, u), axis=1) if len(ln) \
    else np.zeros(0)
check("… on the LAD all along (≤ 1 mm off its axis)",
      len(off) and float(off.max()) <= 1.0, np.round(off, 2))
check("… proximal end first (the AoRoute side)",
      len(ln) and np.linalg.norm(ln[0] - AOR) < np.linalg.norm(ln[-1] - AOR))
rec = [e for e in res.log if isinstance(e, dict) and "series" in e
       and "seeds" in e]
check("… logged as a series", len(rec) == 1 and rec[0]["gaps"] == 0, rec)
# the set order: a single LCX point set BEFORE the series, and an LAD point
# on the series' path set AFTER it
lcx_pt = np.array([60.0, 18.0, 20.0])
on_ser = LAD0 + 0.42 * (LAD1 - LAD0)
res2 = st.trace_from_seeds(vol0, dims, [lcx_pt] + ser_pts + [on_ser],
                           ao_root=AOR, groups=["LCX"] + ["LAD"] * 4,
                           series=[{"idx": [1, 2, 3], "plane": plane}])
check("set order kept (single, series, single)", res2.order == [0, 1, 2, 3, 4])
check("a point on the series' line: skipped as on a line / in its lumen "
      "(the series' line is there first; 0.5 mm since 12-30)",
      any(i == 4 and r in ("on-line", "in-line")
          for i, r in res2.skipped), res2.skipped)
check("the LCX point → its own line too", len(res2.lines) == 2
      and res2.lines[0].seeds == [0], [l_.seeds for l_ in res2.lines])
# a series of one point is a single point; a bad series is ignored
res3 = st.trace_from_seeds(vol0, dims, [ser_pts[1]], ao_root=AOR,
                           groups=["LAD"],
                           series=[{"idx": [0], "plane": plane}])
check("a 'series' of one point: grown as a single point",
      len(res3.lines) == 1 and res3.lines[0].seeds == [0])
res4 = st.trace_from_seeds(vol0, dims, ser_pts[:2], ao_root=AOR,
                           groups=["LAD"] * 2,
                           series=[{"idx": [0, 1], "plane": "bad"}])
check("a series without a usable plane: its points grown one by one",
      len(res4.lines) >= 1)
# a gap in a series' band → the SeedLine carries it
v1 = v0.copy()
mid = LAD0 + 0.5 * (LAD1 - LAD0)
v1[np.linalg.norm(XYZ - mid, axis=-1) < 2.5] = 20.0
vol1 = (ndimage.gaussian_filter(v1, 0.55 / h)
        + np.random.default_rng(1).normal(0, 15, v1.shape)).astype(np.float32)
ax.set_landmarks(vol1, {"LM": LMEND})
res5 = st.trace_from_seeds(vol1, dims, [ser_pts[0], ser_pts[2]],
                           ao_root=AOR, groups=["LAD"] * 2,
                           series=[{"idx": [0, 1], "plane": plane}])
check("an occluded stretch in the band: gap points on the line",
      len(res5.lines) == 1 and len(res5.lines[0].gaps) >= 1,
      [len(l_.gaps) for l_ in res5.lines])

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
