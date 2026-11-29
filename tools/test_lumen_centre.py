# -*- coding: utf-8 -*-
"""The lumen centre in a cross-section (user 2026-11-29) —
core.lumen_centre: the outline at the half-maximum of THIS section, calcium
left out, the centre = the centre of the largest circle inside it.
- a clean round lumen: on the centre (as before);
- a bright neighbour JOINED to the lumen (a vein / myocardium above the
  half-maximum), even a bigger one: the centre stays in the lumen (an
  intensity centroid is pulled towards the neighbour; the largest circle
  is looked for in THIS lumen, never over the waist);
- a crescent lumen beside an eccentric plaque: the centre is INSIDE the
  lumen (a centroid can fall on the plaque);
- calcium on the wall: not on the calcium;
- a vessel fading distally: its outline from its own peak here (the size
  stays right).
Then the same through the Auto-Track (_regions) and the Auto trace
(trace_vessel) on a 3-D tube with a joined vein. Synthetic data only.

    python tools/test_lumen_centre.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from multi_dicomviewer.core import cpr_autoextend as CAE  # noqa: E402
from multi_dicomviewer.core.cpr_autotrack import (TraceParams,  # noqa: E402
                                                  trace_vessel)
from multi_dicomviewer.core.lumen_centre import (calcium_mask,  # noqa: E402
                                                 inscribed_centre)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


h = 0.1
g = np.arange(-4.0, 4.0 + 1e-9, h)
A, B = np.meshgrid(g, g, indexing="ij")
BG, LUM = 40.0, 400.0
rng = np.random.default_rng(1)


def blur(img):
    return ndimage.gaussian_filter(img, 0.35 / h) + rng.normal(0, 12, img.shape)


def centroid(img, seed=(0.0, 0.0)):
    """The intensity centroid above the half-maximum (the old way)."""
    pk = float(img[np.hypot(A - seed[0], B - seed[1]) <= 0.8].max())
    thr = 0.5 * (pk + BG)
    lab, _ = ndimage.label(img > thr)
    i0 = np.unravel_index(np.argmin(np.hypot(A - seed[0], B - seed[1])),
                          A.shape)
    reg = lab == lab[i0]
    w = (img - thr) * reg
    return float((w * A).sum() / w.sum()), float((w * B).sum() / w.sum())


def run(img, seed=(0.0, 0.0), lim=1.5, lum=LUM):
    calc = calcium_mask(img, lum, BG, h)
    return inscribed_centre(img, A, B, seed, BG, lim=lim, peak_r=0.8,
                            calc=calc)


# 1. clean circle r 1.5 at (0.2, -0.1)
img = blur(np.where(np.hypot(A - 0.2, B + 0.1) <= 1.5, LUM, BG))
r = run(img)
check("clean round lumen: on its centre (< 0.1 mm)",
      r is not None and np.hypot(r[0] - 0.2, r[1] + 0.1) < 0.1, r)

# 2. a vein (330 HU, r 1.2) touching the lumen at +a
base = np.where(np.hypot(A, B) <= 1.5, LUM, BG)
base = np.where(np.hypot(A - 2.5, B) <= 1.2, 330.0, base)
img = blur(base)
r = run(img)
ca, cb = centroid(img)
check("a joined vein: the centre stays in the lumen (< 0.25 mm)",
      r is not None and np.hypot(r[0], r[1]) < 0.25, r)
check("… where the old centroid was pulled towards the vein (> 0.5 mm)",
      np.hypot(ca, cb) > 0.5, (ca, cb))

# 2b. a BIGGER vein (330 HU, r 2.4) joined to a small lumen (r 1.2): its
# larger circles lie beyond the waist — the centre stays in the lumen
base = np.where(np.hypot(A, B) <= 1.2, LUM, BG)
base = np.where((np.hypot(A - 3.2, B) <= 2.4) & (base < LUM), 330.0, base)
img = blur(base)
r = run(img, seed=(0.3, 0.0), lim=1.5)
check("a bigger vein joined to a small lumen: the centre stays in the lumen "
      "(< 0.3 mm), never moves over the waist",
      r is not None and np.hypot(r[0], r[1]) < 0.3, r)

# 3. crescent lumen: circle r 2 minus an eccentric plaque circle r 1.4
lum_m = (np.hypot(A, B) <= 2.0) & ~(np.hypot(A - 0.7, B) <= 1.4)
img = blur(np.where(lum_m, LUM, BG))
r = run(img, seed=(-1.5, 0.0), lim=2.0)
inside = r is not None and bool(lum_m[int(round((r[0] + 4) / h)),
                                      int(round((r[1] + 4) / h))])
check("a crescent lumen: the centre is inside the lumen, in its thick part",
      inside and r[0] < -1.0, r)
ca, cb = centroid(img, seed=(-1.5, 0.0))
print(f"   (old centroid {ca:.2f}, {cb:.2f}; new {r[0]:.2f}, {r[1]:.2f})")

# 4. calcium (1500 HU) on the wall at +b
base = np.where(np.hypot(A, B) <= 1.5, LUM, BG)
base = np.where(np.hypot(A, B - 1.6) <= 0.7, 1500.0, base)
img = blur(base)
r = run(img)
check("calcium on the wall: the centre is not pulled onto it "
      "(away from it, inside the lumen)",
      r is not None and r[1] < 0.05 and np.hypot(r[0], r[1]) < 0.8, r)

# 5. a faint distal lumen (180 HU, r 1.0) with the line's lumen 400 HU
img = blur(np.where(np.hypot(A, B) <= 1.0, 180.0, BG))
r = run(img, lum=LUM)
# (the largest circle of a noisy outline is a little smaller than its area)
check("a faint lumen: outline from its own peak — radius right "
      "(0.65 … 1.2 mm), centred",
      r is not None and 0.65 <= r[2] + 0.5 * h <= 1.2
      and np.hypot(r[0], r[1]) < 0.15, r)
check("… its half-maximum is from its own peak, not the line's 400 HU",
      r is not None and r[4] < 0.5 * (LUM + BG) - 50.0, r)

# ---- 3-D: a tube along x with a vein joined to it --------------------------
hv = 0.4
nx, ny, nz = 100, 40, 40
z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32) * hv
CY, CZ = 8.0, 8.0
vol = np.where((y - CY) ** 2 + (z - CZ) ** 2 <= 1.5 ** 2, LUM, BG)
vein = ((y - (CY + 2.5)) ** 2 + (z - CZ) ** 2 <= 1.2 ** 2) & (x > 12) & (x < 28)
vol = np.where(vein & (vol < LUM), 330.0, vol).astype(np.float32)
vol = ndimage.gaussian_filter(vol, 0.35 / hv)
vol += np.random.default_rng(2).normal(0, 15, vol.shape).astype(np.float32)
dims = (hv, hv, hv)
V = CAE._Vol(vol, dims)
d = np.array([1.0, 0.0, 0.0])
Q = np.array([20.0, CY + 0.3, CZ])
thr = BG + 0.5 * (LUM - BG)
off = {}
for meth in ("wide", "inscribed"):
    prm = CAE.ExtendParams(centre_method=meth)
    rg = CAE._regions(V, Q, d, thr, 5.0, 0.25,
                      **CAE._centre_window(BG, LUM, prm))
    best = min(rg, key=lambda q: abs(q["c"][1] - CY))
    off[meth] = float(np.hypot(best["c"][1] - CY, best["c"][2] - CZ))
check("Auto-Track section beside the vein: the inscribed centre is on the "
      "vessel (< 0.2 mm) and no worse than before",
      off["inscribed"] < 0.2 and off["inscribed"] <= off["wide"] + 0.02, off)
pts = [np.array([4.0, CY, CZ]), np.array([36.0, CY, CZ])]
dev = {}
for meth in ("centroid", "inscribed"):
    r = trace_vessel(vol, dims, pts, TraceParams(center_method=meth))
    P = r.path_mm
    m = (P[:, 0] > 14) & (P[:, 0] < 26)
    dev[meth] = float(np.hypot(P[m, 1] - CY, P[m, 2] - CZ).max())
check("Auto trace past the vein: the line stays on the vessel (< 0.3 mm) "
      "and no worse than the centroid",
      dev["inscribed"] < 0.3 and dev["inscribed"] <= dev["centroid"] + 0.02,
      dev)
print(f"   Auto-Track section: {off};  Auto trace: {dev}")

# ---- clicks on the lumen's EDGE (user 2026-11-29, the yellow point on the
# rim): every point of the traced line — the clicked start / via / end
# too — goes to the centre of its lumen outline
vol2 = np.where((y - CY) ** 2 + (z - CZ) ** 2 <= 2.2 ** 2, LUM, BG)
vol2 = ndimage.gaussian_filter(vol2.astype(np.float32), 0.35 / hv)
vol2 += np.random.default_rng(4).normal(0, 15, vol2.shape).astype(np.float32)
edge = [np.array([5.0, CY + 2.0, CZ]), np.array([20.0, CY, CZ - 2.0]),
        np.array([35.0, CY - 1.9, CZ + 0.5])]
r = trace_vessel(vol2, dims, edge)
offs = np.hypot(r.ctrl_mm[:, 1] - CY, r.ctrl_mm[:, 2] - CZ)
ck = [int(np.argmin(np.abs(r.ctrl_mm[:, 0] - q[0]))) for q in edge]
check("clicks on the lumen edge (2 mm off in a 2.2 mm lumen): the clicked "
      "start / middle / end on the centre (< 0.15 mm)",
      r.ok and float(offs[ck].max()) < 0.15, (ck, offs.round(2)))
check("… and every edit point near it (< 0.5 mm)",
      r.ok and float(offs.max()) < 0.5, offs.round(2))
r0 = trace_vessel(vol2, dims, edge, TraceParams(center_final_mm=0.0))
offs0 = np.hypot(r0.ctrl_mm[:, 1] - CY, r0.ctrl_mm[:, 2] - CZ)
check("… closer than without the final centring of the clicks",
      float(offs.max()) < float(offs0.max()), (offs.max(), offs0.max()))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
