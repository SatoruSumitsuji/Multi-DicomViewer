"""region_outline_on_plane samples only the grid window that can reach the
region's box (2026-12-06: 2.5 s of the Windows Territory load) — the result
must be IDENTICAL to the old full-square sampling, for any plane.

Also: the Coronary Tree window is preloaded in the background with the CT
viewer (app start-up, Windows).

    python tools/test_outline_window.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_dicomviewer.core import lv_compact as lc  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        fails.append(name)


def old_outline(comp, bbox, spacing_xyz, origin, u, v, half_mm=100.0,
                step_mm=0.8, convex=False):
    """The pre-2026-12-06 sampling (full ±half_mm square), then the same
    contour tracing as the current function."""
    import cv2
    comp = np.asarray(comp, bool)
    if comp.size == 0 or not comp.any():
        return []
    z0, z1, y0, y1, x0, x1 = bbox
    sx, sy, sz = spacing_xyz
    o = np.asarray(origin, float)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    n = max(2, int(2.0 * half_mm / step_mm) + 1)
    ax = np.linspace(-half_mm, half_mm, n)
    uu, vv = np.meshgrid(ax, ax)
    px = o[0] + uu * u[0] + vv * v[0]
    py = o[1] + uu * u[1] + vv * v[1]
    pz = o[2] + uu * u[2] + vv * v[2]
    ix = np.round(px / sx).astype(np.int64)
    iy = np.round(py / sy).astype(np.int64)
    iz = np.round(pz / sz).astype(np.int64)
    inb = ((ix >= x0) & (ix < x1) & (iy >= y0) & (iy < y1)
           & (iz >= z0) & (iz < z1))
    g = np.zeros((n, n), np.uint8)
    sel = np.where(inb)
    g[sel] = comp[iz[sel] - z0, iy[sel] - y0, ix[sel] - x0]
    if not g.any():
        return []
    cnts, _h = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if convex:
        allpts = np.vstack([c.reshape(-1, 2) for c in cnts
                            if len(c) >= 3]) if cnts else None
        if allpts is None or len(allpts) < 3:
            return []
        hull = cv2.convexHull(allpts.astype(np.int32)).reshape(-1, 2)
        ring = np.column_stack([-half_mm + hull[:, 0].astype(float) * step_mm,
                                -half_mm + hull[:, 1].astype(float) * step_mm])
        return [lc._smooth_ring(lc._resample_closed(ring, 96), passes=16)]
    polys = []
    for c in cnts:
        pc = c.reshape(-1, 2)
        if len(pc) < 3:
            continue
        ring = np.column_stack([-half_mm + pc[:, 0].astype(float) * step_mm,
                                -half_mm + pc[:, 1].astype(float) * step_mm])
        polys.append(lc._smooth_ring(lc._resample_closed(ring, 96), passes=16))
    polys.sort(key=len, reverse=True)
    return polys


# an LV-like region: an ellipsoid shell + a blob, in a Territory-sized box
spacing = (0.461, 0.461, 0.5)
bbox = (60, 300, 140, 380, 130, 380)                  # z0,z1,y0,y1,x0,x1
shape = (bbox[1] - bbox[0], bbox[3] - bbox[2], bbox[5] - bbox[4])
zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
c = np.array(shape) / 2.0
r = ((zz - c[0]) / 110.0) ** 2 + ((yy - c[1]) / 100.0) ** 2 \
    + ((xx - c[2]) / 105.0) ** 2
comp = (r < 1.0) & (r > 0.45)
comp[20:40, 30:60, 200:240] = True                    # an extra speck region
centre = np.array([(bbox[4] + shape[2] / 2) * spacing[0],
                   (bbox[2] + shape[1] / 2) * spacing[1],
                   (bbox[0] + shape[0] / 2) * spacing[2]])

rng = np.random.default_rng(7)
planes = [(centre, np.array([1.0, 0, 0]), np.array([0, 1.0, 0])),   # axial
          (centre, np.array([1.0, 0, 0]), np.array([0, 0, 1.0])),   # coronal
          (centre + [0, 0, 70.0], np.array([0, 1.0, 0]), np.array([0, 0, 1.0])),
          (centre + [200.0, 0, 0], np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))]
for _ in range(40):                                    # random oblique planes
    a = rng.normal(size=3)
    a /= np.linalg.norm(a)
    b = np.cross(a, rng.normal(size=3))
    b /= np.linalg.norm(b)
    planes.append((centre + rng.normal(scale=35.0, size=3), a, b))

same = 0
t_new = t_old = 0.0
nonempty = 0
for k, (o, u, v) in enumerate(planes):
    for kw in ({"half_mm": 100.0, "step_mm": 0.45},
               {"half_mm": 60.0, "step_mm": 0.8, "convex": True},
               {"half_mm": 100.0, "step_mm": 2.8}):
        t0 = time.perf_counter()
        new = lc.region_outline_on_plane(comp, bbox, spacing, o, u, v, **kw)
        t1 = time.perf_counter()
        old = old_outline(comp, bbox, spacing, o, u, v, **kw)
        t2 = time.perf_counter()
        t_new += t1 - t0
        t_old += t2 - t1
        nonempty += bool(old)
        same += (new == old)
total = len(planes) * 3
check("outline identical to the full-square sampling (axial, coronal, "
      "edge, miss, 40 oblique × 3 settings)", same == total,
      f"{same}/{total}, {nonempty} with an outline")
check("… a plane missing the region → []", lc.region_outline_on_plane(
    comp, bbox, spacing, centre + [200.0, 0, 0], np.array([0, 1.0, 0]),
    np.array([0, 0, 1.0])) == [])
check("faster", t_new < t_old, f"new {t_new:.2f} s vs old {t_old:.2f} s")

APP = (ROOT / "multi_dicomviewer/app.py").read_text("utf-8")
check("app: the Coronary Tree window preloaded with the CT viewer",
      "import multi_dicomviewer.ui.coronary_tree_window" in APP
      and APP.index("import multi_dicomviewer.viewers.ct_viewer")
      < APP.index("import multi_dicomviewer.ui.coronary_tree_window"))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
