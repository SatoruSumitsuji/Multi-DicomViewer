"""Fast point-in-polygon / per-level grouping in core/lv_surface.py (user
2026-12-05: the Windows Territory load spent ~35 s in LVSurface.contains —
the Epi display mask, built twice).

The fast versions must give EXACTLY the old answer:
  * _points_in_polygon (sorted points, each edge tests only its y-span run)
    == the old all-points crossing loop, on concave rings, points on vertex
    heights / edges / outside, empty input, NaN points, horizontal edges
  * LVSurface.contains / inside_mask_bbox / voxel_volume_ml (one stable sort
    for the levels) == the old per-level ``lvl == k`` scan
  * and it is much faster on a Territory-sized grid

    python tools/test_lv_surface_fast_pip.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_dicomviewer.core import lv_surface as ls  # noqa: E402
from multi_dicomviewer.core.lv_axis import LVAxis  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        fails.append(name)


def old_pip(pts, poly):
    """The previous implementation, verbatim."""
    x = pts[:, 0]
    y = pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > y) != (yj > y)) & (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi)
        inside ^= cond
        j = i
    return inside


def old_contains(self, pts, extend_base=False):
    """The previous LVSurface.contains, verbatim (old_pip, lvl == k scan)."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    if self.tent:
        extend_base = False
    along, px, py = self.axis.project_array(pts)
    lo_a = float(self.along[0])
    hi_a = float(self.along[-1])
    step = (hi_a - lo_a) / max(1, self.n_levels - 1)
    inside = np.zeros(len(pts), dtype=bool)
    in_range = (along >= lo_a)
    if not extend_base:
        in_range &= (along <= hi_a)
    lvl = np.clip(np.round((along - lo_a) / max(1e-9, step)).astype(int),
                  0, self.n_levels - 1)
    sa = np.column_stack([px, py])
    for k in range(self.n_levels):
        sel = in_range & (lvl == k)
        idx = np.flatnonzero(sel)
        if idx.size == 0:
            continue
        poly = self.rings[k]
        sak = sa[idx]
        inbb = ((sak[:, 0] >= poly[:, 0].min())
                & (sak[:, 0] <= poly[:, 0].max())
                & (sak[:, 1] >= poly[:, 1].min())
                & (sak[:, 1] <= poly[:, 1].max()))
        if not np.any(inbb):
            continue
        idx = idx[inbb]
        inside[idx] = old_pip(sa[idx], poly)
    return inside


rng = np.random.default_rng(7)

# ---- _points_in_polygon ---------------------------------------------------
same = True
for trial in range(60):
    nv = int(rng.integers(3, 140))
    th = np.sort(rng.uniform(0, 2 * np.pi, nv))
    r = rng.uniform(3, 20, nv)                   # star-shaped, concave
    poly = np.column_stack([r * np.cos(th), r * np.sin(th)])
    if trial % 5 == 0:                           # a horizontal edge
        poly[1, 1] = poly[0, 1]
    if trial % 7 == 0:                           # integer grid (exact ties)
        poly = np.round(poly)
    p = rng.uniform(-22, 22, (3000, 2))
    p[:200, 1] = poly[rng.integers(0, nv, 200), 1]       # on vertex heights
    p[200:260] = poly[rng.integers(0, nv, 60)]           # on vertices
    if trial % 7 == 0:
        p = np.round(p)
    p[260:265] = np.nan                                  # NaN points
    a, b = old_pip(p, poly), ls._points_in_polygon(p, poly)
    if not np.array_equal(a, b):
        same = False
        print("  mismatch trial", trial, int((a != b).sum()))
check("_points_in_polygon == the old loop (60 concave rings, ties, NaN)", same)
check("empty input", ls._points_in_polygon(np.zeros((0, 2)), poly).shape == (0,))
sq = np.array([[0.0, 0.0], [10, 0], [10, 10], [0, 10]])
check("a square: inside / outside",
      ls._points_in_polygon(np.array([[5.0, 5], [15, 5], [-1, 5], [5, 11]]), sq)
      .tolist() == [True, False, False, False])

# ---- LVSurface on a realistic, irregular ring stack ---------------------------
ax = LVAxis.from_points((60.0, 52.0, 70.0), (40.0, 48.0, 72.0), (48.0, 30.0, 30.0))
K = 70
along = np.linspace(0.5, ax.length_mm - 0.5, K)
nth = 120
th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
rings = np.empty((K, nth, 2))
for k in range(K):
    base = 4 + 22 * np.sqrt(k / (K - 1))
    rr = base * (1 + 0.12 * np.sin(3 * th + k * 0.1)
                 + 0.04 * rng.standard_normal(nth))
    rings[k] = np.column_stack([rr * np.cos(th), rr * np.sin(th)])
surf = ls.LVSurface(axis=ax, along=along, rings=rings)

g = np.mgrid[10:90:0.7, 0:80:0.7, 15:85:0.9].reshape(3, -1).T
for eb in (False, True):
    a = old_contains(surf, g, extend_base=eb)
    b = surf.contains(g, extend_base=eb)
    check(f"contains == old (extend_base={eb}, {len(g)} pts)",
          np.array_equal(a, b), f"inside {int(b.sum())}")

sp = (0.4, 0.4, 0.5)
shape = (240, 260, 260)
planes = [((50.0, 48.0, 66.0), (0.1, 0.2, 1.0))]
apex = ax.apex
orig = ls.LVSurface.contains
t0 = time.perf_counter()
m_new, bb_new = surf.inside_mask_bbox(sp, shape, planes, apex)
t_new = time.perf_counter() - t0
ls.LVSurface.contains = old_contains
t0 = time.perf_counter()
m_old, bb_old = surf.inside_mask_bbox(sp, shape, planes, apex)
t_old = time.perf_counter() - t0
v_old = surf.voxel_volume_ml(0.8)
ls.LVSurface.contains = orig
check("inside_mask_bbox == old (mask + box)",
      bb_new == bb_old and np.array_equal(m_new, m_old),
      f"{m_new.size} voxels")
check("Territory-sized mask ≥ 1.6× faster", t_new * 1.6 < t_old,
      f"new {t_new:.2f}s / old {t_old:.2f}s")


def old_voxel_volume(self, spacing):
    """voxel_volume_ml with the old per-level scan + old_pip."""
    allp = self._all_ring_points()
    lo = allp.min(axis=0) - spacing
    hi = allp.max(axis=0) + spacing
    gx = np.arange(lo[0], hi[0] + spacing, spacing)
    gy = np.arange(lo[1], hi[1] + spacing, spacing)
    gz = np.arange(lo[2], hi[2] + spacing, spacing)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    al, px, py = self.axis.project_array(pts)
    lo_a = float(self.along[0])
    hi_a = float(self.along[-1])
    step = (hi_a - lo_a) / (self.n_levels - 1)
    inside = np.zeros(len(pts), dtype=bool)
    in_range = (al >= lo_a) & (al <= hi_a)
    lvl = np.clip(np.round((al - lo_a) / max(1e-9, step)).astype(int),
                  0, self.n_levels - 1)
    sa = np.column_stack([px, py])
    for k in range(self.n_levels):
        sel = in_range & (lvl == k)
        if not np.any(sel):
            continue
        inside[sel] = old_pip(sa[sel], self.rings[k])
    return int(np.count_nonzero(inside)) * (spacing ** 3) / 1000.0


import inspect  # noqa: E402
src = inspect.getsource(ls.LVSurface.voxel_volume_ml)
check("voxel_volume_ml uses the grid this test mirrors",
      "np.arange(lo[0], hi[0] + spacing, spacing)" in src, "")
check("voxel_volume_ml == old", surf.voxel_volume_ml(0.8)
      == old_voxel_volume(surf, 0.8), f"{surf.voxel_volume_ml(0.8):.3f} ml")

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
