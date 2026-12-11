# -*- coding: utf-8 -*-
"""The VR 左室 (Territory) surface is closed (user 2026-12-11: a round hole
in the VR LV — the myocardium was whole there).

The surface is built on a box cut round the myocardium with only 4 voxels
to spare, smoothed with the default 'reflect' edge: a flat myocardial face
near the box end (the basal cut of a thin-slice CT: 0.3 mm slices) stayed
above the iso level at the box edge, so the surface was left OPEN there.
Now the box is padded with zeros (≥ 3 σ) and smoothed with a zero edge.
Both builders: the Windows VTK one and the Mac one (core.vr_surface).

    python tools/test_vr_terr_surface_closed.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def open_edges(F):
    F = np.asarray(F, np.int64).reshape(-1, 3)
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _u, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum())


# a thick-walled cup (the LV myocardium), its base cut FLAT at the top z,
# on thin slices (0.3 mm) inside a bigger CT grid
sx = sy = 0.38
sz = 0.30
NZ, NY, NX = 220, 150, 150
z, y, x = np.mgrid[0:NZ, 0:NY, 0:NX].astype(np.float32)
Z, Y, X = z * sz, (y - NY / 2) * sy, (x - NX / 2) * sx
c0 = 40.0                                   # the apex end
r = np.hypot(X, Y)
ro = np.where(Z > c0, 24.0, np.sqrt(np.clip(24.0**2 - (Z - c0)**2, 0, None)))
ri = np.where(Z > c0, 14.0, np.sqrt(np.clip(14.0**2 - (Z - c0)**2, 0, None)))
# slices 54…194: the box starts at 50 and is taken every 3rd slice
# (0.9 mm grid), so the top slice 194 IS sampled and only ONE empty
# sample (197) follows it before the box end — the case that stayed open
myo = (r <= ro) & ~((r < ri) & (Z > c0 - 14.0)) & (z >= 54) & (z <= 194)
lab = myo.astype(np.uint8)
lab[myo & (X > 0)] = 2                     # two territories
cols = [(0.4, 0.6, 0.9, 0.45), (0.9, 0.8, 0.2, 0.45)]
dims = (sx, sy, sz)

try:
    from multi_dicomviewer.viewers.ct_viewer import _vr_terr_surface
    from vtkmodules.vtkFiltersCore import vtkFeatureEdges
    poly = _vr_terr_surface(lab, cols, dims)
    fe = vtkFeatureEdges()
    fe.SetInputData(poly)
    fe.BoundaryEdgesOn()
    fe.FeatureEdgesOff()
    fe.NonManifoldEdgesOff()
    fe.ManifoldEdgesOff()
    fe.Update()
    nb = fe.GetOutput().GetNumberOfCells()
    check("Windows (VTK) surface: closed — no open edge (no hole)",
          poly is not None and nb == 0, nb)
    b = poly.GetBounds()
    check("… it still fits the myocardium (no shift from the padding)",
          abs(b[5] - 194 * sz) < 1.5 and abs(b[4] - 54 * sz) < 1.5, b)
except ImportError as exc:
    print("(no VTK here:", exc, ")")

try:
    import skimage  # noqa: F401
    from multi_dicomviewer.core.vr_surface import lv_surface
    s = lv_surface(lab, cols, dims)
    ne = None if s is None else open_edges(s[1])
    check("Mac surface: closed — no open edge (no hole)",
          s is not None and ne == 0, ne)
    if s is not None:
        V = np.asarray(s[0], float)
        check("… it still fits the myocardium (no shift from the padding)",
              abs(V[:, 2].max() - 194 * sz) < 1.5
              and abs(V[:, 2].min() - 54 * sz) < 1.5,
              (V[:, 2].min(), V[:, 2].max()))
except ImportError as exc:
    print("(no scikit-image here — the Mac surface:", exc, ")")
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
