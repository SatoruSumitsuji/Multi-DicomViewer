# -*- coding: utf-8 -*-
"""VR 左室 surface: a thin apex no longer opens a hole (user 2026-12-13 — a
1.8 mm apex tip vanished under the σ 1.6 mm smoothing). Synthetic cup with
a ~1.6 mm apex (the thin blur on the full-resolution box: the ~0.8 mm
surface grid alone can miss a thin wall) and 7 mm side walls on
0.43 / 0.4 mm voxels:
  - the field (core.vr_surface.lv_field) stays ≥ 0.5 across the thin apex
    (the old σ 1.6 mm blur alone did not — the test is sensitive);
  - a thick wall's boundary is where it was (< 0.2 mm);
  - a stray voxel speck is dropped;
  - the surface is one closed cup (Euler 2, no hole): Mac (scikit-image)
    and Windows (VTK), whichever imports here.

    python tools/test_vr_lv_thin_apex.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from multi_dicomviewer.core import vr_surface as vs  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


SX = SY = 0.43
SZ = 0.40
nz, ny, nx = 110, 120, 120
z, y, x = np.indices((nz, ny, nx), dtype=np.float32)
Z, Y, X = z * SZ, y * SY, x * SX
cz, cy, cx = 36.0, nx * SY / 2, nx * SX / 2
R2 = (Y - cy) ** 2 + (X - cx) ** 2
outer = (Z - cz) ** 2 / 30.0 ** 2 + R2 / 20.0 ** 2 <= 1.0
inner = (Z - cz) ** 2 / 28.5 ** 2 + R2 / 13.0 ** 2 <= 1.0
myo = outer & ~inner & (Z <= cz)                    # a cup, apex at low z
lab = myo.astype(np.uint8)
# territory-like labels: two halves
lab[myo & (X > cx)] = 2
apex_z = cz - 30.0                                   # outer apex (mm)
iz0, iz1 = int((apex_z - 1.0) / SZ), int((apex_z + 3.0) / SZ)
iy, ix = int(cy / SY), int(cx / SX)
check("synthetic apex wall is thin (≤ 1.8 mm)",
      myo[iz0:iz1, iy, ix].sum() * SZ <= 1.8, myo[iz0:iz1, iy, ix].sum() * SZ)

k = 2                                                # the app's ~0.8 mm grid
sub = myo[::k, ::k, ::k]
s = (SZ * k, SY * k, SX * k)
pad = [int(np.ceil(3 * vs.SIGMA_MM / d)) + 1 for d in s]
sub = np.pad(sub, [(p, p) for p in pad])
sig = tuple(vs.SIGMA_MM / d for d in s)
old = gaussian_filter(sub.astype(np.float32), sigma=sig, mode="constant")
new = vs.lv_field(sub, sig, full=myo, steps=(k, k, k), pads=pad)
jz0, jz1 = iz0 // k + pad[0], iz1 // k + pad[0]
jy, jx = iy // k + pad[1], ix // k + pad[2]
check("old σ 1.6 mm field: the thin apex falls below 0.5 (sensitive test)",
      old[jz0:jz1, jy, jx].max() < 0.5, old[jz0:jz1, jy, jx].max())
check("new field: the thin apex stays ≥ 0.5 (closed)",
      new[jz0:jz1, jy, jx].max() >= 0.5, new[jz0:jz1, jy, jx].max())


def crossing(f, line, step):
    """Outer 0.5 crossing along a 1-D profile (mm from the start)."""
    i = np.flatnonzero(line >= 0.5)[-1]
    a, b = line[i], line[i + 1]
    return (i + (a - 0.5) / (a - b)) * step


mz = int((cz - 10.0) / SZ) // k + pad[0]             # a thick side wall
p_old = crossing(old, old[mz, jy, jx:], s[2])
p_new = crossing(new, new[mz, jy, jx:], s[2])
check("thick wall: outer boundary unchanged (< 0.2 mm)",
      abs(p_old - p_new) < 0.2, (p_old, p_new))

speck = sub.copy()
speck[pad[0] + 2, pad[1] + 2, pad[2] + 2] = 1        # a stray voxel far off
f_sp = vs.lv_field(speck, sig)
check("a stray voxel speck is dropped",
      f_sp[pad[0] + 2, pad[1] + 2, pad[2] + 2] < 0.5,
      f_sp[pad[0] + 2, pad[1] + 2, pad[2] + 2])


def euler(V, F):
    F = np.asarray(F, np.int64)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    ue = np.unique(e, axis=0)
    used = np.unique(F)
    return len(used) - len(ue) + len(F)


lab_sp = lab.copy()
lab_sp[3, 3, 3] = 1                                  # + a speck
cols = [(1, 0, 0, .4), (0, 1, 0, .4)]
try:
    import skimage  # noqa: F401
    surf = vs.lv_surface(lab_sp, cols, (SX, SY, SZ))
    check("Mac surface built", surf is not None)
    if surf is not None:
        check("Mac surface: one closed cup (Euler 2, no apex hole)",
              euler(surf[0], surf[3]) == 2, euler(surf[0], surf[3]))
except ImportError:
    print("(skip Mac surface: no scikit-image)")

try:
    import vtkmodules  # noqa: F401
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from multi_dicomviewer.viewers.ct_viewer import _vr_terr_surface
    poly = _vr_terr_surface(lab_sp, cols, (SX, SY, SZ))
    check("Windows surface built", poly is not None)
    if poly is not None:
        V = vtk_to_numpy(poly.GetPoints().GetData())
        cells = vtk_to_numpy(poly.GetPolys().GetConnectivityArray())
        F = cells.reshape(-1, 3)
        check("Windows surface: one closed cup (Euler 2, no apex hole)",
              euler(V, F) == 2, euler(V, F))
except ImportError:
    print("(skip Windows surface: no VTK)")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
