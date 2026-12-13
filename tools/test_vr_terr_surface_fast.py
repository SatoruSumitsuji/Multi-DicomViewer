"""VR 左室 territory surface, faster (user 2026-12-05: 9.5 s of the Windows
.territory.json load): the label box from axis projections (no full-volume
np.nonzero), the nearest-label EDT on a worker thread while the surface is
built, the 4 colour channels blurred in parallel; the ~0.8 mm grid step
ROUNDED (0.46 mm voxels ran at full resolution: 3.6 s on the main PC) and
the vertex colour sampled trilinearly (no zig-zag on the coarser grid).

Against the previous implementation (verbatim below):
  * same grid step (0.39 mm): the SAME vertices / triangles, colours within
    the trilinear-vs-nearest difference (stray-voxel box included)
  * 0.46 / 0.5 mm: step 2 now (was 1), several× faster, the surface within
    a fraction of a millimetre of the old one, the same colours per region
  * empty / tiny maps / no colours still return None

    python tools/test_vr_terr_surface_fast.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy  # noqa: E402
from vtkmodules.util.vtkConstants import VTK_FLOAT, VTK_UNSIGNED_CHAR  # noqa: E402,F401
from vtkmodules.vtkCommonDataModel import vtkPolyData  # noqa: E402

from multi_dicomviewer.viewers import ct_viewer as cv  # noqa: E402
from multi_dicomviewer.viewers.ct_viewer import (  # noqa: E402,F401
    _VR_TERR_FLESH, _VR_TERR_FLESH_MIX, _VR_TERR_GRID_MM, _VR_TERR_SIGMA_MM)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        fails.append(name)


# ---- the previous implementation, verbatim ----------------------------------
def old_vr_terr_surface(lab, colors, dims):
    """The VR 左室 surface of territory label map *lab* (uint8 [z,y,x], 0 =
    not myocardium) in volume mm (*dims* = (sx, sy, sz)): the smoothed
    myocardium boundary, a colour per vertex = its nearest label's RGB, an
    opacity per vertex from that colour's alpha (領域色透過度). Returns a
    vtkPolyData with normals and an RGBA "terr_rgba" point array, or None."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkFiltersCore import (
        vtkFlyingEdges3D, vtkPolyDataNormals, vtkWindowedSincPolyDataFilter)
    lab = np.asarray(lab)
    zs, ys, xs = np.nonzero(lab)
    if len(zs) < 27 or not colors:
        return None
    sx, sy, sz = (float(d) for d in dims)
    mg = 4
    z0, y0, x0 = (max(0, int(a.min()) - mg) for a in (zs, ys, xs))
    z1 = min(lab.shape[0], int(zs.max()) + mg + 1)
    y1 = min(lab.shape[1], int(ys.max()) + mg + 1)
    x1 = min(lab.shape[2], int(xs.max()) + mg + 1)
    ox, oy, oz = x0 * sx, y0 * sy, z0 * sz          # the sub-volume origin
    # taken on a ~0.8 mm grid: the smoothing (σ 1.6 mm) hides finer detail
    # anyway, and it is ~8× faster / fewer triangles at 0.4 mm voxels
    kx, ky, kz = (max(1, int(_VR_TERR_GRID_MM / d)) for d in (sx, sy, sz))
    sub = lab[z0:z1:kz, y0:y1:ky, x0:x1:kx]
    sx, sy, sz = sx * kx, sy * ky, sz * kz
    # (2026-12-11: the closed-box fix — zero padding ≥ 3 σ + a zero edge —
    # applied here too, so this still compares only the speed-ups)
    pz, py, px = (int(np.ceil(3.0 * _VR_TERR_SIGMA_MM / d)) + 1
                  for d in (sz, sy, sx))
    sub = np.pad(sub, ((pz, pz), (py, py), (px, px)))
    ox, oy, oz = ox - px * sx, oy - py * sy, oz - pz * sz
    # (2026-12-13: the thin-wall field — core.vr_surface.lv_field, specks
    # dropped — here too, so this still compares only the speed-ups)
    from multi_dicomviewer.core.vr_surface import lv_field
    f = lv_field(sub > 0, (_VR_TERR_SIGMA_MM / sz, _VR_TERR_SIGMA_MM / sy,
                           _VR_TERR_SIGMA_MM / sx),
                 full=lab[z0:z1, y0:y1, x0:x1] > 0, steps=(kz, ky, kx),
                 pads=(pz, py, px))
    img = vtkImageData()
    img.SetDimensions(f.shape[2], f.shape[1], f.shape[0])
    img.SetSpacing(sx, sy, sz)
    img.SetOrigin(ox, oy, oz)
    img.GetPointData().SetScalars(numpy_to_vtk(
        np.ascontiguousarray(f).ravel(), deep=True, array_type=VTK_FLOAT))
    fe = vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, 0.5)
    fe.ComputeNormalsOff()
    fe.ComputeGradientsOff()
    fe.ComputeScalarsOff()
    sm = vtkWindowedSincPolyDataFilter()
    sm.SetInputConnection(fe.GetOutputPort())
    sm.SetNumberOfIterations(40)
    sm.SetPassBand(0.02)
    sm.NormalizeCoordinatesOn()
    sm.BoundarySmoothingOff()
    sm.FeatureEdgeSmoothingOff()
    nr = vtkPolyDataNormals()
    nr.SetInputConnection(sm.GetOutputPort())
    nr.SplittingOff()
    nr.ConsistencyOn()
    nr.AutoOrientNormalsOn()
    nr.Update()
    poly = vtkPolyData()
    poly.DeepCopy(nr.GetOutput())
    n = poly.GetNumberOfPoints()
    if n == 0:
        return None
    # each vertex: the colour of the nearest labelled voxel, softened over
    # ~1 mm so a territory border is a smooth line, not voxel steps
    ind = distance_transform_edt(sub == 0, return_distances=False,
                                 return_indices=True)
    near = sub[ind[0], ind[1], ind[2]]
    del ind
    P = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
    ix = np.clip(np.rint((P[:, 0] - ox) / sx).astype(int), 0, sub.shape[2] - 1)
    iy = np.clip(np.rint((P[:, 1] - oy) / sy).astype(int), 0, sub.shape[1] - 1)
    iz = np.clip(np.rint((P[:, 2] - oz) / sz).astype(int), 0, sub.shape[0] - 1)
    tab = np.zeros((256, 4), np.float64)
    tab[:, :3] = 0.6
    tab[:, 3] = 1.0
    for i, c in enumerate(colors, 1):
        if i > 255:
            break
        a = float(c[3]) if len(c) > 3 else 0.4
        # the DVR wash built up to near-solid from this alpha; a surface
        # has one layer: the usual 0.4 → opaque, a low 透過度 → see-through
        mix = _VR_TERR_FLESH_MIX                 # a little toward muscle
        tab[i] = tuple([(1.0 - mix) * float(c[k]) + mix * _VR_TERR_FLESH[k]
                        for k in range(3)]
                       + [min(1.0, max(0.15, a * 2.5))])
    sg = (1.0 / sz, 1.0 / sy, 1.0 / sx)
    vc = np.empty((n, 4), np.float64)
    for ch in range(4):
        fld = gaussian_filter(tab[near, ch].astype(np.float32), sigma=sg)
        vc[:, ch] = fld[iz, iy, ix]
    rgba = np.clip(np.rint(vc * 255.0), 0, 255).astype(np.uint8)
    arr = numpy_to_vtk(rgba, deep=True, array_type=VTK_UNSIGNED_CHAR)
    arr.SetName("terr_rgba")
    poly.GetPointData().SetScalars(arr)
    return poly



def shell_labels(shape, sp, stray=True):
    nz, ny, nx = shape
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    X = (xx - nx / 2) * sp[0]
    Y = (yy - ny / 2 + 8) * sp[1]
    Z = (zz - nz / 2) * sp[2]
    r = np.sqrt(X ** 2 + (Y / 0.9) ** 2 + (Z / 1.4) ** 2)
    shell = (r > 18) & (r < 27)
    lab = np.zeros(shape, np.uint8)
    ang = np.arctan2(Y, X) + 0 * Z
    lab[shell & (ang < -1)] = 1
    lab[shell & (ang >= -1) & (ang < 1.2)] = 2
    lab[shell & (ang >= 1.2)] = 3
    lab[shell & (np.abs(Z) < 3) & (ang > 2.5)] = 5          # a target
    if stray:
        lab[3, 4, 5] = 2                    # far away: a big label box
    return lab


colors = [(1, 0, 0, .4), (0, 1, 0, .4), (0, 0, 1, .25), (1, 1, 0, .4),
          (1, 0, 1, .6)]
from scipy.spatial import cKDTree  # noqa: E402


def run_both(sp, stray):
    shape = (int(80 / sp[2]), int(90 / sp[1]), int(90 / sp[0]))
    lab = shell_labels(shape, sp, stray)
    t0 = time.perf_counter()
    a = old_vr_terr_surface(lab, colors, sp)
    t_old = time.perf_counter() - t0
    t0 = time.perf_counter()
    b = cv._vr_terr_surface(lab, colors, sp)
    t_new = time.perf_counter() - t0
    return (a, b, t_old, t_new)


def arrs(poly):
    return (vtk_to_numpy(poly.GetPoints().GetData()).astype(float),
            vtk_to_numpy(poly.GetPointData().GetArray("terr_rgba")).astype(int))


check("grid step rounded: 0.39 → 2, 0.461 → 2, 0.5 → 2, 0.6 → 1, 1.0 → 1",
      [cv._vr_terr_step(d) for d in (0.39, 0.461, 0.5, 0.6, 1.0)]
      == [2, 2, 2, 1, 1])
for sp, stray in (((0.39, 0.39, 0.25), False), ((0.39, 0.39, 0.25), True)):
    a, b, t_old, t_new = run_both(sp, stray)
    Pa, Ca = arrs(a)
    Pb, Cb = arrs(b)
    check(f"{sp} stray={stray}: the same vertices + triangles",
          Pa.shape == Pb.shape and np.array_equal(Pa, Pb)
          and a.GetNumberOfCells() == b.GetNumberOfCells(),
          f"{len(Pb)} pts, old {t_old:.2f}s new {t_new:.2f}s")
    d = np.abs(Ca - Cb) if Ca.shape == Cb.shape else np.array([[999]])
    check("  colours: trilinear vs nearest only (mean < 3, 99% < 40 of 255)",
          d.mean() < 3 and np.percentile(d, 99) < 40,
          f"mean {d.mean():.2f}, 99% {np.percentile(d, 99):.0f}")
    nb = b.GetPointData().GetNormals()
    check("  normals kept", nb is not None and nb.GetNumberOfTuples() == len(Pb))

for sp in ((0.461, 0.461, 0.5), (0.5, 0.5, 0.5)):
    a, b, t_old, t_new = run_both(sp, True)
    Pa, Ca = arrs(a)
    Pb, Cb = arrs(b)
    dist, nn = cKDTree(Pa).query(Pb)
    check(f"{sp}: now on the coarser grid (fewer vertices), ≥ 3× faster",
          len(Pb) * 2 < len(Pa) and t_new * 3 < t_old,
          f"{len(Pa)} → {len(Pb)} pts, old {t_old:.2f}s new {t_new:.2f}s")
    check("  the surface within 0.3 mm of the old one (95%), 0.6 mm max-ish",
          np.percentile(dist, 95) < 0.3 and np.percentile(dist, 99.9) < 0.6,
          f"95% {np.percentile(dist, 95):.3f} mm, 99.9% "
          f"{np.percentile(dist, 99.9):.3f} mm")
    dc = np.abs(Cb - Ca[nn])
    check("  colours match the old surface at the same place (median 0, "
          "95% < 25)", np.median(dc) == 0 and np.percentile(dc, 95) < 25,
          f"median {np.median(dc):.0f}, 95% {np.percentile(dc, 95):.0f}")

empty = np.zeros((40, 40, 40), np.uint8)
check("empty map → None", cv._vr_terr_surface(empty, colors, (1, 1, 1)) is None)
tiny = empty.copy()
tiny[20, 20, 20:30] = 1
check("< 27 voxels → None", cv._vr_terr_surface(tiny, colors, (1, 1, 1)) is None)
check("no colours → None", cv._vr_terr_surface(shell_labels(
    (60, 60, 60), (1.0, 1.0, 1.0)), [], (1, 1, 1)) is None)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
