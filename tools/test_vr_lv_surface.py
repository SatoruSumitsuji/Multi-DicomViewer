# -*- coding: utf-8 -*-
"""VR 左室 with depth (user 2026-12-05, Windows first): in territory mode
the labelled myocardium is drawn as ONE smooth, lit surface (Phong, soft
highlight) — coloured per vertex by its territory, no seam between systems
— instead of the flat colour wash; the wash (DVR) is hidden meanwhile and
back when the territory is cleared. Fake HOME, no dialogs.

    python tools/test_vr_lv_surface.py [out.png]
"""
import os
import sys
import tempfile
import time
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM", "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: None))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)

from vtkmodules.util.numpy_support import vtk_to_numpy  # noqa: E402

from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# a thick-walled ellipsoidal "LV" (myocardium 60 HU), split into 3 systems
NZ, NY, NX = 80, 110, 110
vol = np.full((NZ, NY, NX), -100.0, np.float32)
zz, yy, xx = np.mgrid[:NZ, :NY, :NX]
sx = sy = 0.7
sz = 1.0
X, Y, Z = (xx - 55) * sx, (yy - 55) * sy, (zz - 40) * sz
r = np.sqrt(X ** 2 + Y ** 2 + (Z * 0.8) ** 2)
myo = (r < 30) & (r > 20)
vol[myo] = 60.0
vol[r <= 20] = 350.0
lab = np.zeros(vol.shape, np.uint8)
ang = np.degrees(np.arctan2(Y, X)) % 360
lab[myo & (ang < 120)] = 1
lab[myo & (ang >= 120) & (ang < 240)] = 2
lab[myo & (ang >= 240)] = 3
colors = [(0.25, 0.45, 1.0, 0.4), (1.0, 0.85, 0.2, 0.4), (0.2, 0.8, 0.3, 0.4)]

s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(sx, sy),
                 cine_fps=None, window=800.0, level=200.0, slice_mm=sz,
                 patient_basis=None, series_uid="lv-surf")
v = ctv.CTViewer()
v.resize(1200, 700)
v.show()
v.load_series(s, "lvsurf")
v._set_mode("3D")
app.processEvents()
v._vr_set("B", True)
app.processEvents()
t0 = time.perf_counter()
v.set_territory_mask(lab, colors)
app.processEvents()
dt = time.perf_counter() - t0
p = v.pane["B"]
ac = p.vr_terr_actors[0]
poly = ac.GetMapper().GetInput()
check("territory: the 左室 surface shown", ac.GetVisibility()
      and poly is not None and poly.GetNumberOfPoints() > 1000,
      poly.GetNumberOfPoints() if poly else None)
check("… the flat colour wash (DVR) hidden meanwhile",
      not p.vr_volume.GetVisibility())
check("built quickly (< 4 s for this LV)", dt < 4.0, f"{dt:.2f}s")
pr = ac.GetProperty()
check("lit material: Phong, matte (diffuse, a faint warm sheen only)",
      pr.GetInterpolation() == 2 and pr.GetDiffuse() > 0.6
      and 0.0 < pr.GetSpecular() <= 0.1 and pr.GetSpecularPower() >= 14
      and pr.GetAmbient() < 0.4)
check("normals for smooth shading",
      poly.GetPointData().GetNormals() is not None)
rgba = vtk_to_numpy(poly.GetPointData().GetScalars())
cols = {tuple(c[:3]) for c in rgba}
_mx, _fl = ctv._VR_TERR_FLESH_MIX, ctv._VR_TERR_FLESH
want = {tuple(int(round(((1 - _mx) * c[k] + _mx * _fl[k]) * 255))
              for k in range(3)) for c in colors}
check("one surface, coloured per vertex by its territory (all 3)",
      want <= cols, sorted(cols)[:6])
check("… opaque at the usual 透過度 (0.4)", int(rgba[:, 3].min()) == 255)
check("… the territory colours as they are (no flesh tint)", _mx == 0.0)
# smooth: the vertex normals change gently (no voxel steps)
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals  # noqa: E402,F401
P = vtk_to_numpy(poly.GetPoints().GetData())
N = vtk_to_numpy(poly.GetPointData().GetNormals())
rr_ = np.sqrt(((P - [55 * sx, 55 * sy, 40 * sz]) ** 2
               * [1, 1, 0.64]).sum(1))
outer = rr_ > 27
radial = (P - [55 * sx, 55 * sy, 40 * sz]) * [1, 1, 0.64]
radial /= np.linalg.norm(radial, axis=1)[:, None]
dev = np.degrees(np.arccos(np.clip(np.abs((N[outer] * radial[outer]).sum(1)),
                                   -1, 1)))
check("smooth surface: outer normals follow the shape (median < 8°)",
      float(np.median(dev)) < 8.0, round(float(np.median(dev)), 2))

# rendered: shading varies over the surface (light → dark), not one flat tone
v._refresh()
app.processEvents()
from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter  # noqa: E402
w2i = vtkWindowToImageFilter()
w2i.SetInput(p.ren.GetRenderWindow())
w2i.ReadFrontBufferOff()
w2i.Update()
im = w2i.GetOutput()
W, H, _ = im.GetDimensions()
img = vtk_to_numpy(im.GetPointData().GetScalars()).reshape(H, W, -1)[..., :3]
lum = img.astype(float).mean(2)
blue = (img[..., 2] > img[..., 0] + 30) & (lum > 15)
check("rendered: one territory shows a range of shading (遠近感)",
      blue.sum() > 200 and float(np.percentile(lum[blue], 90)
                                 - np.percentile(lum[blue], 10)) > 25,
      (int(blue.sum()), round(float(np.percentile(lum[blue], 90)
                                    - np.percentile(lum[blue], 10)), 1)
       if blue.sum() else None))
if len(sys.argv) > 1:
    from vtkmodules.vtkIOImage import vtkPNGWriter
    wr = vtkPNGWriter()
    wr.SetFileName(sys.argv[1])
    wr.SetInputConnection(w2i.GetOutputPort())
    wr.Write()

calls = []
_orig = ctv._vr_terr_surface
ctv._vr_terr_surface = lambda *a, **k: calls.append(1) or _orig(*a, **k)
v._vr_update_territory("B")
check("the same map again: not rebuilt (cached)", calls == [], calls)
ctv._vr_terr_surface = _orig

# Flip-H / Flip-V keep the lighting (user 2026-12-05: the surface and the
# tubes turned dark after a Flip — the mirror reversed the mesh winding)
def coloured_lum():
    p.render()
    w2 = vtkWindowToImageFilter()
    w2.SetInput(p.ren.GetRenderWindow())
    w2.ReadFrontBufferOff()
    w2.Update()
    im2 = w2.GetOutput()
    W2, H2, _ = im2.GetDimensions()
    a2 = vtk_to_numpy(im2.GetPointData().GetScalars()).reshape(
        H2, W2, -1)[..., :3].astype(float)
    m2 = a2.max(2) > 12
    return float(a2[m2].mean()) if m2.any() else 0.0, int(m2.sum())


l0, n0 = coloured_lum()
for kinds, name in ((["fliph"], "Flip-H"), (["flipv"], "Flip-V"),
                    (["fliph", "flipv"], "Flip-H+V")):
    for k_ in kinds:
        v._vr_orient("B", k_)
    app.processEvents()
    l1, n1 = coloured_lum()
    check(f"{name}: the surface stays lit (not darkened)",
          n1 > 0.5 * n0 and l1 > 0.85 * l0, (round(l0, 1), round(l1, 1)))
    for k_ in reversed(kinds):
        v._vr_orient("B", k_)
    app.processEvents()
l2, _n2 = coloured_lum()
check("flipped back: the same brightness as before", abs(l2 - l0) < 2.0,
      (round(l0, 1), round(l2, 1)))
check("flipped back: the surface fed straight again (no reversal left)",
      not v.__dict__.get("_vr_rev_state"), v.__dict__.get("_vr_rev_state"))

# the panel's VR hide / show
v.set_vr_volume_visible(False) if hasattr(v, "set_vr_volume_visible") else None
v.set_territory_mask(None)
app.processEvents()
check("territory cleared: the surface gone, the volume back",
      not ac.GetVisibility() and p.vr_volume.GetVisibility()
      or not hasattr(v, "set_vr_volume_visible"))
# Territory load (user 2026-12-05, 5.4 s of ~150 renders): VR on + the
# territory surface inside ONE render batch → nothing drawn meanwhile, each
# pane drawn once at the end, and the VR comes up coloured (not black).
v._vr_set("B", False)
app.processEvents()
draws = []
_real_rw = p.canvas.GetRenderWindow


class _RW:
    def __init__(self, rw):
        self._rw = rw

    def Render(self):
        draws.append(1)
        return self._rw.Render()

    def __getattr__(self, n):
        return getattr(self._rw, n)


with v._render_batch():
    p.canvas.GetRenderWindow = lambda: _RW(_real_rw())
    v._vr_set("B", True)
    v.set_territory_mask(lab, colors)
    v._refresh()
    n_in = len(draws)
n_end = len(draws) - n_in
p.canvas.GetRenderWindow = _real_rw
app.processEvents()
w2i = vtkWindowToImageFilter()
w2i.SetInput(p.ren.GetRenderWindow())
w2i.ReadFrontBufferOff()
w2i.Update()
im = w2i.GetOutput()
W, H, _ = im.GetDimensions()
img = vtk_to_numpy(im.GetPointData().GetScalars()).reshape(H, W, -1)[..., :3]
lum = img.astype(float).mean(2)
blue = (img[..., 2] > img[..., 0] + 30) & (lum > 15)
check("batched Territory steps: no pane render inside, one at the end",
      n_in == 0 and n_end == 1, f"inside {n_in}, at end {n_end}")
check("… the VR comes up with the coloured surface (not black)",
      int(blue.sum()) > 500, int(blue.sum()))
check("… and the flat wash (DVR) stays hidden under it",
      ac.GetVisibility() and not p.vr_volume.GetVisibility())
# (user 2026-12-06: a .territory.json drop showed the OLD flat look first —
# the territory is there BEFORE VR is turned on, and the VR start showed the
# volume again after the surface had hidden it; a Calc fixed it)
for _round in (1, 2):
    v._vr_set("B", False)
    app.processEvents()
    v._vr_set("B", True)                     # the territory is already there
    app.processEvents()
    check(f"territory first, then VR on (round {_round}): surface, no wash",
          ac.GetVisibility() and not p.vr_volume.GetVisibility(),
          (ac.GetVisibility(), p.vr_volume.GetVisibility()))

SRC = (ROOT / "multi_dicomviewer/viewers/ct_viewer.py").read_text("utf-8")
check("the flat DVR kept as the fall-back (switch / failure)",
      "_VR_TERR_SURFACE = True" in SRC
      and "return self._vr_terr_surface_show(key, None)" in SRC)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
