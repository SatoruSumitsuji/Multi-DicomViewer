# -*- coding: utf-8 -*-
"""VR coronary tubes, stage 1 of the look upgrade (user 2026-12-04, Windows
first): a lit, glossy material (colour kept at full strength facing the
light, shaded toward the rim, a white highlight), 16-sided tubes / caps,
and bends rounded along a Catmull-Rom curve (the stored line unchanged).
Fake HOME, no dialogs.

    python tools/test_vr_coro_tube_look.py [out.png]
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

from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


# ---- 1. the tube path ---------------------------------------------------------
sq = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0]], float)   # a hard 90° bend
Q = ctv._vr_coro_smooth(sq)
check("ends stay put (junctions / caps unchanged)",
      np.allclose(Q[0], sq[0]) and np.allclose(Q[-1], sq[-1]))
step = np.linalg.norm(np.diff(Q, axis=0), axis=1)
check("long segments filled in (≤ ~0.8 mm steps)", step.max() < 1.0,
      round(float(step.max()), 3))
d = np.diff(Q, axis=0)
d /= np.linalg.norm(d, axis=1)[:, None]
turn = np.degrees(np.arccos(np.clip((d[:-1] * d[1:]).sum(1), -1, 1))).max()
check("the 90° kink is a round bend (no step turns > 25°)", turn < 25,
      round(float(turn), 1))
dense = np.c_[np.linspace(0, 20, 41), np.zeros(41), np.zeros(41)]
check("an already dense straight line stays straight, same count",
      len(ctv._vr_coro_smooth(dense)) == 41
      and np.allclose(ctv._vr_coro_smooth(dense)[:, 1:], 0))
check("two points: as is", len(ctv._vr_coro_smooth(sq[:2])) == 2)

# ---- 2. the real VR pane --------------------------------------------------------
vol = np.full((60, 96, 96), -100.0, np.float32)
zz, yy, xx = np.mgrid[:60, :96, :96]
vol[(xx - 48) ** 2 + (yy - 48) ** 2 + ((zz - 30) * 1.6) ** 2 < 30 ** 2] = 60.0
s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.7, 0.7),
                 cine_fps=None, window=800.0, level=200.0, slice_mm=1.0,
                 patient_basis=None, series_uid="tube-look")
v = ctv.CTViewer()
v.resize(1200, 700)
v.show()
v.load_series(s, "tube")
v._set_mode("3D")
app.processEvents()
v._vr_set("B", True)
app.processEvents()
c = np.array([48 * 0.7, 48 * 0.7, 30.0])
t = np.linspace(0, np.pi, 30)
lad = np.c_[c[0] + 22 * np.cos(t), c[1] - 22 * np.sin(t),
            np.full(30, c[2] + 4)]
rca = np.array([c + [-15, 15, 0], c + [-5, 20, 6], c + [8, 18, 10]])
v.set_vr_coronary([
    {"points": lad, "color": "#3a7bff", "role": "LAD"},
    {"points": rca, "color": "#2ecc40", "role": "RCA"},
])
app.processEvents()
p = v.pane["B"]
pr = p.vr_coro_actor.GetProperty()
check("tube: lit material (diffuse + specular on, not flat)",
      pr.GetDiffuse() > 0.5 and pr.GetSpecular() > 0.2
      and pr.GetAmbient() < 0.6, (pr.GetAmbient(), pr.GetDiffuse(),
                                  pr.GetSpecular()))
kp = p.vr_coro_cap_actor.GetProperty()
check("caps: the same material", abs(kp.GetDiffuse() - pr.GetDiffuse()) < 1e-6
      and abs(kp.GetSpecular() - pr.GetSpecular()) < 1e-6)
check("16-sided tubes and halo", p.vr_coro_tube.GetNumberOfSides() == 16
      and p.vr_coro_halo_tube.GetNumberOfSides() == 16)
inp = p.vr_coro_tube.GetInput()
check("the hand-clicked RCA (3 points) drawn along a filled-in curve",
      inp.GetNumberOfPoints() > 30 + 3, inp.GetNumberOfPoints())
check("tubes shown", p.vr_coro_actor.GetVisibility()
      and p.vr_coro_cap_actor.GetVisibility())

# time: a tree of 40 vessels × 120 points rebuilt once
big = [{"points": np.c_[np.linspace(0, 60, 120), np.full(120, i * 0.7),
                        np.full(120, 30.0)], "color": "#ffcc00",
        "role": "LCX"} for i in range(40)]
t0 = time.perf_counter()
v.set_vr_coronary(big)
app.processEvents()
dt = time.perf_counter() - t0
check("a 40-vessel tree rebuilds quickly (< 1.5 s)", dt < 1.5, f"{dt:.2f}s")

# ---- 3. stage 2: as thick as the vessel ---------------------------------------
from scipy.ndimage import gaussian_filter  # noqa: E402
from multi_dicomviewer.core.vessel_radius import section_radii, tube_radii  # noqa: E402

sx, sy, sz = 0.4, 0.4, 0.5
gz, gy, gx = np.mgrid[:60, :60, :150]
X, Y, Z = gx * sx, gy * sy, gz * sz
true_r = 2.0 - 1.2 * X / X.max()                    # tapers 2.0 → 0.8 mm
vv = np.where((Y - 12) ** 2 + (Z - 15) ** 2 < true_r ** 2, 400.0, 40.0)
vv[(Y - 20) ** 2 + (Z - 15) ** 2 < 1.0] = 600.0     # a bright neighbour
vv = gaussian_filter(vv, 0.8).astype(np.float32)
line = np.c_[np.linspace(2, 57, 200), np.full(200, 12.0), np.full(200, 15.0)]
rr = tube_radii(vv, (sx, sy, sz), line)
err = np.abs(rr - (2.0 - 1.2 * line[:, 0] / X.max()))[10:-10]
check("measured radius follows the vessel (≤ 0.15 mm off)", err.max() < 0.15,
      round(float(err.max()), 3))
check("… proximal thicker than distal", rr[20] > rr[-20] + 0.5,
      (round(float(rr[20]), 2), round(float(rr[-20]), 2)))
check("no contrast lumen → nan / None (fixed radius kept)",
      np.isnan(section_radii(vv, (sx, sy, sz), [[30.0, 4.0, 4.0]])[0])
      and tube_radii(vv, (sx, sy, sz),
                     [[30.0, 4.0, 4.0], [40.0, 4.0, 4.0]]) is None)
gap = line.copy()
gap[90:110, 1] = 4.0                                 # 20 points off the vessel
rg = tube_radii(vv, (sx, sy, sz), gap)
check("a stretch off the lumen takes its neighbours' size, within limits",
      rg is not None and np.all(rg >= 0.5) and np.all(rg <= 2.8))

v._vol = vv
v._dims = (sx, sy, sz)
v._coro_params = dict(v._coro_params or {}, tube_real_size=True)
v.set_vr_coronary([{"points": line, "color": "#3a7bff", "role": "LAD"}])
app.processEvents()
rad = np.asarray([p.vr_coro_tube.GetInput().GetPointData().GetScalars()
                  .GetValue(i) for i in range(
                      p.vr_coro_tube.GetInput().GetNumberOfPoints())])
check("VR tube: radius varies along the vessel",
      rad.max() - rad.min() > 0.6, (round(float(rad.min()), 2),
                                    round(float(rad.max()), 2)))
calls = []
import multi_dicomviewer.core.vessel_radius as vr_mod  # noqa: E402
_orig = vr_mod.tube_radii
vr_mod.tube_radii = lambda *a, **k: calls.append(1) or _orig(*a, **k)
v.set_vr_coronary([{"points": line, "color": "#3a7bff", "role": "LAD"}])
app.processEvents()
check("the same line again: not measured again (cached)", calls == [], calls)
vr_mod.tube_radii = _orig
v._coro_params = dict(v._coro_params, tube_real_size=False)
v.set_vr_coronary([{"points": line, "color": "#3a7bff", "role": "LAD"}])
app.processEvents()
inp = p.vr_coro_tube.GetInput()
rad2 = {round(inp.GetPointData().GetScalars().GetValue(i), 4)
        for i in range(inp.GetNumberOfPoints())}
check("setting off: one fixed radius (the 太さ setting)", len(rad2) == 1, rad2)

from multi_dicomviewer.core import settings as st  # noqa: E402
check("setting saved / loaded, default on",
      st.load_coronary_params()["tube_real_size"] is True)
st.save_coronary_params({"tube_real_size": False})
check("… off kept", st.load_coronary_params()["tube_real_size"] is False)
from multi_dicomviewer.ui.settings_dialog import SettingsDialog  # noqa: E402
SRC = (ROOT / "multi_dicomviewer/ui/settings_dialog.py").read_text("utf-8")
check("Settings dialog: the checkbox, saved with the coronary params",
      "self._coro_real = QCheckBox" in SRC
      and '"tube_real_size": bool(self._coro_real.isChecked())' in SRC)

# Flip-H / Flip-V keep the tubes lit (user 2026-12-05: the tube colours
# stayed dark after a Flip — tube-filter STRIPS kept their winding under a
# plain cell reversal, and the halo then drew over the whole tube)
from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter  # noqa: E402
from vtkmodules.util.numpy_support import vtk_to_numpy  # noqa: E402
TREE = [{"points": lad, "color": "#3a7bff", "role": "LAD"},
        {"points": rca, "color": "#2ecc40", "role": "RCA"}]
v.set_vr_coronary(TREE)
app.processEvents()
_vis = p.vr_volume.GetVisibility()
p.vr_volume.SetVisibility(False)               # the tubes alone


def tube_lum():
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
    return float(a2[m2].max(1).mean()) if m2.any() else 0.0, int(m2.sum())


t0, n0 = tube_lum()
check("tubes rendered (reference)", n0 > 300, n0)
for kinds, name in ((["fliph"], "Flip-H"), (["flipv"], "Flip-V"),
                    (["fliph", "flipv"], "Flip-H+V")):
    for k_ in kinds:
        v._vr_orient("B", k_)
    app.processEvents()
    t1, n1 = tube_lum()
    check(f"{name}: the tubes stay lit (not darkened)",
          n1 > 0.6 * n0 and t1 > 0.85 * t0, (round(t0, 1), round(t1, 1)))
    if name == "Flip-H":
        v.set_vr_coronary(TREE)               # rebuilt while mirrored
        app.processEvents()
        t2, _n = tube_lum()
        check("Flip-H: the tubes rebuilt while flipped stay lit",
              t2 > 0.85 * t0, (round(t0, 1), round(t2, 1)))
    for k_ in reversed(kinds):
        v._vr_orient("B", k_)
    app.processEvents()
t3, _n = tube_lum()
check("flipped back: the same tube brightness", abs(t3 - t0) < 2.0,
      (round(t0, 1), round(t3, 1)))
p.vr_volume.SetVisibility(_vis)

if len(sys.argv) > 1:
    v.set_vr_coronary([
        {"points": lad, "color": "#3a7bff", "role": "LAD"},
        {"points": rca, "color": "#2ecc40", "role": "RCA"},
    ])
    app.processEvents()
    v._refresh()
    app.processEvents()
    from vtkmodules.vtkIOImage import vtkPNGWriter
    from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
    w2i = vtkWindowToImageFilter()
    w2i.SetInput(p.ren.GetRenderWindow())
    w2i.Update()
    wr = vtkPNGWriter()
    wr.SetFileName(sys.argv[1])
    wr.SetInputConnection(w2i.GetOutputPort())
    wr.Write()
    print("wrote", sys.argv[1])

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
