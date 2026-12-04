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
