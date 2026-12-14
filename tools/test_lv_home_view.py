# -*- coding: utf-8 -*-
"""LVモード's view (user 2026-12-14): entering LVモード (or clicking it again)
shows the Epi trace's first image —

* right (B): the long axis Apex → MV-AoV point on the first plane (θ = 0 =
  the head direction across the axis), apex down
* left (A): the short axis seen apex → base, head up (Spin=), the apex and
  the MV-AoV point on one spot; its crossline (the right's plane) vertical
  with the green ▲ pointing right (the right image looks that way)

Without the apex / the MV-AoV point the view is left alone. Real CT viewer
(VTK, else pygfx) on a synthetic volume (no patient data), fake HOME.

    python tools/test_lv_home_view.py
"""
import math
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
QMessageBox.exec = lambda self: 0
QMenu.exec = lambda self, *a, **k: None
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def unit(a):
    a = np.asarray(a, float)
    return a / np.linalg.norm(a)


# ---- a synthetic 'LV': an ellipsoid of contrast along a tilted axis --------
H = 0.8
NZ, NY, NX = 110, 120, 120
vol = np.full((NZ, NY, NX), -40.0, np.float32)
APEX = np.array([40.0, 60.0, 25.0])
MV = np.array([62.0, 50.0, 70.0])             # the MV-AoV point
A = unit(MV - APEX)
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in (NZ, NY, NX)),
                         indexing="ij")
Q = np.stack([xx, yy, zz], -1) - APEX
al = Q @ A
rr = np.linalg.norm(Q - al[..., None] * A, axis=-1)
vol[(al > 0) & (al < np.linalg.norm(MV - APEX)) & (rr < 14.0)] = 350.0
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(H, H), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=H, patient_basis=None,
                   series_uid="lv-tl-uid")
v = CTViewer()
v.resize(1400, 800)
v.show()
v.load_series(ser, "lv")
for _ in range(5):
    app.processEvents()
L = float(np.linalg.norm(MV - APEX))
Hp = unit(np.array([0.0, 0.0, 1.0]) - A[2] * A)     # pbasis None: head = +Z


def scr(k, x, y):
    q = (v._world_to_qt(k, x, y) if hasattr(v, "_world_to_qt")
         else v._world_to_screen(k, x, y))
    return np.array([float(q[0]), float(q[1])])        # Qt: y down


def to_screen(k, P):
    x, y = v._world3d_to_out(k, np.asarray(P, float))
    return scr(k, x, y)


def tri_dir(k):
    """The crossline ▲'s pointing direction on the screen (y down)."""
    if VTK:
        v._update_cross(k)
        pd = v.pane[k].tri_mapper.GetInput()
        P = np.array([pd.GetPoint(i) for i in range(3)])
        tip, base = P[0, :2], 0.5 * (P[1, :2] + P[2, :2])
        return unit(scr(k, *tip) - scr(k, *base))
    # pygfx: the painter's rule (Overlay._paint_cross)
    ta = math.radians(v._tri_paint_ang(k))
    sgn = (-1.0 if k == "A" else 1.0) * v._apex_flip.get(k, 1.0)
    tv = np.array([-math.sin(ta), math.cos(ta)]) * sgn
    return unit(scr(k, 10 * tv[0], 10 * tv[1]) - scr(k, 0.0, 0.0))


# ---- no apex / MV-AoV point → the view is left alone -------------------------
v._ct_mode_clicked("standard")
before = [np.asarray(x, float).copy() for x in v._frame["A"]]
v._ct_mode_clicked("lv")
check("no apex / MV-AoV point: LVモード leaves the view",
      all(np.allclose(a, b) for a, b in zip(before, v._frame["A"])))

# ---- with them: LVモード = the Epi trace's first image -----------------------
v._lv_valves["mitral"] = (MV.copy(), A.copy(), 4.0)
v._lv_mvaov = {"kind": "mv-aov-point"}
v._lv_apex = APEX.copy()
v._ct_mode_clicked("standard")
v._frame["A"] = v._ortho(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
v._ct_mode_clicked("lv")
app.processEvents()
uB, vB, nB = (np.asarray(x, float) for x in v._frame["B"])
uA, vA, nA = (np.asarray(x, float) for x in v._frame["A"])
check("right: the long axis apex → MV-AoV point (vertical, apex down)",
      float(vB @ A) > 0.999 and to_screen("B", APEX)[1]
      > to_screen("B", MV)[1] + 5, (vB, A))
check("right: the first plane = the head direction across the axis",
      float(uB @ Hp) > 0.999, uB)
check("left: ⟂ the axis, seen apex → base", np.allclose(nA, -A, atol=1e-6))
check("left: the apex and the MV-AoV point on one spot",
      np.linalg.norm(to_screen("A", APEX) - to_screen("A", MV)) < 1.0)
hs = to_screen("A", v._pc["A"] + 10 * Hp) - to_screen("A", v._pc["A"])
check("left: head up (Spin=)", unit(hs)[1] < -0.999, hs)
check("left: the right looks along the left's screen right",
      float((-nB) @ uA) > 0.999 and unit(to_screen("A", v._pc["A"] + 10 * uA)
                                         - to_screen("A", v._pc["A"]))[0]
      > 0.999)
check("left: its crossline (the right's plane) vertical",
      abs(float(v._cross_ang["A"]) % 180.0 - 90.0) < 1e-6)
td = tri_dir("A")
check("left: the green ▲ points right (▶)", td[0] > 0.999, td)
tdb = tri_dir("B")
check("right: its ▲ points up (the left looks apex → base)", tdb[1] < -0.999,
      tdb)
check("thin sections", v._thick["A"] == 0.0 and v._thick["B"] == 0.0)


def mm_per_px(k):
    a = to_screen(k, v._pc[k])
    b = to_screen(k, v._pc[k] + 50.0 * np.asarray(v._frame[k][1], float))
    return 50.0 / float(np.linalg.norm(b - a))


check("the right long axis at the left short axis's scale (mm / pixel)",
      abs(mm_per_px("A") - mm_per_px("B")) < 0.01 * mm_per_px("A"),
      (mm_per_px("A"), mm_per_px("B")))

# ---- clicking LVモード again: back to that view ------------------------------
v._frame["A"] = v._ortho(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
v._cross_ang["A"] = 0.0
v._ct_mode_clicked("lv")
check("LVモード clicked again: the view back",
      np.allclose(v._frame["A"][2], -A, atol=1e-6)
      and abs(v._cross_ang["A"] - 90.0) < 1e-6)
# an LV step being edited: its own view, not reset
v._lv_mode_active = lambda: True
v._frame["A"] = v._ortho(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
v._ct_mode_clicked("lv")
check("… not while an LV step is being edited",
      np.allclose(v._frame["A"][0], [1, 0, 0]))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
