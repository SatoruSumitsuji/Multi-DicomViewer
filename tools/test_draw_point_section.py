# -*- coding: utf-8 -*-
"""Draw Point (user 2026-12-14): setting (or moving) a point makes the OTHER
pane show the section through it, centred on it.

- the first point of a group: the section keeps its orientation (no lumen
  axis yet) — only moved through the point
- with another point of the group: ⟂ to the line to the nearest point; a
  point between its two nearest: ⟂ to the line through those two (in the
  clicked pane's plane — the panes stay at right angles)
- the clicked pane keeps its plane (frame + reslice centre)
- a dragged point: the section follows it
- the clicked pane is NOT moved (user 2026-12-22: a single AutoTrack
  point brought the image's centre onto it; a Shift series never did):
  the point stays where it was clicked on the screen — after a drag too;
  the old pan (_SEED_PAN_CLICKED = True, user 2026-12-15) still puts it
  in the pane's middle
Synthetic CT, fake HOME, no real dialogs. VTK, else pygfx.

    python tools/test_draw_point_section.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
print("viewer:", "VTK" if VTK else "pygfx")
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# a synthetic CT: an 'aorta' ball and a straight vessel along x (in the
# axial plane), then bending in y
H = 0.5
NZ, NY, NX = 120, 140, 140
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in (NZ, NY, NX)),
                         indexing="ij")
vol = np.full((NZ, NY, NX), -50.0, np.float32)
AO = np.array([20.0, 35.0, 30.0])
Q = np.stack([xx, yy, zz], -1)
vol[np.linalg.norm(Q - AO, axis=-1) <= 11.0] = 420.0
a, b = np.array([30.0, 35.0, 30.0]), np.array([60.0, 35.0, 30.0])
ab = b - a
tt = np.clip(((Q - a) @ ab) / float(ab @ ab), 0, 1)
vol[np.linalg.norm(Q - (a + tt[..., None] * ab), axis=-1) <= 1.6] = 420.0
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(H, H), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=H, patient_basis=None,
                   series_uid="dp-sect-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "dps")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace(
    coronary_seed_trace=lambda *a, **k: None)
v._coronary_mode = True
v._coronary_sync_ui()
v._coro_ao_local = AO.copy()
v._coro_lm_local = {"ostia": {"LAD": np.array([1.0, 1.0, 1.0]),
                                "LCX": np.array([2.0, 1.0, 1.0])},
                      "grafts": []}     # LADos / LCXos set (12-14)
v._coronary_sync_ui()
v._cpr_pt_btn.click()
app.processEvents()
v._seed_grp_btns["RCA"].click()
app.processEvents()


def on_plane(key, P):
    n = np.asarray(v._frame[key][2], float)
    return abs(float(np.dot(np.asarray(P, float)
                            - np.asarray(v._pc[key], float), n)))


def scr(P, key="B"):
    return v._seed_screen(key, P)


P1 = np.array([38.0, 35.0, 30.0])
v.sync_center_on(np.array([50.0, 35.0, 45.0]))   # the left pane elsewhere
app.processEvents()
frB0 = tuple(np.asarray(x, float).copy() for x in v._frame["B"])
pcB0 = np.asarray(v._pc["B"], float).copy()
nA0 = np.asarray(v._frame["A"][2], float).copy()
check("before: the left pane is NOT through the point",
      on_plane("A", P1) > 3.0, on_plane("A", P1))
x, y = scr(P1)
v._seed_press("B", x, y)
app.processEvents()
pts = v._seed_pts_get()
check("a point set", len(pts) == 1)
p1 = pts[0]
check("the clicked pane is not panned (by default)",
      v._SEED_PAN_CLICKED is False)
xa, ya = scr(P1)
check("first point: the clicked pane not moved (the point stays where it "
      "was clicked)", abs(xa - x) < 1.0 and abs(ya - y) < 1.0,
      ((x, y), (xa, ya)))
check("first point: the left pane shows its section",
      on_plane("A", p1) < 0.6, on_plane("A", p1))
check("first point: centred on it (the left reslice centre)",
      float(np.linalg.norm(np.asarray(v._pc["A"], float)
                           - np.asarray(v._center, float))) < 1e-6
      and on_plane("B", v._center) < 1e-6)
check("first point: the section keeps its orientation",
      abs(float(np.dot(np.asarray(v._frame["A"][2], float), nA0))) > 0.999)
check("first point: the clicked pane keeps its plane",
      all(np.allclose(u, w) for u, w in zip(v._frame["B"], frB0))
      and np.allclose(v._pc["B"], pcB0))

# a second point along the vessel → ⟂ to the line between them (x)
P2 = np.array([50.0, 35.0, 30.0])
x2, y2 = scr(P2)
v._seed_press("B", x2, y2)
app.processEvents()
pts = v._seed_pts_get()
check("a second point", len(pts) == 2)
nA = np.asarray(v._frame["A"][2], float)
dp = pts[1] - pts[0]
nB = np.asarray(v._frame["B"][2], float)
dp = dp - float(np.dot(dp, nB)) * nB
dp /= np.linalg.norm(dp)
check("second point: the section ⟂ to the line to the nearest point",
      abs(float(np.dot(nA, dp))) > 0.99, float(np.dot(nA, dp)))
check("second point: through it", on_plane("A", pts[1]) < 0.6,
      on_plane("A", pts[1]))
check("second point: panes at right angles",
      abs(float(np.dot(nA, nB))) < 1e-6)
check("second point: the clicked pane keeps its plane",
      all(np.allclose(u, w) for u, w in zip(v._frame["B"], frB0))
      and np.allclose(v._pc["B"], pcB0))

# a third point BETWEEN the two → ⟂ to the line through the two
P3 = np.array([44.0, 35.0, 30.0])
x3, y3 = scr(P3)
v._seed_press("B", x3, y3)
app.processEvents()
pts = v._seed_pts_get()
nA = np.asarray(v._frame["A"][2], float)
check("between two: the section ⟂ to the line through them",
      len(pts) == 3 and abs(float(np.dot(nA, dp))) > 0.99,
      float(np.dot(nA, dp)))
check("between two: through it", on_plane("A", pts[2]) < 0.6)

# drag the third point → the section follows
k = 2
v._seed_drag = {"k": k, "which": "B", "orig": pts[k].copy(),
                "moved": False, "bad": False}
P4 = np.array([46.0, 35.0, 30.0])
x4, y4 = scr(P4)
v._seed_move("B", x4, y4)
v._seed_release()
app.processEvents()
pts = v._seed_pts_get()
check("dragged: the section follows the point",
      on_plane("A", pts[k]) < 0.6 and abs(pts[k][0] - 46.0) < 1.5,
      (on_plane("A", pts[k]), pts[k]))
xb, yb = scr(P4)
check("dragged: the clicked pane not moved",
      abs(xb - x4) < 1.0 and abs(yb - y4) < 1.0, ((x4, y4), (xb, yb)))

# the old pan, kept behind _SEED_PAN_CLICKED: the point to the middle
v._SEED_PAN_CLICKED = True
P5 = np.array([56.0, 35.0, 30.0])
x5, y5 = scr(P5)
v._seed_press("B", x5, y5)
app.processEvents()
cx, cy = scr(P5)
check("_SEED_PAN_CLICKED on: the clicked pane panned (the point moved "
      "on the screen)", abs(cx - x5) > 5.0 or abs(cy - y5) > 5.0,
      ((x5, y5), (cx, cy)))
v._SEED_PAN_CLICKED = False

print("OK" if not fails else f"FAILED: {fails}")
v.close()
sys.exit(1 if fails else 0)
