# -*- coding: utf-8 -*-
"""The Coronary Tree's CPR lines on the MPR pane (user 2027-01-02): one
look along the whole line — no 実線 / 点線 and no width by the slice any
more (the part in the slice lies on the vessel's bright lumen anyway).
Windows and Mac alike: solid, opaque (clear with the image made
transparent; on Windows translucent short segments overlapped into beads
and read dotted), 2 px wide; the selected line 1.5× (3 px).

Real VTK CTViewer (Windows) or pygfx (Mac venv); fake HOME.

    python tools/test_coro_dash_visible.py
"""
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
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
try:
    from multi_dicomviewer.viewers import ct_viewer as ctv
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv
    VTK = False

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


check("constants: 2 px, opaque", ctv.CORO_LINE_W == 2.0
      and ctv.CORO_ALPHA == 255)
check("no in / off-slice or 点線 constants left",
      not hasattr(ctv, "CORO_LINE_W_OFF") and not hasattr(ctv, "CORO_DASH_PX"))

vol = np.full((80, 120, 120), -80, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="cd-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "cd")
v._set_mode("3D")
v.show()
for _ in range(3):
    app.processEvents()

KEY = "B"
u, vv, n = (np.asarray(x, float) for x in v._axes_for(KEY))
po = np.asarray(v._pc[KEY], float)
s_in = np.arange(-15.0, 0.0, 0.4)                # in the slice
s_off = np.arange(0.0, 15.0, 0.4)                # 4 mm off it
P_in = po[None] + s_in[:, None] * u[None]
P_off = po[None] + s_off[:, None] * u[None] + 4.0 * n[None]
pts = np.concatenate([P_in, P_off])
N_SEG = len(pts) - 1
spec = [{"vid": "a", "name": "01", "points": pts.tolist(), "root": "LAD",
         "role": "root", "color": "#22aaff", "selected": False}]
v._coronary_mode = True
v.set_coronary_overlay(spec)
for _ in range(3):
    app.processEvents()

if VTK:
    from vtkmodules.util.numpy_support import vtk_to_numpy
    v._redraw_coronary(KEY)
    p = v.pane[KEY]

    def cells(mapper):
        pd = mapper.GetInput()
        sc = pd.GetCellData().GetScalars()
        return (pd.GetNumberOfLines(),
                vtk_to_numpy(sc) if sc is not None else np.zeros((0, 4)))

    n_l, c_l = cells(p.coro_mapper)
    n_d, _c = cells(p.coro_dash_mapper)
    check("Windows: the whole line (in and off the slice) one actor",
          n_l == N_SEG and n_d == 0, (n_l, n_d, N_SEG))
    check("Windows: one colour, opaque",
          len({tuple(r) for r in c_l.tolist()}) == 1
          and set(c_l[:, 3].tolist()) == {255})
    dpr = max(1.0, p.canvas.devicePixelRatioF())
    wmap = {a.GetMapper(): bw for bw, a in p._meas_line_actors}
    check("Windows: 2 px (selected 3 px)",
          wmap.get(p.coro_mapper) == 2.0
          and wmap.get(p.coro_sel_mappers[0]) == 3.0,
          [wmap.get(m) for m in (p.coro_mapper, p.coro_sel_mappers[0])])
    act = {a.GetMapper(): a for bw, a in p._meas_line_actors}
    check("… set on the actor (× DPR)", abs(
        act[p.coro_mapper].GetProperty().GetLineWidth() - 2.0 * dpr) < 1e-6)
    spec[0]["selected"] = True
    v.set_coronary_overlay(spec)
    v._redraw_coronary(KEY)
    check("Windows: the selected line whole on its own actor",
          cells(p.coro_sel_mappers[0])[0] == N_SEG
          and cells(p.coro_sel_mappers[1])[0] == 0
          and cells(p.coro_mapper)[0] == 0)
else:
    from PyQt6.QtCore import Qt

    class Rec:
        def __init__(self):
            self.pens, self.cur = [], None

        def setPen(self, pen):
            self.cur = pen

        def drawPolyline(self, poly):
            self.pens.append((self.cur, len(poly)))

        def __getattr__(self, name):
            return lambda *a, **k: None

    ov = v._overlay[KEY]
    rec = Rec()
    ov._paint_coronary(rec, KEY, ov.width(), ov.height())
    check("Mac: one solid polyline for the whole line",
          len(rec.pens) == 1 and rec.pens[0][1] == len(pts)
          and rec.pens[0][0].style() == Qt.PenStyle.SolidLine,
          [(q.style(), k) for q, k in rec.pens])
    check("Mac: 2 px, opaque", rec.pens and abs(
        rec.pens[0][0].widthF() - 2.0) < 1e-6
        and rec.pens[0][0].color().alpha() == 255)
    spec[0]["selected"] = True
    v.set_coronary_overlay(spec)
    rec = Rec()
    ov._paint_coronary(rec, KEY, ov.width(), ov.height())
    check("Mac: the selected line 1.5× (3 px)", rec.pens and abs(
        rec.pens[0][0].widthF() - 3.0) < 1e-6)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
