# -*- coding: utf-8 -*-
"""The Coronary Tree's CPR lines on the MPR pane (user 2027-01-02): the
実線 / 点線 split is gone — on Windows every line read dotted (translucent
short segments overlapping into beads). Now, Windows and Mac alike:

- ALL SOLID and opaque (clear with the image made transparent);
- the stretch IN the slice (both ends ≤ 1 mm off the plane) 4 px wide,
  the rest (half or fully off) 2 px; the selected line 1.5× (6 / 3 px).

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


check("constants: in the slice 4 px, off it 2 px, opaque",
      ctv.CORO_LINE_W == 4.0 and ctv.CORO_LINE_W_OFF == 2.0
      and ctv.CORO_ALPHA == 255)
check("no 点線 constants left", not hasattr(ctv, "CORO_DASH_PX"))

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
s_in = np.arange(-15.0, 0.0, 0.4)                # in the slice: 38 points
s_off = np.arange(0.0, 15.0, 0.4)                # 4 mm off it: 38 points
P_in = po[None] + s_in[:, None] * u[None]
P_off = po[None] + s_off[:, None] * u[None] + 4.0 * n[None]
pts = np.concatenate([P_in, P_off])
N_IN, N_OFF = len(s_in) - 1, len(s_off)          # segments (1 half-off)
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

    n_in, c_in = cells(p.coro_mapper)
    n_off, c_off = cells(p.coro_dash_mapper)
    check("Windows: in the slice → the wide actor, every segment (no dashes)",
          n_in == N_IN, (n_in, N_IN))
    check("Windows: off the slice → the thin actor, solid (one cell per "
          "segment, not dashes)", n_off == N_OFF, (n_off, N_OFF))
    check("Windows: all opaque", set(c_in[:, 3].tolist()) == {255}
          and set(c_off[:, 3].tolist()) == {255},
          (set(c_in[:, 3].tolist()), set(c_off[:, 3].tolist())))
    dpr = max(1.0, p.canvas.devicePixelRatioF())
    wmap = {a.GetMapper(): bw for bw, a in p._meas_line_actors}
    check("Windows: widths 4 / 2 px (selected 6 / 3)",
          wmap.get(p.coro_mapper) == 4.0
          and wmap.get(p.coro_dash_mapper) == 2.0
          and wmap.get(p.coro_sel_mappers[0]) == 6.0
          and wmap.get(p.coro_sel_mappers[1]) == 3.0,
          [wmap.get(m) for m in (p.coro_mapper, p.coro_dash_mapper,
                                 *p.coro_sel_mappers)])
    act = {a.GetMapper(): a for bw, a in p._meas_line_actors}
    check("… set on the actors (× DPR)",
          abs(act[p.coro_mapper].GetProperty().GetLineWidth()
              - 4.0 * dpr) < 1e-6
          and abs(act[p.coro_dash_mapper].GetProperty().GetLineWidth()
                  - 2.0 * dpr) < 1e-6)
    spec[0]["selected"] = True
    v.set_coronary_overlay(spec)
    v._redraw_coronary(KEY)
    s_in_n, _ = cells(p.coro_sel_mappers[0])
    s_off_n, _ = cells(p.coro_sel_mappers[1])
    check("Windows: the selected line the same split (its own actors)",
          s_in_n == N_IN and s_off_n == N_OFF
          and cells(p.coro_mapper)[0] == 0, (s_in_n, s_off_n))
else:
    from PyQt6.QtCore import Qt

    class Rec:
        def __init__(self):
            self.pens, self.cur = [], None

        def setPen(self, pen):
            self.cur = pen

        def drawPolyline(self, poly):
            self.pens.append(self.cur)

        def __getattr__(self, name):
            return lambda *a, **k: None

    ov = v._overlay[KEY]
    rec = Rec()
    ov._paint_coronary(rec, KEY, ov.width(), ov.height())
    check("Mac: all solid", rec.pens and all(
        p_.style() == Qt.PenStyle.SolidLine for p_ in rec.pens),
        [p_.style() for p_ in rec.pens])
    check("Mac: widths 4 px in the slice, 2 px off it, opaque",
          {round(p_.widthF(), 2) for p_ in rec.pens} == {4.0, 2.0}
          and {p_.color().alpha() for p_ in rec.pens} == {255},
          [(p_.widthF(), p_.color().alpha()) for p_ in rec.pens])
    spec[0]["selected"] = True
    v.set_coronary_overlay(spec)
    rec = Rec()
    ov._paint_coronary(rec, KEY, ov.width(), ov.height())
    check("Mac: the selected line 1.5× (6 / 3 px)",
          {round(p_.widthF(), 2) for p_ in rec.pens} == {6.0, 3.0},
          [p_.widthF() for p_ in rec.pens])

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
