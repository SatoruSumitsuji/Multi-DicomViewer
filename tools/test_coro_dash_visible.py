# -*- coding: utf-8 -*-
"""The Coronary Tree's CPR lines on the MPR pane (user 2027-01-02):
「断面内が実線・断面外が点線」 hard to tell apart, and faint with the image
made transparent. Now (Windows and Mac alike):

- the 点線 is clear dashes of a fixed on-screen length (≈ 8 px dash,
  6 px gap) along the arc length — a densely sampled centreline's
  off-plane stretch was drawn SOLID before (each 0.4 mm segment dashed
  on its own), only fainter;
- wider (3.6 px, the selected line 1.5×) and stronger (in the slice
  235, off it 170; selected 255 / 205).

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


check("constants: wider, stronger, dashes 8 / 6 px",
      ctv.CORO_LINE_W >= 3.5 and ctv.CORO_A_FULL >= 230
      and ctv.CORO_A_HALF >= 160 and ctv.CORO_DASH_PX == 8.0
      and ctv.CORO_GAP_PX == 6.0)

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
spec = [{"vid": "a", "name": "01", "points": pts.tolist(), "root": "LAD",
         "role": "root", "color": "#22aaff", "selected": False}]
v._coronary_mode = True
v.set_coronary_overlay(spec)
for _ in range(3):
    app.processEvents()


def px_len(seg):
    (x0, y0), (x1, y1) = seg
    a = np.asarray(v._world_to_qt(KEY, x0, y0), float) if VTK \
        else np.asarray(v._world_to_screen(KEY, x0, y0), float)
    b = np.asarray(v._world_to_qt(KEY, x1, y1), float) if VTK \
        else np.asarray(v._world_to_screen(KEY, x1, y1), float)
    return float(np.hypot(*(b - a)))


if VTK:
    from vtkmodules.util.numpy_support import vtk_to_numpy
    v._redraw_coronary(KEY)
    p = v.pane[KEY]
    pd = p.coro_dash_mapper.GetInput()
    P = vtk_to_numpy(pd.GetPoints().GetData())[:, :2]
    L = vtk_to_numpy(pd.GetLines().GetData()).reshape(-1, 3)[:, 1:]
    segs = [(P[a_], P[b_]) for a_, b_ in L]
    cols = vtk_to_numpy(pd.GetCellData().GetScalars())
    # join touching pieces into dashes (one dash may span 2 segments)
    dashes, gaps, cur = [], [], None
    for a_, b_ in segs:
        if cur is not None and np.hypot(*(a_ - cur[1])) < 1e-6:
            cur = (cur[0], b_, cur[2] + px_len((a_, b_)))
        else:
            if cur is not None:
                dashes.append(cur[2])
                gaps.append(px_len((cur[1], a_)))
            cur = (a_, b_, px_len((a_, b_)))
    if cur is not None:
        dashes.append(cur[2])
    inner = dashes[1:-1]
    check("Windows: the off-plane stretch is dashed (not solid)",
          len(inner) >= 4, len(dashes))
    check("Windows: dashes ≈ 8 px, gaps ≈ 6 px on screen",
          inner and abs(np.median(inner) - 8.0) < 1.0
          and abs(np.median(gaps) - 6.0) < 1.0,
          (np.median(inner) if inner else None,
           np.median(gaps) if gaps else None))
    check("Windows: 点線 alpha 170", set(cols[:, 3].tolist()) == {170},
          set(cols[:, 3].tolist()))
    sc = vtk_to_numpy(p.coro_mapper.GetInput().GetCellData().GetScalars())
    check("Windows: in-slice line alpha 235 (the one half-off 170)",
          235 in sc[:, 3].tolist()
          and set(sc[:, 3].tolist()) <= {235, 170},
          set(sc[:, 3].tolist()))
    dpr = max(1.0, p.canvas.devicePixelRatioF())
    ws = {round(bw, 2) for bw, a in p._meas_line_actors
          if a.GetMapper() in (p.coro_mapper, p.coro_dash_mapper)}
    check("Windows: the line 3.6 px wide (solid and 点線)", ws == {3.6}, ws)
    check("… the actors set to it", abs(
        p._meas_line_actors[0][1].GetProperty().GetLineWidth() or 0) > 0
        and any(abs(a.GetProperty().GetLineWidth() - 3.6 * dpr) < 1e-6
                for bw, a in p._meas_line_actors
                if a.GetMapper() is p.coro_dash_mapper))
    # the helper on its own: dense 0.4 mm segments, one pattern
    S = np.stack([np.stack([np.arange(0, 40, 0.4), np.zeros(100)], 1),
                  np.stack([np.arange(0.4, 40.4, 0.4), np.zeros(100)], 1)], 1)
    ds, dc = ctv._dash_chain_np(S, np.full((100, 4), 200, np.uint8), 2.0, 1.5)
    cov = float(np.sum(np.hypot(*(ds[:, 1] - ds[:, 0]).T))) / 40.0
    check("_dash_chain_np: covered ≈ dash / period (not solid)",
          abs(cov - 2.0 / 3.5) < 0.04, cov)
    old, _c = ctv._dash_segs_np(S, np.full((100, 4), 200, np.uint8), 4)
    oc = float(np.sum(np.hypot(*(old[:, 1] - old[:, 0]).T))) / 40.0
    print(f"(before: the per-segment dashes covered {oc:.0%} — solid)")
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
    dash = [p_ for p_ in rec.pens
            if p_.style() == Qt.PenStyle.CustomDashLine]
    solid = [p_ for p_ in rec.pens if p_.style() == Qt.PenStyle.SolidLine]
    check("Mac: the off-plane stretch has a dashed pen", len(dash) == 1,
          [p_.style() for p_ in rec.pens])
    if dash:
        d = dash[0]
        w = d.widthF()
        pat = [x * w for x in d.dashPattern()]
        check("Mac: dashes 8 px / gaps 6 px, flat caps, 3.6 px wide",
              abs(pat[0] - 8.0) < 1e-6 and abs(pat[1] - 6.0) < 1e-6
              and d.capStyle() == Qt.PenCapStyle.FlatCap
              and abs(w - 3.6) < 1e-6, (pat, w))
        check("Mac: 点線 alpha 170", d.color().alpha() == 170,
              d.color().alpha())
    check("Mac: in-slice line alpha 235, 3.6 px",
          any(s.color().alpha() == 235 and abs(s.widthF() - 3.6) < 1e-6
              for s in solid), [(s.color().alpha(), s.widthF())
                                for s in solid])
    spec[0]["selected"] = True
    v.set_coronary_overlay(spec)
    rec = Rec()
    ov._paint_coronary(rec, KEY, ov.width(), ov.height())
    check("Mac: the selected line 1.5× wide, alphas 255 / 205",
          {round(p_.widthF(), 2) for p_ in rec.pens} == {5.4}
          and {p_.color().alpha() for p_ in rec.pens} >= {255, 205},
          [(p_.widthF(), p_.color().alpha()) for p_ in rec.pens])

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
