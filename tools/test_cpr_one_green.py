# -*- coding: utf-8 -*-
"""A CPR line being corrected shows ONE bigger green point (user 2026-12-31:
two showed at times): the point the short axis is on (the selected one) —
while another point is under the cursor or dragged, that one is the green
one instead, never both.

Real VTK CTViewer (count of the green edit-point actor's points) and the
pygfx CTViewer (green pixels at each point) when they import; a synthetic
vessel; fake HOME; no dialogs.

    python tools/test_cpr_one_green.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

VIEWERS = []
try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as _V
    VIEWERS.append((_V, "VTK"))
except Exception as ex:                                  # noqa: BLE001
    print("SKIP VTK viewer:", ex)
try:
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as _G
    VIEWERS.append((_G, "pygfx"))
except Exception as ex:                                  # noqa: BLE001
    print("SKIP pygfx viewer:", ex)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# a straight vessel (380 HU, r 1.5 mm) along x in -80 HU
sx = sy = 0.5
sz = 0.5
nz, ny, nx = 80, 100, 140
z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
vol = np.full((nz, ny, nx), -80.0, np.float32)
vol[(y * sy - 25) ** 2 + (z * sz - 20) ** 2 <= 1.5 ** 2] = 380
vol += np.random.default_rng(0).normal(0, 20, vol.shape).astype(np.float32)
P3 = [[12.0, 25, 20], [30.0, 25, 20], [48.0, 25, 20]]


def run(cls, tag):
    ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                       spacing_mm=(sx, sy), cine_fps=None, window=800.0,
                       level=200.0, slice_mm=sz, patient_basis=None,
                       series_uid="one-green-uid")
    v = cls()
    v.resize(1300, 760)
    v.show()
    v.load_series(ser, "one-green")
    v._set_mode("3D")
    app.processEvents()
    v._coronary_mode = True
    pts = [tuple(map(float, v._world3d_to_out("B", np.array(q))))
           for q in P3]
    v._measures["B"].append({"id": 91, "type": "polyline", "pts": pts,
                             "pts3d": [list(q) for q in P3],
                             "color": "#ffff00"})
    mi = len(v._measures["B"]) - 1
    v._enter_cpr("B", mi)
    app.processEvents()
    v._meas_on = True
    c = v._cpr
    idxs = v._cpr_ctrl_indices()
    c["idx"] = int(idxs[1])                      # the short axis on point 1
    mi = next(i for i, q in enumerate(v._measures["B"]) if q.get("id") == 91)
    m = v._measures["B"][mi]
    check(f"{tag}: (setup) the short axis on edit point 1",
          v._cpr_at_ctrl() == 1, v._cpr_at_ctrl())

    def scr(k):
        q = m["pts"][k]
        if hasattr(v, "_world_to_qt"):
            return v._world_to_qt("B", float(q[0]), float(q[1]))
        return v._world_to_screen("B", float(q[0]), float(q[1]))

    def greens():
        """Green points drawn: VTK — the green actor's points at each edit
        point; pygfx — green pixels round each edit point."""
        v._redraw_meas("B")
        app.processEvents()
        out = []
        if hasattr(v.pane["B"], "meas_pts_edit_mapper"):        # VTK
            pd = v.pane["B"].meas_pts_edit_mapper.GetInput()
            gp = [pd.GetPoint(i)[:2] for i in range(pd.GetNumberOfPoints())]
            for k in range(len(m["pts"])):
                q = m["pts"][k]
                out.append(sum(1 for g in gp if abs(g[0] - q[0]) < 0.5
                               and abs(g[1] - q[1]) < 0.5))
            return out, len(gp)
        ov = v._overlay["B"]
        ov.update()
        app.processEvents()
        img = ov.grab().toImage()
        dpr = img.devicePixelRatio() or 1.0
        for k in range(len(m["pts"])):
            x0, y0 = scr(k)
            n = 0
            for dx in range(-4, 5):
                for dy in range(-4, 5):
                    cc = img.pixelColor(int((x0 + dx) * dpr),
                                        int((y0 + dy) * dpr))
                    if cc.green() > 180 and cc.red() < 120 \
                            and cc.blue() < 140:
                        n += 1
            out.append(1 if n >= 12 else 0)
        return out, sum(out)

    v._meas_hover_handle = None
    v._edit = None
    g, n = greens()
    check(f"{tag}: nothing hovered → the selected point (1) alone is green",
          g == [0, 1, 0] and n == 1, (g, n))
    v._meas_hover_handle = {"key": "B", "mi": mi, "vi": 2}
    g, n = greens()
    check(f"{tag}: point 2 under the cursor → it alone is green (not 1 too)",
          g == [0, 0, 1] and n == 1, (g, n))
    v._meas_hover_handle = None
    v._edit = {"key": "B", "mi": mi, "vi": 0}
    g, n = greens()
    check(f"{tag}: point 0 dragged → it alone is green",
          g == [1, 0, 0] and n == 1, (g, n))
    v._edit = None
    v._meas_hover_handle = {"key": "B", "mi": mi, "vi": 1}
    g, n = greens()
    check(f"{tag}: the selected point under the cursor → one green",
          g == [0, 1, 0] and n == 1, (g, n))
    v._meas_hover_handle = None
    g, n = greens()
    check(f"{tag}: the cursor gone → the selected point green again",
          g == [0, 1, 0] and n == 1, (g, n))
    v.close()
    app.processEvents()


for cls, tag in VIEWERS:
    run(cls, tag)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
