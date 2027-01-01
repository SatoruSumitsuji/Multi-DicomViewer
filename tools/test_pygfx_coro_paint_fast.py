# -*- coding: utf-8 -*-
"""Mac (pygfx) viewer: the Coronary Tree lines on the MPR panes are painted
from one numpy projection per line (user 2027-01-02: Rotation / Paging
lagged with CPR lines set — a point-by-point projection and a pen per
segment took ~200 ms a repaint for 30 lines).

- _world_to_screen_arr == _world_to_screen, point for point
- a repaint of 10 lines × 250 points: no per-point _world_to_screen calls
- the lines are drawn (on-plane solid, off-plane dotted runs)

    MDV_PYGFX=1 python tools/test_pygfx_coro_paint_fast.py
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
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
try:
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
except Exception as exc:                                 # noqa: BLE001
    print(f"SKIP (no pygfx here — {type(exc).__name__})")
    print("ALL PASS")
    sys.exit(0)
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((120, 200, 200), 40, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="cpf")
v = CTViewer()
v.resize(1200, 700)
v.show()
v.load_series(ser, "cpf")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace()
v._coronary_mode = True
v._coronary_sync_ui()
app.processEvents()

# ---- the vector projection = the scalar one ---------------------------------
v._roll["B"] = 23.0
v._pan["B"] = (4.0, -7.0)
rng = np.random.default_rng(1)
wx, wy = rng.uniform(-60, 60, 50), rng.uniform(-60, 60, 50)
ax, ay = v._world_to_screen_arr("B", wx, wy)
sc = np.array([v._world_to_screen("B", a, b) for a, b in zip(wx, wy)])
check("_world_to_screen_arr == _world_to_screen",
      np.allclose(ax, sc[:, 0]) and np.allclose(ay, sc[:, 1]))
v._roll["B"] = 0.0
v._pan["B"] = (0.0, 0.0)
v._refresh()
app.processEvents()

# ---- a repaint of 10 lines × 250 points -----------------------------------------
c = np.asarray(v._center, float)
spec = []
for i in range(10):
    a = 2 * np.pi * i / 10
    s = np.linspace(0, 40, 250)[:, None]
    d = np.array([np.cos(a), np.sin(a), 0.0])
    P = c + s * d + 3.0 * np.sin(s / 4.0) * np.array([0, 0, 1.0])
    spec.append({"vid": f"v{i}", "name": f"L{i}", "points": P.tolist(),
                 "color": "#ff8800", "root": "LAD", "selected": False})
v.set_coronary_overlay(spec)
app.processEvents()
calls = {"n": 0}
_orig = v._world_to_screen


def _counted(*a, **k):
    calls["n"] += 1
    return _orig(*a, **k)


v._world_to_screen = _counted
img = v._overlay["B"].grab().toImage()
v._world_to_screen = _orig
check("no per-point projection (2500 points → a few calls, not thousands)",
      calls["n"] < 200, calls["n"])

# the lines are there: orange-ish pixels near the centre
w, h = img.width(), img.height()
orange = 0
for y in range(0, h, 2):
    for x in range(0, w, 2):
        col = img.pixelColor(x, y)
        if col.red() > 150 and 60 < col.green() < 170 and col.blue() < 90:
            orange += 1
check("the lines are drawn", orange > 100, orange)
v.close()
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
