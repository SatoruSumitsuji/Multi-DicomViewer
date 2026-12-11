# -*- coding: utf-8 -*-
"""The green ▲ handles (user 2026-12-11): the crossline turns the way the
grabbed ▲ is dragged — whichever of the two ▲ is grabbed. (Grabbing the
other ▲ — on the far side of the crossing — turned it the opposite way.)
Run on the VTK viewer, else the pygfx one.

    python tools/test_tri_side.py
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    KIND = "VTK"
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    KIND = "pygfx"
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + f"[{KIND}] " + name,
          info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((80, 100, 100), -50, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="tri-side")
v = CTViewer()
v.resize(1100, 700)
v.show()
v.load_series(ser, "ts")
app.processEvents()
v._set_mode("3D")
app.processEvents()


def scr(which, x, y):
    if hasattr(v, "_world_to_qt"):
        return v._world_to_qt(which, x, y)
    return v._world_to_screen(which, x, y)


def turn(which, side, deg):
    """Grab ▲ *side* (0 / 1) of *which* and drag it *deg* round the
    crossing (in steps, as a hand would). The crossline angle change."""
    a0 = float(v._cross_ang[which])
    ccx, ccy = v._cc(which)
    tx, ty = v._tri_centers(which)[side]
    sx, sy = scr(which, tx, ty)
    ok = v._tri_grab(which, sx, sy)
    if not ok or getattr(v, "_tri_side", None) != side:
        return None
    rx, ry = tx - ccx, ty - ccy
    for k in range(1, 13):
        t = math.radians(deg * k / 12.0)
        x = ccx + rx * math.cos(t) - ry * math.sin(t)
        y = ccy + rx * math.sin(t) + ry * math.cos(t)
        v._tri_drag_move(which, *scr(which, x, y))
        if v._tri_drag and v._tri_drag.get("locked"):
            break
    v._tri_drag = None
    app.processEvents()
    return ((float(v._cross_ang[which]) - a0 + 180.0) % 360.0) - 180.0


for which in ("A", "B"):
    for side in (0, 1):
        for deg in (-90.0, 90.0):
            d = turn(which, side, deg)
            check(f"pane {which}: ▲{side + 1} dragged {deg:+.0f}° → the "
                  f"crossline turns {deg:+.0f}°",
                  d is not None and abs(d - deg) < 1e-6, d)
# the user's sequence: ▲ turned 90° one way, then the OTHER ▲ 90° the same
# way → 180° in all (not back to the start)
a0 = float(v._cross_ang["B"])
d1 = turn("B", 0, -90.0)
d2 = turn("B", 1, -90.0)
tot = ((float(v._cross_ang["B"]) - a0 + 180.0) % 360.0) - 180.0
check("one ▲ −90°, then the other ▲ −90°: 180° in all",
      d1 == -90.0 and d2 == -90.0 and abs(abs(tot) - 180.0) < 1e-6,
      (d1, d2, tot))
v.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
