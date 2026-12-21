# -*- coding: utf-8 -*-
"""A left click on a Coronary Tree line selects it (orange) only when no
other job is under way (user 2026-12-21: while setting a CPR line, a click
near an existing CPR line selected that line). _coro_click_busy names the
job a click belongs to — the CPR-line row, ManualTrack / Draw armed, a line
being clicked (draft), AutoTrack points, 端点の追加 chosen, a line open
(編集 / short axis), Auto-Track stopped / a fork, a Measure tool armed,
Territory target setting, LV picks — and both viewers' press paths ask it.
Real viewer (VTK on Windows, else pygfx): a press on the line through the
canvas. Fake HOME; no dialogs.

    python tools/test_coro_click_select_busy.py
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
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

PYGFX = bool(os.environ.get("MDV_PYGFX"))
if PYGFX:
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv
else:
    try:
        from multi_dicomviewer.viewers import ct_viewer as ctv
    except Exception:                                    # noqa: BLE001
        from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv
        PYGFX = True

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((60, 80, 80), -80, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="cs-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "cs")
v._set_mode("3D")
app.processEvents()
SEL = []
v.set_coronary_select_cb(SEL.append) if hasattr(
    v, "set_coronary_select_cb") else setattr(v, "_coro_select_cb", SEL.append)
v._coro_select_cb = SEL.append
pc = np.asarray(v._pc["B"], float)
u, vv, _n = (np.asarray(a, float) for a in v._frame["B"])
line = [list(map(float, pc + s * u)) for s in (-20.0, -10.0, 0.0, 10.0, 20.0)]
v._coro_overlay = [{"vid": "lad", "name": "LAD", "points": line,
                    "color": "#ff0000", "selected": False}]
sx, sy = v._cpr_screen_xy("B", v._world3d_to_out("B", np.asarray(line[3])))
check("the press point is on the line", v._coronary_pick("B", sx, sy)
      == "lad", (sx, sy))


def press():
    """A plain left press on the line (and its release) on pane B."""
    SEL.clear()
    if PYGFX:
        v._on_down("B", {"button": 1, "x": float(sx), "y": float(sy),
                         "modifiers": ()})
        v._on_up("B", {"button": 1, "x": float(sx), "y": float(sy),
                       "modifiers": ()})
    else:
        from PyQt6.QtCore import QPointF, Qt
        from PyQt6.QtGui import QMouseEvent
        from PyQt6.QtCore import QEvent
        cv = v.pane["B"].canvas
        for typ, btns in ((QEvent.Type.MouseButtonPress,
                           Qt.MouseButton.LeftButton),
                          (QEvent.Type.MouseButtonRelease,
                           Qt.MouseButton.NoButton)):
            ev = QMouseEvent(typ, QPointF(sx, sy),
                             QPointF(cv.mapToGlobal(QPointF(sx, sy))),
                             Qt.MouseButton.LeftButton, btns,
                             Qt.KeyboardModifier.NoModifier)
            (cv.mousePressEvent if typ == QEvent.Type.MouseButtonPress
             else cv.mouseReleaseEvent)(ev)
    app.processEvents()
    v._draft = None if not KEEP.get("draft") else v._draft
    return list(SEL)


KEEP = {}
check("nothing under way: the click selects the line", v._coro_click_busy()
      is None and press() == ["lad"], SEL)

STATES = [
    ("the CPR-line row (Draw …)", "_coronary_mode", True, None),
    ("ManualTrack / Draw armed", "_coronary_mpr_pending", True, False),
    ("ManualTrack live", "_coro_manual_live", True, False),
    ("AutoTrack points being set", "_seed_state", "placing", None),
    ("AutoTrack confirm", "_seed_state", "confirm", None),
    ("Auto-Track stopped (the stop section)", "_cpr_at_pending",
     {"which": "B", "mi": 0}, None),
    ("Territory target setting", "_coro_target_mode", True, False),
]
for label, attr, val, back in STATES:
    old = getattr(v, attr, back)
    setattr(v, attr, val)
    busy = v._coro_click_busy()
    got = press() if attr not in ("_coronary_mode",) else (
        SEL.clear() or press())
    check(f"{label}: no selection ({busy})", busy is not None and got == [],
          (busy, got))
    setattr(v, attr, old if old is not None else back)

# a line being clicked (draft): checked directly (a press would add to it)
v._draft = {"type": "polyline", "pane": "B", "pts": [(0.0, 0.0)]}
check("a line being clicked (draft): busy", v._coro_click_busy() == "draft")
v._draft = None
# a Measure tool armed
v._meas_on, v._meas_type = True, "polyline"
check("a Measure tool armed: busy", v._coro_click_busy() == "measure")
v._meas_on, v._meas_type = False, None
# 端点の追加: the end chosen
v._end_add_pick = {"which": "B", "id": 1, "vi": 0}
check("端点の追加 chosen: busy", v._coro_click_busy() == "end_add")
v._end_add_pick = None
# a line open (編集 / short axis)
v._cpr = {"src": "B", "src_mi": 0}
check("a line open (編集): busy", v._coro_click_busy() == "cpr")
v._cpr = None
check("all cleared: the click selects again", v._coro_click_busy() is None
      and press() == ["lad"], SEL)

for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer/viewers" / f).read_text("utf-8")
    check(f"{f}: the press path asks _coro_click_select_ok",
          "_coro_click_select_ok()" in s
          and 'and not getattr(o, "_coronary_mode", False)):' not in s
          and 'and not getattr(self, "_coronary_mode", False)):' not in s)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
