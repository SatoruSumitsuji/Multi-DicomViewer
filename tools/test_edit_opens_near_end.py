# -*- coding: utf-8 -*-
"""編集 of a CPR line (selected — orange: a name double-clicked in the
vessel list / 編集 on the image line's right-click; user 2026-12-21): the
image is NOT moved — the long-axis pane keeps its position, angle and plane
— and the selected point (green, the short axis on it) is the line's first
or last edit point, whichever is nearer the long-axis pane's centre as
shown. (It was the most proximal point, centred: the jump was unwanted.)
A SaveEdit reopen (a state passed) stays where it was.
MainWindow.coronary_resume_edit on a real CTViewer; fake HOME.

    python tools/test_edit_opens_near_end.py
    MDV_PYGFX=1 python tools/test_edit_opens_near_end.py   (Mac viewer)
"""
import os
import sys
import tempfile
import types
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
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

if os.environ.get("MDV_PYGFX"):
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv  # noqa
else:
    from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((120, 150, 150), -80, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.4, 0.4),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="ep-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.show()
v.load_series(ser, "ep")
v._set_mode("3D")
v.set_side("Bi")
for _ in range(5):
    app.processEvents()
v._view_initial = False
u, w_, n = (np.asarray(a, float).copy() for a in v._frame["B"])
pc = np.asarray(v._pc["B"], float).copy()
CTRL = {"ctrl": []}


class TW:
    def cpr_resume_data(self, vid):
        return {"uid": "ep-uid", "ctrl": CTRL["ctrl"], "name": "LAD",
                "meta": {}}

    def select_row(self, vid):
        pass


sh = types.SimpleNamespace(
    _corotree_win=TW(), _viewer_for_series=lambda uid: v,
    coronary_overlay_refresh=lambda: None)
probe = [pc + 9.0 * u + 4.0 * w_, pc - 12.0 * u - 7.0 * w_]


def screen(P):
    """Where world point *P* is on the SCREEN (global px): the CPR rows
    shown above the panes move the pane itself — the picture must stay."""
    from PyQt6.QtCore import QPoint
    sx, sy = v._cpr_screen_xy("B", v._world3d_to_out("B", P))
    o = v.pane["B"].canvas.mapToGlobal(QPoint(0, 0))
    return np.array([o.x() + float(sx), o.y() + float(sy)])


def open_with(ctrl):
    if v._cpr is not None:
        v._exit_cpr(keep_view=True)
        for _ in range(3):
            app.processEvents()
    CTRL["ctrl"] = [list(map(float, q)) for q in ctrl]
    before = [screen(P) for P in probe]
    fr0 = [a.copy() for a in v._frame["B"]]
    pc0 = np.asarray(v._pc["B"], float).copy()
    MainWindow.coronary_resume_edit(sh, "lad")
    for _ in range(5):
        app.processEvents()
    after = [screen(P) for P in probe]
    moved = max(float(np.linalg.norm(a - b)) for a, b in zip(after, before))
    same_plane = (all(np.allclose(a, b, atol=1e-6)
                      for a, b in zip(fr0, v._frame["B"]))
                  and np.allclose(pc0, v._pc["B"], atol=1e-6))
    return moved, same_plane


# the line's LAST point at the image centre, its first far away
line = [pc + s * u for s in (30.0, 20.0, 10.0, 0.5)]
moved, same = open_with(line)
c = v._cpr
idxs = sorted(set(v._cpr_ctrl_indices())) if c is not None else []
check("編集: the short-axis open", c is not None)
check("… the selected point = the end nearer the centre (the last here)",
      c is not None and idxs and c["idx"] == idxs[-1],
      (c and c["idx"], idxs))
check("… the image not moved on the screen (position / zoom kept)",
      moved < 1.0, moved)
check("… its angle / plane kept", same)

# the same line the other way: its FIRST point is the one at the centre
moved, same = open_with(line[::-1])
c = v._cpr
idxs = sorted(set(v._cpr_ctrl_indices())) if c is not None else []
check("first point at the centre → the first point selected",
      c is not None and idxs and c["idx"] == idxs[0],
      (c and c["idx"], idxs))
check("… the image not moved", moved < 1.0 and same, moved)

v._exit_cpr(keep_view=True)
CTRL["ctrl"] = [list(map(float, q)) for q in line]
MainWindow.coronary_resume_edit(sh, "lad",
                                state={"state": {"idx": 30, "rot": 0.0}})
app.processEvents()
c = v._cpr
check("SaveEdit reopen (state): stays where it was",
      c is not None and c["idx"] == 30, c and c["idx"])

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
