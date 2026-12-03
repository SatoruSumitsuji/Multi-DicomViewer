# -*- coding: utf-8 -*-
"""A click is never mapped onto a stale frame (user 2026-12-03: the 1st
click after トレース再開 landed one button row off — a CPR button row went,
the pane was resized but the old picture stayed up, and the click was mapped
with the new size). A resize is drawn at once; a measuring click on a frame
drawn at another size is not taken (the real picture is drawn first).
Real VTK CTViewer, synthetic CT, real mouse events, fake HOME, no dialogs.

    python tools/test_stale_frame_click.py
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
from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


vol = np.full((120, 150, 150), -80.0, np.float32)
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(0.4, 0.4), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=0.5, patient_basis=None,
                   series_uid="u")
# a 3-D (not flat) line, as a real coronary
LINE = [[10.0, 30.0, 30.0], [20.0, 33.0, 34.0], [30.0, 28.0, 38.0],
        [40.0, 30.0, 42.0]]
v = ctv.CTViewer()
v.resize(1300, 750)
v.show()
v.load_series(ser, "rc")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True


def send(cv, typ, btn, btns, x, y):
    pt = QPointF(x, y)
    QApplication.sendEvent(cv, QMouseEvent(typ, pt, cv.mapToGlobal(pt), btn,
                                           btns, Qt.KeyboardModifier.NoModifier))


def click(cv, x, y):
    send(cv, QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton,
         Qt.MouseButton.LeftButton, x, y)
    app.processEvents()
    send(cv, QEvent.Type.MouseButtonRelease, Qt.MouseButton.LeftButton,
         Qt.MouseButton.NoButton, x, y)
    app.processEvents()


cv = v.pane["A"].canvas
rw = cv.GetRenderWindow()
check("each render remembers the size it was drawn at",
      cv._drawn_size == tuple(rw.GetSize()), f"{cv._drawn_size} {rw.GetSize()}")

# a resize (a button row shown / hidden) is drawn at once, not left to paint
h0 = cv.height()
row = v._coro_row if hasattr(v, "_coro_row") else None
v.resize(1300, 720)
QApplication.processEvents(
    __import__("PyQt6.QtCore", fromlist=["QEventLoop"]).QEventLoop
    .ProcessEventsFlag.ExcludeUserInputEvents)
check("resized → drawn at the new size before any paint",
      cv.height() != h0 and cv._drawn_size == tuple(rw.GetSize()),
      f"{h0}->{cv.height()} drawn {cv._drawn_size} now {rw.GetSize()}")

# the old picture still up (resized, not redrawn): a measuring click there
# is not taken — the real picture is drawn first
v._meas_on = True
v._meas_type = "polyline"
v._draft = None
cv._drawn_size = (1, 1)                    # as if the old frame were shown
click(cv, 200, 200)
check("click on a stale frame: redrawn, no point placed",
      v._draft is None and cv._drawn_size == tuple(rw.GetSize()),
      f"draft {v._draft} drawn {cv._drawn_size}")
click(cv, 200, 200)
check("the next click (current frame) places the point",
      v._draft is not None and len(v._draft["pts"]) == 1)
v._draft = None

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
