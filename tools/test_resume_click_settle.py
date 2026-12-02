# -*- coding: utf-8 -*-
"""Right after トレース再開 / 編集 the CPR rows change and the image panes
are resized; a click on the not-yet-redrawn picture was mapped with the NEW
pane size / camera, so the yellow point landed 10–27 px off the clicked spot
(user 2026-12-02). Now the layout is finished and both panes redrawn before
the next click is taken (CPRMixin._settle_after_layout): a click made AT ONCE
after 「Resume trace」 lands exactly where it was clicked.
Real VTK CTViewer, synthetic CT, real mouse events, fake HOME, no dialogs.

    python tools/test_resume_click_settle.py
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


def disp_of(key, P):
    p = v.pane[key]
    ren = p.ren
    wx, wy = v._world3d_to_out(key, P)
    ren.SetWorldPoint(wx, wy, 0.0, 1.0)
    ren.WorldToDisplay()
    dx, dy, _ = ren.GetDisplayPoint()
    dpr = p.canvas.devicePixelRatioF()
    return dx / dpr, p.canvas.height() - dy / dpr


for end in ("end", "start"):
    v._cpr_apply_saved([list(q) for q in LINE], None, {}, keep_view=True)
    app.processEvents()
    QTest.qWait(200)
    c = v._cpr
    which, mi = c["src"], c["src_mi"]
    # 「Resume trace」 from an end point, as the handle menu runs it
    v._cpr_resume_capture(which, mi)
    v._exit_cpr(keep_view=True)
    v._resume_trace(which, mi, 3 if end == "end" else 0)
    # NO wait: the click comes at once
    key = v._draft["pane"]
    cv = v.pane[key].canvas
    lx, ly = disp_of(key, v._draft["pts3d"][-1])
    cx, cy = lx + 50, ly + 20
    pt = QPointF(cx, cy)
    for typ, btn in ((QEvent.Type.MouseButtonPress,
                      Qt.MouseButton.LeftButton),
                     (QEvent.Type.MouseButtonRelease,
                      Qt.MouseButton.NoButton)):
        QApplication.sendEvent(cv, QMouseEvent(
            typ, pt, cv.mapToGlobal(pt), Qt.MouseButton.LeftButton, btn,
            Qt.KeyboardModifier.NoModifier))
        app.processEvents()
    QTest.qWait(300)
    nx_, ny_ = disp_of(key, v._draft["pts3d"][-1])
    off = float(np.hypot(nx_ - cx, ny_ - cy))
    check(f"resume from the {end}: a click at once lands on the clicked "
          "spot (the yellow point there)", off < 1.5,
          f"off {off:.1f}px clicked ({cx:.0f},{cy:.0f}) "
          f"drawn ({nx_:.0f},{ny_:.0f})")
    v._draft = None

s = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text(encoding="utf-8")
check("編集 (coronary_resume_edit) settles the panes too",
      "v._settle_after_layout()" in s)
for nm in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer/viewers" / nm).read_text(encoding="utf-8")
    check(f"{nm}: _resume_trace settles the panes",
          "self._settle_after_layout()" in s)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
