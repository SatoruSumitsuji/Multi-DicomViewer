# -*- coding: utf-8 -*-
"""The CPR rows stay up in CoronaryTreeモード (user 2026-12-12: the 3rd row
vanished while working with Draw Point).

Entered by the CPR button, the mode was only derived from _coronary_mode, so
Save&Exit / a view restore (both drop _coronary_mode) put the CT back to
標準 and hid the row. Now the mode is pinned on entry: the rows stay through
Save&Exit and a view restore, and go with Exit Mode (→ Simple View).
Synthetic CT, fake HOME, no real dialogs. VTK, else pygfx.

    python tools/test_cpr_rows_stay.py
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
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
ASK = {"answers": [], "log": [], "warn": []}


def _q(*a, **k):
    ASK["log"].append(str(a[2] if len(a) > 2 else ""))
    return (ASK["answers"].pop(0) if ASK["answers"]
            else QMessageBox.StandardButton.No)


QMessageBox.question = staticmethod(_q)
QMessageBox.warning = staticmethod(
    lambda *a, **k: ASK["warn"].append(str(a[2] if len(a) > 2 else "")))
QMessageBox.information = staticmethod(lambda *a, **k: None)
BOXES = []


def _exec(self):                     # no real dialog: recorded, not shown
    BOXES.append(self)
    ASK["warn"].append(self.text())
    return 0


QMessageBox.exec = _exec
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import multi_dicomviewer.ui.autotrack_progress as atp  # noqa: E402

atp.show_result = lambda *a, **k: ASK["log"].append(
    "result: " + str(a[1] if len(a) > 1 else ""))
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
Y, N, C = (QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No,
           QMessageBox.StandardButton.Cancel)
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)

H = 0.5
vol = np.full((60, 80, 80), -50.0, np.float32)
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(H, H), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=H, patient_basis=None,
                   series_uid="rows-uid")
v = CTViewer()
v.resize(1200, 800)
v.show()
v.load_series(ser, "r")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._toggle_coronary_mpr()                       # the CPR button
app.processEvents()
check("CPR button: CoronaryTreeモード pinned, rows shown",
      v._ct_mode_sel == "coronary" and v._cpr_wrap.isVisible(),
      (v._ct_mode_sel, v._cpr_wrap.isVisible()))
v._coronary_exit()                             # what Save&Exit does
v._coronary_sync_ui()
app.processEvents()
check("after Save&Exit (_coronary_exit): still CoronaryTreeモード, rows shown",
      v._ct_current_mode() == "coronary" and v._cpr_wrap.isVisible(),
      (v._ct_current_mode(), v._cpr_wrap.isVisible()))
v.restore_view_state({"mode": "3D"})           # a view restore (no CPR)
v._coronary_sync_ui()
app.processEvents()
check("after a view restore: rows shown",
      v._ct_current_mode() == "coronary" and v._cpr_wrap.isVisible(),
      (v._ct_current_mode(), v._cpr_wrap.isVisible()))
v._coro_exit_clicked()                         # Exit Mode → Simple View
app.processEvents()
check("Exit Mode: Simple View, rows hidden",
      v._ct_current_mode() == "standard" and not v._cpr_wrap.isVisible(),
      (v._ct_current_mode(), v._cpr_wrap.isVisible()))
v.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
