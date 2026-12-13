# -*- coding: utf-8 -*-
"""Shift = both panes in every mode, and an Epi section move leaves the
short-axis where it is (user 2026-12-01):
  - Shift+Zoom / Shift+Spin did only the dragged pane in LV / Measure mode
    (an old rule wanted Ctrl+Shift there; Alt is the tool gate now);
  - dropping an Epi point off the white dotted section line moved the
    section and the left (short-axis) pane jumped to it.
Synthetic CT folder, real MainWindow, fake HOME, no dialogs.

    python tools/test_shift_both_epi_nojump.py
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
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import make_test_data as mk  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402
from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa: E402
from multi_dicomviewer.core import lv_epi_autocontour  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def wait(cond, ms=20000):
    for _ in range(ms // 50):
        if cond():
            return True
        QTest.qWait(50)
    return cond()


D = os.path.join(HOME, "data")
mk.make_ct(D, slices=40, size=128)
m = MainWindow()
m.resize(1400, 900)
m.show()
app.processEvents()
m._load_paths([os.path.join(D, "ct")], m._panes[0])
check("a CT shown", wait(lambda: m._active.shown_series_uid() is not None))
QTest.qWait(300)
v = m._active.current_viewer()
if getattr(v, "_mode", "") != "3D" and hasattr(v, "_set_mode"):
    v._set_mode("3D")
    app.processEvents()


def scales():
    return {k: v.pane[k].ren.GetActiveCamera().GetParallelScale()
            for k in ("A", "B")}


def rolls():
    return {k: v.pane[k].ren.GetActiveCamera().GetRoll() for k in ("A", "B")}


def zoom(shift, ctrl=False):
    v._tool = "ZOOM"
    s0 = scales()
    v._drag("A", 0, 40, shift=shift, ctrl=ctrl)
    s1 = scales()
    return {k: abs(s1[k] - s0[k]) > 1e-6 for k in ("A", "B")}


def spin(shift):
    v._tool = "SPIN"
    v._spin_prev = None
    r0 = rolls()
    cx, cy = v._screen_center("A")
    v._drag("A", 0, 0, shift=shift, sx=cx + 60, sy=cy)
    v._drag("A", 0, 30, shift=shift, sx=cx + 60, sy=cy + 30)
    r1 = rolls()
    return {k: abs(r1[k] - r0[k]) > 1e-3 for k in ("A", "B")}


for case, meas in (("plain", False), ("Measure on (a line type)", True)):
    v._meas_on, v._meas_type = (True, "line") if meas else (False, None)
    check(f"{case}: Shift+Zoom → both panes",
          zoom(True) == {"A": True, "B": True})
    check(f"{case}: Zoom (no Shift) → the dragged pane only",
          zoom(False) == {"A": True, "B": False})
    check(f"{case}: Shift+Spin → both panes",
          spin(True) == {"A": True, "B": True})
    check(f"{case}: Spin (no Shift) → the dragged pane only",
          spin(False) == {"A": True, "B": False})
v._meas_on, v._meas_type = False, None

# ── Epi section move: the short-axis level is NOT changed ───────────────


class Ax:
    apex = np.zeros(3)
    axis = np.array([0.0, 0.0, 1.0])


class Model:
    epi_sax_levels = [10.0, 20.0]
    epi_axis = Ax()

    def plane_angles(self):
        return [0.0, 90.0]


class Host:
    pass


h = Host()
h._lv = {"pane": "B", "model": Model(), "sax": 15.0}
h._measures = {"B": [{"_lv": (0, "epi"),
                      "pts3d": [(1.0, 0.0, 5.0), (2.0, 0.0, 30.0)]}]}
h._lv_sax_active = lambda: True
h._lv_section_snap = lambda *a, **k: {}
h._lv_section_refresh = lambda: None
h._undo_record = lambda *a, **k: None
h._lv_auto_spline_ok = lambda *a, **k: False    # (the SAX auto spline: own test)
orig = lv_epi_autocontour.move_epi_section
lv_epi_autocontour.move_epi_section = lambda *a, **k: {"moved": True,
                                                       "level": 27.0}
try:
    before = {"pts3d": [(1.0, 0.0, 5.0), (2.0, 0.0, 22.0)]}
    ok = CTViewer._lv_epi_section_release(h, "B", 0, 1, before)
finally:
    lv_epi_autocontour.move_epi_section = orig
check("Epi section moved (the release is a section move)", ok is True, ok)
check("… the short-axis stays at its level (no jump)",
      h._lv["sax"] == 15.0, h._lv["sax"])

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
