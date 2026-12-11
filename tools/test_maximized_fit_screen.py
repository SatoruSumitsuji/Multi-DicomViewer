# -*- coding: utf-8 -*-
"""A maximized main window that grew wider than its screen fits back
(user 2026-12-11: the right edge of the image was cut off until the window
was un-maximized and maximized again).

A label in the top bar is made very long (the layout's minimum width passes
the screen, Qt widens the maximized window), then short again: within a
moment the window is maximized again and fits the screen's available area.
While the content is still too wide nothing is done (no loop); a normal
(not maximized) window is never touched.

    python tools/test_maximized_fit_screen.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
if sys.platform == "win32":
    os.environ["QT_QPA_PLATFORM"] = "windows"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication, QLabel, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for _n in ("question", "information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


def pump(sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.02)


w = MainWindow()
w.showMaximized()
pump(1.0)
scr = w.screen()
avail = scr.availableGeometry()
check("maximized fits at start", w.isMaximized()
      and w.geometry().width() <= avail.width() + 2,
      f"{w.geometry().width()} vs {avail.width()}")

# a long label in the window → the minimum width passes the screen
lbl = QLabel("X" * 10)
w.centralWidget().layout().addWidget(lbl)
lbl.setText("Loading " + "very-long-file-name_" * 40)
pump(0.5)
wide = w.geometry().width()
check("the long label widened the window past the screen (the bug's cause)",
      wide > avail.width() + 2,
      f"{wide} vs {avail.width()}")
pump(1.0)
check("still too wide content → left alone (no re-maximize loop)",
      w.isMaximized())

# the label shrinks again (no resize event) → the window fits back by itself
w._fit_last = -1e9
lbl.setText("short")
pump(1.5)
g = w.geometry()
check("label short again → maximized and inside the screen",
      w.isMaximized() and g.width() <= avail.width() + 2
      and g.height() <= avail.height() + 2,
      f"{g.width()}x{g.height()} vs {avail.width()}x{avail.height()}")

# a normal window is never touched
w.showNormal()
pump(0.5)
w.resize(500, 400)
pump(0.6)
check("normal window: not re-maximized", not w.isMaximized())
check("helper returns False for a normal window",
      w._fit_maximized_to_screen() is False)

w.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
