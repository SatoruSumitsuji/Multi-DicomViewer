# -*- coding: utf-8 -*-
"""A maximized main window that grew wider than its screen fits back
(user 2026-12-11: the right edge of the image was cut off until the window
was un-maximized and maximized again).

A label in the top bar is made very long (the layout's minimum width passes
the screen, Qt widens the maximized window), then short again: within a
moment the window is maximized again and fits the screen's available area.
While the content is still too wide nothing is done (no loop); a normal
(not maximized) window is never touched.

The case the user hit (SyncCT, two FullLv phases aligned on the MV-AoV
point + same scale): the SyncCT toolbar's plain push buttons needed ~1.9k px
and widened the window past a ~1.7k px screen. Its buttons are FitButtons
now and the bar never sets the window's minimum width: shown on a 900 px
window, the window stays 900 px.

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

# the SyncCT toolbar never widens the window
lbl.deleteLater()
pump(0.3)
from multi_dicomviewer.ui.study_browser import FitButton  # noqa: E402
from PyQt6.QtWidgets import QPushButton  # noqa: E402

bar = w._syncview_bar
plain = [b for b in bar.findChildren(QPushButton)
         if not isinstance(b, FitButton)]
check("SyncCT bar: every button is a FitButton", not plain,
      str([b.text() for b in plain]))
bar.setVisible(True)
pump(0.8)
check("SyncCT bar shown: window minimum stays far below the screen",
      w.minimumSizeHint().width() < 900, str(w.minimumSizeHint().width()))
w.showNormal()
pump(0.5)
w.resize(900, 700)
pump(0.6)
check("SyncCT bar shown on a 900 px window: it stays 900 px",
      abs(w.geometry().width() - 900) <= 2, str(w.geometry().width()))
bar.setVisible(False)
pump(0.3)
w.showMaximized()
pump(1.0)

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
