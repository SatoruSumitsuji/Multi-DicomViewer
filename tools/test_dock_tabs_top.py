# -*- coding: utf-8 -*-
"""The left dock's tabs (Studies / Case Presentation / Coronary Tree) are
at the TOP and the selected one is coloured (user 2026-12-01: at the bottom
they were hard to find) — the teal of a selected CT mode button, white;
the others grey. Real MainWindow, fake HOME, no dialogs.

    python tools/test_dock_tabs_top.py [grab.png]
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

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtGui import QColor  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox, QTabBar, QTabWidget  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui import main_window as mw_mod  # noqa: E402
from multi_dicomviewer.viewers.ct_mode_bar import _MODE_CSS  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


m = mw_mod.MainWindow()
m.resize(1400, 900)
m.show()
w = m._open_coronary_tree()
for _ in range(10):
    app.processEvents()
check("left dock tabs at the top",
      m.tabPosition(Qt.DockWidgetArea.LeftDockWidgetArea)
      == QTabWidget.TabPosition.North)
bars = [b for b in m.findChildren(QTabBar)
        if b.parent() is m and b.isVisible() and b.count() >= 2]
check("a dock tab bar is shown (Studies + Coronary Tree)", len(bars) == 1,
      len(bars))
if bars:
    tb = bars[0]
    names = [tb.tabText(i) for i in range(tb.count())]
    check("… with both tabs", any("Coronary" in n for n in names), names)
    check("… above the panel",
          tb.geometry().bottom() <= w.geometry().top() + 4,
          (tb.geometry(), w.geometry()))
    img = tb.grab().toImage()
    if len(sys.argv) > 1:
        img.save(sys.argv[1])
    sel = tb.currentIndex()
    r = tb.tabRect(sel)
    dpr = img.devicePixelRatio()
    c = QColor(img.pixel(int((r.left() + 4) * dpr),
                         int((r.top() + r.height() // 2) * dpr)))
    check("the selected tab is teal (as a selected mode button)",
          abs(c.red() - 0x2a) < 24 and abs(c.green() - 0x7f) < 24
          and abs(c.blue() - 0x8f) < 24, c.name())
    o = 1 - sel
    r2 = tb.tabRect(o)
    c2 = QColor(img.pixel(int((r2.left() + 4) * dpr),
                          int((r2.top() + r2.height() // 2) * dpr)))
    check("… another tab grey", abs(c2.red() - c2.green()) < 12
          and abs(c2.green() - c2.blue()) < 12 and c2.red() > 180, c2.name())
check("the same teal as the selected mode button",
      "#2a7f8f" in _MODE_CSS and "#2a7f8f" in mw_mod.DOCK_TAB_CSS)
check("styled for the dock tab bars only",
      mw_mod.DOCK_TAB_CSS.count("QMainWindow > QTabBar") >= 3)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
