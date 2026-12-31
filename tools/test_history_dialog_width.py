# -*- coding: utf-8 -*-
"""Measure History window width (user 2026-12-31): on its first opening the
window is as wide as its longest entry (no wrapping), at most 80 % of the
image area's width; an entry wider than that wraps at the right edge — no
horizontal scrolling. A later opening keeps the size the window has.

Offscreen Qt; fake HOME; no real dialogs.

    python tools/test_history_dialog_width.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication, QWidget  # noqa: E402

app = QApplication.instance() or QApplication([])

from multi_dicomviewer.ui import history_dialog as hd  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


class M:
    def __init__(self, kind, text):
        self.kind, self._t = kind, text

    def label(self):
        return self._t


def settle():
    for _ in range(5):
        app.processEvents()


def one_line_h(dlg):
    """A one-line entry's height (the style's padding included): the last
    entry of each case is a short one."""
    return item_h(dlg, dlg._list.count() - 1)


def line_px(dlg):
    return dlg._list.fontMetrics().lineSpacing()


def item_h(dlg, i):
    return dlg._list.visualItemRect(dlg._list.item(i)).height()


def no_hscroll(dlg):
    sb = dlg._list.horizontalScrollBar()
    return (not sb.isVisible()) or sb.maximum() == 0


# 1) short entries → MIN_W, one line each
d = hd.MeasureHistoryDialog()
d.set_entries("History", [M("Distance", "12.3 mm"), M("Angle", "45°")])
d.fit_width(1600)
d.show()
settle()
check(d.width() == hd.MIN_W, f"short entries: width {d.width()} == {hd.MIN_W}")
check(item_h(d, 0) <= one_line_h(d) + 2, "short entry on one line")
d.close()

# 2) a medium entry: as wide as it, on one line
mid = "LV Epi: " + "volume 123.4 mL / mass 98.7 g / " * 4
d = hd.MeasureHistoryDialog()
d.set_entries("History", [M("LV", mid), M("Distance", "5 mm")])
tw = d._list.fontMetrics().horizontalAdvance(d._list.item(0).text())
d.fit_width(3000)
d.show()
settle()
check(d.width() >= tw and d.width() <= 0.8 * 3000,
      f"medium entry: width {d.width()} >= text {tw}, <= 80 % of 3000")
check(item_h(d, 0) <= one_line_h(d) + 2,
      f"medium entry on one line (h {item_h(d, 0)} vs {one_line_h(d)})")
check(no_hscroll(d), "medium entry: no horizontal scroll")
d.close()

# 3) a long entry: 80 % of the area, wrapped, no horizontal scroll
long_t = "CPR: " + "segment length 45.6 mm, min lumen 1.2 mm, " * 20
d = hd.MeasureHistoryDialog()
d.set_entries("History", [M("CPR", long_t), M("Distance", "5 mm")])
d.fit_width(1000)
d.show()
settle()
check(d.width() == 800, f"long entry: width {d.width()} == 80 % of 1000")
check(item_h(d, 0) >= one_line_h(d) + 2 * line_px(d),
      f"long entry wraps (h {item_h(d, 0)} vs one line {one_line_h(d)})")
r = d._list.visualItemRect(d._list.item(0))
check(r.right() <= d._list.viewport().width() + 1,
      "long entry within the visible width")
check(no_hscroll(d), "long entry: no horizontal scroll")
d.close()

# 4) the shell: first opening fits the image area; a later one keeps the size


class Shell(QWidget):
    _show_history = MainWindow._show_history
    _refresh_history_dialog = MainWindow._refresh_history_dialog

    def __init__(self):
        super().__init__()
        self._hist_dialog = None
        self._cur_study_uid = "u1"
        self._measure_history = {"u1": [M("CPR", long_t)]}
        self._grid_host = QWidget(self)
        self._grid_host.resize(900, 600)


sh = Shell()
sh.resize(1000, 700)
sh._show_history()
settle()
dl = sh._hist_dialog
check(dl.width() == 720, f"shell first opening: width {dl.width()} == 80 % of 900")
dl.resize(500, 400)
dl.close()
sh._show_history()
settle()
check(dl.width() == 500, f"shell later opening keeps the size ({dl.width()})")
check(no_hscroll(dl), "shell: no horizontal scroll")
dl.close()

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL")
sys.exit(1 if FAILS else 0)
