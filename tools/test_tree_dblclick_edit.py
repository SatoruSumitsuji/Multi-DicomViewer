# -*- coding: utf-8 -*-
"""A double-click on a vessel NAME in the Coronary Tree list goes to 編集 of
that CPR line (user 2026-11-30) — also when the list is rebuilt between the
two clicks (the first click's selection refreshes it: Qt's
itemDoubleClicked was lost then). A double-click never folds / opens a
row (only >); the 「CT: …」 row is left alone. Real mouse events (QTest),
offscreen, fake HOME.

    python tools/test_tree_dblclick_edit.py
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

import numpy as np  # noqa: E402
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


w = ctw.CoronaryTreeWindow(None)
w.resize(500, 600)
w.show()
w._use_uid("dbl-ct")
tree = w._bundle()["tree"]
tree.add_root("lad", "LAD", "LAD", CenterLine.from_points(
    np.array([[0, 0, 0], [10, 0, 0]], float), step_mm=0.5).points)
tree.add_branch("d1", "D1", CenterLine.from_points(
    np.array([[5, 0, 0], [5, 8, 0]], float), step_mm=0.5).points)
w._populate()
app.processEvents()
calls = []
w.edit_row = lambda vid: calls.append(vid)      # = right-click ▸ 編集
tw = w._tree_w


def dbl(vid, dx=30, rebuild=False):
    it = w._item_for_vid(vid) if vid else tw.topLevelItem(0)
    r = tw.visualItemRect(it)
    pos = r.center()
    pos.setX(r.left() + dx)
    QTest.mouseClick(tw.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    if rebuild:
        w._populate()                        # the selection refreshed it
        app.processEvents()
    QTest.mouseDClick(tw.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    QTest.qWait(30)
    app.processEvents()


dbl("d1")
check("double-click on a name → 編集 of that line", calls == ["d1"], calls)
calls.clear()
dbl("lad", rebuild=True)
check("… also when the list is rebuilt between the two clicks",
      calls == ["lad"], calls)
check("… and the row is not folded by the double-click",
      w._item_for_vid("lad").isExpanded())
calls.clear()
dbl(None)
check("the 「CT: …」 row: no 編集, not folded",
      calls == [] and tw.topLevelItem(0).isExpanded(), calls)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
