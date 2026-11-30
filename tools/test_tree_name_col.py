# -*- coding: utf-8 -*-
"""The Coronary Tree list's 血管 column can be narrowed by hand (user
2026-11-30): it was ResizeToContents, fixed to the long 「CT: …」 header
row. That row now runs on over the empty columns to its right (spanned),
the column fits the vessel names when the list is built, and a width the
user drags is kept on the next rebuild. Fake HOME, no dialogs.

    python tools/test_tree_name_col.py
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
from PyQt6.QtWidgets import QApplication, QHeaderView  # noqa: E402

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
w.resize(480, 600)
w.show()
w._use_uid("col-ct")
b = w._bundle()
b["series"] = {"patient": "TEST^LONG^NAME^FOR^THE^HEADER^ROW",
               "date": "20260101", "series_number": "26",
               "description": "a very long series description for the row"}
tree = b["tree"]
ctrl = np.array([[0, 0, 0], [10, 0, 0]], float)
tree.add_root("lad", "LAD", "LAD", CenterLine.from_points(
    ctrl, step_mm=0.5).points)
tree.add_root("lcx", "LCX", "LCX", CenterLine.from_points(
    ctrl + 5, step_mm=0.5).points)
w._populate()
app.processEvents()
tw = w._tree_w
hdr = tw.header()
grp = tw.topLevelItem(0)
check("the 「CT: …」 row runs on over the empty columns (spanned)",
      grp is not None and grp.isFirstColumnSpanned()
      and grp.text(0).startswith("CT"), grp and grp.text(0))
check("the 血管 column is resizable by hand (not ResizeToContents)",
      hdr.sectionResizeMode(ctw._C_NAME)
      == QHeaderView.ResizeMode.Interactive)
long_w = tw.fontMetrics().horizontalAdvance(grp.text(0))
cw = tw.columnWidth(ctw._C_NAME)
check("… fitted to the vessel names, not to the long CT row",
      cw < long_w and cw >= tw.fontMetrics().horizontalAdvance("LCX"),
      (cw, long_w))

# the user narrows it: kept on the next rebuild
hdr.resizeSection(ctw._C_NAME, 60)
app.processEvents()
w._populate()
app.processEvents()
check("a width the user set is kept on a rebuild",
      tw.columnWidth(ctw._C_NAME) == 60, tw.columnWidth(ctw._C_NAME))

# ---- folded rows stay folded; the selection stays (user 2026-11-30) ----
tree.add_branch("d1", "D1", CenterLine.from_points(
    np.array([[5, 0, 0], [5, 8, 0]], float), step_mm=0.5).points)
w._populate()
app.processEvents()
lad_it = w._item_for_vid("lad")
check("LAD has its branch row", lad_it is not None and lad_it.childCount() == 1)
tw.collapseItem(lad_it)                     # the user clicks v
app.processEvents()
w._populate()                               # e.g. a save / overlay refresh
app.processEvents()
check("a folded row stays folded after a rebuild",
      not w._item_for_vid("lad").isExpanded())
tw.expandItem(w._item_for_vid("lad"))       # the user clicks >
app.processEvents()
w._populate()
app.processEvents()
check("… opened by > it stays open", w._item_for_vid("lad").isExpanded())
w.select_row("lcx")
app.processEvents()
w._populate()
app.processEvents()
it = w._item_for_vid("lcx")
check("the selected (last edited) row stays selected after a rebuild",
      it is not None and it.isSelected() and w.selected_vid() == "lcx",
      w.selected_vid())

# ---- a line picked on the image shows selected in the list ----
from PyQt6.QtGui import QPalette  # noqa: E402
pal = tw.palette()
check("the selection keeps its colour while the list has no focus",
      pal.color(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Highlight)
      == pal.color(QPalette.ColorGroup.Active, QPalette.ColorRole.Highlight))
tw.collapseItem(w._item_for_vid("lad"))
app.processEvents()
w.select_vessel("d1")                       # = a click on D1 on the image
app.processEvents()
d1 = w._item_for_vid("d1")
check("image click → that row alone selected (also inside a folded row)",
      d1.isSelected() and [x.data(0, ctw._UID_ROLE)
                           for x in tw.selectedItems()] == ["d1"]
      and w.selected_vid() == "d1", [x.text(0) for x in tw.selectedItems()])
check("… the folded row is not opened", not w._item_for_vid("lad").isExpanded())
w._populate()
app.processEvents()
check("… nor by a rebuild (the selected row inside it restored)",
      not w._item_for_vid("lad").isExpanded()
      and w._item_for_vid("d1").isSelected())
tw.clearSelection()                         # current kept, nothing selected
app.processEvents()
w.select_vessel("d1")
app.processEvents()
check("a current-but-unselected row is selected again",
      w._item_for_vid("d1").isSelected())
w.select_vessel("lcx")
app.processEvents()
check("another line: only it selected",
      [x.data(0, ctw._UID_ROLE) for x in tw.selectedItems()] == ["lcx"])

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
