# -*- coding: utf-8 -*-
"""The vessel list's columns under their titles (user 2026-12-03):
役割 centred, the 除外 check box centred in its cell (a click there
toggles it, the old left-edge spot no longer does), 状況 centred as
before, 心筋量 left. Temp files, fake HOME, no dialogs.

    python tools/test_tree_col_align.py [png]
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
from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: ("", ""))
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


w = ctw.CoronaryTreeWindow(None)
w._use_uid("al-ct")
tree = w._bundle()["tree"]
for vid, nm, yy in (("lad", "LAD", 0), ("rca", "RCA", 10)):
    tree.add_root(vid, nm, nm, CenterLine.from_points(
        np.array([[0, yy, 0], [10, yy, 0]], float), step_mm=0.5).points)
w._populate()
w.resize(460, 400)
w.show()
app.processEvents()
tw = w._tree_w
it = w._item_for_vid("lad")
A = Qt.AlignmentFlag
al = lambda c: int(it.textAlignment(c))  # noqa: E731
check("役割 centred", al(ctw._C_ROLE) & int(A.AlignHCenter), al(ctw._C_ROLE))
check("状況 centred (as before)", al(ctw._C_FIN) & int(A.AlignHCenter))
check("心筋量 not centred (left)",
      not (al(ctw._C_MYO) & int(A.AlignHCenter)), al(ctw._C_MYO))

rect = tw.visualItemRect(it)
cx = tw.header().sectionViewportPosition(ctw._C_EXCL)
cwid = tw.header().sectionSize(ctw._C_EXCL)
row_y = rect.center().y()
mid = QPoint(cx + cwid // 2, row_y)
left = QPoint(cx + 6, row_y)
dg = tw.itemDelegate()
from PyQt6.QtWidgets import QStyleOptionViewItem  # noqa: E402
opt = QStyleOptionViewItem()
opt.rect = tw.visualRect(tw.indexFromItem(it, ctw._C_EXCL))
opt.widget = tw
cr = dg._check_rect(opt)
check("the check box sits in the middle of its cell",
      abs(cr.center().x() - (cx + cwid // 2)) <= 1, (cr, cx, cwid))
ex0 = bool(tree.vessels["lad"].excluded)
QTest.mouseClick(tw.viewport(), Qt.MouseButton.LeftButton,
                 Qt.KeyboardModifier.NoModifier, left)
app.processEvents()
check("a click at the old left-edge spot does not toggle",
      bool(tree.vessels["lad"].excluded) == ex0)
QTest.mouseClick(tw.viewport(), Qt.MouseButton.LeftButton,
                 Qt.KeyboardModifier.NoModifier, mid)
app.processEvents()
it = w._item_for_vid("lad")
check("a click on the centred box toggles 除外",
      bool(tree.vessels["lad"].excluded) != ex0
      and it.checkState(ctw._C_EXCL) == Qt.CheckState.Checked,
      tree.vessels["lad"].excluded)
it = w._item_for_vid("lad")
rect = tw.visualItemRect(it)
QTest.mouseClick(tw.viewport(), Qt.MouseButton.LeftButton,
                 Qt.KeyboardModifier.NoModifier,
                 QPoint(cx + cwid // 2, rect.center().y()))
app.processEvents()
check("… and back", bool(tree.vessels["lad"].excluded) == ex0)
if len(sys.argv) > 1:
    w.grab().save(sys.argv[1])
w.hide()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
