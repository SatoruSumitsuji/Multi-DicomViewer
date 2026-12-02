# -*- coding: utf-8 -*-
"""CoronaryTree: which CPR line may be edited / selected (user 2026-12-01).
- 編集 only on the selected line, and only when exactly one is selected
  (nothing selected: any line — it is selected as it opens); the image
  line's right-click ▸ 編集 is greyed on another line;
- a line being edited holds the selection: list clicks (also Ctrl /
  Shift), 選択 / 選択を解除 and image clicks select nothing else until the
  edit is ended (Exit / Save&Exit / SaveNext / 編集終了 / 選択を解除) —
  the user is told how;
- a line only selected (not edited): another line is selected straight
  away (list or image), no 選択を解除 needed;
- the selected row is drawn darker with a near-black bar at the left.
Real list + real mouse clicks (QTest), fake HOME, no dialogs.

    python tools/test_cpr_edit_select_rule.py [grab.png]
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
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtGui import QColor  # noqa: E402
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


class Viewer:
    _coro_edit_vid = ""

    # the edited line is open (a left-over edit with nothing open is no
    # edit — CoronaryTreeWindow._edit_alive, user 2026-12-02)
    def _cpr_parked_target(self):
        return ("B", 0) if self._coro_edit_vid else None


class Shell:
    def __init__(self):
        self.resumed = []

    def coronary_resume_edit(self, vid, state=None):
        self.resumed.append(vid)
        V._coro_edit_vid = vid               # the viewer now edits it


V = Viewer()
sh = Shell()
w = ctw.CoronaryTreeWindow(None)
w._shell = sh
w._source_viewer = lambda: V
w.resize(520, 600)
w.show()
w._use_uid("rule-ct")
tree = w._bundle()["tree"]
tree.add_root("lad", "LAD", "LAD", CenterLine.from_points(
    np.array([[0, 0, 0], [10, 0, 0]], float), step_mm=0.5).points)
tree.add_branch("d1", "D1", CenterLine.from_points(
    np.array([[5, 0, 0], [5, 8, 0]], float), step_mm=0.5).points)
tree.add_root("rca", "RCA", "RCA", CenterLine.from_points(
    np.array([[0, 20, 0], [10, 20, 0]], float), step_mm=0.5).points)
w._populate()
app.processEvents()
tw = w._tree_w


def click(vid, mod=Qt.KeyboardModifier.NoModifier):
    it = w._item_for_vid(vid)
    r = tw.visualItemRect(it)
    pos = r.center()
    pos.setX(r.left() + 30)
    QTest.mouseClick(tw.viewport(), Qt.MouseButton.LeftButton, mod, pos)
    app.processEvents()


def sel():
    return sorted(w._selected_vids())


# ---- nothing selected: any line may be edited --------------------------------
check("nothing selected: 編集 allowed on any line",
      w.can_edit_vid("d1") and w.can_edit_vid("rca"))
# ---- a line only selected: others selectable at once, not editable ----------
click("lad")
check("LAD selected", sel() == ["lad"], sel())
check("… 編集 on LAD allowed, on D1 / RCA not",
      w.can_edit_vid("lad") and not w.can_edit_vid("d1")
      and not w.can_edit_vid("rca"))
w.edit_row("rca")
check("… 編集 on RCA refused, told why", sh.resumed == []
      and w._hint.text() == ctw.t(w._EDIT_ONLY_SEL_MSG),
      (sh.resumed, w._hint.text()))
click("rca")
check("selected-only LAD: a click on RCA selects RCA (no 選択を解除 needed)",
      sel() == ["rca"], sel())
w.select_vessel("d1")                     # = an image left-click on D1
check("… and an image click on D1 selects D1", sel() == ["d1"], sel())
click("lad", Qt.KeyboardModifier.ControlModifier)
check("two selected (Ctrl): 編集 on neither",
      sel() == ["d1", "lad"] and not w.can_edit_vid("d1")
      and not w.can_edit_vid("lad"), sel())
# ---- edit the selected line --------------------------------------------------
click("d1")
w.edit_row("d1")
check("D1 selected → 編集 opens D1", sh.resumed == ["d1"]
      and w.editing_vid() == "d1", sh.resumed)
# ---- editing: the selection is held -----------------------------------------
click("rca")
check("editing D1: a click on RCA keeps D1 selected", sel() == ["d1"], sel())
check("… told to end the edit first",
      w._hint.text() == ctw.t(w._EDIT_LOCK_MSG),
      w._hint.text())
click("lad", Qt.KeyboardModifier.ControlModifier)
check("… Ctrl+click adds nothing", sel() == ["d1"], sel())
w.select_vessel("rca")
check("… an image click on RCA selects nothing else", sel() == ["d1"], sel())
w.select_vessel("")
check("… nor clears it", sel() == ["d1"], sel())
w.select_row("lad")
check("… nor 選択", sel() == ["d1"], sel())
check("… 編集 on no line (D1 is open; others wait)",
      not any(w.can_edit_vid(v) for v in ("lad", "d1", "rca")))
w.edit_row_dbl("rca")
check("… a double-click on RCA's name does not open it", sh.resumed == ["d1"],
      sh.resumed)
# ---- the edit ended explicitly → free again ---------------------------------
V._coro_edit_vid = ""                     # (Exit / Save&Exit / … end it)
click("rca")
check("edit ended: RCA can be selected", sel() == ["rca"], sel())
w.edit_row_dbl("rca")
check("… and its name double-clicked opens it", sh.resumed == ["d1", "rca"],
      sh.resumed)
V._coro_edit_vid = ""

# ---- the image line's menu: 編集 greyed on another line ---------------------
src = (ROOT / "multi_dicomviewer/viewers/cpr_mixin.py").read_text(
    encoding="utf-8")
i = src.index("    def _cpr_tree_menu(")
j = src.index("    def _cpr_tree_edit(")
check("image right-click ▸ 編集 asks the panel (greyed + a note)",
      "tw.can_edit_vid(vid)" in src[i:j]
      and "（選択中の線だけ編集できます）" in src[i:j])
k = src.index("    def _cpr_line_menu_add(")
check("… and 編集 itself refuses another line", "tw.can_edit_vid(vid)"
      in src[j:k])

# ---- the selected row: darker background, near-black bar at the left --------
click("lad")
app.processEvents()
img = tw.viewport().grab().toImage()
if len(sys.argv) > 1:
    img.save(sys.argv[1])
r = tw.visualItemRect(w._item_for_vid("lad"))
dpr = img.devicePixelRatio()
bar = QColor(img.pixel(int(2 * dpr), int(r.center().y() * dpr)))
bg = QColor(img.pixel(int((r.left() + r.width() - 8) * dpr),
                      int(r.center().y() * dpr)))
check("selected row: a near-black bar at the very left",
      bar.red() < 60 and bar.green() < 60 and bar.blue() < 70, bar.name())
check("… a darker blue-grey background", bg.name() == ctw._SEL_BG, bg.name())
ro = tw.visualItemRect(w._item_for_vid("rca"))
other = QColor(img.pixel(int(2 * dpr), int(ro.center().y() * dpr)))
check("… an unselected row has no bar", other.red() > 150, other.name())

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
