# -*- coding: utf-8 -*-
"""Two lines each other's parent (user 2026-12-03): after 一括自動延長 hung
06 on the LOOSE line 07, 接続 hung 07 on 06 — a loop; both were drawn
(grey, no trunk) but missing from the vessel list, 接続 could not reach
them and 06 could be neither edited nor deleted.

Now: 接続 counts as connected only a line whose chain reaches a trunk and
never attaches a line to its own branch; set_parent refuses a loop; a
loop / a lost parent / a trunk with a parent is undone on load and on
every list rebuild (→ 未接続). Temp files, fake HOME, no dialogs.

    python tools/test_tree_loop.py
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
from multi_dicomviewer.core.coronary_territory import CoronaryTree  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


LAD = np.array([[0, 0, z] for z in range(0, 60, 2)], float)
B07 = np.array([[30 + x, 0, 30] for x in range(0, 30, 2)], float)
B06 = np.array([[58, y, 30] for y in range(0, 30, 2)], float)


def case():
    tr = CoronaryTree()
    tr.add_vessel("LAD", "LAD", "LAD", LAD.copy())
    tr.add_vessel("v07", "07", "branch", B07.copy())
    tr.add_vessel("v06", "06", "branch", B06.copy())
    tr.set_parent("v06", "v07", None)    # 一括: 06 ends ON the loose 07
    return tr


def listed(tr):
    seen = set()

    def walk(v):
        if v in seen:
            return
        seen.add(v)
        for c in tr.children(v):
            walk(c)
    for r in tr.roots() + tr.unconnected():
        walk(r)
    return seen


# 1. 接続 on a branch hung on a loose line: no loop any more
tr = case()
res = tr.connect_all(snap_tol_mm=5.0)
check("接続: 07 is not hung on its own branch 06",
      tr.vessels["v07"].parent is None, res)
check("接続: 07 stays 未接続 (no trunk near), 06 still on 07",
      res["unconnected"] == ["v07"] and tr.vessels["v06"].parent == "v07",
      res)
check("接続: every line is in the list", listed(tr) == set(tr.vessels),
      listed(tr))
check("reaches_root: 06 on a loose 07 does not",
      not tr.reaches_root("v06") and tr.reaches_root("LAD"))

# a loose chain that does reach the trunk: attached, its branch with it,
# and a third line can then attach to that branch
tr = CoronaryTree()
tr.add_vessel("LAD", "LAD", "LAD", LAD.copy())
tr.add_vessel("a", "a", "branch",
              np.array([[1, 0, 20 + 0 * x] for x in range(1)] +
                       [[1 + x, 0, 20] for x in range(2, 20, 2)], float))
tr.add_vessel("b", "b", "branch",
              np.array([[19, y, 20] for y in range(0, 20, 2)], float))
tr.set_parent("b", "a", None)
tr.add_vessel("c", "c", "branch",
              np.array([[19 + x, 18, 20] for x in range(1, 20, 2)], float))
res = tr.connect_all(snap_tol_mm=5.0)
check("接続: a loose chain near the trunk is attached (a → LAD)",
      tr.vessels["a"].parent == "LAD", res)
check("接続: then a line near its branch b attaches to b",
      tr.vessels["c"].parent == "b", res)

# 2. set_parent refuses a loop
tr = case()
ok = tr.set_parent("v07", "v06", None)
check("set_parent: a loop is refused (False, nothing changed)",
      ok is False and tr.vessels["v07"].parent is None)
check("set_parent: itself refused", tr.set_parent("v07", "v07") is False)
check("set_parent: a normal one still works (True)",
      tr.set_parent("v07", "LAD", None) is True
      and tr.vessels["v07"].parent == "LAD")

# 3. repair: a loop, a lost parent, a trunk with a parent
tr = case()
tr.vessels["v07"].parent = "v06"         # the loop as it was made
tr.vessels["v07"].junction = 0
check("loop: both missing from the list before the repair",
      listed(tr) == {"LAD"}, listed(tr))
fixed = tr.repair_parents()
check("repair: the loop is broken (one line let go)", len(fixed) == 1, fixed)
check("repair: both back in the list (未接続)",
      listed(tr) == set(tr.vessels) and len(tr.unconnected()) == 1,
      (listed(tr), tr.unconnected()))
tr = case()
tr.vessels["v06"].parent = "gone"
tr.vessels["LAD"].parent = "v07"
tr.repair_parents()
check("repair: a lost parent → 未接続",
      tr.vessels["v06"].parent is None and "v06" in tr.unconnected())
check("repair: a trunk with a parent → none", tr.vessels["LAD"].parent is None)
check("repair: a good tree is left alone",
      case().repair_parents() == [])

# from_json (a saved loop) is repaired
tr = case()
tr.vessels["v07"].parent = "v06"
tr.vessels["v07"].junction = 0
d = tr.to_json()
tr2 = CoronaryTree.from_json(d)
check("load: a saved loop comes back 未接続, all listed",
      listed(tr2) == set(tr2.vessels), listed(tr2))

# 4. the list: a loop made in memory shows after the next rebuild
w = ctw.CoronaryTreeWindow(None)
w._use_uid("loop-ct")
t3 = w._bundle()["tree"]
t3.add_vessel("LAD", "LAD", "LAD", LAD.copy())
t3.add_vessel("v07", "07", "branch", B07.copy())
t3.add_vessel("v06", "06", "branch", B06.copy())
t3.set_parent("v06", "v07", None)
t3.vessels["v07"].parent = "v06"
t3.vessels["v07"].junction = 0
w._populate()
check("list: 06 and 07 are rows again (under 未接続)",
      w._item_for_vid("v06") is not None
      and w._item_for_vid("v07") is not None)
# 接続 button: no loop, nothing lost
w._connect()
check("list: 接続 leaves no loop",
      listed(t3) == set(t3.vessels), listed(t3))

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
