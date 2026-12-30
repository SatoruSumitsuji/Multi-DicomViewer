# -*- coding: utf-8 -*-
"""逆順 on the CPR edit = swap the line's start and end (user 2026-12-30;
was the short-axis scroll direction only). A line connected on the tree:
「このCPR線はすでに接続済みです。接続を解除して逆順にしますか？」 —
Yes → it lets go of its parent and is swapped, No → nothing. 始点にする /
終点にする the same. The tree vessel is swapped with it, so the save (which
keeps the tree's direction) keeps the new one. Fake HOME; no real dialogs.

    python tools/test_cpr_reverse_connected.py
"""
import os
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
ASKED = []
ANSWER = {"v": QMessageBox.StandardButton.No}


def _question(*a, **k):
    ASKED.append(a[2] if len(a) > 2 else "")
    return ANSWER["v"]


QMessageBox.question = staticmethod(_question)
from multi_dicomviewer.core.coronary_territory import CoronaryTree  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.coronary_tree_window import (  # noqa: E402
    CoronaryTreeWindow as CTW)
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# ---- a tree: LAD + a branch hanging on it (connected at its first point) ----
def make_tree():
    tr = CoronaryTree()
    tr.add_root("lad", "LAD", "LAD",
                np.array([[x, 0.0, 0.0] for x in range(0, 60, 2)], float))
    br = np.array([[20.0, y, 0.0] for y in range(0, 30, 2)], float)
    r = tr.add_branch("b1", "D1", br)
    assert r["ok"], r
    tr.vessels["b1"].ctrl = br[::3].copy()
    return tr


class FakeTW:
    """The tree window's two methods on a real tree (bound unbound)."""

    def __init__(self, tree):
        self.tree = tree
        self._by_uid = {"u": {"tree": tree}}
        self.changed = 0
        self.treeChanged = SimpleNamespace(emit=self._emit)

    def _emit(self):
        self.changed += 1

    def _ct_of_vessel(self, vid):
        return "u" if vid in self.tree.vessels else ""

    def _populate(self):
        pass

    vessel_connected = CTW.vessel_connected
    reverse_vessel_line = CTW.reverse_vessel_line


tree = make_tree()
tw = FakeTW(tree)
check("tree: the branch is connected", tw.vessel_connected("b1")
      and not tw.vessel_connected("lad"))
p0 = tree.vessels["b1"].points.copy()
tw.reverse_vessel_line("b1")
b = tree.vessels["b1"]
check("tree 逆順: the branch flipped and let go of its parent",
      np.allclose(b.points, p0[::-1]) and b.parent is None
      and b.junction is None and tw.changed == 1)
# the save after the swap (and a cut at the old junction end) keeps it
new = b.points[:-3].copy()                   # the old first points cut off
tree.replace_points("b1", new, None)
check("… the save keeps the new direction (not turned back)",
      np.allclose(tree.vessels["b1"].points, new))
lad0 = tree.vessels["lad"].points.copy()
tw.reverse_vessel_line("lad")
check("a trunk: just flipped", np.allclose(tree.vessels["lad"].points,
                                           lad0[::-1]))


# ---- the viewer side (CPRMixin on a stand-in) --------------------------------
def make_viewer(tree, vid):
    o = SimpleNamespace()
    line = [(float(i), float(i)) for i in range(5)]
    o._measures = {"B": [{"type": "polyline", "_lv": None, "id": 1,
                          "pts": list(line),
                          "pts3d": [[float(i), 0.0, 0.0] for i in range(5)]}]}
    o._coro_edit_vid = vid
    o._cpr = {"src": "B", "src_mi": 0, "reversed": False}
    o.hints = []
    o.tw = FakeTW(tree)
    o._coro_tree_win = lambda: o.tw
    o.window = lambda: None
    o._cpr_is_src = lambda w, mi: (w, mi) == ("B", 0)
    o._redraw_meas = lambda w: None
    o._cpr_edit_rebuild = lambda: None
    o._cpr_sync_bar = lambda: None
    o._cpr_autotrack_hint = lambda s: o.hints.append(s)
    for nm in ("_cpr_name_vid", "_cpr_line_connected", "_cpr_reverse_ask",
               "_cpr_reverse_line", "_cpr_toggle_reverse",
               "_cpr_se_menu_run"):
        setattr(o, nm, types.MethodType(getattr(CPRMixin, nm), o))
    return o


def first(o):
    return o._measures["B"][0]["pts3d"][0][0]


# an unconnected line: swapped at once, no question
tr = make_tree()
tr.vessels["b1"].parent = None
tr.vessels["b1"].junction = None
o = make_viewer(tr, "b1")
ASKED.clear()
o._cpr_toggle_reverse()
check("逆順, not connected: swapped at once, no question",
      not ASKED and first(o) == 4.0 and o.hints, (ASKED, first(o)))
check("… the tree vessel swapped too (the save keeps it)",
      np.allclose(tr.vessels["b1"].points[0], make_tree()
                  .vessels["b1"].points[-1]))

# connected: asked; No → nothing
tr = make_tree()
o = make_viewer(tr, "b1")
ASKED.clear()
ANSWER["v"] = QMessageBox.StandardButton.No
o._cpr_toggle_reverse()
check("逆順, connected: asked 「…接続済みです。接続を解除して逆順に…」",
      len(ASKED) == 1 and ASKED[0] == t(
          "このCPR線はすでに接続済みです。接続を解除して逆順にしますか？"),
      ASKED)
check("… No: nothing changed (still connected)", first(o) == 0.0
      and tr.vessels["b1"].parent == "lad")
# Yes → disconnected + swapped
ANSWER["v"] = QMessageBox.StandardButton.Yes
ASKED.clear()
o._cpr_toggle_reverse()
check("… Yes: disconnected and swapped", len(ASKED) == 1
      and first(o) == 4.0 and tr.vessels["b1"].parent is None
      and o.hints[-1] == t(
          "逆順：始点と終点を入れ替えました（接続を解除しました）"))

# an older scroll flip is cleared
tr = make_tree()
o = make_viewer(tr, "b1")
o._cpr["reversed"] = True
ANSWER["v"] = QMessageBox.StandardButton.No
o._cpr_toggle_reverse()
check("an older scroll flip (reversed) is cleared", not o._cpr["reversed"])

# 始点にする on a connected line: the question once the menu has gone
tr = make_tree()
o = make_viewer(tr, "b1")
acts = {"start": object(), "end": object()}
ASKED.clear()
ANSWER["v"] = QMessageBox.StandardButton.Yes
ran = o._cpr_se_menu_run(acts["start"], acts, "B", 0)
check("始点にする, connected: not asked inside the menu's handler",
      ran and not ASKED and first(o) == 0.0)
for _ in range(3):
    app.processEvents()
check("… asked just after, Yes → disconnected and swapped",
      len(ASKED) == 1 and first(o) == 4.0
      and tr.vessels["b1"].parent is None)
# 始点にする, not connected: at once
tr = make_tree()
tr.vessels["b1"].parent = None
o = make_viewer(tr, "b1")
ASKED.clear()
o._cpr_se_menu_run(acts["end"], acts, "B", 0)
check("終点にする, not connected: swapped at once", not ASKED
      and first(o) == 4.0)
# a line not in the tree (no vessel): swapped, nothing asked
o = make_viewer(make_tree(), "")
ASKED.clear()
o._cpr_toggle_reverse()
check("a line not in the tree: swapped, nothing asked", not ASKED
      and first(o) == 4.0)

# ---- both viewers: the 逆順 button is a push button now ----------------------
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer/viewers" / f).read_text("utf-8")
    i = s.find('self._cpr_rev_btn = FitButton(t("Reverse"))')
    check(f"{f}: 逆順 not a toggle, its help says it swaps start / end",
          i > 0 and "self._cpr_rev_btn.setCheckable(False)" in s[i:i + 600]
          and "編集中の CPR 線の始点と終点を入れ替えます" in s[i:i + 900]
          and 'bool(state.get("reversed", False))' not in s)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
