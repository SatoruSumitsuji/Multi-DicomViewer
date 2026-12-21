"""CPR line right-click ▸ 選択を解除 (Deselect): a click on a Coronary Tree line
selects it (orange); the short menu (編集 / この血管名 / 全血管名) now also offers
選択を解除 under them, which clears the tree selection so the orange highlight
goes. Shared CPRMixin menu → both viewers. Fake menu (nothing pops up).
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_FAKE_HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = _FAKE_HOME

import PyQt6.QtWidgets as QtW  # noqa: E402
from PyQt6.QtCore import QPoint  # noqa: E402
from PyQt6.QtWidgets import QApplication, QTreeWidget, QTreeWidgetItem  # noqa: E402

app = QApplication.instance() or QApplication([])

from multi_dicomviewer import i18n  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

i18n.set_language("ja")
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


class FakeAct:
    def __init__(self, text):
        self.text, self.enabled = text, True

    def setEnabled(self, b):
        self.enabled = bool(b)

    def setCheckable(self, b):                   # (グループ ▸ items)
        self.checkable = bool(b)

    def setChecked(self, b):
        self.checked = bool(b)


class FakeMenu:
    pick, seen, seqs = None, [], []

    def __init__(self, *_a):
        self.items = []
        self.seq = []                            # texts and "─" separators

    def addAction(self, text):
        a = FakeAct(text)
        self.items.append(a)
        self.seq.append(text)
        return a

    def addSeparator(self):
        self.seq.append("─")

    def exec(self, *_a):
        FakeMenu.seen.append(self.items)
        FakeMenu.seqs.append(self.seq)
        for a in self.items:
            if FakeMenu.pick and a.text == FakeMenu.pick:
                return a
        return None


class _Canvas:
    def mapToGlobal(self, p):
        return p


class _Pane:
    canvas = _Canvas()


class Host(CPRMixin):
    def __init__(self):
        self._coro_names = set()
        self.pane = {"A": _Pane(), "B": _Pane()}
        self.sel = []
        self._coro_select_cb = self.sel.append
        self._coro_overlay = [{"vid": "v7", "selected": True},
                              {"vid": "v8", "selected": False}]

    def _redraw_geom(self, k):
        pass


QtW.QMenu = FakeMenu
h = Host()
FakeMenu.pick = None
h._cpr_tree_menu("B", 3, 4, None, "v7")
texts = FakeMenu.seqs[-1]
check("menu: 編集 ─ 選択を解除 ─ この血管名 / 全血管名 (user 2026-12-21: "
      "not last — between separators below 編集)",
      texts == [t("編集 (Edit)"), "─", t("選択を解除 (Deselect)"), "─",
                t("この血管名"), t("全血管名")], str(texts))


def desel_item():
    return next(a for a in FakeMenu.seen[-1]
                if a.text == t("選択を解除 (Deselect)"))


check("選択を解除 enabled while a line is selected (orange)",
      desel_item().enabled)
FakeMenu.pick = t("選択を解除 (Deselect)")
h._cpr_tree_menu("B", 3, 4, None, "v7")
check("選択を解除 → select callback with '' (clear)", h.sel == [""], str(h.sel))
h._coro_overlay = [{"vid": "v7", "selected": False}]
FakeMenu.pick = None
h._cpr_tree_menu("B", 3, 4, None, "v7")
check("nothing selected → 選択を解除 greyed", not desel_item().enabled)
check("i18n en", i18n.t("選択を解除 (Deselect)") == "選択を解除 (Deselect)")


# Tree panel: select_vessel("") clears the selection + pushes the overlay.
class TW:
    select_vessel = ctw.CoronaryTreeWindow.select_vessel

    def __init__(self):
        self._tree_w = QTreeWidget()
        self.it = QTreeWidgetItem(["05"])
        self._tree_w.addTopLevelItem(self.it)
        self._tree_w.setCurrentItem(self.it)
        self.pushed = self.selcalls = 0

    def _on_selection(self):
        self.selcalls += 1

    def editing_vid(self):           # (no line being edited)
        return ""

    def _push_overlay(self):
        self.pushed += 1


tw = TW()
tw.select_vessel("")
check("tree: '' clears the current row + selection",
      tw._tree_w.currentItem() is None and not tw._tree_w.selectedItems())
check("tree: overlay pushed (orange line redrawn normal)", tw.pushed == 1)
tw.select_vessel("")
check("tree: already clear → no extra push", tw.pushed == 1)


# ---- (user 2026-11-29) the orange (selected) line: right-click ▸ 編集 -------
class Host2(CPRMixin):
    """A confirmed CPR line parked (no short-axis open) = the live line."""

    def __init__(self):
        self._mode = "3D"
        self._draft = None
        self._vr_on = {}
        self._cpr = None
        self.m = {"type": "polyline", "_cpr_src": True,
                  "pts3d": [[0, 0, 0], [5, 0, 0]]}
        self._measures = {"B": [self.m]}
        self._cpr_parked = {"m": self.m}
        self._coro_overlay = [{"vid": "v7", "selected": True,
                               "points": [[0, 0, 0], [5, 0, 0]]},
                              {"vid": "v8", "selected": False,
                               "points": [[0, 9, 0], [5, 9, 0]]}]
        self.handle = None
        self.body = 0
        self.picks = []

    def _cpr_parked_target(self):
        return ("B", 0)

    def _pick_handle(self, which, sx, sy):
        return self.handle

    def _pick_measure(self, which, sx, sy):
        return self.body

    def _cpr_is_cpr_line(self, m):
        return bool(m.get("_cpr_src"))

    def _coronary_pick(self, which, sx, sy, tol=6.0):
        # a fake projection: the line y=0 of each overlay entry at screen
        # y = its world y * 10; distance in px
        best, vid = tol, None
        for e in self._coro_overlay:
            d = abs(sy - e["points"][0][1] * 10.0)
            if d < best:
                best, vid = d, e["vid"]
        self.picks.append(tol)
        return vid


h2 = Host2()
r = h2._cpr_tree_hit("B", 20, 0)
check("parked (confirmed, no short-axis) line body: the 編集 menu answers",
      r is not None and r[0] == 0, r)
h2.handle = (0, 1)
check("… on its edit POINT: its own point menu (Add / Delete) keeps it",
      h2._cpr_tree_hit("B", 20, 0) is None)
h2.handle = None
h2._cpr = {"src": "B", "src_mi": 0}
check("… while its short-axis is open (being edited): its own menus",
      h2._cpr_tree_hit("B", 20, 0) is None)
h2._cpr = None
h2.body = None
r = h2._cpr_tree_hit("B", 20, 9.0)
check("the selected (orange) line is hit a little wider (9 px off → v7)",
      r == (None, "v7"), (r, h2.picks))
h2._coro_overlay[0]["selected"] = False
check("… not when it is not selected (plain 6 px pick → nothing)",
      h2._cpr_tree_hit("B", 20, 9.0) is None)
h2._coro_overlay[0]["selected"] = True
check("… the overlay list is left as it was",
      [e["vid"] for e in h2._coro_overlay] == ["v7", "v8"])

# both viewers: 編集 also on the VR vessel menu
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (Path(__file__).resolve().parents[1] / "multi_dicomviewer/viewers"
           / f).read_text(encoding="utf-8")
    i = src.index('t("この血管を非表示")') - 900
    seg = src[i:i + 2400]
    check(f"{f}: the VR vessel menu offers 編集 (Edit) → _cpr_tree_edit",
          't("編集 (Edit)")' in seg and "_cpr_tree_edit(" in seg)


# ---- the tree tab: right-click ▸ 選択 / 選択を解除 ----------------------------
class FakeQMenu(FakeMenu):
    def addMenu(self, text):
        return FakeQMenu()

    def setEnabled(self, b):
        pass


class TW2:
    _menu = ctw.CoronaryTreeWindow._menu
    select_row = ctw.CoronaryTreeWindow.select_row
    select_vessel = ctw.CoronaryTreeWindow.select_vessel
    _set_current_quiet = ctw.CoronaryTreeWindow._set_current_quiet
    _scroll_to_visible = ctw.CoronaryTreeWindow._scroll_to_visible
    selected_vid = ctw.CoronaryTreeWindow.selected_vid
    _item_for_vid = ctw.CoronaryTreeWindow._item_for_vid
    editing_vid = ctw.CoronaryTreeWindow.editing_vid
    _edit_alive = staticmethod(ctw.CoronaryTreeWindow._edit_alive)
    edit_row = ctw.CoronaryTreeWindow.edit_row
    edit_end = ctw.CoronaryTreeWindow.edit_end
    can_edit_vid = ctw.CoronaryTreeWindow.can_edit_vid
    _tell = ctw.CoronaryTreeWindow._tell
    _EDIT_LOCK_MSG = ctw.CoronaryTreeWindow._EDIT_LOCK_MSG
    _EDIT_ONLY_SEL_MSG = ctw.CoronaryTreeWindow._EDIT_ONLY_SEL_MSG

    def __init__(self):
        self._tree_w = QTreeWidget()
        self._tree_w.setSelectionMode(
            QtW.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.items = {}
        for v in ("a1", "a2"):
            it = QTreeWidgetItem([v])
            it.setData(0, ctw._UID_ROLE, v)
            self._tree_w.addTopLevelItem(it)
            self.items[v] = it
        self.pushed = 0
        self.calls = []
        tw = self
        self._hint = QtW.QLabel()

        class _V:                                # the source viewer
            _coro_edit_vid = ""

            def _cpr_parked_target(self):        # the edited line is open
                return ("B", 0) if self._coro_edit_vid else None

            def _ct_mode_auto(self, mode):
                tw.calls.append(("mode", mode))

            def _cpr_save_and_exit(self):
                tw.calls.append(("save_exit", self._coro_edit_vid))
                self._coro_edit_vid = ""

        class _Sh:                               # the main window
            def coronary_resume_edit(self, vid):
                tw.calls.append(("resume", vid))
                tw.viewer._coro_edit_vid = vid
        self.viewer = _V()
        self._shell = _Sh()

        class _T:
            vessels = {"a1": type("V", (), {"ctrl_manual": None})(),
                       "a2": type("V", (), {"ctrl_manual": None})()}
        self._tree = _T()

    def _activate_item_ct(self, it):
        pass

    def _source_viewer(self):
        return self.viewer

    def _selected_vids(self):
        return [i.data(0, ctw._UID_ROLE) for i in self._tree_w.selectedItems()]

    def _on_selection(self):
        pass

    def _push_overlay(self):
        self.pushed += 1


ctw.QMenu = FakeQMenu
tw2 = TW2()
tw2._tree_w.itemAt = lambda pos: tw2.items["a2"]
FakeMenu.pick = t("選択")
tw2._menu(QPoint(0, 0))
texts = [a.text for a in FakeMenu.seen[-1]]
check("tree row right-click: 選択 / 選択を解除 at the top",
      texts[:2] == [t("選択"), t("選択を解除")], texts)
check("… 選択 → that row selected alone (orange on the image)",
      tw2.selected_vid() == "a2"
      and [i.text(0) for i in tw2._tree_w.selectedItems()] == ["a2"]
      and tw2.pushed >= 1)
FakeMenu.pick = None
tw2._menu(QPoint(0, 0))
check("… 選択 greyed on the row already selected; 選択を解除 enabled",
      not FakeMenu.seen[-1][0].enabled and FakeMenu.seen[-1][1].enabled)
FakeMenu.pick = t("選択を解除")
tw2._menu(QPoint(0, 0))
check("… 選択を解除 → nothing selected",
      tw2._tree_w.currentItem() is None and not tw2._tree_w.selectedItems())
FakeMenu.pick = None
tw2._menu(QPoint(0, 0))
check("… then 選択を解除 greyed", not FakeMenu.seen[-1][1].enabled)

# ---- (user 2026-11-30) 編集 / 編集終了 under 選択 / 選択を解除 -------------
texts = [a.text for a in FakeMenu.seen[-1]]
check("tree row right-click: 編集 / 編集終了 right under 選択 / 選択を解除",
      texts[:4] == [t("選択"), t("選択を解除"), t("編集"), t("編集終了")],
      texts)
check("… nothing being edited: 編集 enabled, 編集終了 greyed",
      FakeMenu.seen[-1][2].enabled and not FakeMenu.seen[-1][3].enabled)
FakeMenu.pick = t("編集")
tw2._menu(QPoint(0, 0))
check("… 編集 → the row selected, CoronaryTreeモード, its line resumed",
      tw2.calls == [("mode", "coronary"), ("resume", "a2")]
      and tw2.selected_vid() == "a2", tw2.calls)
FakeMenu.pick = None
tw2._menu(QPoint(0, 0))
check("… while it is edited: 編集 greyed on it, 編集終了 enabled",
      not FakeMenu.seen[-1][2].enabled and FakeMenu.seen[-1][3].enabled)
tw2._tree_w.itemAt = lambda pos: tw2.items["a1"]
tw2._menu(QPoint(0, 0))
check("… 編集 greyed on another row while one is edited (user 2026-12-01)",
      not FakeMenu.seen[-1][2].enabled)
FakeMenu.pick = t("編集終了")
tw2.calls.clear()
tw2._menu(QPoint(0, 0))
check("… 編集終了 → saved to its file and closed (Save&Exit)",
      tw2.calls == [("save_exit", "a2")] and tw2.editing_vid() == "",
      tw2.calls)
FakeMenu.pick = None

# ---- (user 2026-11-30) the vessel NAME double-clicked → exactly the
# right-click ▸ 編集 (no question asked) -------------------------------------
TW2._on_item_double_clicked = ctw.CoronaryTreeWindow._on_item_double_clicked
TW2.edit_row_dbl = ctw.CoronaryTreeWindow.edit_row_dbl
V = type(tw2.viewer)
V._cpr = None
asked = []


def _q(*a, **k):
    asked.append(a[2] if len(a) > 2 else "")
    return ctw.QMessageBox.StandardButton.No


ctw.QMessageBox.question = staticmethod(_q)
tw2.viewer._coro_edit_vid = ""
tw2.calls.clear()
tw2.select_row("a1")                         # (the double-click's 1st click)
tw2._on_item_double_clicked(tw2.items["a1"], ctw._C_NAME)
check("name double-click, nothing being edited: 編集 at once (no question)",
      tw2.calls == [("mode", "coronary"), ("resume", "a1")] and not asked
      and tw2.selected_vid() == "a1", (tw2.calls, asked))
tw2.calls.clear()
tw2._on_item_double_clicked(tw2.items["a1"], ctw._C_NAME)
check("… on the line already being edited: nothing redone (編集 greyed)",
      tw2.calls == [] and not asked, tw2.calls)
menu_calls = []
tw2.calls.clear()
tw2.edit_row("a2")                            # the right-click ▸ 編集
menu_calls = list(tw2.calls)
tw2.viewer._coro_edit_vid = "a1"
tw2.select_row("a1")
tw2.calls.clear()
tw2.select_row("a2")                         # (held: a1 is being edited)
tw2._on_item_double_clicked(tw2.items["a2"], ctw._C_NAME)
check("… another line being edited: not opened until that edit ends "
      "(user 2026-12-01), no question", tw2.calls == [] and not asked
      and tw2.editing_vid() == "a1" and tw2.selected_vid() == "a1",
      (tw2.calls, asked))
tw2.calls.clear()
tw2.viewer._coro_edit_vid = ""
tw2.viewer._cpr = {"src": "B"}               # a new line open, not saved
tw2.select_row("a1")
tw2._on_item_double_clicked(tw2.items["a1"], ctw._C_NAME)
check("… a short-axis open: the same as right-click ▸ 編集, no question",
      tw2.calls == [("mode", "coronary"), ("resume", "a1")] and not asked,
      (tw2.calls, asked))
tw2.calls.clear()
tw2.viewer._coro_edit_vid = ""
tw2.vesselSelected = type("S", (), {"emit": lambda self, x: None})()
tw2._on_item_double_clicked(tw2.items["a2"], ctw._C_ROLE)
check("double-click on another column (Role): no 編集",
      not any(c[0] == "resume" for c in tw2.calls), tw2.calls)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
