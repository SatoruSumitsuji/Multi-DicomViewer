"""CPR line right-click on the Coronary Tree lines + Coronary Tree tab tweaks.

* Every tree CPR line (overlay line, or a CPR line of this session that is not
  the one being edited) gets the SAME short menu — 編集 (Edit) / この血管名 / 全血管名 —
  with Measure on or off; 編集 opens the full edit menu (a tree vessel is
  resumed first). The line being edited and ordinary measures keep their menus.
* The edit menu: no Auto-Trace / lumen snap; no Hide on CPR lines; Save split
  into 上書き保存 (Save) and 名前を付けて保存….
* Results hidden by Next (Hide All Result) are not picked any more.
* Coronary Tree tab: Vessel column = DetailName; FixName header "+" copies the
  selected FixName to every vessel (after a confirm).
Fake hosts, menus and dialogs patched (nothing pops up). The viewer methods are
lifted from the viewer SOURCE with ast (no VTK / pygfx DLL has to load).
"""
import ast
import os
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_FAKE_HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = _FAKE_HOME
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:                                   # noqa: BLE001
    pass

import PyQt6.QtWidgets as QtW  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402

app = QApplication.instance() or QApplication([])
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


_VDIR = Path(__file__).resolve().parents[1] / "multi_dicomviewer" / "viewers"
_SRC = {f: (_VDIR / f).read_text(encoding="utf-8")
        for f in ("ct_viewer.py", "ct_viewer_pygfx.py")}


def _func_src(fname, name):
    for node in ast.walk(ast.parse(_SRC[fname])):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return textwrap.dedent(ast.get_source_segment(_SRC[fname], node))
    raise KeyError(name)


# ---------------------------------------------------------------- fake menu
class FakeAct:
    def __init__(self, text):
        self.text = text
        self.enabled = True

    def setEnabled(self, b):
        self.enabled = bool(b)

    def setVisible(self, _b):
        pass

    def isSeparator(self):
        return False

    def setText(self, s):                # (CPR line menu, user 2026-12-19)
        self.text = s

    def setToolTip(self, _s):
        pass

    def setCheckable(self, _b):          # (この血管名 / 全血管名, 12-21)
        pass

    def setChecked(self, b):
        self.checked = bool(b)

    def setData(self, _d):               # (途中点の追加 on a point, 12-20)
        pass

    def menu(self):
        return None

    def setCheckable(self, _b):
        pass

    def setChecked(self, _b):
        pass

    def setIcon(self, _i):
        pass

    def isChecked(self):
        return False


class FakeMenu:
    pick = None                     # label (prefix) to choose
    seen = []

    def __init__(self, *_a):
        self.items = []

    def addAction(self, text):
        # (an action put back: the CPR line menu laid out, 12-19)
        a = text if isinstance(text, FakeAct) else FakeAct(text)
        self.items.append(a)
        return a

    def addMenu(self, text):
        self.items.append(FakeAct(text))      # submenu title (never chosen)
        return FakeMenu()

    def addSeparator(self):
        pass

    # (the CPR line menu is re-ordered: _cpr_menu_order, user 2026-12-05)
    def actions(self):
        return list(self.items)

    def removeAction(self, a):
        self.items.remove(a)

    def insertAction(self, before, a):
        self.items.insert(self.items.index(before), a)

    def exec(self, *_a):
        FakeMenu.seen.append([a.text for a in self.items])
        for a in self.items:
            if FakeMenu.pick and a.text == FakeMenu.pick:
                return a
        return None


class _Canvas:
    def mapToGlobal(self, p):
        return p

    def mapFromGlobal(self, p):
        return p


class _Pane:
    canvas = _Canvas()


# ---------------------------------------------------------------- host
def _poly(**kw):
    m = {"type": "polyline", "pts": [(0, 0), (5, 0), (9, 0)],
         "pts3d": [(0, 0, 0), (5, 0, 0), (9, 0, 0)], "id": 1}
    m.update(kw)
    return m


class Host(CPRMixin):
    def __init__(self):
        self._mode = "3D"
        self._draft = None
        self._cpr = None
        self._cpr_parked = None
        self._lv = None
        self._coronary_mode = True
        self._vr_on = {}
        self._coro_names = set()
        self._measures = {"A": [], "B": []}
        self.pane = {"A": _Pane(), "B": _Pane()}
        self.hit_mi = None          # what _pick_measure returns
        self.hit_vid = None         # what _coronary_pick returns
        self.calls = []
        self._coro_resume_cb = self._resume

    def window(self):
        return None

    def _pick_handle(self, which, sx, sy):
        return None

    def _pick_measure(self, which, sx, sy):
        return self.hit_mi

    def _coronary_pick(self, which, sx, sy):
        return self.hit_vid

    def _redraw_geom(self, k):
        pass

    def _outline_right(self, which, mi, sx, sy):
        self.calls.append(("outline", which, mi))

    def _resume(self, vid):
        # like main_window.coronary_resume_edit → apply_cpr_data: the vessel
        # becomes the live (short-axis source) line on pane B
        self.calls.append(("resume", vid))
        self._measures["B"].append(_poly(_cpr_src=True, id=99))
        self._cpr = {"src": "B", "src_mi": len(self._measures["B"]) - 1}


QtW.QMenu = FakeMenu                                 # mixin imports it inline

h = Host()
check("nothing under the cursor → normal flow", h._cpr_tree_hit("B", 1, 1) is None)
h.hit_vid = "v7"
check("overlay line only → short menu (None, vid)",
      h._cpr_tree_hit("B", 1, 1) == (None, "v7"))
h._measures["B"] = [_poly(_cpr_saved="x.cpr.json")]
h.hit_mi, h.hit_vid = 0, None
check("saved CPR line of this session → short menu (0, None)",
      h._cpr_tree_hit("B", 1, 1) == (0, None))
h._measures["B"] = [_poly()]
check("ordinary polyline → its own menu", h._cpr_tree_hit("B", 1, 1) is None)
h._measures["B"] = [_poly(_cpr_src=True)]
h._cpr = {"src": "B", "src_mi": 0}
check("the line being edited → its own (full) menu",
      h._cpr_tree_hit("B", 1, 1) is None)
h._cpr = None
h._draft = {"pane": "B", "type": "polyline", "pts": []}
check("a trace being drawn → right-click finishes it (normal flow)",
      h._cpr_tree_hit("B", 1, 1) is None)
h._draft = None
h._vr_on = {"B": True}
check("VR pane → its own routing", h._cpr_tree_hit("B", 1, 1) is None)
h._vr_on = {}
h._mode = "2D"
check("2-D → normal flow", h._cpr_tree_hit("B", 1, 1) is None)

# ---- the short menu
h = Host()
FakeMenu.seen, FakeMenu.pick = [], None
h._cpr_tree_menu("B", 3, 4, None, "v7")
items = FakeMenu.seen[-1]
NAMES = [t("この血管名"), t("全血管名")]
check("short menu = 編集 + この血管名 / 全血管名 (nothing else)",
      items == [t("編集 (Edit)")] + NAMES, f"{items}")
FakeMenu.pick = t("この血管名")
h._cpr_tree_menu("B", 3, 4, None, "v7")
check("この血管名 → name shown", h._coro_names == {"v7"})
h._coro_overlay = [{"vid": "v7"}, {"vid": "v8"}, {"vid": "v9"}]
FakeMenu.pick = t("全血管名")
h._cpr_tree_menu("B", 3, 4, None, "v7")
check("全血管名 → every line's name shown",
      h._coro_names == {"v7", "v8", "v9"}, h._coro_names)
h._cpr_tree_menu("B", 3, 4, None, "v8")
check("全血管名 again (all shown) → all hidden", h._coro_names == set(),
      h._coro_names)
h._coro_overlay = None
FakeMenu.pick = t("編集 (Edit)")
h._cpr_tree_menu("B", 3, 4, None, "v7")
check("編集 on a tree vessel → resumed, then the full menu on the live line",
      h.calls == [("resume", "v7"), ("outline", "B", 0)], f"{h.calls}")
h = Host()
h._measures["A"] = [_poly(_cpr_saved=True)]
FakeMenu.pick = t("編集 (Edit)")
h._cpr_tree_menu("A", 3, 4, 0, None)
check("編集 on a session CPR line → the full menu on it",
      h.calls == [("outline", "A", 0)], f"{h.calls}")

# ---------------------------------------------------------------- full menu
# The REAL _outline_right / _handle_right of both viewers on a fake host.
from multi_dicomviewer.ui.measure_style_menu import (  # noqa: E402
    add_color_submenu, add_transparency_submenu)

for fname in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    nm = "VTK" if fname == "ct_viewer.py" else "pygfx"
    from PyQt6.QtGui import QColor, QIcon, QPixmap
    ns = {"np": np, "t": t, "QMenu": FakeMenu, "QColor": QColor,
          "QIcon": QIcon, "QPixmap": QPixmap, "QPoint": lambda *a: a,
          "QtPoint": lambda *a: a, "add_color_submenu": add_color_submenu,
          "add_transparency_submenu": add_transparency_submenu,
          "QTimer": type("QT", (), {"singleShot": staticmethod(lambda *a: None)})}
    for fn in ("_outline_right", "_handle_right", "_nearest_vertex"):
        exec(compile(_func_src(fname, fn), fname, "exec"), ns)

    class VHost(Host):
        _outline_right = ns["_outline_right"]
        _handle_right = ns["_handle_right"]
        _nearest_vertex = ns["_nearest_vertex"]

        def _disp_to_world(self, w, sx, sy):
            return float(sx), float(sy)

        def _meas_pane_snap(self, w):
            return []

        def _meas_record(self, w, b):
            pass

        def _redraw_meas(self, w):
            pass

        def _recompute_compares(self, w):
            pass

        def _redraw_compare(self, w):
            pass

        def _reset_pointer_state(self):
            pass

        def _cpr_ensure_built(self, tgt=None):
            self.calls.append(("built", tgt))
            return True

        def _cpr_register_to_tree(self, save_as=False, rearm=True):
            self.calls.append(("save", save_as, rearm))
            return True

    v = VHost()
    v._measures["B"] = [_poly(_cpr_saved=True), _poly(id=2)]
    FakeMenu.seen, FakeMenu.pick = [], None
    v._outline_right("B", 0, 1, 1)
    cpr_items = FakeMenu.seen[-1]
    v._outline_right("B", 1, 1, 1)
    plain_items = FakeMenu.seen[-1]
    v._handle_right("B", (0, 2), 1, 1)
    handle_items = FakeMenu.seen[-1]
    for lbl in ("端点の追加(Auto)", "端点の追加(Manual)", "途中点の追加",
                "Change Color",
                "Copy (Ctrl+V to paste)", "CPR線を削除"):
        check(f"{nm}: CPR edit menu keeps {lbl}", t(lbl) in cpr_items)
    check(f"{nm}: CPR edit menu keeps Create/ReCalc short-axis",
          t("CPR線短軸再計算") in cpr_items
          or t("この線で短軸CPRを作成 (Coronary)") in cpr_items, f"{cpr_items}")
    for lbl in ("Auto-Trace", "Snap trace to lumen", "Auto-snap to lumen", "Hide"):
        check(f"{nm}: CPR edit menu has no {lbl}", t(lbl) not in cpr_items)
    check(f"{nm}: Save split into 上書き保存 (Save) + 名前を付けて保存…",
          t("上書き保存 (Save)") in cpr_items and t("名前を付けて保存…") in cpr_items)
    check(f"{nm}: CPR vertex menu has no Hide", t("Hide") not in handle_items)
    check(f"{nm}: ordinary polyline keeps Hide", t("Hide") in plain_items)
    v.calls = []
    FakeMenu.pick = t("上書き保存 (Save)")
    v._outline_right("B", 0, 1, 1)
    check(f"{nm}: 上書き保存 → save without dialog (Next-style), no re-arm",
          v.calls == [("built", ("B", 0)), ("save", False, False)], f"{v.calls}")
    v.calls = []
    FakeMenu.pick = t("名前を付けて保存…")
    v._outline_right("B", 0, 1, 1)
    check(f"{nm}: 名前を付けて保存… → Save As dialog",
          v.calls == [("built", ("B", 0)), ("save", True, True)], f"{v.calls}")

    # source checks: routing + Next-hidden results not pickable
    src = _SRC[fname]
    i_tree = src.find("_cpr_tree_hit(")
    i_meas = src.find("_measure_right(", src.find("Right-click priority"))
    check(f"{nm}: tree-line menu is checked before the measure menu",
          0 < i_tree < i_meas)
    check(f"{nm}: _pick_measure skips results hidden by Next",
          "_bulk_hidden" in _func_src(fname, "_pick_measure"))
    check(f"{nm}: _pick_handle skips results hidden by Next",
          "_bulk_hidden" in _func_src(fname, "_pick_handle"))
check("VTK overlay right-click uses the short menu",
      "_cpr_tree_menu(" in _func_src("ct_viewer.py", "_coronary_right"))
check("pygfx overlay right-click uses the short menu",
      "_cpr_tree_menu(" in _func_src("ct_viewer_pygfx.py", "_coronary_menu"))
# Mac = Windows: MPR line menu without ここにターゲット設定; the VR pane's vessel
# menu = ここにターゲット設定 / この血管を非表示 (the REAL pygfx methods).
check("pygfx: MPR tree-line menu has no target item",
      "with_target=True" not in _SRC["ct_viewer_pygfx.py"])
ns = {"np": np, "t": t, "QMenu": FakeMenu, "QPoint": lambda *a: a}
for fn in ("_coronary_menu", "_vr_vessel_menu"):
    exec(compile(_func_src("ct_viewer_pygfx.py", fn), "pygfx", "exec"), ns)


class MacHost(Host):
    _coronary_menu = ns["_coronary_menu"]
    _vr_vessel_menu = ns["_vr_vessel_menu"]

    def __init__(self):
        super().__init__()
        self._coro_target_cb = lambda v, i: self.calls.append(("target", v, i))
        self._coro_vessel_hide_cb = lambda v: self.calls.append(("hide", v))

    def _reset_pointer_state(self):
        pass

    def _coronary_pick_sample_vr(self, which, sx, sy):
        return "v3", 17


mh = MacHost()
FakeMenu.seen, FakeMenu.pick = [], None
mh._coronary_menu("B", "v3", 1, 1)
check("pygfx: MPR overlay line → 編集 / この血管名 / 全血管名 only",
      FakeMenu.seen[-1] == [t("編集 (Edit)"), t("この血管名"), t("全血管名")],
      f"{FakeMenu.seen[-1]}")
mh._vr_on = {"A": True}
mh._coronary_menu("A", "v3", 1, 1)
check("pygfx: VR vessel → ここにターゲット設定 / 編集 / この血管を非表示 "
      "(Windows; 編集 user 2026-11-29)",
      FakeMenu.seen[-1] == [t("ここにターゲット設定"), t("編集 (Edit)"),
                            t("この血管を非表示")],
      f"{FakeMenu.seen[-1]}")
FakeMenu.pick = t("ここにターゲット設定")
mh._coronary_menu("A", "v3", 1, 1)
FakeMenu.pick = t("この血管を非表示")
mh._coronary_menu("A", "v3", 1, 1)
check("pygfx: VR target set at the clicked sample / vessel hidden",
      mh.calls == [("target", "v3", 17), ("hide", "v3")], f"{mh.calls}")
check("pygfx: set_coronary_vessel_hide_cb exists (main window wires it)",
      "def set_coronary_vessel_hide_cb" in _SRC["ct_viewer_pygfx.py"])
check("VTK: list-selected vessel drawn orange 1.5x",
      "_CORO_SEL_RGB" in _SRC["ct_viewer.py"]
      and "CORO_LINE_W * 1.5" in _SRC["ct_viewer.py"])   # (2027-01-02)
check("pygfx: list-selected vessel drawn orange 1.5x",
      "rgb = _CORO_SEL_RGB" in _SRC["ct_viewer_pygfx.py"]
      and "wk = 1.5 if sel" in _SRC["ct_viewer_pygfx.py"]
      and "wk * CORO_LINE_W" in _SRC["ct_viewer_pygfx.py"])   # (2027-01-02)

# ---------------------------------------------------------------- tree tab
from PyQt6.QtCore import QPoint  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QTreeWidget  # noqa: E402

from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402


class V:
    def __init__(self, name, det="", fix=""):
        self.name, self.detail_name, self.fix_name = name, det, fix


W = ctw.CoronaryTreeWindow
check("Vessel column = the name without FixName",
      W._display_name(V("LAD7@030", "LAD7")) == "LAD7")
check("Vessel column = name until renamed",
      W._display_name(V("14")) == "14")


import json as _json  # noqa: E402

from multi_dicomviewer.core.coronary_territory import CoronaryTree  # noqa: E402


class FakeTree:
    def __init__(self, fix=""):
        self.vessels = {"a": V("01"), "b": V("02", "LAD7"),
                        "c": V("RCA@030", "RCA", "@030")}
        self.fix_name = fix


class TW:
    """The dock's naming methods on a fake (no SnapDock)."""
    _display_name = staticmethod(W._display_name)
    _read_cpr = staticmethod(W._read_cpr)
    _write_cpr = staticmethod(W._write_cpr)
    _tree_fix = W._tree_fix
    _rename_base = W._rename_base
    _rename_plan_raw = W._rename_plan_raw
    _batch_rename = W._batch_rename
    _batch_rename_files = W._batch_rename_files
    _emit_renamed = W._emit_renamed
    _rename = W._rename
    _rename_commit = W._rename_commit
    _name_owner = W._name_owner                  # one name per line (12-21)
    _retarget_viewer_path = W._retarget_viewer_path

    def _populate(self):
        pass

    def _source_viewer(self):
        return None

    def _refresh_rename_btn(self):
        pass

    def __init__(self, folder, fix=""):
        self._tree = FakeTree(fix)
        self._last_path = None
        self.b = {"paths": {}}
        for vid, v in self._tree.vessels.items():
            path = os.path.join(folder, v.name + ".cpr.json")
            with open(path, "w", encoding="utf-8") as f:
                _json.dump({"ctrl": [[0, 0, 0], [1, 1, 1]]}, f)
            self.b["paths"][vid] = path
        self.synced, self.warned = [], []
        self.treeChanged = type("S", (), {"emit": lambda *_a: None})()
        self._hint = type("H", (), {"setText": lambda *_a: None})()

    def _bundle(self):
        return self.b

    def _populate(self):
        pass

    def _push_overlay(self):
        pass

    def _warn(self, m):
        self.warned.append(m)

    def _resync_from_folder(self, folder=None):
        self.synced.append(folder)


check("no DetailName / FixName columns any more",
      ctw._N_COLS == 6 and not hasattr(ctw, "_C_AUTO")
      and not hasattr(ctw, "_C_DETAIL")
      and not hasattr(ctw, "_C_FIX") and ctw._XHeader.PLUS_COLS == ())
check("no per-line FixName actions left",
      not hasattr(W, "_fix_name_copy_all") and not hasattr(W, "_set_fix_name_bulk"))

real_q = QMessageBox.question
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
try:
    tmp = tempfile.mkdtemp(prefix="mdv_cpr_")
    w = TW(tmp)
    check("an older tree's per-line FixName is adopted as the tree's",
          w._tree_fix() == "@030" and w._tree.fix_name == "@030")
    check("a name already ending with the FixName is not doubled",
          w._rename_base(w._tree.vessels["c"], "@030") == "RCA")
    plan = {vid: new for vid, _b, new, _p in w._rename_plan_raw()}
    check("plan: <vessel name> + FixName (the renamed 02 = LAD7)",
          plan == {"a": "01@030", "b": "LAD7@030"}, str(plan))
    w._batch_rename()
    files = sorted(os.listdir(tmp))
    check("files renamed to <name> + FixName",
          files == ["01@030.cpr.json", "LAD7@030.cpr.json",
                    "RCA@030.cpr.json"], str(files))
    v = w._tree.vessels["b"]
    d = _json.load(open(os.path.join(tmp, "LAD7@030.cpr.json"), encoding="utf-8"))
    check("vessel: name = file name, list text = the name without FixName",
          v.name == "LAD7@030" and W._display_name(v) == "LAD7"
          and d.get("detail_name") == "LAD7" and d.get("fix_name") == "@030")
    check("Folder sync run on the folder", w.synced == [tmp])
    check("nothing left to rename", w._rename_plan_raw() == [])
    w._tree.fix_name = "@031"
    w._batch_rename()
    check("a new tree FixName renames every file again (not doubled)",
          sorted(os.listdir(tmp)) == ["01@031.cpr.json", "LAD7@031.cpr.json",
                                      "RCA@031.cpr.json"],
          str(sorted(os.listdir(tmp))))
finally:
    QMessageBox.question = real_q

tr = CoronaryTree()
tr.fix_name = "@030"
check("the tree FixName is saved in the .corotree.json",
      tr.to_json().get("fix_name") == "@030"
      and CoronaryTree.from_json(tr.to_json()).fix_name == "@030")
old = {"vessels": [{"vid": "x", "name": "a", "points": [[0, 0, 0], [1, 0, 0]],
                    "fix_name": "@9"}]}
check("an older .corotree.json: the FixName from its lines",
      CoronaryTree.from_json(old).fix_name == "@9")

# 名前を変更 renames that one line's file at once (B案), no preview / Folder sync.


class FakeViewer:
    def __init__(self):
        self._cpr_last_path = None
        self._measures = {"A": [], "B": []}


real_in = ctw.QInputDialog.getText
real_q = QMessageBox.question
asked = []
QMessageBox.question = staticmethod(
    lambda *a, **k: asked.append(1) or QMessageBox.StandardButton.Yes)
try:
    tmp = tempfile.mkdtemp(prefix="mdv_cpr1_")
    w = TW(tmp, fix="@030")
    for vid in ("a", "b"):                     # names already <name>+FixName
        v = w._tree.vessels[vid]
        nm = W._display_name(v) + "@030"
        np_ = os.path.join(tmp, nm + ".cpr.json")
        os.replace(w.b["paths"][vid], np_)
        w.b["paths"][vid] = np_
        v.name, v.detail_name = nm, W._display_name(v)
    fv = FakeViewer()
    old = w.b["paths"]["a"]
    fv._cpr_last_path = old
    fv._measures["B"].append({"_cpr_file": old})
    w._source_viewer = lambda: fv
    w._refresh_rename_btn = lambda: None
    w._write_to = lambda *_a: None
    w.selected_vid = lambda: "a"
    w._rename_commit("a", "LAD6")              # typed in place + Enter
    app.processEvents()
    files = sorted(os.listdir(tmp))
    check("rename → that line's file renamed at once (<name> + FixName)",
          "LAD6@030.cpr.json" in files and "01@030.cpr.json" not in files
          and "LAD7@030.cpr.json" in files, str(files))
    check("… without a preview and without Folder sync",
          not asked and w.synced == [])
    va = w._tree.vessels["a"]
    newp = os.path.join(tmp, "LAD6@030.cpr.json")
    check("… vessel / path updated, name written into the file",
          va.name == "LAD6@030" and W._display_name(va) == "LAD6"
          and w.b["paths"]["a"] == newp
          and _json.load(open(newp, encoding="utf-8")).get("detail_name") == "LAD6")
    check("… the viewer's Overwrite / Next target follows the new file",
          fv._cpr_last_path == newp and fv._measures["B"][0]["_cpr_file"] == newp)
    w._rename_commit("a", "LAD7")
    app.processEvents()
    check("a clash with another line's name: file kept, user told",
          os.path.exists(newp) and w.warned, str(w.warned))
finally:
    ctw.QInputDialog.getText = real_in
    QMessageBox.question = real_q

# 名前を変更 = the Vessel cell of the selected row is edited IN PLACE (no
# separate window; user 2026-11-19) on the real dock
from PyQt6.QtWidgets import QLineEdit  # noqa: E402
from PyQt6.QtCore import Qt as _Qt  # noqa: E402
from multi_dicomviewer.core.centerline import CenterLine as _CL  # noqa: E402
ctw.QInputDialog.getText = staticmethod(
    lambda *a, **k: (_ for _ in ()).throw(AssertionError("dialog opened")))
dk = W(None)
dk._use_uid("rename-uid")
dk.resize(500, 400)
dk.show()
_b = dk._bundle()
_b["tree"].add_root("x", "01", "LAD",
                    _CL.from_points([[0, 0, 0], [0, 0, 20]], step_mm=0.5).points)
dk._populate()
app.processEvents()
_it = dk._tree_w.topLevelItem(0)
while _it is not None and _it.data(0, ctw._UID_ROLE) != "x":
    _it = (_it.child(0) if _it.childCount() else None)
dk._tree_w.setCurrentItem(_it)
_seen = []
dk._batch_rename = lambda *a, **k: _seen.append(k.get("only"))
dk._rename()
app.processEvents()
ed_ = dk._tree_w.findChild(QLineEdit)
check("rename: an editor opens in the row itself (no dialog)",
      ed_ is not None and ed_.isVisible()
      and ed_.text() == W._display_name(_b["tree"].vessels["x"]),
      ed_.text() if ed_ else None)
if ed_ is not None:
    ed_.setText("LAD9")
    from PyQt6.QtTest import QTest
    QTest.keyClick(ed_, _Qt.Key.Key_Return)
for _ in range(5):
    app.processEvents()
check("rename: Enter → the vessel renamed, its file follows",
      W._display_name(_b["tree"].vessels["x"]) == "LAD9"
      and _seen == [{"x"}], (_b["tree"].vessels["x"].name, _seen))
_it2 = None
for _i in range(dk._tree_w.topLevelItemCount()):
    _t = dk._tree_w.topLevelItem(_i)
    stack = [_t]
    while stack:
        _n = stack.pop()
        if _n.data(0, ctw._UID_ROLE) == "x":
            _it2 = _n
        stack.extend(_n.child(j) for j in range(_n.childCount()))
check("rename: afterwards the row is not editable (double-click = old use)",
      _it2 is not None
      and not (_it2.flags() & _Qt.ItemFlag.ItemIsEditable)
      and dk._col_delegate.edit_vid == "")
dk._rename()
app.processEvents()
ed_ = dk._tree_w.findChild(QLineEdit)
if ed_ is not None and ed_.isVisible():
    ed_.setText("ZZZ")
    QTest.keyClick(ed_, _Qt.Key.Key_Escape)
for _ in range(5):
    app.processEvents()
check("rename: Esc → name unchanged",
      W._display_name(_b["tree"].vessels["x"]) == "LAD9")
ctw.QInputDialog.getText = real_in
# Open Folder (right of FixName): the listed lines' .cpr.json folder
from PyQt6.QtGui import QDesktopServices  # noqa: E402
_opened = []
_real_open = QDesktopServices.openUrl
QDesktopServices.openUrl = staticmethod(lambda u: _opened.append(u.toLocalFile()))
_fold = tempfile.mkdtemp(prefix="mdv_of_")
_b["paths"]["x"] = os.path.join(_fold, "LAD9.cpr.json")
open(_b["paths"]["x"], "w").write("{}")
dk._tree_w.setCurrentItem(_it2)
dk._open_folder_btn.click()
_warned = []
dk._warn = lambda m: _warned.append(m)
_b["paths"].clear()
_b["last_path"] = None
dk._open_folder_btn.click()
QDesktopServices.openUrl = _real_open
check("Open Folder: next to FixName, opens the folder of the line files",
      dk._open_folder_btn.parentWidget() is dk._fix_edit.parentWidget()
      and len(_opened) == 1
      and os.path.normcase(os.path.normpath(_opened[0]))
      == os.path.normcase(os.path.normpath(_fold)), _opened)
check("Open Folder: no file yet → told, nothing opened",
      len(_opened) == 1 and len(_warned) == 1, _warned)
# 除外・Excl. column (right of Role, left of Branches): a checked line is
# left out of the Territory (user 2026-11-19)
import json as _json  # noqa: E402
from multi_dicomviewer.core import coronary_territory as _ct  # noqa: E402
check("Excl. column sits right of Role, left of Branches",
      ctw._C_ROLE + 1 == ctw._C_EXCL == ctw._C_BR - 1
      and dk._tree_w.headerItem().text(ctw._C_EXCL) == t("除外・Excl."),
      dk._tree_w.headerItem().text(ctw._C_EXCL))
_xp = os.path.join(_fold, "LAD9.cpr.json")
open(_xp, "w").write(_json.dumps({"ctrl": [[0, 0, 0], [0, 0, 20]]}))
_b["paths"]["x"] = _xp
dk._populate()
_it3 = dk._item_for_vid("x")
_tc = []
dk.treeChanged.connect(lambda: _tc.append(1))
_it3.setCheckState(ctw._C_EXCL, _Qt.CheckState.Checked)
app.processEvents()
check("Excl. checked → the line is excluded, its .cpr.json records it, "
      "the Territory is re-assigned",
      _b["tree"].vessels["x"].excluded
      and _json.load(open(_xp)).get("territory_excluded") is True
      and _tc, (_b["tree"].vessels["x"].excluded, _json.load(open(_xp))))
check("Excl. survives the list rebuild",
      dk._item_for_vid("x").checkState(ctw._C_EXCL) == _Qt.CheckState.Checked)
dk._item_for_vid("x").setCheckState(ctw._C_EXCL, _Qt.CheckState.Unchecked)
app.processEvents()
check("Excl. unchecked → back in, the key removed from the file",
      not _b["tree"].vessels["x"].excluded
      and "territory_excluded" not in _json.load(open(_xp)))
# core: an excluded line gets no voxels; the nearest other line takes them
_tr = _ct.CoronaryTree()
_tr.add_root("lm", "LM", "LM", [[0, 0, 0], [0, 0, 10]])
_tr.add_root("lad", "LAD", "LAD", [[10, 0, 0], [10, 0, 10]])
_vox = np.array([[1.0, 0, 5], [9.0, 0, 5]])
_a0 = _tr.assign(_vox)
_tr.vessels["lm"].excluded = True
_a1 = _tr.assign(_vox)
check("core: an excluded line takes no voxels (they go to the next line)",
      [_a0["code_to_vid"][c] for c in _a0["code"]] == ["lm", "lad"]
      and [_a1["code_to_vid"][c] for c in _a1["code"]] == ["lad", "lad"])
_rt = _ct.CoronaryTree.from_json(_tr.to_json())
check("core: Excl. saved in / loaded from .corotree.json",
      _rt.vessels["lm"].excluded and not _rt.vessels["lad"].excluded)
# CPR row: フォルダ更新 / 一括自動延長 / 接続 / 全消去 (user 2026-12-02,
# 6.1.0: 読込 = drag & drop; 全消去 moved up from the removed ツリー row;
# 一括自動延長 added 2026-12-03)
from PyQt6.QtWidgets import QLabel as _QL, QPushButton as _QPB  # noqa: E402
_cpr_lbl = next(w_ for w_ in dk.findChildren(_QL) if w_.text() == t("CPR："))
_lay = None
for _l in dk.widget().layout().children():
    if any(_l.itemAt(i).widget() is _cpr_lbl for i in range(_l.count())):
        _lay = _l
_texts = [_l_.widget().text() for _l_ in
          (_lay.itemAt(i) for i in range(_lay.count()))
          if isinstance(_l_.widget(), _QPB)] if _lay else None
# 全表示 / 全非表示 between 保存 and 全消去 (user 2026-12-19)
check("CPR row: Folder / Batch auto-extend / Connect / Save / Show All / "
      "Hide All / Clear All",
      _texts == [t("フォルダ更新"), t("一括自動延長"), t("接続"), t("保存"),
                 t("全表示"), t("全非表示"), t("全消去")], _texts)
# the list's right-click 削除 takes the whole Ctrl / Shift selection
_b["tree"].add_root("y", "02", "LCX",
                    _CL.from_points([[5, 0, 0], [5, 0, 20]], step_mm=0.5).points)
_b["tree"].add_root("z", "03", "RCA",
                    _CL.from_points([[9, 0, 0], [9, 0, 20]], step_mm=0.5).points)
dk._populate()
dk._tree_w.clearSelection()
dk._item_for_vid("y").setSelected(True)
dk._item_for_vid("z").setSelected(True)
_real_q = QMessageBox.question
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
dk._ask_delete_mode = lambda *a, **k: "list"     # 「リストから消去」
_mtext = (Path(ctw.__file__).read_text(encoding="utf-8"))
check("right-click 削除 → every selected line (the old 消去 job)",
      "elif chosen is a_del:" in _mtext
      and "self._delete_selected()" in
      _mtext[_mtext.index("elif chosen is a_del:"):][:300])
dk._delete_selected()
QMessageBox.question = _real_q
check("…both selected lines removed, the others kept",
      "y" not in _b["tree"].vessels and "z" not in _b["tree"].vessels
      and "x" in _b["tree"].vessels, list(_b["tree"].vessels))
dk.hide()
_ = QPoint

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
