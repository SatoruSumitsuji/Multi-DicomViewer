# -*- coding: utf-8 -*-
"""6.1.0 info-tab reorganization (user 2026-12-02):
- left dock tabs Studies / LV/Coronary/Territory / CoronaryTree;
- the CoronaryTree tab = フォルダ更新 / 接続 / 全消去 / FixName / Open Folder
  over the vessel list (no 読込 / 読込み / ツリー表示 / 保存 / target rows);
  its Territory parts (領域色, targets, the table and results) are in the
  LV/Coronary/Territory tab;
- 背景心臓: hidden only after editing; while hidden only Zoom / Spin /
  Rotate / Move; back on leaving CoronaryTreeモード or starting an edit;
  never both the tree and the heart off;
- Territory Manage: delete selected / last / all + 元に戻す (names and the
  hidden state come back).
Real MainWindow, synthetic CT, fake HOME; dialogs patched.

    python tools/test_analysis_panel.py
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
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QFileDialog, QMessageBox,  # noqa: E402
                             QPushButton, QTabBar)

app = QApplication.instance() or QApplication([])
boxes = []
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, _n=nm, **k: boxes.append((_n, a[2] if len(a) > 2 else ""))
        or QMessageBox.StandardButton.No))
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: ("", ""))
QFileDialog.getOpenFileNames = staticmethod(lambda *a, **k: ([], ""))
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import make_test_data as mk  # noqa: E402
from multi_dicomviewer.core import bg_precompute as BG  # noqa: E402


class _FakePC:
    def __getattr__(self, _n):
        return lambda *a, **k: None


BG._PC = _FakePC()
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def wait(cond, ms=20000):
    for _ in range(ms // 50):
        if cond():
            return True
        QTest.qWait(50)
    return cond()


def dock_tabs():
    out = []
    for tb in m.findChildren(QTabBar):
        if tb.parent() is m:
            out.append([tb.tabText(i) for i in range(tb.count())])
    return out


D = os.path.join(HOME, "data")
mk.make_ct(D, slices=30, size=96)
m = MainWindow()
m.resize(1300, 850)
m.show()
app.processEvents()
ap = m._analysis_panel
check("a LV/Coronary/Territory tab next to Studies at start",
      any(tabs[:2] == [t("Studies"), t("LV/Coronary/Territory")]
          for tabs in dock_tabs()), dock_tabs())

m._load_paths([os.path.join(D, "ct")], m._panes[0])
check("(setup) CT shown",
      wait(lambda: m._active.shown_series_uid() is not None))
QTest.qWait(300)
v = m._active.current_viewer()
uid = m._active.shown_series_uid()
v._set_mode("3D")
QTest.qWait(300)
w = m._open_coronary_tree()
app.processEvents()
check("tab order Studies / LV/Coronary/Territory / Coronary Tree",
      any(tabs[:3] == [t("Studies"), t("LV/Coronary/Territory"),
                       t("Coronary Tree")] for tabs in dock_tabs()),
      dock_tabs())

# ---- the CoronaryTree tab: the vessel list and its own buttons only --------
texts = [b.text() for b in w.findChildren(QPushButton) if not b.isHidden()]
check("CoronaryTree tab: フォルダ更新 / 接続 / 全消去 / Open Folder",
      all(x in texts for x in (t("フォルダ更新"), t("接続"), t("全消去"),
                               t("Open Folder"))), texts)
check("… no 読込 / 読込み / 設定 / 最後の1つ削除 / 全削除 any more",
      not any(x in texts for x in (t("読込"), t("読込み"), t("設定"),
                                    t("最後の1つ削除"), t("全削除"))), texts)
check("… 接続 still outlined", "#e08a00" in w._connect_btn.styleSheet())


def inside(wid, anc):
    p = wid
    while p is not None:
        if p is anc:
            return True
        p = p.parentWidget()
    return False


check("Territory table / results / 領域色 / targets 表示 are in the new tab",
      all(inside(x, ap) and not inside(x, w) for x in
          (w._terr_lbl, w._targets_w, w._terr_out, w._terr_vis_btn,
           w._terr_alpha_combo, w._targets_vis_btn)))
check("the list's splitter: the list + the hint text",
      w._split.count() == 2 and w._split.indexOf(w._hint_area) == 1)

# ---- the tab follows the active CT -----------------------------------------
m.analysis_panel_refresh()
check("tab enabled for the active CT", ap._g_files.isEnabled()
      and ap._g_coro.isEnabled())
check("no tree yet: Coronary 保存 / ツリー表示 disabled",
      not ap._tree_save.isEnabled() and not ap._tree_btn.isEnabled())
w._use_uid(uid)
w._tree.add_root("rca", "RCA", "RCA", CenterLine.from_points(
    np.array([[0, 0, 0], [10, 0, 0], [20, 5, 0]], float), step_mm=0.5).points)
w._populate()
m.ct_tree_show(v, True)
QTest.qWait(200)
m.refresh_ct_mode_bars()
check("a tree: 保存 / ツリー表示 enabled, ツリー表示 checked",
      ap._tree_save.isEnabled() and ap._tree_btn.isEnabled()
      and ap._tree_btn.isChecked(),
      (ap._tree_save.isEnabled(), ap._tree_btn.isEnabled(),
       ap._tree_btn.isChecked()))
check("file row mirrors the bar's readout (corotree)",
      ap._file_rows["tree"][0].text() == v._ct_file_lbls["tree"].text()
      and ap._file_rows["tree"][0].text() != "")

# ---- 背景心臓 ---------------------------------------------------------------
check("標準モード: 背景心臓 cannot be hidden",
      v.coro_bg_set(True) is False and not v._coro_bg_view_only())
v._ct_switch_inplace("coronary")
QTest.qWait(200)
m.refresh_ct_mode_bars()
check("(setup) CoronaryTreeモード", v._ct_current_mode() == "coronary",
      v._ct_current_mode())
v._coro_edit_vid = "rca"
m.refresh_ct_mode_bars()
check("a line 編集中: 背景心臓 greyed, hiding refused",
      not ap._heart_btn.isEnabled() and v.coro_bg_set(True) is False)
v._coro_edit_vid = ""
v._set_tool("PAGING")
m.refresh_ct_mode_bars()
check("no edit: 背景心臓 can be switched", ap._heart_btn.isEnabled()
      and ap._heart_btn.isChecked())
ap._heart_btn.click()
app.processEvents()
check("背景心臓 off: the CT image hidden in panes A / B",
      v._coro_bg_view_only()
      and not v.pane["A"].actor.GetVisibility()
      and not v.pane["B"].actor.GetVisibility())
check("… Paging → Move (a view tool)", v._tool == "MOVE", v._tool)
v._set_tool("PAGING")
v._set_tool("WL")
check("… Paging / WL cannot be chosen", v._tool == "MOVE", v._tool)
v._set_tool("ZOOM")
ok_z = v._tool == "ZOOM"
v._set_tool("SPIN")
ok_s = v._tool == "SPIN"
v._set_tool("ROTATE")
check("… Zoom / Spin / Rotate can", ok_z and ok_s and v._tool == "ROTATE")
c0 = np.asarray(v._center, float).copy()
v._wheel("A", 120)
v._page_step(1)
check("… wheel / paging do nothing",
      np.allclose(np.asarray(v._center, float), c0))
check("… Measure / ColorMap / Undo / Redo / the CPR row greyed",
      not v._meas_btn.isEnabled() and not v._cmap_btn.isEnabled()
      and not v._undo_btn.isEnabled() and not v._cpr_wrap.isEnabled())
check("… Paging / WL tool buttons greyed",
      not v._tool_btns["PAGING"].isEnabled()
      and not v._tool_btns["WL"].isEnabled()
      and v._tool_btns["ZOOM"].isEnabled())
m.refresh_ct_mode_bars()
check("… ツリー表示 cannot be turned off (never both off)",
      not ap._tree_btn.isEnabled() and ap._tree_btn.isChecked())
v._refresh()
check("… stays hidden over a redraw", not v.pane["A"].actor.GetVisibility())

# leaving CoronaryTreeモード → the heart is back
v._ct_switch_inplace("standard")
QTest.qWait(200)
check("leaving CoronaryTreeモード: the heart back, controls back",
      not v._coro_bg_hidden and v.pane["A"].actor.GetVisibility()
      and v._meas_btn.isEnabled() and v._tool_btns["PAGING"].isEnabled())
v._ct_switch_inplace("coronary")
QTest.qWait(200)
check("(setup) hidden again", v.coro_bg_set(True) and v._coro_bg_view_only())
# an edit entry (Draw) → shown first (A案)
v._coronary_draw()
app.processEvents()
check("Draw while hidden: the heart shown first, then Draw",
      not v._coro_bg_hidden and v.pane["A"].actor.GetVisibility())
if getattr(v, "_coronary_mpr_pending", False):
    v._coronary_draw()                   # disarm
    app.processEvents()
v._draft = None
v._coronary_mpr_pending = False
# the tree list's 編集 (apply_cpr_data) while hidden → shown first (A案)
check("(setup) hidden again for 編集", v.coro_bg_set(True), v.coro_bg_busy())
ctr = np.asarray(v._center, float)
v.apply_cpr_data({"ctrl": [list(ctr + [-8, 0, 0]), list(ctr),
                           list(ctr + [8, 3, 0])]}, keep_view=True)
app.processEvents()
check("編集 from the tree list while hidden: the heart shown first",
      not v._coro_bg_hidden and v.pane["B"].actor.GetVisibility())
if v._cpr is not None:
    v._coronary_exit()
    app.processEvents()
# the tree off → the heart cannot be hidden
v._draft = None
v._coronary_mpr_pending = False
v._coro_edit_vid = ""
m.ct_tree_show(v, False)
QTest.qWait(100)
m.refresh_ct_mode_bars()
check("ツリー非表示: 背景心臓 cannot be hidden (greyed)",
      not ap._heart_btn.isEnabled() and v.coro_bg_set(True) is False,
      v.coro_bg_busy())
m.ct_tree_show(v, True)
QTest.qWait(100)

# ---- Territory Manage: delete + 元に戻す ------------------------------------
from multi_dicomviewer.ui.territory_manager import TerritoryManagerDialog  # noqa: E402

w._targets = [{"vid": "rca", "idx": 3, "ml": 1.0, "pct": 1.0,
               "hidden": True, "name": "A"},
              {"vid": "rca", "idx": 10, "ml": 2.0, "pct": 2.0,
               "hidden": False, "name": "B"}]
w._refresh_targets_table()
dlg = TerritoryManagerDialog(w, m)
dlg.refresh()
check("Manage: 元に戻す greyed before any delete",
      not dlg._undo_btn.isEnabled())
dlg._tbl.setCurrentCell(0, 1)
dlg._delete_selected()
check("delete selected → 1 left", [x["name"] for x in w._targets] == ["B"])
check("… 元に戻す enabled", dlg._undo_btn.isEnabled())
dlg._undo()
check("元に戻す: both back, name and hidden state too",
      [(x["name"], x["hidden"]) for x in w._targets]
      == [("A", True), ("B", False)], w._targets)
dlg._delete_last()
check("delete last → A left", [x["name"] for x in w._targets] == ["A"])
dlg._delete_all()
check("delete all → none", w._targets == [])
dlg._undo()
check("元に戻す after delete all → A back",
      [x["name"] for x in w._targets] == ["A"])
dlg._undo()
check("元に戻す again → A and B back",
      [x["name"] for x in w._targets] == ["A", "B"]
      and not dlg._undo_btn.isEnabled())
dlg.close()

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
