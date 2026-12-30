# -*- coding: utf-8 -*-
"""Two CPR-edit fixes (user 2026-12-30):

(1) 「元ファイルごと削除」 in the Coronary Tree of the line being edited:
    the line is gone from the image at once (its short axis closed,
    nothing saved) — it stayed until Save… did it; 「リストから消去」
    leaves the image as it was; another line deleted: nothing happens.
(2) ManualTrack / 端点の追加(Manual): a right-click on the pane confirms
    the line being set — before the menu of a tree line under the cursor
    (the line being extended is under it at its end), which answered so
    only Save… confirmed. No line being set: the menus as before.

Real VTK CTViewer (else pygfx); fake HOME; no dialogs or menus.

    python tools/test_cpr_delete_rclick.py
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
from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMenu.exec = lambda *a, **k: None                # never a real menu
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
try:
    from multi_dicomviewer.viewers import ct_viewer as ctv
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv
    VTK = False

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((60, 80, 80), -80, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="dr-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "dr")
v._set_mode("3D")
v.show()
app.processEvents()
v._coronary_mode = True
v._meas_on = True
v.window = lambda: v
line = [[8.0, 20.0, 15.0], [14.0, 20.0, 15.0], [20.0, 20.0, 15.0],
        [26.0, 20.0, 15.0], [32.0, 20.0, 15.0]]


def open_line(pts, vid="b1"):
    v._cpr_apply_saved([list(q) for q in pts], None, {}, keep_view=True)
    app.processEvents()
    s_, i_ = v._cpr["src"], v._cpr["src_mi"]
    mm = v._measures[s_][i_]
    mm["_cpr_src"] = True
    mm["id"] = mm.get("id") or 41
    v._coro_edit_vid = vid
    return s_, i_, mm


# ---- (1) the viewer side ---------------------------------------------------
src, mi, m = open_line(line)
n0 = len(v._measures[src])
check("(1) another line deleted: nothing happens",
      not v._coro_lines_deleted({"other"}) and v._cpr is not None
      and len(v._measures[src]) == n0)
check("(1) the line being edited deleted (元ファイルごと削除): gone at once",
      v._coro_lines_deleted({"b1", "x"}) and v._cpr is None
      and v._cpr_find_measure(m) is None and not v._coro_edit_vid
      and getattr(v, "_cpr_parked", None) is None
      and len(v._measures[src]) == n0 - 1)
check("… Save has nothing left to save", not v._cpr_can_save())

# 端点の追加 under way on it (the vessel known by its file): dropped too
src, mi, m = open_line(line)
FP = os.path.join(HOME, "b1.cpr.json")
open(FP, "w", encoding="utf-8").write("{}")
m["_cpr_file"] = FP
v._cpr_bar_ctrl_end(True)
app.processEvents()
v._cpr_end_add_run(src, mi, "manual")
for _ in range(3):
    app.processEvents()
had = isinstance(v._draft, dict) and v._draft.get("_end_add")
check("… (the vessel being added on is known)",
      v._coro_resume_hidden_vid() == "b1", v._coro_resume_hidden_vid())
v._coro_edit_vid = ""                    # (as the short axis' close leaves it)
ok = v._coro_lines_deleted({"b1"})
check("(1) during 端点の追加 on it: the line being added dropped too",
      ok and bool(had) and v._draft is None
      and v._cpr_find_measure(m) is None
      and not v._coro_resume_hidden_vid(), (ok, had))

# ---- (1) the tree window calls it only for 元ファイルごと削除 --------------------
class Shell:
    got = []

    def coronary_lines_deleted(self, vids):
        Shell.got.append(set(vids))


def line3(a, b, n=21):
    return np.linspace(np.asarray(a, float), np.asarray(b, float), n)


w = ctw.CoronaryTreeWindow(None)
w._shell = Shell()
w._use_uid("1.2.9")
tr = w._bundle()["tree"]
tr.add_root("a", "01", "LAD", line3([0, 0, 0], [0, 0, 40]))
tr.add_vessel("a1", "02", "branch", line3([0, 0, 20], [15, 0, 20]))
tr.vessels["a1"].parent, tr.vessels["a1"].junction = "a", 10
tr.add_root("c", "03", "RCA", line3([30, 0, 0], [30, 0, 40]))
w._populate()


def select(*vids):
    w._tree_w.clearSelection()
    for x in vids:
        w._item_for_vid(x).setSelected(True)


select("c")
w._ask_delete_mode = lambda text: "list"
w._delete_selected()
check("(1) リストから消去: the image left alone", Shell.got == [])
select("a")
w._ask_delete_mode = lambda text: "file"
w._delete_selected()
check("(1) 元ファイルごと削除: the viewers told (the line + its branch)",
      Shell.got == [{"a", "a1"}], Shell.got)
tr.add_root("e", "04", "LCX", line3([60, 0, 0], [60, 0, 40]))
w._populate()
w._tree_w.setCurrentItem(w._item_for_vid("e"))
w._delete()
check("(1) the single-line delete the same", Shell.got[-1] == {"e"},
      Shell.got)
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402
check("(1) the shell passes it to every viewer",
      callable(getattr(MainWindow, "coronary_lines_deleted", None)))

# ---- (2) the right-click confirms the line being set ------------------------
MENUS = []
v._cpr_tree_menu = lambda *a, **k: MENUS.append("tree")
v._cpr_context_menu = lambda *a, **k: MENUS.append("cpr") or True
v._coronary_right = lambda *a, **k: MENUS.append("coro") or True


def rpress(pane, x, y):
    if VTK:
        cv = v.pane[pane].canvas if hasattr(v.pane[pane], "canvas") \
            else v.pane[pane]
        QTest.mousePress(cv, Qt.MouseButton.RightButton,
                         Qt.KeyboardModifier.NoModifier, QPoint(x, y))
        QTest.mouseRelease(cv, Qt.MouseButton.RightButton,
                           Qt.KeyboardModifier.NoModifier, QPoint(x, y))
    else:
        v._on_down(pane, {"button": 2, "x": x, "y": y, "modifiers": ()})
        v._on_up(pane, {"button": 2, "x": x, "y": y, "modifiers": ()}) \
            if hasattr(v, "_on_up") else None
    for _ in range(5):
        app.processEvents()


src, mi, m = open_line(line, "b2")
v._cpr_bar_ctrl_end(True)
app.processEvents()
v._cpr_end_add_run(src, mi, "manual")
for _ in range(3):
    app.processEvents()
d = v._draft
pane = d["pane"]
for x in (38.0, 44.0):
    P = np.array([x, 20.0, 15.0])
    d["pts3d"].append(P)
    d["pts"].append(v._world3d_to_out(pane, P))
v._cpr_tree_hit = lambda *a, **k: ("B", 0)       # a tree line under it
done = []
orig_fin = v._measure_finish_draft
v._measure_finish_draft = lambda: done.append(1) or setattr(v, "_draft",
                                                            None)
MENUS.clear()
rpress(pane, 300, 300)
check("(2) 端点の追加(Manual): the right-click confirms the line "
      "(not the tree line's menu)", done == [1] and MENUS == [], MENUS)

# ManualTrack (a new line)
v._draft = {"pane": pane, "type": "polyline", "pts": [(1, 1), (5, 5)],
            "pts3d": [np.zeros(3), np.ones(3)]}
v._coronary_mpr_pending = True
done.clear()
MENUS.clear()
rpress(pane, 300, 300)
check("(2) ManualTrack: the right-click confirms the line", done == [1]
      and MENUS == [], MENUS)
# no line being set → the tree line's menu as before
v._coronary_mpr_pending = False
v._draft = None
MENUS.clear()
rpress(pane, 300, 300)
check("(2) no line being set: the tree line's menu as before",
      done == [1] and MENUS == ["tree"], MENUS)
# a plain measure polyline (not a Coronary Tree line) keeps its order
v._draft = {"pane": pane, "type": "polyline", "pts": [(1, 1), (5, 5)]}
check("(2) a plain measure's draft is not taken by it",
      not v._cpr_draft_right(pane))
v._draft = None
v._measure_finish_draft = orig_fin

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
