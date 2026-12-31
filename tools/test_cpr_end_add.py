# -*- coding: utf-8 -*-
"""「端点の追加」 (user 2026-12-19; was 遠位点の追加) on a CPR line's
right-click: the end the short axis is at (|◀ / ▶|) is extended — at
neither end the user is guided. Since 2026-12-30 two items, 「端点の
追加(Auto)」 / 「端点の追加(Manual)」, each starting its own way at once
(no AutoTrack / ManualTrack press after the menu):

- ManualTrack: the points as placed (no band), the view free, the end
  shown; confirmed with SaveNext / the right-click;
- a first-point (proximal) add: the line keeps its first → last order and,
  once saved, is connected again (its parent let go);
- AutoTrack (user 2026-12-21): Auto-Track from that end — exactly the
  short axis' 「Auto-Track 開始」 (from the first point: from_start; the
  last: guided); stopped → AutoTrack goes on from the corrected end;
- the short axis closed between the menu and the button → cancelled.

Plus: the CPR line's menu is moved by dragging its frame (menu_drag), and
the tree window's same-line test. Real VTK CTViewer (else pygfx); fake
HOME; no dialogs.

    python tools/test_cpr_end_add.py
"""
import json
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
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.menu_drag import FRAME_PX, make_draggable  # noqa
try:
    from multi_dicomviewer.viewers import ct_viewer as ctv
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# ---- menu_drag: the frame moves the menu; the items still work -------------
mn = make_draggable(QMenu())
a1 = mn.addAction("one")
mn.addSeparator()
mn.addAction("two")
mn.resize(mn.sizeHint())
mn.move(300, 300)
f = mn._mdv_drag
check("menu_drag: a frame round the items",
      mn.contentsMargins().top() == FRAME_PX and mn.actionAt(QPoint(2, 2))
      is None)


def mev(typ, local, btn=Qt.MouseButton.LeftButton):
    g = mn.mapToGlobal(local)
    return QMouseEvent(typ, QPointF(local), QPointF(g), btn,
                       btn if typ != QEvent.Type.MouseButtonRelease
                       else Qt.MouseButton.NoButton,
                       Qt.KeyboardModifier.NoModifier)


p0 = mn.pos()
took = f.eventFilter(mn, mev(QEvent.Type.MouseButtonPress, QPoint(2, 2)))
gm = QPointF(mn.mapToGlobal(QPoint(2, 2)) + QPoint(60, 40))
mv = QMouseEvent(QEvent.Type.MouseMove, QPointF(2, 2), gm,
                 Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                 Qt.KeyboardModifier.NoModifier)
f.eventFilter(mn, mv)
rel = f.eventFilter(mn, mev(QEvent.Type.MouseButtonRelease, QPoint(2, 2)))
check("menu_drag: a drag on the frame moves the menu (60, 40)",
      took and rel and mn.pos() - p0 == QPoint(60, 40), mn.pos() - p0)
r1 = mn.actionGeometry(a1).center()
check("menu_drag: a press on an item is left to the menu",
      not f.eventFilter(mn, mev(QEvent.Type.MouseButtonPress, r1)))

# ---- a CPR line --------------------------------------------------------------
INFO = []
QMessageBox.information = staticmethod(
    lambda *a, **k: INFO.append(a[2] if len(a) > 2 else "")
    or QMessageBox.StandardButton.Ok)
vol = np.full((60, 80, 80), -80, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="da-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "da")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
v._meas_on = True
FD = os.path.join(HOME, "CPR@001")
os.makedirs(FD)
v._cpr_next_dirs = {v._cpr_series_uid(): FD}


class Shell:
    calls = []
    near = None                  # (mm, name) for a point with y > 22

    def coronary_connect_quiet(self, viewer):
        Shell.calls.append(("connect",))
        return "connected"

    def coronary_reconnect_at(self, viewer, P):
        Shell.calls.append(("reconnect", [float(c) for c in P]))
        return "reconnected"

    def coronary_line_near(self, viewer, P, skip=None):
        Shell.calls.append(("near", None if skip is None else len(skip)))
        return (1.0, "D1") if float(P[1]) > 22.0 else (9.0, "LAD")

    def coronary_ao_root(self, viewer):
        return None


v._ct_mode_shell = lambda: Shell()
v.window = lambda: v                     # (no shell window: hints only)
line = [[8.0, 20.0, 15.0], [14.0, 20.0, 15.0], [20.0, 20.0, 15.0],
        [26.0, 20.0, 15.0], [32.0, 20.0, 15.0]]


def open_line(pts):
    v._cpr_apply_saved([list(q) for q in pts], None, {}, keep_view=True)
    app.processEvents()
    s_, i_ = v._cpr["src"], v._cpr["src_mi"]
    mm = v._measures[s_][i_]
    mm["_cpr_src"] = True
    mm["id"] = mm.get("id") or 41
    return s_, i_, mm


src, mi, m = open_line(line)
PICK = {"label": None}
orig_exec = QMenu.exec


def pick(self, *a, **k):
    for x in self.actions():
        if not x.isSeparator() and x.text() == PICK["label"]:
            return x
    return None


def menu_end_add(how="manual"):
    QMenu.exec = pick
    PICK["label"] = t("端点の追加(Auto)" if how == "auto"
                      else "端点の追加(Manual)")
    mm = v._measures[src][v._cpr["src_mi"]] if v._cpr else m
    p0 = np.asarray(v._cpr_screen_xy(src, mm["pts"][1]), float)
    p1 = np.asarray(v._cpr_screen_xy(src, mm["pts"][2]), float)
    mid = 0.5 * (p0 + p1)
    v._outline_right(src, v._cpr["src_mi"], float(mid[0]), float(mid[1]))
    QMenu.exec = orig_exec
    for _ in range(3):                 # (the start runs once the menu is gone)
        app.processEvents()


# the short axis between the ends → guided, nothing chosen
v._cpr_bar_ctrl_end(False)
v._cpr_bar_step_ctrl(+1)
app.processEvents()
INFO.clear()
menu_end_add()
check("short axis at neither end: guided (|◀ / ▶|), nothing chosen",
      len(INFO) == 1 and "|◀" in INFO[0] and not v._end_add_picking()
      and v._draft is None, INFO)

# ---- the last point + ManualTrack -------------------------------------------
v._cpr_bar_ctrl_end(True)
app.processEvents()
menu_end_add("manual")
d = v._draft
check("端点の追加(Manual) at the last point: open for adding at once "
      "(no ManualTrack press), the choice gone", not v._end_add_picking()
      and isinstance(d, dict))
check("ManualTrack: the line open for adding at its last point",
      isinstance(d, dict) and d.get("_end_add") == "end"
      and d.get("_end_add_how") == "manual" and v._cpr is None
      and d.get("resume_id") == m["id"]
      and np.allclose(d["pts3d"][-1], line[-1]), d and list(d))
check("… the end shown (the crossing on it)",
      np.allclose(v._center, line[-1], atol=1e-6), v._center)
check("… no band, the view free, no Auto; ManualTrack lit, AutoTrack not",
      d.get("_band_n0") is None and not v._seed_view_locked()
      and not v._cpr_auto_on() and v._cpr_draw_btn.isChecked()
      and not v._cpr_pt_btn.isChecked())
check("… SaveEdit / SaveNext / SaveExit usable",
      v._cpr_save_edit_btn.isEnabled() and v._cpr_register_btn.isEnabled()
      and v._cpr_save_exit_btn.isEnabled())
for x in (38.0, 44.0):
    P = np.array([x, 20.0, 15.0])
    d["pts3d"].append(P)
    d["pts"].append(v._world3d_to_out(d["pane"], P))
    v._track_point_check(d)
check("… points beyond it kept as placed (no 2.5 mm check for ManualTrack)",
      len(d["pts3d"]) == 7)
Shell.calls.clear()
v._cpr_register_btn.click()                      # SaveNext
app.processEvents()
files = sorted(x for x in os.listdir(FD) if x.endswith(".cpr.json"))
ctrl = (json.load(open(os.path.join(FD, files[0]), encoding="utf-8"))
        .get("ctrl") if files else None)
L7 = line + [[38.0, 20.0, 15.0], [44.0, 20.0, 15.0]]
check("SaveNext: confirmed and saved — the line + the 2 points exactly",
      v._draft is None and len(files) == 1 and ctrl is not None
      and np.allclose(ctrl, L7, atol=1e-6), (files, ctrl))
check("… connected (接続) once saved", ("connect",) in Shell.calls,
      Shell.calls)

# ---- the first point + ManualTrack: order kept, connected again -------------
src, mi, m = open_line(L7)
v._cpr_bar_ctrl_end(False)
app.processEvents()
menu_end_add("manual")
d = v._draft
check("… open for adding at the first point (the draft runs from it)",
      isinstance(d, dict) and d.get("_end_add") == "start"
      and np.allclose(d["pts3d"][-1], L7[0])
      and np.allclose(v._center, L7[0], atol=1e-6))
for x in (2.0, -4.0):
    P = np.array([x, 20.0, 15.0])
    d["pts3d"].append(P)
    d["pts"].append(v._world3d_to_out(d["pane"], P))
saves = []
orig_se = v._cpr_save_edit
v._cpr_save_edit = lambda: saves.append(1) or True
Shell.calls.clear()
v._measure_finish_draft()                        # the right-click
for _ in range(5):
    app.processEvents()
v._cpr_save_edit = orig_se
mm = next((q for q in v._measures[src] if q.get("id") == m["id"]), None)
p3 = np.asarray(mm["pts3d"], float) if mm else None
check("right-click: confirmed, first → last kept (the new points first)",
      p3 is not None and len(p3) == 9 and np.allclose(p3[0], [-4, 20, 15])
      and np.allclose(p3[1], [2, 20, 15]) and np.allclose(p3[-1], L7[-1]),
      p3)
check("… saved (SaveEdit), then connected AGAIN from its new first point",
      saves and ("reconnect", [-4.0, 20.0, 15.0]) in Shell.calls,
      (saves, Shell.calls))

# ---- AutoTrack (user 2026-12-21): Auto-Track from that end — exactly the
# short axis' 「Auto-Track 開始」 (no band, no draft) ---------------------------
AT = []
_real_at = v._cpr_autotrack


def _fake_at(which, mi, guided=False, from_start=False):
    AT.append({"which": which, "mi": mi, "guided": guided,
               "from_start": from_start, "at": v._cpr_at_ctrl(),
               "quiet": bool(getattr(v, "_cpr_at_quiet", False))})
    return None


v._cpr_autotrack = _fake_at
v._coro_work_on = lambda: True
for end, last in (("distal", True), ("proximal", False)):
    v._draft = None
    if v._cpr is not None:
        v._exit_cpr(keep_view=True)
    src, mi, m = open_line(line)
    v._cpr_bar_ctrl_end(last)
    app.processEvents()
    AT.clear()
    menu_end_add("auto")                         # 端点の追加(Auto)
    want = ({"guided": True, "from_start": False} if last
            else {"guided": False, "from_start": True})
    check(f"端点の追加(Auto) at the {end} end: Auto-Track from it at once, "
          "as the short axis' 「Auto-Track 開始」", len(AT) == 1
          and AT[0]["which"] == src and AT[0]["mi"] == mi
          and AT[0]["guided"] == want["guided"]
          and AT[0]["from_start"] == want["from_start"]
          and AT[0]["at"] == (len(line) - 1 if last else 0), AT)
    check("… run quiet: no step drawn, only the stop (user 2026-12-31)",
          len(AT) == 1 and AT[0]["quiet"] is True
          and not getattr(v, "_cpr_at_quiet", False), AT)
    check("… no band / draft, the choice gone", v._draft is None
          and not v._end_add_picking()
          and getattr(v, "_seed_state", None) is None)

# stopped (the stop section shown, its centre to be set): AutoTrack goes on
v._cpr_at_pending = {"which": src, "mi": mi, "keep": None}
v._coronary_sync_ui()
check("stopped: AutoTrack usable (to go on)", v._cpr_pt_btn.isEnabled())
AT.clear()
v._cpr_pt_btn.click()
app.processEvents()
check("… pressed: Auto-Track on from the corrected end (guided)",
      len(AT) == 1 and AT[0]["guided"] is True, AT)
v._cpr_at_pending = None
v._coronary_sync_ui()
check("… not stopped: AutoTrack not offered while the line is open",
      not v._cpr_pt_btn.isEnabled())

# Auto-Track cannot run (not CoronaryTreeモード) → told, nothing run
v._coro_work_on = lambda: False
v._draft = None
if v._cpr is not None:
    v._exit_cpr(keep_view=True)
src, mi, m = open_line(line)
v._cpr_bar_ctrl_end(True)
app.processEvents()
AT.clear()
menu_end_add("auto")
check("Auto-Track not possible: nothing run, no draft", not AT
      and v._draft is None and not v._end_add_picking(), AT)
v._cpr_autotrack = _real_at
del v._coro_work_on

# ---- the end chosen alone (no Auto / Manual: the older path, kept), the
# short axis closed before the button → cancelled ------------------------------
v._draft = None
if v._cpr is not None:
    v._exit_cpr(keep_view=True)
src, mi, m = open_line(line)
v._cpr_bar_ctrl_end(True)
app.processEvents()
v._cpr_end_add_run(src, v._cpr["src_mi"])
check("the end chosen alone: AutoTrack / ManualTrack both usable",
      v._end_add_picking() and v._cpr_draw_btn.isEnabled()
      and v._cpr_pt_btn.isEnabled() and v._draft is None)
v._exit_cpr(keep_view=True)
app.processEvents()
v._cpr_draw_btn.click()
app.processEvents()
check("short axis closed meanwhile: the add cancelled (no draft), the "
      "choice gone", not v._end_add_picking()
      and not (isinstance(v._draft, dict) and v._draft.get("_end_add")))
v._coronary_draw() if getattr(v, "_coronary_mpr_pending", False) else None

# ---- the tree window: the same line (the skip) ------------------------------
from multi_dicomviewer.ui.coronary_tree_window import (  # noqa: E402
    CoronaryTreeWindow as CTW)
Lv = np.array([[x * 0.5, 20.0, 15.0] for x in range(0, 70)])
check("tree: the line's own edit points → the same line",
      CTW._line_is(Lv, np.array(line)))
check("… another line's points → not", not CTW._line_is(
    Lv, np.array([[x, 25.0, 15.0] for x in (8, 14, 20)])))

# source checks: the confirm by the buttons, the pygfx viewer the same
mx = (ROOT / "multi_dicomviewer/viewers/cpr_mixin.py").read_text("utf-8")
i = mx.find("def _cpr_register_to_tree(")
check("SaveEdit / SaveNext / SaveExit confirm a 端点の追加 first",
      0 < mx.find("self._cpr_end_add_flush()", i) < mx.find(
          "ok = self._cpr_register_to_tree_impl", i))
gs = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text("utf-8")
check("pygfx: the 端点の追加 pick handled on both menus, its commit hook",
      gs.count("self._cpr_end_add_run(which, mi, ea_how)") == 2
      and "self._end_add_commit(d)" in gs
      and "self._track_point_check(d)" in gs)
mw = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text("utf-8")
check("shell: coronary_reconnect_at → the tree's reconnect_line_at",
      "def coronary_reconnect_at" in mw and "w.reconnect_line_at(P)" in mw
      and "w.line_near_for_series(uid, P, skip=skip)" in mw)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
