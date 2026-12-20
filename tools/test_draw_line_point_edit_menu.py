"""Draw Line/Point right-click editing after the 確定 (user 2026-12-17):
on a point 「この点を移動」 (it follows the cursor with no button held, a
left click sets it, a right click / Ctrl+Z puts it back; a series' point
on its own pane, any image since 12-20), on a point or the band 「この一連の点を削除」 (one
undo step); the on-line warning's 「OK（次回以降は1秒表示）」 (from then on it
closes by itself after 1 s).

    python tools/test_draw_line_point_edit_menu.py          (VTK viewer)
    MDV_PYGFX=1 python tools/test_draw_line_point_edit_menu.py   (Mac viewer)
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
ASK = {"info": []}
QMessageBox.information = staticmethod(
    lambda *a, **k: ASK["info"].append(a[2] if len(a) > 2 else "") or
    QMessageBox.StandardButton.Ok)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
BOX = {"seen": [], "pick": None, "clicked": None}


def _box_exec(self):
    BOX["seen"].append([b.text() for b in self.buttons()])
    BOX["clicked"] = next((b for b in self.buttons()
                           if b.text() == BOX["pick"]), None)
    return 0


QMessageBox.exec = _box_exec
QMessageBox.clickedButton = lambda self: BOX["clicked"]
MENU = {"pick": None, "seen": []}


def _menu_exec(self, *a, **k):
    MENU["seen"].append([(a_.text(), a_.isEnabled()) for a_ in self.actions()
                         if a_.text()])
    for act in self.actions():
        if act.text() == MENU["pick"]:
            return act
    return None


QMenu.exec = _menu_exec
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

PYGFX = bool(os.environ.get("MDV_PYGFX"))
if not PYGFX:
    try:
        from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa
    except ImportError:
        PYGFX = True
if PYGFX:
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer  # noqa

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


H = 0.5
N = 120
vol = np.full((N, N, N), -40, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(H, H),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=H,
                   patient_basis=None, series_uid="dlpe-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "dlpe")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace()
v._coronary_mode = True
v._coronary_sync_ui()
u, w_, n = (np.asarray(a, float) for a in v._frame["B"])
pc = np.asarray(v._pc["B"], float)
V = v._vol
sx, sy, sz = (float(d) for d in v._dims)
zz, yy, xx = np.meshgrid(np.arange(V.shape[0]) * sz,
                         np.arange(V.shape[1]) * sy,
                         np.arange(V.shape[2]) * sx, indexing="ij")
XYZ = np.stack([xx, yy, zz], -1)
D = XYZ - pc
along = D @ u
dist = np.linalg.norm(D - along[..., None] * u, axis=-1)
V[(dist < 1.6) & (np.abs(along) < 22)] = 420
del XYZ, D, along, dist

v._seed_state = "placing"
v._seed_group = "LAD"
v._seed_pts, v._seed_grps = [], []
v._seed_sync()
SHIFT = {"on": True}
v._seed_shift_held = lambda: SHIFT["on"]
v._seed_on_line = lambda P: None


def scr(P):
    return v._seed_screen("B", np.asarray(P, float))


def click(P):
    return v._seed_press("B", *scr(P))


def along_u(P):
    return float((np.asarray(P, float) - pc) @ u)


for s in (-15.0, -3.0, 13.0):
    click(pc + s * u)
sid = v._seed_ser_open
k = v._seed_menu_hit("B", *scr(pc + 13.0 * u))
v._seed_menu("B", k, *scr(pc + 13.0 * u))
SHIFT["on"] = False
check("a series of 3 confirmed", v._seed_ser_open is None
      and v._seed_sers_get() == [sid] * 3)

# ---- 「この点を移動」 -------------------------------------------------------
k = v._seed_menu_hit("B", *scr(pc - 3.0 * u))
check("right press on the 2nd point hits it", k == 1, k)
MENU["pick"] = t("この点を移動")
v._seed_menu("B", k, *scr(pc - 3.0 * u))
items = dict(MENU["seen"][-1])
check("its menu: 移動 (usable) / この点を削除 / この一連の点を削除",
      items.get(t("この点を移動")) is True and t("この点を削除") in items
      and t("この一連の点を削除") in items, MENU["seen"][-1])
check("「この点を移動」: the point picked up", v._seed_picking())
nu = len(v._seed_hist("_seed_undo"))
# the cursor moves with no button held (the canvas / pygfx move event)
tx, ty = scr(pc - 7.0 * u)
if PYGFX:
    v._on_move("B", {"x": tx, "y": ty, "buttons": ()})
else:
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtCore import QEvent
    ev = QMouseEvent(QEvent.Type.MouseMove, QPointF(tx, ty), QPointF(tx, ty),
                     Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                     Qt.KeyboardModifier.NoModifier)
    v.pane["B"].canvas.mouseMoveEvent(ev)
app.processEvents()
check("… it follows the cursor (no button held)",
      v._seed_picking() and abs(along_u(v._seed_pts_get()[1]) + 7.0) < 1.0,
      along_u(v._seed_pts_get()[1]))
# a release (e.g. of the menu's right button) does not set it
if PYGFX:
    v._on_up("B", {"x": tx, "y": ty, "button": 2})
else:
    ev = QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(tx, ty),
                     QPointF(tx, ty), Qt.MouseButton.RightButton,
                     Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    v.pane["B"].canvas.mouseReleaseEvent(ev)
check("… a button release does not set it", v._seed_picking())
click(pc - 8.0 * u)
pts = v._seed_pts_get()
check("a left click sets it there (series and order kept)",
      not v._seed_picking() and abs(along_u(pts[1]) + 8.0) < 1.0
      and v._seed_sers_get() == [sid] * 3 and len(pts) == 3,
      [round(along_u(p), 1) for p in pts])
check("… one undo step", len(v._seed_hist("_seed_undo")) == nu + 1)
v._seed_undo_step()
check("Ctrl+Z: back where it was", abs(along_u(v._seed_pts_get()[1]) + 3.0)
      < 1.0, along_u(v._seed_pts_get()[1]))
# picked up, then a right click: back, nothing in the undo list
nu = len(v._seed_hist("_seed_undo"))
v._seed_pick_start("B", 1)
v._seed_move("B", *scr(pc - 9.0 * u))
k = v._seed_menu_hit("B", *scr(pc - 9.0 * u))
check("while moving, a right press = cancel", k == ("cancel_move", None), k)
v._seed_menu("B", k, *scr(pc - 9.0 * u))
check("… the point back, no undo step left",
      not v._seed_picking() and abs(along_u(v._seed_pts_get()[1]) + 3.0) < 1.0
      and len(v._seed_hist("_seed_undo")) == nu)
v._seed_pick_start("B", 1)
v._seed_move("B", *scr(pc - 9.0 * u))
v._seed_undo_step()
check("… Ctrl+Z while moving: the same",
      not v._seed_picking() and abs(along_u(v._seed_pts_get()[1]) + 3.0) < 1.0
      and len(v._seed_hist("_seed_undo")) == nu)
# dropped where there is no lumen: back, with the warning
v._seed_pick_start("B", 1)
WARN = []
v._seed_warn_no_lumen = lambda: WARN.append(1)
click(pc - 3.0 * u + 8.0 * w_)
check("dropped off the vessel: back, the no-lumen warning",
      not v._seed_picking() and WARN == [1]
      and abs(along_u(v._seed_pts_get()[1]) + 3.0) < 1.0)

# ---- 「この一連の点を削除」 ------------------------------------------------
click(pc + 19.0 * u)                    # a single point stays
x, y = scr(pc + 5.0 * u)
hit = v._seed_menu_hit("B", x, y)
check("right press on the band → its menu", hit == ("band", sid), hit)
MENU["pick"] = t("この一連の点を削除")
v._seed_menu("B", hit, x, y)
check("the band's 「この一連の点を削除」 is there",
      t("この一連の点を削除") in dict(MENU["seen"][-1]), MENU["seen"][-1])
check("… every point of the series removed, the single point kept",
      v._seed_sers_get() == [None] and len(v._seed_pts_get()) == 1,
      v._seed_sers_get())
v._seed_undo_step()
check("Ctrl+Z: the series back", v._seed_sers_get() == [sid] * 3 + [None],
      v._seed_sers_get())
k = v._seed_menu_hit("B", *scr(pc - 15.0 * u))
v._seed_menu("B", k, *scr(pc - 15.0 * u))
check("… also from a point's menu", v._seed_sers_get() == [None])
v._seed_undo_step()
k = v._seed_menu_hit("B", *scr(pc + 19.0 * u))
MENU["pick"] = None
v._seed_menu("B", k, *scr(pc + 19.0 * u))
names = [s for s, _e in MENU["seen"][-1]]
check("a single point's menu: 移動, 削除 last, no series delete",
      t("この点を移動") in names and names[-1] == t("この点を削除")
      and t("この一連の点を削除") not in names, names)
# off its image: 移動 still offered (its own pane, the view free since
# 12-20), 戻る offered too
v._pc["B"] = pc + 3.0 * n
v._refresh()
app.processEvents()
k = v._seed_menu_hit("B", *scr(pc - 3.0 * u + 3.0 * n))
v._seed_menu("B", k, *scr(pc - 3.0 * u + 3.0 * n))
items = dict(MENU["seen"][-1])
check("a series' point off its image: 移動 usable, 戻る offered",
      items.get(t("この点を移動")) is True
      and t("この一連の点の画面に戻る") in items, MENU["seen"][-1])

# ---- the on-line warning: 「OK（次回以降は1秒表示）」 ----------------------
from PyQt6.QtCore import QTimer  # noqa: E402
from multi_dicomviewer.viewers import cpr_mixin  # noqa: E402

TIMERS = []
_ss = QTimer.singleShot


def _ss_rec(ms, *a):
    TIMERS.append(ms)
    return _ss(ms, *a)


QTimer.singleShot = staticmethod(_ss_rec)
hit_ = (0.2, "LAD", 2.5)
BOX["pick"] = "OK"
v._seed_warn_on_line(hit_)
check("1st warning: OK and 「OK（次回以降は1秒表示）」, no timer",
      t("OK（次回以降は1秒表示）") in BOX["seen"][-1]
      and len(BOX["seen"][-1]) == 2 and 1000 not in TIMERS, BOX["seen"][-1])
v._seed_warn_on_line(hit_)
check("… OK chosen: asked the same next time",
      t("OK（次回以降は1秒表示）") in BOX["seen"][-1]
      and not cpr_mixin._SEED_SESSION["line_quick"])
BOX["pick"] = t("OK（次回以降は1秒表示）")
v._seed_warn_on_line(hit_)
check("「OK（次回以降は1秒表示）」 chosen: remembered",
      cpr_mixin._SEED_SESSION["line_quick"] is True)
TIMERS.clear()
v._seed_warn_on_line(hit_)
check("… next time: OK only, closes by itself after 1 s",
      len(BOX["seen"][-1]) == 1 and v._SEED_WARN_MS in TIMERS,
      (BOX["seen"][-1], TIMERS))
QTimer.singleShot = _ss

print(("pygfx — " if PYGFX else "VTK — ")
      + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.stdout.flush()
os._exit(1 if fails else 0)
