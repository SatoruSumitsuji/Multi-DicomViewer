"""MultiReg (user 2026-12-23):

(1) Undo / Redo — Ctrl+Z / Ctrl+Y and the Undo / Redo buttons: the MultiReg
    points (add / edit = one step, delete, sort, rename, delete all, a load),
    the guides (an edit, Clear), each pane's rotation / zoom / move / WL drag
    and Reverse. Inside 追加・修正 only its own steps (the circle, a turn)
    undo; its commit is one step.
(2) Zoom per pane (was: all panes at once); panes with Zoom on zoom together
    by the same factor (as Shift+Zoom); Move / WL stay all-pane modes (on →
    every Zoom off; a Zoom on → Move / WL off); Z = Zoom on all / off all.
Synthetic, fake HOME, no dialogs.
"""
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_mr_undo_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QKeySequence, QMouseEvent, QShortcut  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import coreg, settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui import coreg_window as cw  # noqa: E402

QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
QMessageBox.information = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Ok)
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


w = cw.CoregWindow([])
w.resize(1300, 800)
w.panes = []


def ivus(i):
    p = cw._CoregPane(i, w)
    p.is_ivus, p.total, p.cur = True, 20, 3
    p._stack = np.random.default_rng(i).normal(
        120, 30, (20, 64, 64)).astype(np.float32)
    p.window, p.level = 255.0, 128.0
    p.canvas.set_free_rotation_enabled(True)
    for b in (p.zoom_btn, p.move_btn, p.wl_btn, p.reverse_btn):
        b.setVisible(True)
    return p


iv1, iv2 = ivus(0), ivus(1)
gd = cw._CoregPane(2, w)
gd.load_guide({"image": np.random.default_rng(5).normal(
    100, 40, (120, 200)).astype(np.float32), "window": 400.0, "level": 100.0,
    "spacing_mm": 0.3, "label": "CT long-axis"})
w.panes = [iv1, iv2, gd]
for p in w.panes:
    w._wire_pane_undo(p)
    p.frame.resize(420, 420)
    p.frame.show()
    p.show_frame(p.cur)
w._active_ivus = 0
app.processEvents()


def mev(tp, x, y, btn=Qt.MouseButton.LeftButton):
    btns = Qt.MouseButton.NoButton \
        if tp == QEvent.Type.MouseButtonRelease else btn
    return QMouseEvent(tp, QPointF(x, y), QPointF(x, y), btn, btns,
                       Qt.KeyboardModifier.NoModifier)


def drag(cv, x0, y0, x1, y1, n=6):
    cv.mousePressEvent(mev(QEvent.Type.MouseButtonPress, x0, y0))
    for k in range(1, n + 1):
        cv.mouseMoveEvent(mev(QEvent.Type.MouseMove,
                              x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n))
    cv.mouseReleaseEvent(mev(QEvent.Type.MouseButtonRelease, x1, y1))
    app.processEvents()


def zdrag(p, dy=60):
    c = p.canvas
    x, y = c.width() / 2, c.height() / 2
    drag(c, x, y, x, y + dy)


# ==== (2) Zoom per pane =======================================================
iv1.zoom_btn.click()
check("Zoom on one pane: that pane only",
      iv1.zoom_btn.isChecked() and not iv2.zoom_btn.isChecked()
      and not gd.zoom_btn.isChecked()
      and iv1.canvas._drag_mode == "zoom" and iv2.canvas._drag_mode == "rotate"
      and w._zoom_panes == {0}, w._zoom_panes)
zdrag(iv1)
check("… a zoom drag zooms that pane only",
      iv1.canvas._zoom > 1.1 and iv2.canvas._zoom == 1.0,
      (iv1.canvas._zoom, iv2.canvas._zoom))
for p in w.panes:
    p.canvas.reset_zoom()
iv2.zoom_btn.click()
zdrag(iv1)
z1, z2 = iv1.canvas._zoom, iv2.canvas._zoom
check("two panes with Zoom on: a drag on one zooms both, the same factor "
      "(the third, Zoom off, not)", z1 > 1.1 and abs(z1 - z2) < 1e-9
      and gd.canvas._zoom == 1.0, (z1, z2, gd.canvas._zoom))
iv2.canvas._zoom = 2.0
zdrag(iv2, dy=-30)
check("… the same FACTOR from different zooms",
      abs(iv1.canvas._zoom / z1 - iv2.canvas._zoom / 2.0) < 1e-9,
      (iv1.canvas._zoom, iv2.canvas._zoom))
iv2.zoom_btn.click()
zb = iv2.canvas._zoom
zdrag(iv1)
check("Zoom off on one: it no longer follows", iv2.canvas._zoom == zb
      and not iv2.zoom_btn.isChecked() and w._zoom_panes == {0})
gd.move_btn.click()
check("Move on (an all-pane mode) → every Zoom off, every pane moves",
      w._drag_mode == "move" and not w._zoom_panes
      and all(p.canvas._drag_mode == "move" and p.move_btn.isChecked()
              and not p.zoom_btn.isChecked() for p in w.panes))
iv2.zoom_btn.click()
check("a Zoom on → Move off (the other panes rotate)",
      w._drag_mode == "rotate" and w._zoom_panes == {1}
      and iv2.canvas._drag_mode == "zoom" and iv1.canvas._drag_mode == "rotate"
      and not any(p.move_btn.isChecked() for p in w.panes))
w._toggle_drag_mode("zoom")
check("Z: Zoom on in every pane", w._zoom_panes == {0, 1, 2}
      and all(p.zoom_btn.isChecked() for p in w.panes))
w._toggle_drag_mode("zoom")
check("Z again: Zoom off in every pane", not w._zoom_panes
      and not any(p.zoom_btn.isChecked() for p in w.panes))
for p in w.panes:
    p.canvas.reset_zoom()

# ---- 元の大きさに戻す: right-click on a Zoom button (user 2026-12-23) -------
from PyQt6.QtWidgets import QMenu  # noqa: E402
MENU = []
QMenu.exec = lambda self, *a, **k: MENU.append(
    [x.text() for x in self.actions()])
check("Zoom button: a right-click menu, the tooltip says so",
      all(p.zoom_btn.contextMenuPolicy()
          == Qt.ContextMenuPolicy.CustomContextMenu
          and "×1" in p.zoom_btn.toolTip() for p in w.panes))
iv1.zoom_btn.click()
iv2.zoom_btn.click()
zdrag(iv1)
gd.canvas._zoom = 1.7
gd.canvas._pan = [12.0, -5.0]
w._zoom_menu(0, iv1.zoom_btn.rect().center())
check("menu on a Zoom-on pane: 元の大きさに戻す for the Zoom-on images",
      bool(MENU)
      and MENU[-1] == [cw.t("元の大きさに戻す（Zoom オンの {n} 画像）", n=2)],
      MENU)
w._undo_stack.clear()
w._reset_zoom(0)
check("… resets every Zoom-on pane to ×1 (the Zoom-off pane kept)",
      iv1.canvas._zoom == 1.0 and iv2.canvas._zoom == 1.0
      and iv1.canvas._pan == [0.0, 0.0] and gd.canvas._zoom == 1.7,
      (iv1.canvas._zoom, iv2.canvas._zoom, gd.canvas._zoom))
check("… one Undo step", len(w._undo_stack) == 1)
w._undo()
check("… Undo → both zoomed again", iv1.canvas._zoom > 1.1
      and iv2.canvas._zoom > 1.1)
w._zoom_menu(2, gd.zoom_btn.rect().center())
check("menu on a Zoom-off pane: that image only",
      MENU[-1] == [cw.t("元の大きさに戻す")], MENU[-1])
w._reset_zoom(2)
check("… resets that pane only (zoom and move)",
      gd.canvas._zoom == 1.0 and gd.canvas._pan == [0.0, 0.0]
      and iv1.canvas._zoom > 1.1 and iv2.canvas._zoom > 1.1)
n0 = len(w._undo_stack)
w._reset_zoom(2)
check("… already ×1: nothing (no Undo step)", len(w._undo_stack) == n0)
iv1.zoom_btn.click()
iv2.zoom_btn.click()
for p in w.panes:
    p.canvas.reset_zoom()

# ==== (1) Undo / Redo =========================================================
w._undo_stack.clear()
w._redo_stack.clear()
w._undo_sync_buttons()
check("Undo / Redo buttons, greyed with nothing to undo",
      not w._undo_btn.isEnabled() and not w._redo_btn.isEnabled())
keys = {(sc.key().toString(), sc.context()) for sc in w.findChildren(QShortcut)}
undo_k = QKeySequence(QKeySequence.StandardKey.Undo).toString()
check("Ctrl+Z / Ctrl+Y shortcuts in this window",
      (undo_k, Qt.ShortcutContext.WindowShortcut) in keys
      and ("Ctrl+Y", Qt.ShortcutContext.WindowShortcut) in keys, keys)

# a turn
c1 = iv1.canvas
r0 = c1.free_rotation()
W_, H_ = c1.width(), c1.height()
drag(c1, W_ * 0.85, H_ * 0.1, W_ * 0.15, H_ * 0.1, n=10)
r1 = c1.free_rotation()
check("a turn drag: one Undo step", abs(r1 - r0) > 5 and len(w._undo_stack) == 1
      and w._undo_btn.isEnabled(), (r0, r1, len(w._undo_stack)))
w._undo()
check("Undo → the turn back", abs(c1.free_rotation() - r0) < 1e-6
      and w._redo_btn.isEnabled(), c1.free_rotation())
w._redo()
check("Redo → turned again", abs(c1.free_rotation() - r1) < 1e-6)
w._undo()

# a click without a change is no step
n0 = len(w._undo_stack)
c1.mousePressEvent(mev(QEvent.Type.MouseButtonPress, W_ / 2, H_ / 2))
c1.mouseReleaseEvent(mev(QEvent.Type.MouseButtonRelease, W_ / 2, H_ / 2))
check("a click that changes nothing: no Undo step",
      len(w._undo_stack) == n0)

# a synced zoom: both back in one step
iv1.zoom_btn.click()
iv2.zoom_btn.click()
zdrag(iv1)
check("synced zoom: both zoomed", iv1.canvas._zoom > 1.1
      and iv2.canvas._zoom > 1.1)
w._undo()
check("Undo → both panes' zoom back in one step",
      iv1.canvas._zoom == 1.0 and iv2.canvas._zoom == 1.0,
      (iv1.canvas._zoom, iv2.canvas._zoom))
w._set_drag_mode("rotate")
iv1.zoom_btn.click()
iv1.zoom_btn.click()

# move
w._set_drag_mode("move")
c1._zoom = 2.0
p_before = list(c1._pan)
drag(c1, W_ / 2, H_ / 2, W_ / 2 + 30, H_ / 2 + 20)
moved = list(c1._pan)
w._undo()
check("Move drag → Undo puts the image back",
      moved != p_before and c1._pan == p_before, (p_before, moved, c1._pan))
c1._zoom = 1.0
c1._pan = [0.0, 0.0]

# WL
w._set_drag_mode("wl")
wl0 = (iv1.window, iv1.level)
drag(c1, W_ / 2, H_ / 2, W_ / 2 + 40, H_ / 2 - 30)
wl1 = (iv1.window, iv1.level)
w._undo()
check("WL drag → Undo puts the window / level back",
      wl1 != wl0 and (iv1.window, iv1.level) == wl0, (wl0, wl1))
w._set_drag_mode("rotate")

# the points
LM = [{"frames": {0: 10, 1: 12}, "rots": {0: 0.0, 1: 0.0}, "fracs": {}},
      {"frames": {0: 4, 1: 5}, "rots": {0: 0.0, 1: 0.0}, "fracs": {},
       "name": "LAD"}]
w._apply_loaded([dict(x) for x in LM], {})
check("a load: an Undo step", len(w._undo_stack) >= 1)
w._delete_landmark(0)
check("delete a point", len(w._landmarks) == 1)
w._undo()
check("Undo → the deleted point back (in its place)",
      len(w._landmarks) == 2 and w._landmarks[0]["frames"][0] == 10)
w._sort_landmarks()
check("sort", [lm["frames"][0] for lm in w._landmarks] == [4, 10])
w._undo()
check("Undo → the order before the sort",
      [lm["frames"][0] for lm in w._landmarks] == [10, 4])
w._renaming = 0
w._commit_rename(0, "RCA")
w._undo()
check("Undo → the name before the rename",
      not w._landmarks[0].get("name"), w._landmarks[0])
w._clear_all_landmarks()
check("delete all", not w._landmarks)
w._undo()
check("Undo → every point back", len(w._landmarks) == 2)

# reverse
iv1.reverse_btn.click()
check("Reverse: the point frames mirrored",
      iv1._reversed and w._landmarks[0]["frames"][0] == 20 - 1 - 10)
w._undo()
check("Undo → Reverse off, the frames back",
      not iv1._reversed and w._landmarks[0]["frames"][0] == 10,
      (iv1._reversed, w._landmarks[0]["frames"]))

# 追加・修正: its own steps inside, one step at commit
w._selected_lm = -1
n_lm = len(w._landmarks)
r_pre = c1.free_rotation()
w._start_placing()
check("placing started", w._placing)
w._undo()
check("inside 追加・修正: a step from before is not undone (a note)",
      w._placing and len(w._landmarks) == n_lm and w._status.text() != "")
drag(c1, W_ * 0.85, H_ * 0.1, W_ * 0.15, H_ * 0.1, n=10)
r_in = c1.free_rotation()
w._undo()
check("inside 追加・修正: Undo turns the IVUS back, still placing",
      w._placing and abs(c1.free_rotation() - r_pre) < 1e-6
      and abs(r_in - r_pre) > 5)
drag(c1, W_ * 0.85, H_ * 0.1, W_ * 0.15, H_ * 0.1, n=10)
w._exclude_xa_cb.setChecked(True)          # (an IVUS-only point)
w._commit_placing()
check("commit: a new point", not w._placing and len(w._landmarks) == n_lm + 1)
check("… the steps inside are gone (one step for the whole edit)",
      not any(s.get("placing") for s in w._undo_stack))
w._undo()
check("Undo after commit → the new point gone, the turn before it back",
      len(w._landmarks) == n_lm and abs(c1.free_rotation() - r_pre) < 1e-6,
      (len(w._landmarks), c1.free_rotation(), r_pre))
w._redo()
check("Redo → the point again", len(w._landmarks) == n_lm + 1)

# a cancelled edit keeps its turn as a normal step
w._selected_lm = -1
w._start_placing()
drag(c1, W_ * 0.85, H_ * 0.1, W_ * 0.15, H_ * 0.1, n=10)
r_c = c1.free_rotation()
w._cancel_placing()
check("cancel: no new point; the turn stays and is a normal step",
      len(w._landmarks) == n_lm + 1 and abs(c1.free_rotation() - r_c) < 1e-6
      and w._undo_stack and not w._undo_stack[-1].get("placing"))
w._undo()
check("… Undo turns it back", abs(c1.free_rotation() - r_c) > 5)

# a guide: Clear is a step
g_v = [(20.0, 60.0), (100.0, 50.0), (180.0, 70.0)]
w._guides[2] = {"vertices": list(g_v), "curve": coreg.smooth_curve(g_v),
                "frame": 0}
gd.canvas.set_coreg_guide(g_v, w._guides[2]["curve"])
w._clear_guide(2)
check("Clear a guide", not gd.canvas.coreg_vertices)
w._undo()
check("Undo → the guide back (data and drawn)",
      w._guides[2]["vertices"] == g_v and gd.canvas.coreg_vertices == g_v)
# a guide edit through the canvas (a vertex moved): one step
gd.canvas.pressed.emit()
gd.canvas.coreg_guide_changed.emit([(25.0, 60.0)] + g_v[1:])
w._on_guide_changed(2, [(25.0, 60.0)] + g_v[1:])
gd.canvas.coreg_guide_changed.emit([(30.0, 60.0)] + g_v[1:])
w._on_guide_changed(2, [(30.0, 60.0)] + g_v[1:])
w._undo()
check("a guide edit (one gesture, several moves) → one Undo",
      w._guides[2]["vertices"] == g_v, w._guides[2]["vertices"])

w.retranslate_ui()
check("retranslate keeps the Undo / Redo texts",
      w._undo_btn.text() != "" and w._redo_btn.text() != "")
w.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
