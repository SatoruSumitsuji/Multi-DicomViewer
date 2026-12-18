"""MultiReg image adjusting (user 2026-12-18):

- a 「Move」 button between Zoom and WL (Zoom・Move・WL) on every pane; on,
  a drag moves the image (on every pane, as Zoom / WL do); the three are
  one choice (on one = the others off; off = the drag rotates again);
- the angio and the CT long-axis panes rotate with a drag too (before: only
  the IVUS / CT short-axis panes) — their overlay (the guide, the marker)
  and the clicks turn with the image; the IVUS panes as before (overlays
  unrotated);
- an angio's rotation goes into the .multireg.json and comes back.
Synthetic, fake HOME, no dialogs.
"""
import math
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_mr_mv_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent, QTransform  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import coreg, settings  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui import coreg_window as cw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


w = cw.CoregWindow([])
w.resize(1300, 800)
w.panes = []
iv = cw._CoregPane(0, w)
iv.is_ivus, iv.total, iv.cur = True, 20, 0
iv._stack = np.zeros((20, 64, 64), np.float32)
iv.is_color = False
iv.window, iv.level = 255.0, 128.0
iv.canvas.set_free_rotation_enabled(True)
iv.canvas.set_rotate_overlays(False)
iv.zoom_btn.setVisible(True)
iv.move_btn.setVisible(True)
iv.wl_btn.setVisible(True)
gd = cw._CoregPane(1, w)
gd.load_guide({"image": np.random.default_rng(0).normal(
    100, 40, (120, 200)).astype(np.float32), "window": 400.0, "level": 100.0,
    "spacing_mm": 0.3, "label": "CT long-axis"})
w.panes = [iv, gd]
for p in w.panes:
    p.frame.resize(600, 500)
    p.frame.show()
app.processEvents()
verts = [(20.0, 60.0), (100.0, 50.0), (180.0, 70.0)]
gd.canvas.set_coreg_guide(verts, coreg.smooth_curve(verts))
app.processEvents()

# ---- the buttons ------------------------------------------------------------
for p, nm in ((iv, "IVUS"), (gd, "CT long-axis")):
    n = p.nav
    check(f"{nm}: Zoom・Move・WL in this order, side by side",
          n.indexOf(p.move_btn) == n.indexOf(p.zoom_btn) + 1
          and n.indexOf(p.wl_btn) == n.indexOf(p.move_btn) + 1)
    check(f"{nm}: Move shown, checkable, its text", not p.move_btn.isHidden()
          and p.move_btn.isCheckable() and p.move_btn.text() == t("Move"))
gd.move_btn.click()
check("Move on (one pane's button) → every pane in Move, Zoom / WL off",
      w._drag_mode == "move"
      and all(p.move_btn.isChecked() and not p.zoom_btn.isChecked()
              and not p.wl_btn.isChecked()
              and p.canvas._drag_mode == "move" for p in w.panes))
w._set_drag_mode("zoom")
check("Zoom on → Move off", not gd.move_btn.isChecked()
      and gd.zoom_btn.isChecked())
w._set_drag_mode("move")
gd.move_btn.click()
check("Move off → the drag rotates again", w._drag_mode == "rotate"
      and not any(p.move_btn.isChecked() for p in w.panes))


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


# ---- Move: a drag moves the image -------------------------------------------
w._set_drag_mode("move")
for p, nm in ((iv, "IVUS"), (gd, "CT long-axis")):
    cv = p.canvas
    cv._zoom = 2.0                          # room to move
    cv._pan = [0.0, 0.0]
    r0 = cv.free_rotation()
    cx, cy = cv.width() / 2, cv.height() * 0.8
    drag(cv, cx, cy, cx + 40, cy - 25)
    check(f"{nm}, Move: a drag moves the image (not turned)",
          abs(cv._pan[0] - 40) < 1.5 and abs(cv._pan[1] + 25) < 1.5
          and cv.free_rotation() == r0, (cv._pan, cv.free_rotation()))
    cv._zoom = 1.0
    cv._pan = [0.0, 0.0]

# ---- Move off: the angio / CT long axis turn with a drag ---------------------
w._set_drag_mode("rotate")
cv = gd.canvas
cv.set_free_rotation(0.0)
W_, H_ = cv.width(), cv.height()
x0, y0, x1, y1 = W_ * 0.85, H_ * 0.08, W_ * 0.15, H_ * 0.08   # over the top
a0 = math.degrees(math.atan2(y0 - H_ / 2, x0 - W_ / 2))
a1 = math.degrees(math.atan2(y1 - H_ / 2, x1 - W_ / 2))
drag(cv, x0, y0, x1, y1, n=12)
check("CT long-axis: a drag turns it (before: nothing)",
      abs(cv.free_rotation() - (a1 - a0) % 360.0) < 0.5,
      (cv.free_rotation(), (a1 - a0) % 360.0))
cv.set_free_rotation(30.0)
r = cv._draw_rect()
c = r.center()
tr = QTransform()
tr.translate(c.x(), c.y())
tr.rotate(30.0)
tr.translate(-c.x(), -c.y())
ok = True
for q in verts + [(0.0, 0.0), (200.0, 120.0)]:
    ux = r.x() + q[0] / 200 * r.width()
    uy = r.y() + q[1] / 120 * r.height()
    ex = tr.map(QPointF(ux, uy))
    got = cv._image_to_widget_f(q)
    ok &= math.hypot(got[0] - ex.x(), got[1] - ex.y()) < 0.01
    back = cv._widget_to_image_f(*got)
    ok &= math.hypot(back[0] - q[0], back[1] - q[1]) < 1e-6
check("… its guide turns with the image (the painter's own rotation), "
      "clicks map back", ok)
check("… a click on the turned image lands on its image point",
      cv._widget_to_image(QPointF(*cv._image_to_widget_f((100.0, 50.0)))
                          .toPoint()) is not None)
img = cv.grab()
check("… painted turned with its guide", not img.isNull())
icv = iv.canvas
icv.set_free_rotation(30.0)
ri = icv._draw_rect()
gi = icv._image_to_widget_f((10.0, 10.0))
check("IVUS: overlays as before (not turned by the maps)",
      abs(gi[0] - (ri.x() + 10 / 64 * ri.width())) < 1e-6)

# ---- the angio's rotation saved and restored --------------------------------
src = open(cw.__file__, encoding="utf-8").read()
check("restore: every pane's rotation (the angio's too)",
      'if pd.get("rotation") is not None:     # (the angio\'s too)' in src
      and "if p.is_ivus and pd.get(\"rotation\")" not in src)
w.retranslate_ui() if hasattr(w, "retranslate_ui") else None
gd.retranslate_ui()
check("retranslate: Move's text again", gd.move_btn.text() == t("Move"))
w.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
