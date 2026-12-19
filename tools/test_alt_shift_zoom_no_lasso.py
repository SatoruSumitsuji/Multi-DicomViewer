# -*- coding: utf-8 -*-
"""Alt+Shift+drag in CoronaryTree mode zooms BOTH panes — it drew the line-
ends lasso (水色の折れ線・領域) instead (user 2026-12-02). Shift+drag (no
Alt) is still the lasso; Alt = the view tools (計測中は Alt), Shift = both.
Synthetic CT folder, real MainWindow + real mouse events on the canvas,
fake HOME, no dialogs.

    python tools/test_alt_shift_zoom_no_lasso.py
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

from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import make_test_data as mk  # noqa: E402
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


D = os.path.join(HOME, "data")
mk.make_ct(D, slices=40, size=128)
m = MainWindow()
m.resize(1400, 900)
m.show()
app.processEvents()
m._load_paths([os.path.join(D, "ct")], m._panes[0])
check("a CT shown", wait(lambda: m._active.shown_series_uid() is not None))
QTest.qWait(300)
v = m._active.current_viewer()
if getattr(v, "_mode", "") != "3D" and hasattr(v, "_set_mode"):
    v._set_mode("3D")
    app.processEvents()

# CoronaryTree work with line ends on screen (the lasso is live); 計測中
bands = []
v._coro_end_sel_ok = lambda which: True
v._coro_end_sel_clear = lambda: None
v._cpr_band_start = lambda *a, **k: bands.append(a)
v._meas_on, v._meas_type = True, None
v._tool = "ZOOM"
cv = v.canvas_a
SH = Qt.KeyboardModifier.ShiftModifier
ALT = Qt.KeyboardModifier.AltModifier
LB = Qt.MouseButton.LeftButton


def send(typ, x, y, mods, btns):
    p = QPointF(x, y)
    ev = QMouseEvent(typ, p, cv.mapToGlobal(p), LB if typ != QEvent.Type
                     .MouseMove else Qt.MouseButton.NoButton, btns, mods)
    QApplication.sendEvent(cv, ev)
    app.processEvents()


def scales():
    return {k: v.pane[k].ren.GetActiveCamera().GetParallelScale()
            for k in ("A", "B")}


def drag(mods):
    bands.clear()
    s0 = scales()
    x, y = cv.width() * 0.3, cv.height() * 0.3
    send(QEvent.Type.MouseButtonPress, x, y, mods, LB)
    for i in range(1, 6):
        send(QEvent.Type.MouseMove, x, y + 8 * i, mods, LB)
    send(QEvent.Type.MouseButtonRelease, x, y + 40, mods,
         Qt.MouseButton.NoButton)
    s1 = scales()
    return bool(bands), {k: abs(s1[k] - s0[k]) > 1e-6 for k in ("A", "B")}


lasso, zoomed = drag(ALT | SH)
check("Alt+Shift+drag: no lasso", not lasso)
check("… zooms BOTH panes", zoomed == {"A": True, "B": True}, zoomed)
lasso, zoomed = drag(ALT)
check("Alt+drag: no lasso, zooms this pane only",
      not lasso and zoomed == {"A": True, "B": False}, (lasso, zoomed))
lasso, zoomed = drag(SH)
check("Shift+drag (no Alt): still the line-ends lasso", lasso)

# 赤枠 (Measure off — user 2026-12-19: 赤枠なのに Alt+ was needed: the
# Shift+drag for both panes drew the lasso once the LM line was there)
v._meas_on = False
v._update_active_frames()
f = v._frames[v._active_pane].styleSheet()
check("Measure off: the frame is red (no Alt needed)", "#ff2020" in f, f)
lasso, zoomed = drag(SH)
check("赤枠 Shift+drag off the line ends: no lasso — zooms BOTH panes",
      not lasso and zoomed == {"A": True, "B": True}, (lasso, zoomed))
lasso, zoomed = drag(Qt.KeyboardModifier.NoModifier)
check("赤枠 plain drag: zooms this pane (no Alt)",
      not lasso and zoomed == {"A": True, "B": False}, (lasso, zoomed))
x0, y0 = cv.width() * 0.3, cv.height() * 0.3
v._coro_line_ends = lambda: [("v1", "last", None)]
v._coro_end_screen = lambda which, P: (x0, y0)
lasso, zoomed = drag(SH)
check("赤枠 Shift+press ON a line end: the lasso / toggle as before", lasso)
src = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text(
    "utf-8")
check("pygfx: the same rule (_coro_end_lasso_ok)",
      "if self._coro_end_lasso_ok(key, x, y):" in src)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
