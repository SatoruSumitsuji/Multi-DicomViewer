# -*- coding: utf-8 -*-
"""Right-click on the LMend's TEXT and on the AoRoute + (user 2026-12-21):

* the 「LMend」 label takes the right-click like its circle — 「LMend を
  削除」「LMend を非表示」 (was the circle only)
* the green + of the AoRoute点 takes a right-click: 「AoRoute を非表示」
  (shown again from the AoRoute button's right-click)
* neither while a line is being clicked (its right-click confirms it)

Real viewer (VTK on Windows, else pygfx): presses through the canvas. Fake
HOME; no real dialogs / menus.

    python tools/test_mark_label_ao_hit.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMessageBox.exec = lambda self: 0
MENU = {"pick": -1, "texts": [], "n": 0}


def _menu_exec(self, *a, **k):             # no real menu: one action chosen
    acts = [x for x in self.actions() if not x.isSeparator()]
    MENU["texts"] = [x.text() for x in acts]
    MENU["n"] += 1
    i = MENU["pick"]
    return acts[i] if 0 <= i < len(acts) else None


QMenu.exec = _menu_exec
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

PYGFX = bool(os.environ.get("MDV_PYGFX"))
if PYGFX:
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv
else:
    try:
        from multi_dicomviewer.viewers import ct_viewer as ctv
    except Exception:                                    # noqa: BLE001
        from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv
        PYGFX = True

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


H = 0.5
vol = np.full((60, 80, 80), -50, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(H, H),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=H,
                   patient_basis=None, series_uid="mk-uid")
v = ctv.CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "mk")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace()     # points kept locally
v._coronary_mode = True
v._coronary_sync_ui()
v._cc_set(False)
CPR = os.path.normpath(os.path.join(HOME, "cpr"))
os.makedirs(CPR, exist_ok=True)
v._src_dir = os.path.join(HOME, "study", "ct")
os.makedirs(v._src_dir, exist_ok=True)
v._cpr_next_dirs = {v._cpr_series_uid(): CPR}
v._coro_lm_ask_dir = lambda base: base
v._coronary_mode = False                         # (the row: not under way)
app.processEvents()

pc = np.asarray(v._pc["B"], float)
u, vv, _n = (np.asarray(a, float) for a in v._frame["B"])
A = pc - 9.0 * u + 7.0 * vv                      # AoRoute
B = pc + 6.0 * u - 5.0 * vv                      # LMend
v._center = A.copy()
v._coro_ao_set(A)
lm_b = v._coro_ao_btn2.lm_btns[0]
v._center = B.copy()
lm_b.click()
lm_b.click()                                     # red → set → green
app.processEvents()
if hasattr(v, "_refresh"):
    v._refresh()
app.processEvents()


def to_qt(key, x, y):
    if hasattr(v, "_world_to_qt"):
        return v._world_to_qt(key, x, y)
    return v._world_to_screen(key, x, y)


mk = [m for m in v._coro_lm_mark_pts("B") if m[0] == "LM"]
check("the LMend mark drawn on pane B", len(mk) == 1, mk)
ao = v._coro_ao_mark_pt("B")
check("the AoRoute + drawn on pane B", ao is not None)
k, i, lab, _c, (mx, my) = mk[0]
qx, qy = to_qt("B", mx, my)
ax, ay = to_qt("B", ao[0], ao[1])
x0, y0, x1, y1 = v._coro_lm_label_box("B", qx, qy, lab)
tx, ty = (x0 + x1) / 2.0, (y0 + y1) / 2.0
tr = x1 - 2.0, (y0 + y1) / 2.0                   # the text's right end
check("the label box: up-right of the circle, about the text's size",
      x1 > qx + 15 and y1 < qy + 4 and 20 < x1 - x0 < 140
      and 8 < y1 - y0 < 40, (qx, qy, x0, y0, x1, y1))
check("the marks far apart on the screen (the test's layout)",
      np.hypot(ax - qx, ay - qy) > 60, (ax, ay, qx, qy))
check("the text's right end is beyond the circle's reach (10 px)",
      np.hypot(tr[0] - qx, tr[1] - qy) > v._LM_HIT_PX, tr)

check("hit: the circle → LMend", v._coro_lm_hit("B", qx, qy) == ("LM", 0))
check("hit: the text's centre → LMend",
      v._coro_lm_hit("B", tx, ty) == ("LM", 0), (tx, ty))
check("hit: the text's right end → LMend",
      v._coro_lm_hit("B", *tr) == ("LM", 0), tr)
check("no hit: well right of the text",
      v._coro_lm_hit("B", x1 + 25, ty) is None)
check("no hit: well below the circle",
      v._coro_lm_hit("B", qx, qy + 30) is None)
check("hit: the AoRoute + centre → AoRoute",
      v._coro_lm_hit("B", ax, ay) == ("AoRoute", 0), (ax, ay))
check("hit: on the + arm (8 px right) → AoRoute",
      v._coro_lm_hit("B", ax + 8, ay) == ("AoRoute", 0))
check("no hit: 25 px off the +",
      v._coro_lm_hit("B", ax + 25, ay + 25) is None)


def rpress(sx, sy):
    """A plain right press (and its release) on pane B."""
    n0 = MENU["n"]
    if PYGFX:
        v._on_down("B", {"button": 2, "x": float(sx), "y": float(sy),
                         "modifiers": ()})
        app.processEvents()
        v._on_up("B", {"button": 2, "x": float(sx), "y": float(sy),
                       "modifiers": ()})
    else:
        from PyQt6.QtCore import QEvent, QPointF, Qt
        from PyQt6.QtGui import QMouseEvent
        cv = v.pane["B"].canvas
        for typ, btns in ((QEvent.Type.MouseButtonPress,
                           Qt.MouseButton.RightButton),
                          (QEvent.Type.MouseButtonRelease,
                           Qt.MouseButton.NoButton)):
            ev = QMouseEvent(typ, QPointF(sx, sy),
                             QPointF(cv.mapToGlobal(QPointF(sx, sy))),
                             Qt.MouseButton.RightButton, btns,
                             Qt.KeyboardModifier.NoModifier)
            (cv.mousePressEvent if typ == QEvent.Type.MouseButtonPress
             else cv.mouseReleaseEvent)(ev)
    for _ in range(3):
        app.processEvents()
    return MENU["n"] > n0


def lm_drawn():
    return any(m[0] == "LM" for m in v._coro_lm_mark_pts("B"))


# ---- a line being clicked: the right-click is its own ---------------------
v._draft = {"type": "polyline", "pane": "B", "pts": [(0.0, 0.0)]}
check("a line being clicked: no mark hit (text / +)",
      v._coro_lm_hit("B", tx, ty) is None
      and v._coro_lm_hit("B", ax, ay) is None)
v._draft = None
v._coro_manual_live = True
check("ManualTrack live: no mark hit", v._coro_lm_hit("B", ax, ay) is None)
v._coro_manual_live = False

# ---- a real right press on the text → the mark menu -----------------------
MENU["pick"] = -1                                # (closed, nothing chosen)
opened = rpress(tx, ty)
check("right press on the 「LMend」 text → 「LMend を削除」「LMend を非表示」",
      opened and MENU["texts"] == [t("{m} を削除", m="LMend"),
                                   t("{m} を非表示", m="LMend")],
      MENU["texts"])
check("… nothing chosen: still drawn", lm_drawn())
MENU["pick"] = 1                                 # 「非表示」
rpress(tx, ty)
check("… 「LMend を非表示」 → hidden", not lm_drawn())
check("… the LMend still set (only the drawing)",
      "LM" in v._coro_lm_get()["ostia"])
v._coro_lm_set_hidden("LM", False)
check("(shown again from the button)", lm_drawn())

# ---- a real right press on the AoRoute + -----------------------------------
MENU["pick"] = -1
opened = rpress(ax, ay)
check("right press on the AoRoute + → 「AoRoute を非表示」",
      opened and MENU["texts"] == [t("{m} を非表示", m="AoRoute")],
      MENU["texts"])
check("… nothing chosen: still drawn", v._coro_ao_mark_pt("B") is not None)
MENU["pick"] = 0
rpress(ax, ay)
check("… chosen → the + hidden", v._coro_ao_mark_pt("B") is None)
check("… the AoRoute点 still set", v._coro_ao_root() is not None)
MENU["pick"] = 0
v._coro_lm_btn_menu("AoRoute")
check("AoRoute button right-click: 「AoRoute を表示」 → shown again",
      MENU["texts"][:1] == [t("{m} を表示", m="AoRoute")]
      and v._coro_ao_mark_pt("B") is not None, MENU["texts"])
MENU["pick"] = -1
n0 = MENU["n"]
rpress(ax + 40, ay + 40)
check("a right press away from the marks: no mark menu",
      MENU["texts"] != [t("{m} を非表示", m="AoRoute")] or MENU["n"] == n0,
      MENU["texts"])

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
