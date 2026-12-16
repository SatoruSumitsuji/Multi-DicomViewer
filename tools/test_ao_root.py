# -*- coding: utf-8 -*-
"""Ao 基部点 (user 2026-12-02): entering CoronaryTreeモード asks for one
point on the aortic root (2026-12-11: like the MV-AoV point — the
centreline crossing onto it, then the red 「AortaRoute」; a left-click on the
image no longer sets it); a trunk's
(LM / LAD / LCX / RCA) end nearer it is PROXIMAL — the order the points
were placed in no longer matters (an RCA stored distal → proximal gave a
wrong territory). Kept in the .corotree.json. Auto-Track from either end.
Synthetic CT, real MainWindow + real mouse events, fake HOME, no dialogs.

    python tools/test_ao_root.py
"""
import os
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)

app = QApplication.instance() or QApplication([])
boxes = []
QMessageBox.exec = lambda self, *a, **k: 0   # no real window (LMend 12-15)
QMessageBox.information = staticmethod(
    lambda *a, **k: boxes.append(a[1] if len(a) > 1 else "")
    or QMessageBox.StandardButton.Ok)
for nm in ("warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import make_test_data as mk  # noqa: E402
from multi_dicomviewer.core.coronary_territory import CoronaryTree  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402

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


# ---- core: the trunks by the Ao point ------------------------------------
AO = np.array([0.0, 0.0, 0.0])
line = np.array([[10.0 + 2 * i, 0.0, 0.0] for i in range(20)])   # 10 → 48
tree = CoronaryTree()
tree.add_root("rca", "RCA", "RCA", line[::-1].copy())     # stored distal first
tree.add_vessel("b1", "b1", "branch", np.array(
    [[40.0, 0.0, 30.0], [40.0, 0.0, 12.0]]))               # unattached, toward
check("no Ao point: a trunk as stored (first = proximal)",
      not tree.runs_reversed("rca") and tree.proximal_idx("rca") == 0)
flipped = tree.set_ao_root(AO)
check("Ao point set: the RCA stored distal→proximal is turned round",
      flipped == ["rca"] and np.allclose(tree.vessels["rca"].points[0],
                                         [10.0, 0.0, 0.0]))
check("… now proximal first (territory reads it so)",
      not tree.runs_reversed("rca") and tree.proximal_idx("rca") == 0)
tree.vessels["rca"].points = tree.vessels["rca"].points[::-1].copy()
check("a trunk reversed again: territory still takes the end nearer the "
      "Ao point as proximal", tree.runs_reversed("rca")
      and tree.proximal_idx("rca") == tree.vessels["rca"].n - 1)
check("an unattached branch: proximal = its end nearer the Ao point",
      tree.runs_reversed("b1"))
d = tree.to_json()
t2 = CoronaryTree.from_json(d)
check("kept in the .corotree.json", d.get("ao_root") == [0.0, 0.0, 0.0]
      and t2.ao_root is not None and np.allclose(t2.ao_root, AO))
check("an old file without it: none", CoronaryTree.from_json(
    {"vessels": []}).ao_root is None)

# ---- Auto-Track from either end ------------------------------------------
o = SimpleNamespace(_mode="3D", _vol=np.zeros((2, 2, 2)), _measures={"B": [
    {"type": "polyline", "_lv": None, "pts": [(0, 0), (1, 1), (2, 2)],
     "pts3d": [(0, 0, 0), (1, 1, 1), (2, 2, 2)]}]})
o._coro_work_on = lambda: True
ok = types.MethodType(CPRMixin._cpr_autotrack_ok, o)
check("Auto-Track offered on BOTH end points (not the middle)",
      ok("B", 0, 0) and ok("B", 0, 2) and not ok("B", 0, 1))
rev = []
o2 = SimpleNamespace(_measures={"B": [{"pts3d": [(0, 0, 0)]}]},
                     _cpr_fork_marks=None)
o2._cpr_reverse_line = lambda w, mi: rev.append((w, mi))
at = types.MethodType(CPRMixin._cpr_autotrack, o2)
at("B", 0)
check("from the last point: the line as it is", rev == [])
at("B", 0, from_start=True)
check("from the first point: the line turned round first (own Ctrl+Z)",
      rev == [("B", 0)])

# ---- viewer: entering CoronaryTreeモード asks for it ------------------------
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
boxes.clear()
v._ct_switch_inplace("coronary")
QTest.qWait(100)
check("CoronaryTreeモード: the Ao point asked for (a message + click armed)",
      getattr(v, "_coro_ao_pick", False) and len(boxes) == 1, boxes)
check("… the 「AortaRoute」 button shows it (pressed = red)",
      v._coro_ao_btn.isChecked()
      and v._coro_ao_btn.text() == t("AortaRoute"))
cv = v.canvas_b
LB = Qt.MouseButton.LeftButton
p = QPointF(cv.width() * 0.5, cv.height() * 0.5)
for typ, btn in ((QEvent.Type.MouseButtonPress, LB),
                 (QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton)):
    QApplication.sendEvent(cv, QMouseEvent(
        typ, p, cv.mapToGlobal(p), LB, btn, Qt.KeyboardModifier.NoModifier))
    app.processEvents()
uid = m._active.shown_series_uid()
w = getattr(m, "_corotree_win", None)
ao = w.ao_root_for_series(uid) if w is not None else None
check("a left-click on the image does NOT set it (still red)",
      ao is None and v._coro_ao_pick, (ao, v._coro_ao_pick))
X = np.asarray(v._center, float).copy()       # the centreline crossing
v._coro_ao_btn.click()                        # the red button
app.processEvents()
w = getattr(m, "_corotree_win", None)
ao = w.ao_root_for_series(uid) if w is not None else None
check("the red button sets it at the crossing (kept with the CT's tree)",
      ao is not None and np.allclose(ao, X) and not v._coro_ao_pick,
      (ao, X))
check("… the button: not pressed",
      not v._coro_ao_btn.isChecked())
check("an 「AoRoute点」 button heads the CPR row too (Draw's left)",
      getattr(v, "_coro_ao_btn2", None) is not None
      and v._coro_ao_btn2 in v._coro_ao_btns)
check("set: both buttons green (background)",
      all("background:#2e8b57" in b.styleSheet().split(":checked")[0]
          for b in v._coro_ao_btns),
      [(b.text(), b.styleSheet()) for b in v._coro_ao_btns])
QTest.qWait(100)
# the AoRoute点 on the image: a green + at the crossing
pb = v.pane["B"]
am = getattr(pb, "ao_mark", None)
ok_pos, info = False, None
if am is not None and am.GetVisibility():
    x, y, _z = am.GetPosition()
    ex, ey = v._world3d_to_out("B", X)
    info = (x, y, ex, ey)
    ok_pos = abs(x - ex) < 0.5 and abs(y - ey) < 0.5
check("set: a green + on the image, at the crossing", ok_pos
      and am.GetTextProperty().GetColor()[1] > 0.8, info)
check("… none on the other pane's VR / not shown twice",
      v._coro_ao_mark_pt("B") is not None)
v._ct_switch_inplace("standard")
QTest.qWait(100)
check("outside CoronaryTreeモード: no +",
      v._coro_ao_mark_pt("B") is None and not am.GetVisibility())
boxes.clear()
v._ct_switch_inplace("coronary")
QTest.qWait(100)
check("entering again: not asked (it is set)",
      not getattr(v, "_coro_ao_pick", False) and boxes == [])
v._coro_ao_btn.click()
app.processEvents()
check("the button: set it again (armed)", v._coro_ao_pick)
v._center = X + np.array([5.0, 0.0, 0.0])     # the crossing moved
v._coro_ao_btn2.click()
app.processEvents()
check("pressed again (red): set anew at the crossing (green)",
      not v._coro_ao_pick and not v._coro_ao_btn2.isChecked()
      and np.allclose(w.ao_root_for_series(uid), X + [5.0, 0.0, 0.0]))

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
