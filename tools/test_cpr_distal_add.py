# -*- coding: utf-8 -*-
"""「遠位点の追加」 (user 2026-12-19) on a CPR line's right-click: the most
distal point shown (crossing / image centre), points added beyond it as
placed — no 3 mm band points, no Auto, the view not locked (Rotation /
Paging usable) — and confirmed with the right-click or SaveEdit / SaveNext
/ SaveExit (those buttons usable while adding). The distal end = the end
farther from the AoRoute点. Plus: the CPR line's menu is moved by dragging
its frame (menu_drag). Real VTK CTViewer; fake HOME; no dialogs.

    python tools/test_cpr_distal_add.py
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
line = [[8.0, 20.0, 15.0], [14.0, 20.0, 15.0], [20.0, 20.0, 15.0],
        [26.0, 20.0, 15.0], [32.0, 20.0, 15.0]]
v._cpr_apply_saved([list(q) for q in line], None, {}, keep_view=True)
app.processEvents()
src, mi = v._cpr["src"], v._cpr["src_mi"]
m = v._measures[src][mi]
m["_cpr_src"] = True
m["id"] = m.get("id") or 41
v._center = np.array([20.0, 30.0, 20.0])

PICK = {"label": None}
orig_exec = QMenu.exec


def pick(self, *a, **k):
    for x in self.actions():
        if not x.isSeparator() and x.text() == PICK["label"]:
            return x
    return None


QMenu.exec = pick
PICK["label"] = t("遠位点の追加")
p0 = np.asarray(v._cpr_screen_xy(src, m["pts"][1]), float)
p1 = np.asarray(v._cpr_screen_xy(src, m["pts"][2]), float)
mid = 0.5 * (p0 + p1)
v._outline_right(src, mi, float(mid[0]), float(mid[1]))
QMenu.exec = orig_exec
app.processEvents()
d = v._draft
check("遠位点の追加: the line is open for adding (its draft)",
      isinstance(d, dict) and d.get("_distal_add") and v._cpr is None
      and d.get("resume_id") == m["id"], d and list(d))
check("… from the distal end (the last point, no AoRoute)",
      d and np.allclose(d["pts3d"][-1], line[-1]))
check("… the most distal point shown (the crossing on it)",
      np.allclose(v._center, line[-1], atol=1e-6), v._center)
check("… no 3 mm band, the view not locked (Rotation / Paging usable)",
      d.get("_band_n0") is None and not v._seed_view_locked())
check("… no Auto (the points as placed)", not v._cpr_auto_on())
check("… SaveEdit / SaveNext / SaveExit usable",
      v._cpr_save_edit_btn.isEnabled() and v._cpr_register_btn.isEnabled()
      and v._cpr_save_exit_btn.isEnabled())
# two points added beyond the end
for x in (38.0, 44.0):
    P = np.array([x, 20.0, 15.0])
    d["pts3d"].append(P)
    d["pts"].append(v._world3d_to_out(d["pane"], P))
check("… still not locked with points added (no band)",
      not v._band_resume_active() and not v._seed_view_locked())
v._cpr_register_btn.click()                      # SaveNext
app.processEvents()
files = sorted(x for x in os.listdir(FD) if x.endswith(".cpr.json"))
ctrl = (json.load(open(os.path.join(FD, files[0]), encoding="utf-8"))
        .get("ctrl") if files else None)
check("SaveNext: confirmed and saved (one file)",
      v._draft is None and len(files) == 1, files)
check("… the line + the 2 points exactly (no 3 mm points between)",
      ctrl is not None and len(ctrl) == 7
      and np.allclose(ctrl, line + [[38.0, 20.0, 15.0], [44.0, 20.0, 15.0]],
                      atol=1e-6), ctrl)

# the distal end = the end farther from the AoRoute点
mm = {"pts": [(0, 0), (1, 0), (2, 0)],
      "pts3d": [[30.0, 0, 0], [20.0, 0, 0], [10.0, 0, 0]]}
v._coro_ao_root = lambda: np.array([31.0, 0.0, 0.0])
check("distal end: the end farther from the AoRoute (here the last)",
      v._cpr_distal_end_vi(mm) == 2)
v._coro_ao_root = lambda: np.array([9.0, 0.0, 0.0])
check("… (the first when that is farther: the line drawn distal → "
      "proximal)", v._cpr_distal_end_vi(mm) == 0)

# source checks: the confirm by the buttons, the pygfx viewer the same
mx = (ROOT / "multi_dicomviewer/viewers/cpr_mixin.py").read_text("utf-8")
i = mx.find("def _cpr_register_to_tree(")
check("SaveEdit / SaveNext / SaveExit confirm a 遠位点の追加 first",
      0 < mx.find("self._cpr_distal_flush()", i) < mx.find(
          "ok = self._cpr_register_to_tree_impl", i))
gs = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text("utf-8")
check("pygfx: the 遠位点の追加 pick handled on both menus",
      gs.count("self._cpr_distal_add_run(which, mi)") == 2)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
