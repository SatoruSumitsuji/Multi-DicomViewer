# -*- coding: utf-8 -*-
"""「CPR線を削除」 on the line open in the short axis (user 2026-12-19: the
short axis stayed open on the deleted line — SaveNext then said there was
no short axis to save):

- the short axis is closed with it (as Exit, nothing saved), the Save
  buttons greyed; from the outline menu and the edit-point menu alike;
- a Save with the short axis left open on a line gone some other way →
  「保存する CPR 線がありません」, nothing written, the short axis closed;
- deleting ANOTHER line listed before the open one keeps the short axis on
  its own line.

Real VTK CTViewer (else pygfx); fake HOME; no dialogs.

    python tools/test_cpr_delete_open_line.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_cprdel_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
MSG = []
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: MSG.append(a[2] if len(a) > 2 else "")
        or QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
try:
    from multi_dicomviewer.viewers import ct_viewer as ctv
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((60, 80, 80), -80, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="del-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "del")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
v._meas_on = True
FD = os.path.join(HOME, "CPR@001")
os.makedirs(FD)
v._cpr_next_dirs = {v._cpr_series_uid(): FD}
line = [[8.0, 20.0, 15.0], [14.0, 20.0, 15.0], [20.0, 20.0, 15.0],
        [26.0, 20.0, 15.0]]
DEL = t("CPR線を削除")


def open_line(pts):
    v._cpr_apply_saved([list(q) for q in pts], None, {}, keep_view=True)
    app.processEvents()
    s_, i_ = v._cpr["src"], v._cpr["src_mi"]
    v._measures[s_][i_]["_cpr_src"] = True
    return s_, i_


def pick(self, *a, **k):
    for x in self.actions():
        if not x.isSeparator() and x.text() == DEL:
            return x
    return None


orig_exec = QMenu.exec


def delete_by_menu(src, mi, handle=False):
    m = v._measures[src][mi]
    QMenu.exec = pick
    if handle:
        v._handle_right(src, (mi, 1), *v._cpr_screen_xy(src, m["pts"][1]))
    else:
        p0 = np.asarray(v._cpr_screen_xy(src, m["pts"][1]), float)
        p1 = np.asarray(v._cpr_screen_xy(src, m["pts"][2]), float)
        mid = 0.5 * (p0 + p1)
        v._outline_right(src, mi, float(mid[0]), float(mid[1]))
    QMenu.exec = orig_exec
    app.processEvents()


def saves_off():
    return not (v._cpr_register_btn.isEnabled()
                or v._cpr_save_edit_btn.isEnabled()
                or v._cpr_save_exit_btn.isEnabled())


# ---- the outline menu --------------------------------------------------------
src, mi = open_line(line)
check("the line open: the Save buttons usable",
      v._cpr is not None and v._cpr_register_btn.isEnabled())
delete_by_menu(src, mi)
check("CPR線を削除 (outline menu): the line gone, its short axis closed",
      not v._measures[src] and v._cpr is None, (len(v._measures[src]),
                                                v._cpr is not None))
check("… the Save buttons greyed (nothing to save)", saves_off())

# ---- the edit-point menu ------------------------------------------------------
src, mi = open_line(line)
delete_by_menu(src, mi, handle=True)
check("CPR線を削除 (edit-point menu): gone, the short axis closed",
      not v._measures[src] and v._cpr is None and saves_off())

# ---- the short axis left on nothing → told, closed ---------------------------
src, mi = open_line(line)
del v._measures[src][mi]                         # (gone some other way)
MSG.clear()
ok = v._cpr_register_to_tree()
check("short axis on nothing: SaveNext told 「保存する CPR 線がありません」, "
      "the short axis closed", not ok and len(MSG) == 1 and v._cpr is None
      and not os.listdir(FD), (MSG, v._cpr is not None))

# ---- another line before the open one -----------------------------------------
v._measures[src] = []
other = {"id": 7, "type": "polyline", "pane": src,
         "pts": [(1.0, 1.0), (5.0, 1.0), (9.0, 1.0)]}
v._measures[src].append(other)
src, mi = open_line(line)
m_open = v._measures[src][mi]
check("(setup) the open line after the other one", mi == 1, mi)
v._cpr_line_deleting(src, 0)
v._cpr_line_deleted(src, other)
check("another line (before it) deleted: the short axis still on its own "
      "line", v._cpr is not None and v._cpr["src_mi"] == 0
      and v._cpr_src_measure() is m_open)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
