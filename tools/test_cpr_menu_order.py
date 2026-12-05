# -*- coding: utf-8 -*-
"""CPR line right-click menu order (user 2026-12-05): 選択を解除 ─ then
CPR線短軸再計算 (was 「このCPR線を短軸で再計算 (ReCalc)」), トレース再開,
点の追加 (outline), 点の削除, この点以降の遠位点全削除, 複数点の削除,
ここでCPR線を分割 (「する」 dropped); a plain polyline's menu unchanged.
Real VTK CTViewer; fake HOME; no dialogs.

    python tools/test_cpr_menu_order.py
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
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((60, 80, 80), -80, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="mo-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "mo")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
v._meas_on = True
line = [[8.0, 20.0, 15.0], [14.0, 20.0, 15.0], [20.0, 20.0, 15.0],
        [26.0, 20.0, 15.0], [32.0, 20.0, 15.0]]
v._cpr_apply_saved([list(q) for q in line], None, {}, keep_view=True)
app.processEvents()
src, mi = v._cpr["src"], v._cpr["src_mi"]
m = v._measures[src][mi]
m["_cpr_src"] = True

seen = []
orig_exec = QMenu.exec


def grab(self, *a, **k):
    seen.append([("—" if x.isSeparator() else x.text())
                 for x in self.actions()])
    return None


QMenu.exec = grab
REC, RES = t("CPR線短軸再計算"), t("Resume trace")
ADD, DEL = t("Add point"), t("Delete point")
CUT, MULTI = t("この点以降の遠位点全削除"), t("Delete multiple points")
SPLIT, DESEL = t("ここでCPR線を分割"), t("選択を解除 (Deselect)")

# the edit-point menu, on the distal end point (トレース再開 offered there)
k = len(m["pts"]) - 1
v._handle_right(src, (mi, k), *v._cpr_screen_xy(src, m["pts"][k]))
lab = seen[-1]
want = [DESEL, "—", REC, RES, DEL, CUT, MULTI]
check("edit-point menu: 選択を解除 ─ CPR線短軸再計算 / トレース再開 / "
      "点の削除 / 遠位点全削除 / 複数点の削除",
      lab[:len(want)] == want, lab)
check("… ここでCPR線を分割 next (if offered: tree line), the rest after",
      SPLIT not in lab or lab.index(SPLIT) == len(want), lab)

# the outline menu (between two points)
p0 = np.asarray(v._cpr_screen_xy(src, m["pts"][1]), float)
p1 = np.asarray(v._cpr_screen_xy(src, m["pts"][2]), float)
mid = 0.5 * (p0 + p1)
v._outline_right(src, mi, float(mid[0]), float(mid[1]))
lab = seen[-1]
want = [DESEL, "—", REC, RES, ADD, DEL, CUT, MULTI]
check("outline menu: 選択を解除 ─ CPR線短軸再計算 / トレース再開 / 点の追加 "
      "/ 点の削除 / 遠位点全削除 / 複数点の削除", lab[:len(want)] == want, lab)
check("the old long label is gone",
      t("このCPR線を短軸で再計算 (ReCalc)") not in lab
      and t("ここでCPR線を分割する") not in lab)

# a plain polyline (not a CPR line): its menu as it was
v._exit_cpr(keep_view=True)
v._measures[src].append({"id": 99, "type": "polyline",
                         "pts": [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]})
pmi = len(v._measures[src]) - 1
v._outline_right(src, pmi, *v._cpr_screen_xy(src, (2.5, 0.0)))
lab = seen[-1]
check("a plain polyline: 点の追加 still first (order unchanged)",
      lab and lab[0] == ADD, lab)
QMenu.exec = orig_exec

# ---- MV-AoV+Apex row (user 2026-12-05): … Save, Load, Exit, クリア, 非表示
lay = v._lv_grp_r2_valve_edit.layout()
row = [lay.itemAt(i).widget() for i in range(lay.count())]
names = {id(getattr(v, n)): n for n in (
    "_lv_ve_apex_set_btn", "_lv_ve_save_btn", "_lv_ve_load_btn",
    "_lv_ve_exit_btn", "_lv_ve_clear_btn", "_lv_ve_show_btn")}
seq = [names[id(w)] for w in row if id(w) in names]
check("MV-AoV+Apex row: Apex Set, Save, Load, Exit, クリア, 非表示",
      seq == ["_lv_ve_apex_set_btn", "_lv_ve_save_btn", "_lv_ve_load_btn",
              "_lv_ve_exit_btn", "_lv_ve_clear_btn", "_lv_ve_show_btn"], seq)
gs = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text("utf-8")
i_l = gs.find("self._lv_ve_load_btn,\n", gs.find("for b in (self._lv_ve_auto_btn"))
check("pygfx: the same order (Load, Exit, Clear, Hide)",
      i_l > 0 and gs[i_l:i_l + 200].replace(" ", "").startswith(
          "self._lv_ve_load_btn,\nself._lv_ve_exit_btn,\n"
          "self._lv_ve_clear_btn,self._lv_ve_show_btn"))

for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer/viewers" / f).read_text("utf-8")
    check(f"{f}: both menus ordered the same way",
          s.count("self._cpr_menu_order(menu, which, mi, desel_act, [") == 2
          and 't("CPR線短軸再計算")' in s)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
