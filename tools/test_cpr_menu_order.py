# -*- coding: utf-8 -*-
"""CPR line right-click menu (user 2026-12-05; re-ordered 2026-12-19):

    選択を解除
    ──
    遠位点の追加 / 途中点の追加 / 点の削除 / この点含め以降の遠位点全削除 /
    複数点の削除 / ここでCPR線を分割 / CPR線を削除
    ──
    スプライン解除 / 上書き保存 / 名前を付けて保存… / 色を変更 /
    透明度を変更 / コピー (+ the rest)

トレース再開 is gone from a CPR line's menu (遠位点の追加 instead),
CPR線短軸再計算 only while the line is not open; the menu is draggable by
its frame; a plain polyline's menu unchanged. VTK CTViewer (pygfx without VTK); fake HOME;
no dialogs.

途中点の追加 on the edit-point menu too (user 2026-12-20).
「番号を表示」 (✓) last in both menus (user 2026-12-21): the number by a CPR
line's first point hidden / shown for every CPR line, remembered; a plain
polyline keeps its number.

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

seen, drag = [], []
orig_exec = QMenu.exec


def grab(self, *a, **k):
    seen.append([("—" if x.isSeparator() else x.text())
                 for x in self.actions()])
    drag.append(getattr(self, "_mdv_drag", None) is not None)
    return None


QMenu.exec = grab
REC, RES = t("CPR線短軸再計算"), t("Resume trace")
DIST, MID = t("端点の追加"), t("途中点の追加")   # (端点 since 12-19)
DEL, CUT = t("Delete point"), t("この点含め以降の遠位点全削除")
MULTI, SPLIT = t("Delete multiple points"), t("ここでCPR線を分割")
CDEL, DESEL = t("CPR線を削除"), t("選択を解除 (Deselect)")
UNSP, SAVE, SAVEAS = t("UnSpline"), t("上書き保存 (Save)"), t("名前を付けて保存…")
COL, TRA = t("Change Color"), t("Change Transparency")
COPY = t("Copy (Ctrl+V to paste)")

# the outline menu (between two points) — the user's list exactly
p0 = np.asarray(v._cpr_screen_xy(src, m["pts"][1]), float)
p1 = np.asarray(v._cpr_screen_xy(src, m["pts"][2]), float)
mid = 0.5 * (p0 + p1)
v._outline_right(src, mi, float(mid[0]), float(mid[1]))
lab = seen[-1]
up = [DESEL, "—", DIST, MID, DEL, CUT, MULTI]
up += [SPLIT] if SPLIT in lab else []
up += [CDEL, "—"]
lo = [UNSP if UNSP in lab else t("Spline"), SAVE, SAVEAS, COL, TRA, COPY]
check("outline menu: 選択を解除 ─ 端点の追加 / 途中点の追加 / 点の削除 / "
      "この点含め以降の遠位点全削除 / 複数点の削除 / (分割) / CPR線を削除 ─",
      lab[:len(up)] == up, lab)
check("… ─ スプライン解除 / 上書き保存 / 名前を付けて保存 / 色 / 透明度 / コピー",
      lab[len(up):len(up) + len(lo)] == lo, lab)
check("… no トレース再開 / CPR線短軸再計算 (the line is open)",
      RES not in lab and REC not in lab, lab)
check("… the menu drags by its frame", drag[-1])

# the edit-point menu, on the distal end point
k = len(m["pts"]) - 1
v._handle_right(src, (mi, k), *v._cpr_screen_xy(src, m["pts"][k]))
lab = seen[-1]
up = [DESEL, "—", DIST, MID, DEL, CUT, MULTI]     # 途中点 too (12-20)
up += [SPLIT] if SPLIT in lab else []
up += [CDEL, "—", COL, TRA, COPY]
check("edit-point menu: the same order, 途中点の追加 under 端点の追加",
      lab[:len(up)] == up, lab)
check("… no トレース再開 on the end point", RES not in lab, lab)

# 途中点の追加 chosen on an edit point (user 2026-12-20): a point half-way
# to the next point (the last point: to the one before), 3-D too; the open
# short axis goes to it


def pick(label):
    def ex(self, *a, **k):
        seen.append([x.text() for x in self.actions()])
        for x in self.actions():
            if x.text() == label:
                return x
        return None
    return ex


n0 = len(m["pts3d"])
p3 = [list(map(float, q)) for q in m["pts3d"]]
QMenu.exec = pick(MID)
v._handle_right(src, (mi, 1), *v._cpr_screen_xy(src, m["pts"][1]))
m = v._measures[src][v._cpr["src_mi"]]
want = [(a + b) / 2.0 for a, b in zip(p3[1], p3[2])]
check("途中点の追加 on point 1: a point half-way to point 2 (3-D)",
      len(m["pts3d"]) == n0 + 1 and len(m["pts"]) == n0 + 1
      and np.allclose(m["pts3d"][2], want, atol=1e-6), m["pts3d"][:4])
check("… the short axis at the new point",
      v._cpr_at_ctrl() == 2, v._cpr_at_ctrl())
k = len(m["pts"]) - 1
p3 = [list(map(float, q)) for q in m["pts3d"]]
v._handle_right(src, (mi, k), *v._cpr_screen_xy(src, m["pts"][k]))
m = v._measures[src][v._cpr["src_mi"]]
want = [(a + b) / 2.0 for a, b in zip(p3[k - 1], p3[k])]
check("… on the last point: half-way to the one before",
      len(m["pts3d"]) == n0 + 2 and np.allclose(m["pts3d"][k], want,
                                                 atol=1e-6))
QMenu.exec = grab

# a CPR line NOT open: CPR線短軸再計算 heads the edit items
v._exit_cpr(keep_view=True)
m["_cpr_src"] = True
v._outline_right(src, mi, float(mid[0]), float(mid[1]))
lab = seen[-1]
check("not open: CPR線短軸再計算 then 端点の追加 / 途中点の追加",
      REC in lab and lab.index(DIST) == lab.index(REC) + 1
      and lab.index(MID) == lab.index(DIST) + 1, lab)
check("… CPR線を削除 before the separator, no トレース再開",
      CDEL in lab and lab[lab.index(CDEL) + 1] == "—" and RES not in lab,
      lab)

# a plain polyline (not a CPR line): its menu as it was
v._measures[src].append({"id": 99, "type": "polyline",
                         "pts": [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]})
pmi = len(v._measures[src]) - 1
v._outline_right(src, pmi, *v._cpr_screen_xy(src, (2.5, 0.0)))
lab = seen[-1]
check("a plain polyline: 点の追加 first, トレース再開 kept, 削除",
      lab and lab[0] == t("Add point") and RES in lab
      and lab[-1] == t("Delete") and DIST not in lab, lab)
check("… not made draggable", not drag[-1])
check("… no 番号を表示 there", t("番号を表示") not in lab, lab)

# 番号を表示 (user 2026-12-21)
NUM = t("番号を表示")
got_lab = {}
_rb = v._rebuild_labels if hasattr(v, "_rebuild_labels") else None
if _rb is not None:
    def _cap(p, labels, _o=_rb):
        got_lab[id(p)] = [s for s, _xy in labels]
        return _o(p, labels)
    v._rebuild_labels = _cap


def nums():
    got_lab.clear()
    v._redraw_meas(src)
    return got_lab.get(id(v.pane[src]), None)


v._outline_right(src, mi, float(mid[0]), float(mid[1]))
lab = seen[-1]
check("番号を表示: last in the outline menu, after a separator",
      lab[-2:] == ["—", NUM], lab)
k = len(m["pts"]) - 1
v._handle_right(src, (mi, k), *v._cpr_screen_xy(src, m["pts"][k]))
check("… and in the edit-point menu", seen[-1][-2:] == ["—", NUM],
      seen[-1])
n0 = nums()
check("shown at first: the CPR line's number drawn",
      v._cpr_num_shown() and (n0 is None or str(m["id"]) in n0), n0)


def choose(label, checked_out):
    def ex(self, *a, **k):
        for x in self.actions():
            if x.text() == label:
                checked_out.append(x.isChecked())
                x.trigger()
                return x
        return None
    QMenu.exec = ex


st0 = []
choose(NUM, st0)
v._outline_right(src, mi, float(mid[0]), float(mid[1]))
QMenu.exec = grab
n1 = nums()
check("chosen (was ✓): numbers hidden", st0 == [True]
      and not v._cpr_num_shown() and v._cpr_num_hidden_for(m), st0)
check("… the CPR line's number not drawn, the plain polyline's kept",
      n1 is None or (str(m["id"]) not in n1 and "99" in n1), n1)
check("… remembered", settings.load_ui_state("cpr_line_number_shown",
                                             True) is False)
st1 = []
choose(NUM, st1)
v._handle_right(src, (mi, k), *v._cpr_screen_xy(src, m["pts"][k]))
QMenu.exec = grab
n2 = nums()
check("chosen again (✓ off): numbers shown again", st1 == [False]
      and v._cpr_num_shown() and (n2 is None or str(m["id"]) in n2), st1)
v._cpr_num_on = None                             # a new session
check("… remembered as shown", v._cpr_num_shown())
QMenu.exec = orig_exec

for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer/viewers" / f).read_text("utf-8")
    check(f"{f}: both menus laid out the same way",
          s.count("distal_act = self._cpr_menu_layout(") == 2
          and s.count("self._cpr_end_add_run(which, mi)") == 2
          and "_cpr_menu_order" not in s)
    check(f"{f}: the short-axis menu drags too",
          "menu = make_draggable(QMenu(self))" in s)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
