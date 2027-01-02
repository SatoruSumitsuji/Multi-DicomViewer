# -*- coding: utf-8 -*-
"""CPR line setting (user 2027-01-02): after a line is confirmed and its
short axis checked, a right-click on an EMPTY spot of the map (right) pane
= the SaveNext button. On the line → its own menu; on the short-axis pane
→ the point menu; a step under way (Draw / ManualTrack armed, Auto-Track
waiting, 側枝候補, VR表示, a draw type, Measure off, a line being set) →
no SaveNext. The deferred SaveNext skips a short axis closed meanwhile.

Real VTK CTViewer (else pygfx); fake HOME; no dialogs or menus.

    python tools/test_cpr_rclick_savenext.py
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
from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMenu.exec = lambda *a, **k: None                # never a real menu
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
try:
    from multi_dicomviewer.viewers import ct_viewer as ctv
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv
    VTK = False

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((60, 80, 80), -80, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="rs-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "rs")
v._set_mode("3D")
v.show()
app.processEvents()
v._coronary_mode = True
v._meas_on = True
v.window = lambda: v
line = [[8.0, 20.0, 15.0], [14.0, 20.0, 15.0], [20.0, 20.0, 15.0],
        [26.0, 20.0, 15.0], [32.0, 20.0, 15.0]]
v._cpr_apply_saved([list(q) for q in line], None, {}, keep_view=True)
app.processEvents()
SRC = v._cpr["src"]
m = v._measures[SRC][v._cpr["src_mi"]]
m["_cpr_src"] = True
m["id"] = m.get("id") or 41
v._coro_edit_vid = "b1"
v._coronary_mpr_pending = False
v._draft = None
v._meas_type = None
check("(setup) the line is open on the short axis, drawn on the map pane",
      v._cpr is not None and SRC != "A" and v._cpr_can_save(), SRC)

# ---- stubs: the saves and the menus recorded --------------------------------
SAVES, MENUS = [], []
v._cpr_register_to_tree = lambda *a, **k: SAVES.append(k) or True
ON_LINE = [False]


def meas_right(*a, **k):
    if ON_LINE[0]:
        MENUS.append("line")
        return True
    return False


v._measure_right = meas_right
v._cpr_src_under = lambda *a, **k: ON_LINE[0]
v._cpr_tree_hit = lambda *a, **k: None
v._cpr_tree_menu = lambda *a, **k: MENUS.append("tree")
v._cpr_context_menu = lambda *a, **k: MENUS.append("cpr") or True
v._coronary_right = lambda *a, **k: False
v._coronary_pick = lambda *a, **k: None
v._export_pane = lambda *a, **k: MENUS.append("export")


def rpress(pane, x=300, y=300):
    if VTK:
        cv = v.pane[pane].canvas if hasattr(v.pane[pane], "canvas") \
            else v.pane[pane]
        QTest.mousePress(cv, Qt.MouseButton.RightButton,
                         Qt.KeyboardModifier.NoModifier, QPoint(x, y))
        QTest.mouseRelease(cv, Qt.MouseButton.RightButton,
                           Qt.KeyboardModifier.NoModifier, QPoint(x, y))
    else:
        v._on_down(pane, {"button": 2, "x": x, "y": y, "modifiers": ()})
        if hasattr(v, "_on_up"):
            v._on_up(pane, {"button": 2, "x": x, "y": y, "modifiers": ()})
    for _ in range(5):
        app.processEvents()


def case(name, want_save, want_menus=(), pane=None):
    SAVES.clear()
    MENUS.clear()
    rpress(pane or SRC)
    ok = (SAVES == ([{"fin": True}] if want_save else [])
          and MENUS == list(want_menus))
    check(name, ok, (SAVES, MENUS))


case("an empty spot of the map pane: SaveNext", True)
# the same call as the SaveNext button
SAVES.clear()
v._cpr_register_btn.setEnabled(True)
v._cpr_register_btn.click()
app.processEvents()
check("… the same call as the SaveNext button", SAVES == [{"fin": True}],
      SAVES)

ON_LINE[0] = True
case("on the line being edited: its menu, no SaveNext", False, ["line"])
ON_LINE[0] = False
case("the short-axis pane A: the point menu, no SaveNext", False, ["cpr"],
     pane="A")

v._coronary_mpr_pending = True
case("Draw / ManualTrack armed: nothing", False)
v._coronary_mpr_pending = False

v._cpr_at_pending = {"which": SRC, "mi": 0, "keep": []}
case("Auto-Track waiting (中心を指定して続ける): nothing", False)
v._cpr_at_pending = None

v._cpr_auto_busy = True
case("自動延長 running: nothing", False)
v._cpr_auto_busy = False

v._cpr_branch = {"cpr": v._cpr, "pts3d": [], "redo": [], "saved": []}
case("側枝候補 on: nothing", False)
v._cpr_branch = None

v._cpr_vr_on = True
case("VR表示: nothing", False)
v._cpr_vr_on = False

v._meas_type = "polygon"
case("a draw type chosen (the 複数点の削除 lasso): nothing", False)
v._meas_type = None

v._meas_on = False
case("Measure off: not SaveNext (the still-image export as before)",
     False, ["export"] if VTK else [])
v._meas_on = True

v._draft = {"pane": SRC, "type": "polyline", "pts": [(1, 1)],
            "pts3d": [np.zeros(3)]}
case("a line being set (a point placed): nothing", False)
v._draft = None

case("(back to normal) SaveNext again", True)

# the deferred SaveNext: not if the short axis was closed / changed meanwhile
SAVES.clear()
took = v._cpr_empty_right_save_next(SRC)
c0 = v._cpr
v._cpr = dict(c0)                               # another short axis now
for _ in range(5):
    app.processEvents()
v._cpr = c0
check("the deferred SaveNext skips a short axis changed meanwhile",
      took and SAVES == [], (took, SAVES))

# ---- the tooltips say so (ja key, en / es / zh translated) -----------------
R = ROOT / "multi_dicomviewer" / "resources" / "i18n"
SN = ("確定したCPR線を連番の仮名（01.cpr.json, 02.cpr.json …）で保存して "
      "Coronary Tree に登録し、続けて次の線を描けるようにします。"
      "読み込んだ線・編集中の線は元のファイルに上書き。名前は最後に "
      "Coronary Tree の DetailName / FixName →「ファイル名更新」で付けます。"
      "短軸で確認しているときは、右ペインの何もない所の右クリックでも"
      "同じ動作になります。")
for lang in ("en", "es", "zh"):
    d = json.load(open(R / f"{lang}.json", encoding="utf-8"))
    hits = [k for k in d if "右ペインの何もない所の右クリック" in k]
    import re
    bad = (re.compile(r"[぀-ヿ]") if lang == "zh"
           else re.compile(r"[぀-ヿ一-鿿]"))
    check(f"i18n {lang}: the SaveNext + ManualTrack tooltips translated",
          SN in d and len(hits) == 2
          and all(d[k] != k and not bad.search(d[k]) for k in hits), hits)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
