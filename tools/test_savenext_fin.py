# -*- coding: utf-8 -*-
"""Save&Exit marks the line saved 状況 ◯ (user 2026-12-01) — in the
Coronary Tree and in its .cpr.json. SaveNext / SaveEdit leave 状況 as it is
(user 2026-12-03: × stays ×), like any other save.
Real VTK CTViewer + real CoronaryTreeWindow; the file save itself stubbed
to a temp .cpr.json; fake HOME; no dialogs.

    python tools/test_savenext_fin.py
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
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


z, y, x = np.mgrid[0:100, 0:120, 0:120].astype(np.float32)
vol = np.full((100, 120, 120), -80.0, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.4, 0.4),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="fin-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "fin")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
w = ctw.CoronaryTreeWindow(None)
w._use_uid("fin-uid")
v._coro_tree_win = lambda: w
n_saved = [0]


def fake_impl(save_as=False):
    """= _cpr_next_save + register: a serial file, registered as new."""
    n_saved[0] += 1
    path = os.path.join(HOME, f"{n_saved[0]:02d}.cpr.json")
    m = v._cpr_source_measure()
    data = {"format": "MDV-CPR", "version": 1, "type": "cpr",
            "series": {"series_uid": "fin-uid"},
            "ctrl": [list(map(float, q)) for q in m["pts3d"]]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    v._cpr_last_path = path
    w.register_cpr(data, f"{n_saved[0]:02d}", path)
    return True


v._cpr_register_to_tree_impl = fake_impl
v._coro_select_cb = w.select_vessel          # (as the shell wires it)


def open_line(y0):
    v._cpr_apply_saved([[10.0, y0, 20.0], [20.0, y0, 20.0], [30.0, y0, 20.0]],
                       None, {}, keep_view=True)
    app.processEvents()


def vessel_of(path):
    vid = w.vid_for_path(path)
    return vid, (w._tree.vessels.get(vid) if vid else None)


def file_fin(path):
    with open(path, encoding="utf-8") as f:
        return bool(json.load(f).get("fin_traced"))


# SaveNext (the button)
open_line(20.0)
v._coronary_sync_ui()
v._cpr_register_btn.click()
app.processEvents()
p1 = v._cpr_last_path
vid1, ves1 = vessel_of(p1)
check("SaveNext: the line registered", ves1 is not None, p1)
check("… 状況 stays × in the list (user 2026-12-03)",
      ves1 is not None and not ves1.fin_traced)
check("… and in its .cpr.json", not file_fin(p1))
check("… 一括自動延長 still takes it", vid1 in w.batch_targets_to_tree())
check("… and no line stays selected (選択CPR線なし, user 2026-12-02)",
      w._selected_vids() == [], w._selected_vids())
w.select_row(vid1)                           # a line selected again

# a save not from the buttons (自動延長's SaveNext, the line menu): ×
open_line(30.0)
v._cpr_register_to_tree(rearm=False)
p2 = v._cpr_last_path
vid2, ves2 = vessel_of(p2)
check("another save (not the buttons): 状況 stays ×",
      ves2 is not None and not ves2.fin_traced and not file_fin(p2))
check("… 自動延長 still takes it", vid2 in w.batch_targets_to_tree())

# Save&Exit
open_line(40.0)
v._coronary_exit = lambda: v._exit_cpr()
v._cpr_save_and_exit()
p3 = v._cpr_last_path
vid3, ves3 = vessel_of(p3)
check("Save&Exit: 状況 ◯ (list + file)",
      ves3 is not None and ves3.fin_traced and file_fin(p3))
check("… and no line stays selected (選択CPR線なし)",
      w._selected_vids() == [], w._selected_vids())

# SaveNext with a line selected in the list
w.select_row(vid1)
open_line(50.0)
v._coronary_sync_ui()
check("(setup) a line selected before SaveNext", w._selected_vids() == [vid1])
v._cpr_register_btn.click()
app.processEvents()
check("SaveNext: the selection is cleared (選択CPR線なし)",
      w._selected_vids() == [], w._selected_vids())

src = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text(
    encoding="utf-8")
check("pygfx: SaveNext the same button call",
      "self._cpr_register_to_tree(fin=True)" in src)
mx = (ROOT / "multi_dicomviewer/viewers/cpr_mixin.py").read_text(
    encoding="utf-8")
check("◯ only from Save&Exit (rearm off)",
      "if fin and not rearm:\n                    self._cpr_mark_fin(m, evid0)"
      in mx.replace("\r\n", "\n"))

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
