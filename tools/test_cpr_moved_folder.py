# -*- coding: utf-8 -*-
"""A CPR folder moved away by hand is not read back (user 2026-12-19: the
old CPR@003 moved into a folder 「OLD」 — a new analysis started with the
old CPR lines on it). On a CT opened / shown again and on entering the CPR
setting, what this session kept from files no longer where they were saved
is dropped: the tree lines whose .cpr.json is gone (a direct child → 未接続;
lines never saved, a tree whose .corotree.json is still there: kept), the
session's saved lines on the image, the AoRoute / LMend whose CPR folder is
gone. Synthetic CT, fake HOME, no dialogs.

    python tools/test_cpr_moved_folder.py
"""
import json
import os
import shutil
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
    setattr(QMessageBox, nm, staticmethod(lambda *a, **k: None))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMenu.exec = lambda self, *a, **k: None
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


UID = "moved-uid"
CASE = os.path.join(HOME, "case")
FD = os.path.join(CASE, "CPR@003")
os.makedirs(FD)


def cpr_file(name, ctrl):
    p = os.path.join(FD, name + ".cpr.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"format": "MDV-CPR", "version": 1, "type": "cpr",
                   "series": {"series_uid": UID}, "src_dir": "",
                   "ctrl": ctrl, "state": {"idx": 0}}, f)
    return p


w = ctw.CoronaryTreeWindow(None)
w._use_uid(UID)
b = w._bundle()
tree = b["tree"]
pts = np.array([[10.0, 20.0, 15.0], [20.0, 20.0, 15.0], [30.0, 20.0, 15.0]])
p1 = cpr_file("01", pts.tolist())
p2 = cpr_file("02", (pts + [0, 5, 0]).tolist())
tree.add_vessel("v1", "01", "branch", pts, ctrl=pts)
tree.add_vessel("v2", "02", "branch", pts + [0, 5, 0], ctrl=pts + [0, 5, 0])
tree.add_vessel("v3", "new", "branch", pts + [0, 9, 0],
                ctrl=pts + [0, 9, 0])                 # never saved
tree.vessels["v3"].parent = "v1"
b["paths"].update({"v1": p1, "v2": p2})

vol = np.full((60, 80, 80), -50, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid=UID)
v = CTViewer()
v.resize(1200, 700)
v.load_series(ser, "mv")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace(
    coronary_drop_missing=lambda vv: w.drop_missing_files(UID),
    coronary_lm_dir=lambda vv: w.lm_dir_for_series(UID))
v._cpr_next_dirs = {v._cpr_series_uid(): FD}
v._coro_ao_set(np.array([20.0, 20.0, 15.0]))       # → AoRoute.json in FD
check("setup: AoRoute.json in the CPR folder, the AoRoute set",
      os.path.isfile(os.path.join(FD, "AoRoute.json"))
      and v._coro_ao_root() is not None)
v._measures["B"].append({"id": 501, "type": "polyline",
                         "pts": [(0.0, 0.0), (5.0, 0.0)],
                         "pts3d": pts[:2].tolist(), "_cpr_saved": p1})
v._measures["B"].append({"id": 502, "type": "polyline",
                         "pts": [(0.0, 1.0), (5.0, 1.0)]})   # not saved
out = v._cpr_sync_files()
check("files all there: nothing dropped",
      out == {"tree": [], "lines": 0, "points": []}
      and set(tree.vessels) == {"v1", "v2", "v3"}, out)

# the user moves the CPR folder into 「OLD」 (same name kept)
os.makedirs(os.path.join(CASE, "OLD"))
shutil.move(FD, os.path.join(CASE, "OLD", "CPR@003"))
out = v._cpr_sync_files()
check("CPR@003 moved into OLD: its 2 tree lines dropped",
      sorted(out["tree"]) == ["01", "02"]
      and set(tree.vessels) == {"v3"} and not b["paths"], out)
check("… the line never saved kept, its parent gone → 未接続",
      tree.vessels["v3"].parent is None)
ids = [m.get("id") for m in v._measures["B"]]
check("… the session's saved line on the image dropped, the unsaved kept",
      out["lines"] == 1 and 501 not in ids and 502 in ids, ids)
check("… the AoRoute (its folder gone) dropped",
      out["points"] == ["AoRoute"] and v._coro_ao_root() is None, out)
check("… a second check: nothing more",
      v._cpr_sync_files() == {"tree": [], "lines": 0, "points": []})

# a tree backed by its .corotree.json (still there): kept as it is
U2 = "moved-uid-2"
w._use_uid(U2)
b2 = w._bundle()
b2["tree"].add_vessel("w1", "a", "branch", pts, ctrl=pts)
b2["paths"]["w1"] = os.path.join(HOME, "nowhere", "a.cpr.json")
ct = os.path.join(HOME, "t.corotree.json")
open(ct, "w").write("{}")
b2["last_path"] = ct
check("a tree whose .corotree.json is there: its lines kept",
      w.drop_missing_files(U2) == [] and "w1" in b2["tree"].vessels)
os.remove(ct)
check("… that file gone too: the line goes",
      w.drop_missing_files(U2) == ["a"])

mw = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text("utf-8")
check("main_window: a CT opened / shown again → _cpr_sync_files (both paths)",
      mw.count("v._cpr_sync_files()") == 2
      and "def coronary_drop_missing(self, viewer)" in mw)
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer/viewers" / f).read_text("utf-8")
    i = s.find("def _toggle_coronary_mpr")
    j = s.find("self._coro_entry_landmarks()", i)
    check(f"{f}: the CPR setting entered → _cpr_sync_files first",
          i > 0 and 0 < s.find("self._cpr_sync_files()", i) < j)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
