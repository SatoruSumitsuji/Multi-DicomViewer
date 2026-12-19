# -*- coding: utf-8 -*-
"""The right-click that confirms a new Draw line = SaveEdit (user
2026-12-02): the line is saved + registered in the Coronary Tree, then
opened for editing (its vid handed to 編集). With VR表示 open it is only
confirmed, as before (the VR stays). A save that does not happen (folder
not chosen …) leaves the line confirmed and Draw armed again; a line
removed before its turn is not saved.
Real VTK CTViewer + real CoronaryTreeWindow; the file save stubbed to a
temp .cpr.json; fake HOME; no dialogs.

    python tools/test_draw_confirm_save_edit.py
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
from PyQt6.QtWidgets import (QApplication, QFileDialog,  # noqa: E402
                             QMessageBox)

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
dialogs = []
QFileDialog.getExistingDirectory = staticmethod(
    lambda *a, **k: dialogs.append(a) or "")
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((100, 120, 120), -80.0, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.4, 0.4),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="dc-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "dc")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
w = ctw.CoronaryTreeWindow(None)
w._use_uid("dc-uid")
v._coro_tree_win = lambda: w
resumed = []


class Shell:
    _corotree_win = w

    def coronary_resume_edit(self, vid, state=None):
        resumed.append(vid)


sh = Shell()
v.window = lambda: sh
n_saved = [0]
SAVE = {"ok": True}


def fake_impl(save_as=False):
    """= _cpr_next_save + register: a serial file, registered as new."""
    if not SAVE["ok"]:
        return False
    n_saved[0] += 1
    path = os.path.join(HOME, f"{n_saved[0]:02d}.cpr.json")
    m = v._cpr_source_measure()
    data = {"format": "MDV-CPR", "version": 1, "type": "cpr",
            "series": {"series_uid": "dc-uid"},
            "ctrl": [list(map(float, q)) for q in m["pts3d"]]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    v._cpr_last_path = path
    w.register_cpr(data, f"{n_saved[0]:02d}", path)
    return True


v._cpr_register_to_tree_impl = fake_impl
import multi_dicomviewer.core.bg_precompute as BG  # noqa: E402


class FakePC:                                    # no worker process
    def submit(self, *a, **k):
        return True


BG._PC = FakePC()
draws = []
_real_draw = v._coronary_draw


def spy_draw(*a, **k):
    draws.append(1)
    return _real_draw(*a, **k)


v._coronary_draw = spy_draw


def new_line(y0):
    """A Draw line just finished by its right-click (as _commit_draft)."""
    p3 = [[10.0, y0, 20.0], [20.0, y0, 22.0], [30.0, y0, 20.0]]
    v._meas_seq += 1
    m = {"id": v._meas_seq, "type": "polyline", "pts3d": p3,
         "pts": [v._world3d_to_out("A", q) for q in p3]}
    v._measures["A"].append(m)
    v._coronary_mpr_pending = False          # _commit_draft clears it
    v._cpr_finish_trace("A", m)
    return m


def settle():
    for _ in range(5):
        app.processEvents()


# 1. the right-click: saved + registered, then opened for editing
resumed.clear()
draws.clear()
m1 = new_line(20.0)
check("right after the right-click nothing saved yet (the click finishes "
      "first)", n_saved[0] == 0 and not resumed)
settle()
vid1 = w.vid_for_path(getattr(v, "_cpr_last_path", "") or "")
check("right-click confirm = SaveEdit: saved and registered in the tree",
      n_saved[0] == 1 and vid1 and vid1 in w._tree.vessels,
      (n_saved[0], vid1))
check("… and that line opened for editing (編集 with its vid)",
      resumed == [vid1], (resumed, vid1))
check("… no folder dialog (the folder is known)", not dialogs, dialogs)

# 2. VR表示 open: confirmed only, as before — Draw armed, nothing saved
v._cpr_vr_active = lambda: True
resumed.clear()
n0 = n_saved[0]
draws.clear()
m2 = new_line(30.0)
settle()
check("VR表示: confirmed only (nothing saved, no 編集), Draw armed again",
      n_saved[0] == n0 and not resumed and draws, (n_saved[0], resumed))
v._cpr_vr_active = lambda: False
v._cpr_parked = None

# 3. the save does not happen: the line stays confirmed, Draw armed again
SAVE["ok"] = False
resumed.clear()
draws.clear()
m3 = new_line(40.0)
settle()
check("save not done: no 編集, the line kept (SaveNext stores it), "
      "Draw armed again",
      not resumed and draws and v._cpr_parked_target() is not None
      and v._cpr_find_measure(m3) is not None, (resumed, draws))
SAVE["ok"] = True
v._cpr_parked = None

# 4. the line removed before its turn: nothing saved
n0 = n_saved[0]
resumed.clear()
m4 = new_line(50.0)
v._measures["A"] = [m for m in v._measures["A"] if m is not m4]
settle()
check("line removed before its turn: nothing saved, no 編集",
      n_saved[0] == n0 and not resumed, (n_saved[0], resumed))

for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer/viewers" / f).read_text(encoding="utf-8")
    # the old Draw Line button is 側枝候補 only now (user 2026-12-16);
    # the right-click confirm = SaveEdit stays for a line still traced
    # (user 2026-12-19: the button is ManualTrack — made by the mixin)
    check(f"{f}: the old Draw tooltip gone, the button ManualTrack",
          "SaveEdit と同じく保存" not in s
          and "self._cpr_draw_btn = self._coro_manual_make_btn(row)" in s)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
