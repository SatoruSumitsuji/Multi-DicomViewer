# -*- coding: utf-8 -*-
"""A tree line could stay 「編集中」 with no short-axis open (user
2026-12-02: 21 — Exit / Save / 編集終了 all failed with "open the
short-axis first", and no other line could be edited):
- Exit with no short-axis open ends the edit,
- a 3D / 2D switch (it drops the short-axis) ends it,
- the tree panel treats a left-over edit (no short-axis, nothing parked)
  as none — 編集 works on other lines again,
- 編集終了 that cannot save asks and ends the edit anyway.
Real VTK CTViewer, synthetic CT, fake HOME, no dialogs.

    python tools/test_edit_end_stuck.py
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
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
asked = []
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: asked.append(a[1] if len(a) > 1 else "")
    or QMessageBox.StandardButton.Yes)
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui.coronary_tree_window import (  # noqa: E402
    CoronaryTreeWindow)
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


vol = np.full((80, 100, 100), -80.0, np.float32)
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(0.4, 0.4), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=0.5, patient_basis=None,
                   series_uid="u")
v = ctv.CTViewer()
v.resize(1100, 650)
v.load_series(ser, "e")
v._set_mode("3D")
app.processEvents()
LINE = [[8.0, 20.0, 20.0], [16.0, 22.0, 22.0], [24.0, 20.0, 24.0]]

# 1. Exit with no short-axis open
v._coronary_mode = True
v._coro_edit_vid = "21"                  # left over, no short-axis
v._coronary_exit()
check("Exit with no short-axis open: the edit ends", v._coro_edit_vid == "")

# 2. a 3D / 2D switch drops the short-axis → the edit ends
v._coronary_mode = True
v._cpr_apply_saved([list(q) for q in LINE], None, {}, keep_view=True)
v._coro_edit_vid = "21"
check("(setup) a short-axis open, 21 edited", v._cpr is not None)
v._set_mode("2D")
check("3D/2D switch: short-axis gone and the edit ended",
      v._cpr is None and v._coro_edit_vid == "")
v._set_mode("3D")

# 3. the tree panel: a left-over edit is none
ended = []
fake = SimpleNamespace(_coro_edit_vid="21", _cpr=None, _cpr_headless=None,
                       _cpr_parked_target=lambda: None)
fake._coro_edit_end = lambda: (ended.append(1),
                               setattr(fake, "_coro_edit_vid", ""))
w = SimpleNamespace(_source_viewer=lambda: fake,
                    _tree=SimpleNamespace(vessels={"21": object()}),
                    _edit_alive=CoronaryTreeWindow._edit_alive)
got = CoronaryTreeWindow.editing_vid(w)
check("tree: a left-over edit (no short-axis, nothing parked) is none — "
      "and is ended", got == "" and ended and fake._coro_edit_vid == "")
fake._coro_edit_vid = "21"
fake._cpr = {"src": "B"}
check("tree: a live edit (short-axis open) still counts",
      CoronaryTreeWindow.editing_vid(w) == "21")
fake._cpr = None
fake._cpr_parked_target = lambda: ("B", 0)
check("tree: a parked line (Save rebuilds it) still counts",
      CoronaryTreeWindow.editing_vid(w) == "21")

# 4. 編集終了 that cannot save: asked, then ended
v2 = SimpleNamespace(_coro_edit_vid="21", _cpr=None)
v2._cpr_save_and_exit = lambda: None     # could not build → nothing saved
v2._coronary_exit = lambda: None
v2._coro_edit_end = lambda: setattr(v2, "_coro_edit_vid", "")
told = []
w2 = SimpleNamespace(_source_viewer=lambda: v2, _push_overlay=lambda: None,
                     _tell=lambda m: told.append(m))
asked.clear()
CoronaryTreeWindow.edit_end(w2)
check("編集終了 that could not save: asked, then the edit ends",
      len(asked) == 1 and v2._coro_edit_vid == "" and told, (asked, told))

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
