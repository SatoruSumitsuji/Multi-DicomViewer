# -*- coding: utf-8 -*-
"""編集 (a CPR line selected — orange: a name double-clicked in the vessel
list / 編集 on the image line's right-click) opens the short-axis at the
most DISTAL edit point (the line's last point), that point at the centre of
the long-axis pane (user 2026-12-21: the distal part is what is edited
mostly; it was the most proximal since 2026-12-01). A SaveEdit reopen (a
state passed) stays where it was.
MainWindow.coronary_resume_edit on a real CTViewer; fake HOME.

    python tools/test_edit_opens_distal.py
    MDV_PYGFX=1 python tools/test_edit_opens_distal.py   (Mac viewer)
"""
import os
import sys
import tempfile
import types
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
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

if os.environ.get("MDV_PYGFX"):
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv  # noqa
else:
    from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


sx, sy, sz = 0.4, 0.4, 0.5
z, y, x = np.mgrid[0:120, 0:150, 0:150].astype(np.float32)
vol = np.full((120, 150, 150), -80.0, np.float32)
vol[((y * sy) - 30) ** 2 + ((z * sz) - 30) ** 2 <= 1.6 ** 2] = 380
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(0.4, 0.4), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=0.5, patient_basis=None,
                   series_uid="ep-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "ep")
v._set_mode("3D")
app.processEvents()
ctrl = [[10.0, 30.0, 30.0], [20.0, 30.0, 30.0], [30.0, 30.0, 30.0],
        [40.0, 30.0, 30.0]]


class TW:
    def cpr_resume_data(self, vid):
        return {"uid": "ep-uid", "ctrl": ctrl, "name": "LAD", "meta": {}}

    def select_row(self, vid):
        pass


sh = types.SimpleNamespace(
    _corotree_win=TW(), _viewer_for_series=lambda uid: v,
    coronary_overlay_refresh=lambda: None)
MainWindow.coronary_resume_edit(sh, "lad")
app.processEvents()
c = v._cpr
idxs = sorted(set(v._cpr_ctrl_indices())) if c is not None else []
last = idxs[-1] if idxs else None
check("編集: the short-axis open", c is not None)
check("… at the most distal edit point (the line's last point)",
      c is not None and c["idx"] == last and c["idx"] > 3 * c["cl"].n // 4,
      (c and c["idx"], last, c and c["cl"].n))
P = np.asarray(c["cl"].points[c["idx"]], float) if c is not None else None
check("… that point at the long-axis pane's centre",
      P is not None and np.allclose(np.asarray(v._pc["B"], float), P,
                                    atol=0.6),
      (P, v._pc.get("B")))

v._exit_cpr()
MainWindow.coronary_resume_edit(sh, "lad",
                                state={"state": {"idx": 30, "rot": 0.0}})
app.processEvents()
c = v._cpr
check("SaveEdit reopen (state): stays where it was",
      c is not None and c["idx"] == 30, c and c["idx"])

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
