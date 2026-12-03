"""Ctrl+Z on the Territory VR (user 2026-12-03): a view step recorded while the
right pane was still MPR put its parallel MPR camera onto the VR pane → black,
and VR off/on, Reset, Territory Calc could not bring it back. A camera is now
restored only onto a pane in the same VR / MPR state.

    python tools/test_vr_undo_camera.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM", "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
import multi_dicomviewer.viewers.ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


vol = np.full((40, 48, 48), -1000.0, np.float32)
z, y, x = np.ogrid[:40, :48, :48]
vol[(z - 20) ** 2 + (y - 24) ** 2 + (x - 24) ** 2 < 150] = 400
s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.7, 0.7),
                 cine_fps=None, window=800.0, level=200.0, slice_mm=1.5,
                 patient_basis=None, series_uid="vu-ct")
v = ctv.CTViewer()
v.resize(1400, 800)
v.show()
v.load_series(s, "vu")
v._set_mode("3D")
app.processEvents()
v._run_busy = lambda title, msg, fn, *a, **k: fn(*a, **k)


def pose(k):
    c = v.pane[k].ren.GetActiveCamera()
    return (np.round(c.GetPosition(), 3).tolist(),
            np.round(c.GetFocalPoint(), 3).tolist(), c.GetParallelProjection())


# a view step on the right pane while it is still MPR
before = v._view_snapshot()
v.pane["B"].ren.GetActiveCamera().Zoom(1.3)
v._undo_view(before, v._view_snapshot())
v._vr_set("B", True)
app.processEvents()
vr_pose = pose("B")
check("VR on: perspective camera", vr_pose[2] == 0, vr_pose)

v._undo_last()
app.processEvents()
check("Ctrl+Z keeps the VR camera (no MPR pose → no black pane)",
      pose("B") == vr_pose, pose("B"))
v._redo_last()
check("Ctrl+Y too", pose("B") == vr_pose, pose("B"))

# a step recorded inside VR still restores the VR camera
b2 = v._view_snapshot()
v.pane["B"].ren.GetActiveCamera().Azimuth(30)
moved = pose("B")
v._undo_view(b2, v._view_snapshot())
v._undo_last()
check("a VR step: Ctrl+Z restores the VR camera",
      pose("B") == vr_pose and moved != vr_pose, pose("B"))
v._redo_last()
check("…and Ctrl+Y re-applies it", pose("B") == moved, pose("B"))

# back on MPR: a snapshot taken in VR does not put its pose on the MPR pane
v._vr_set("B", False)
app.processEvents()
mpr_pose = pose("B")
v._undo_last()
check("VR off: a VR-time step leaves the MPR camera alone",
      pose("B") == mpr_pose and mpr_pose[2] == 1, pose("B"))

check("an old snapshot without 'vr' still restores the MPR panes",
      "vr" in v._view_snapshot())

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
