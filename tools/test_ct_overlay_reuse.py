"""Rotation / Paging with CPR points / lines (user 2027-01-02: it lagged on
Windows): the overlay actors are KEPT across refreshes — the AutoTrack
points (dots, numbers, the series' line), the vessel names of the tree and
the measure labels are moved / given new polydata, not removed and built
again (a new billboard text builds its texture again on its first render).
VTK viewer (the Mac viewer paints them with QPainter).

    python tools/test_ct_overlay_reuse.py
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
QMessageBox.information = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Ok)
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa: E402
except ImportError as ex:                                # noqa: BLE001
    print("SKIP: no VTK viewer here:", ex)
    sys.exit(0)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


vol = np.full((100, 100, 100), -40, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="ov-reuse")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "ov-reuse")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace()
v._coronary_mode = True
v._coronary_sync_ui()
c = np.asarray(v._center, float)
u = np.asarray(v._frame["B"][0], float)
spec = []
for i in range(3):
    d = np.array([np.cos(i), np.sin(i), 0.2])
    P = c + np.linspace(0, 20, 60)[:, None] * d
    spec.append({"vid": f"v{i}", "name": f"L{i}", "points": P.tolist(),
                 "color": "#ff8800", "selected": False})
v.set_coronary_overlay(spec)
v._coro_names = {"v0", "v1", "v2"}                  # the vessel names shown
v._seed_state = "placing"
v._seed_group = "LAD"
v._seed_pts = [c + s * u for s in (-6.0, -2.0, 2.0, 6.0)]
v._seed_grps = ["LAD"] * 4
v._seed_sync()
v._refresh()
app.processEvents()
pB = v.pane["B"]
nums0 = [a for a in pB.seed_marks if hasattr(a, "GetTextProperty")]
names0 = [a for k in ("A", "B") for a in v.pane[k].coro_labels]
check("4 AutoTrack numbers and the vessel names drawn",
      len(nums0) == 4 and len(names0) >= 3, (len(nums0), len(names0)))
n_act = {k: v.pane[k].ren.GetActors().GetNumberOfItems() for k in "AB"}
pos0 = [tuple(a.GetPosition()) for a in nums0]

v._gesture_begin()
for k in range(12):
    v._drag("B", 2.0, 1.0, tool="ROTATE", sx=500.0 + k, sy=400.0)
    app.processEvents()
for k in range(12):
    v._drag("B", 0.0, 0.5, tool="PAGING", sx=500.0, sy=400.0 + k)
    app.processEvents()
v._gesture_commit()
app.processEvents()
nums1 = [a for a in pB.seed_marks if hasattr(a, "GetTextProperty")]
names1 = [a for k in ("A", "B") for a in v.pane[k].coro_labels]
n_act1 = {k: v.pane[k].ren.GetActors().GetNumberOfItems() for k in "AB"}
check("Rotation + Paging: the same number actors (moved, not rebuilt)",
      len(nums1) == 4 and {id(a) for a in nums1} == {id(a) for a in nums0},
      (len(nums1),))
check("… they moved with the image",
      [tuple(a.GetPosition()) for a in nums1] != pos0)
check("… the same vessel-name actors",
      {id(a) for a in names1} == {id(a) for a in names0},
      (len(names0), len(names1)))
check("… no actors piled up in the renderers", n_act1 == n_act,
      (n_act, n_act1))
# a point added: one new number, the others kept
v._seed_pts.append(c + 10.0 * u)
v._seed_grps.append("LAD")
v._refresh()
app.processEvents()
nums2 = [a for a in pB.seed_marks if hasattr(a, "GetTextProperty")]
check("a 5th point: 5 numbers, the first 4 actors kept",
      len(nums2) == 5 and {id(a) for a in nums0} <= {id(a) for a in nums2},
      len(nums2))
# all points gone → hidden (kept for later), none shown
v._seed_pts, v._seed_grps = [], []
v._refresh()
app.processEvents()
check("no points → nothing shown, the kept actors hidden",
      pB.seed_marks == [] and not any(a.GetVisibility() for a in nums2))
v.close()
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
