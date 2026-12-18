"""CPR line: an edit point moved on the SHORT AXIS is one Ctrl+Z step (user
2026-12-18: on the Mac the move could not be undone).

- grab the marker + drag + release → the point moved; Ctrl+Z → back where
  it was (the line itself kept, still open); Ctrl+Y → moved again;
- the click that jumps the current section's point (no grab) → undoable too;
- a press that does not move the point → no undo step.

Runs on the VTK viewer, or the pygfx one when VTK is missing (Mac venv).
"""
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_cpr_pmu_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
# VTK needs the real platform on Windows (offscreen: segfault)
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
QMessageBox.exec = lambda self: 0
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMenu.exec = lambda self, *a, **k: None
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

try:
    if os.environ.get("MDV_PYGFX"):
        raise ImportError
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


h = 0.5
nz, ny, nx = 60, 80, 120
zz, yy, xx = np.meshgrid(np.arange(nz) * h, np.arange(ny) * h,
                         np.arange(nx) * h, indexing="ij")
v0 = np.full((nz, ny, nx), 20.0, np.float32)
v0[np.hypot(yy - 20, zz - 15) < 2.0] = 420.0          # a vessel along x
vol = ndimage.gaussian_filter(v0, 0.8).astype(np.float32)
srs = LoadedSeries(modality=Modality.CT, volume=np.round(vol).astype(np.int16),
                   spacing_mm=(h, h), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=h, patient_basis=None,
                   series_uid="pmu-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(srs, "p")
app.processEvents()
v._set_mode("3D")
app.processEvents()
L = [[10.0, 20, 15], [25, 20, 15], [40, 20, 15], [50, 20, 15]]
v.apply_cpr_data({"ctrl": L}, keep_view=True)
app.processEvents()


def ctrl():
    sm = v._cpr_source_measure()
    return None if sm is None else np.asarray(sm["pts3d"], float)


def goto(ci):
    idxs = v._cpr_ctrl_indices()
    v._cpr["idx"] = int(idxs[ci])
    v._cpr_sync_bar()
    v._refresh()
    app.processEvents()


def marker_screen(ci):
    if VTK:
        for k, (du, dv) in v._cpr_marker_pts:
            if k == ci:
                return v._world_to_qt("A", du, dv)
    else:
        for k, (du, dv) in v._cpr_marker_geom():
            if k == ci:
                return v._cpr_offset_to_screen(du, dv)
    return None


c0 = ctrl()
check("the line open with its 4 points", c0 is not None and len(c0) == 4)
n0 = len(v._undo_cmds) if hasattr(v, "_undo_cmds") else 0

# ---- grab + drag + release ---------------------------------------------------
goto(1)
mx, my = marker_screen(1)
check("point 2's marker on the short axis", mx is not None)
check("a press on the marker grabs it", v._cpr_grab(mx, my))
v._cpr_drag_move(mx + 25, my + 15)
v._cpr_drag_move(mx + 40, my + 30)
v._cpr_drag_end()
app.processEvents()
c1 = ctrl()
moved = float(np.linalg.norm(c1[1] - c0[1]))
check("point 2 moved in its section", moved > 1.0, moved)
check("… the others not", np.allclose(np.delete(c1, 1, 0),
                                       np.delete(c0, 1, 0)))
check("… one undo step recorded", len(v._undo_cmds) == n0 + 1,
      (n0, len(v._undo_cmds)))
v._undo_last()
app.processEvents()
check("Ctrl+Z: point 2 back where it was", np.allclose(ctrl(), c0),
      ctrl()[1] - c0[1])
check("… the line still open", v._cpr is not None and v._cpr_can_save())
v._redo_last()
app.processEvents()
check("Ctrl+Y: moved again", np.allclose(ctrl(), c1))
v._undo_last()
app.processEvents()

# ---- the click that jumps the current section's point (no grab) -------------
goto(2)
v._cpr_drag = 2
mx, my = marker_screen(2)
v._cpr_drag_move(mx - 30, my + 20)
v._cpr_drag_end()
app.processEvents()
c2 = ctrl()
check("a click moved point 3", float(np.linalg.norm(c2[2] - c0[2])) > 1.0)
v._undo_last()
app.processEvents()
check("Ctrl+Z: point 3 back", np.allclose(ctrl(), c0), ctrl()[2] - c0[2])

# ---- a press that moves nothing --------------------------------------------
n1 = len(v._undo_cmds[:v._undo_idx])
goto(1)
mx, my = marker_screen(1)
v._cpr_grab(mx, my)
v._cpr_drag_end()
app.processEvents()
check("a press without a move: no undo step",
      len(v._undo_cmds[:v._undo_idx]) == n1, (n1, v._undo_idx))
v.close()
print("VTK" if VTK else "pygfx", "—", "ALL PASS" if not fails
      else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
