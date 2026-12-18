"""CPR line edit-point moves stay undoable when the pointer-up is lost (user
2026-12-18: on the Mac a map-pane point move could not be undone).

The pygfx viewer recovers from a lost pointer-up (the release outside the
pane / dropped while busy) at the next press (_reset_pointer_state). It
used to drop the drag's undo snapshot there; the drag is now finished as
the release would:

- map pane (Measure on): press on an edit point + drag, NO release, a new
  press → one undo step; Ctrl+Z → the point back; the short axis rebuilt;
- short axis: grab the marker + drag, NO release, a new press → one undo
  step; Ctrl+Z → back;
- the normal release still records exactly one step (not two).

pygfx only (the VTK viewer has no such recovery: Qt always delivers the
release there). Run with the Mac venv (MDV_PYGFX=1); skipped elsewhere.
"""
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_cpr_lup_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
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
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
except Exception as exc:                                 # noqa: BLE001
    print(f"(skip: no pygfx viewer here — {type(exc).__name__})")
    print("ALL PASS")
    sys.stdout.flush()
    os._exit(0)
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
                   series_uid="lup-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(srs, "p")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v.apply_cpr_data({"ctrl": [[10.0, 20, 15], [25, 20, 15], [40, 20, 15],
                           [50, 20, 15]]}, keep_view=True)
app.processEvents()
if not v._meas_on:
    v._meas_btn.click()
    app.processEvents()
pane = v._cpr["src"]


def ctrl():
    return np.asarray(v._cpr_source_measure()["pts3d"], float)


def steps():
    return v._undo_idx


def down(k, x, y):
    v._on_down(k, {"button": 1, "x": x, "y": y, "modifiers": ()})


def move(k, x, y):
    v._on_move(k, {"x": x, "y": y, "buttons": (1,), "modifiers": ()})


def up(k, x, y):
    v._on_up(k, {"button": 1, "x": x, "y": y, "modifiers": ()})


def handle(i):
    wx, wy = v._cpr_source_measure()["pts"][i]
    return v._world_to_screen(pane, wx, wy)


check("the line open, Measure on, its map pane " + str(pane),
      v._cpr is not None and v._meas_on and pane != "A")

# ---- normal release: one step ----------------------------------------------
c0, n0 = ctrl(), steps()
sx, sy = handle(1)
down(pane, sx, sy)
for k in range(1, 6):
    move(pane, sx + 4 * k, sy + 3 * k)
up(pane, sx + 20, sy + 15)
app.processEvents()
check("map pane, released: the point moved, one undo step",
      float(np.linalg.norm(ctrl()[1] - c0[1])) > 1.0 and steps() == n0 + 1,
      (ctrl()[1] - c0[1], n0, steps()))
v._undo_last()
app.processEvents()
check("… Ctrl+Z: back", np.allclose(ctrl(), c0))

# ---- map pane: the release lost --------------------------------------------
c0, n0 = ctrl(), steps()
sx, sy = handle(2)
down(pane, sx, sy)
for k in range(1, 6):
    move(pane, sx + 4 * k, sy - 3 * k)
c1 = ctrl()
check("map pane drag (no release yet): the point moved",
      float(np.linalg.norm(c1[2] - c0[2])) > 1.0)
far = (v.pane[pane].canvas.width() - 15, 15)
down(pane, *far)                       # the next press: the recovery
up(pane, *far)
app.processEvents()
check("… release lost, the next press: one undo step for the move",
      steps() == n0 + 1, (n0, steps()))
check("… the move kept", np.allclose(ctrl(), c1))
v._undo_last()
app.processEvents()
check("… Ctrl+Z: the point back", np.allclose(ctrl(), c0), ctrl()[2] - c0[2])
check("… the line still open", v._cpr is not None and v._cpr_can_save())


# ---- short axis: the release lost ------------------------------------------
def marker_screen(ci):
    for k, (du, dv) in v._cpr_marker_geom():
        if k == ci:
            return v._cpr_offset_to_screen(du, dv)
    return None


idxs = v._cpr_ctrl_indices()
v._cpr["idx"] = int(idxs[1])
v._cpr_sync_bar()
v._refresh()
app.processEvents()
c0, n0 = ctrl(), steps()
mx, my = marker_screen(1)
check("short axis: a press on point 2's marker grabs it",
      v._cpr_grab(mx, my))
v._drag_btn = 1
v._cpr_drag_move(mx + 25, my + 15)
v._cpr_drag_move(mx + 40, my + 30)
c1 = ctrl()
# release lost: the next press, on an empty spot of the map pane (a press
# on the short axis itself would jump the point there — its own step)
down(pane, *far)
up(pane, *far)
app.processEvents()
check("… release lost, the next press: the drag ended",
      v._cpr_drag is None)
check("… one undo step", steps() == n0 + 1, (n0, steps()))
check("… the move kept", np.allclose(ctrl(), c1), ctrl()[1] - c1[1])
v._undo_last()
app.processEvents()
check("… Ctrl+Z: point 2 back", np.allclose(ctrl(), c0), ctrl()[1] - c0[1])
v.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
