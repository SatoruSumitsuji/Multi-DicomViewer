"""トレース再開 / 端点の追加 → SaveEdit: the short axis opens on the point the
trace was resumed from. The RIGHT long axis (the map pane) is NOT moved now
(user 2026-12-21: 「移動オフ」 — the image stays where it is; the screen
position of the image kept). With _CPR_RESUME_RECENTER on it is centred on
the point as before (user 2026-12-18) — the switch kept for trying both.

Runs on the VTK viewer, or the pygfx one when VTK is missing (Mac venv).
"""
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_cpr_rmc_")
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
                   series_uid="rmc-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(srs, "p")
app.processEvents()
v._set_mode("3D")
app.processEvents()
L = [[6.0, 20, 15], [18, 20, 15], [30, 20, 15], [42, 20, 15], [54, 20, 15]]
v.apply_cpr_data({"ctrl": L}, keep_view=True)
app.processEvents()
c = v._cpr
mapkey = c.get("src") if c is not None else None
check("the line open, its map pane on the right (B)", mapkey == "B", mapkey)


def screen_of(P):
    """Screen px of world point P on the map pane."""
    wx, wy = v._world3d_to_out(mapkey, np.asarray(P, float))
    if VTK:
        return v._world_to_qt(mapkey, wx, wy)
    return v._world_to_screen(mapkey, wx, wy)


def pane_centre():
    cv = v.pane[mapkey].canvas
    return cv.width() / 2.0, cv.height() / 2.0


p3 = np.asarray(v._cpr_ctrl_pts3d(), float)
idxs = v._cpr_ctrl_indices()
# the map pane looking at the first point (as after a reopen elsewhere)
c["idx"] = int(idxs[0])
v._cpr_sync_bar()
v._cpr_center_map_on_current()
v._refresh()
app.processEvents()
P = p3[3]                                   # the resumed-from point
sx, sy = screen_of(P)
cx, cy = pane_centre()
check("before: the resumed point is off the long axis' centre",
      np.hypot(sx - cx, sy - cy) > 30, (sx, sy, cx, cy))

check("移動オフ by default (_CPR_RESUME_RECENTER False)",
      v._CPR_RESUME_RECENTER is False)
# トレース再開 from point 4 (the end of the line as it was), then SaveEdit
s0 = screen_of(P)
v._cpr_resume_mark(p3[:4], 3)
moved = v._cpr_show_resume_point()
app.processEvents()
check("SaveEdit: the short axis on the resumed point",
      moved and v._cpr["idx"] == int(idxs[3]) and v._cpr_at_ctrl() == 3,
      (v._cpr["idx"], idxs))
s1 = screen_of(P)
check("… the right long axis NOT moved (the image where it was)",
      np.hypot(s1[0] - s0[0], s1[1] - s0[1]) < 1.0, (s0, s1))
check("… only once", not v._cpr_show_resume_point())

# the switch on: centred as before (2026-12-18)
c["idx"] = int(idxs[0])
v._cpr_sync_bar()
v._refresh()
app.processEvents()
type(v)._CPR_RESUME_RECENTER = True
try:
    v._cpr_resume_mark(p3[:4], 3)
    moved = v._cpr_show_resume_point()
    app.processEvents()
finally:
    type(v)._CPR_RESUME_RECENTER = False
sx, sy = screen_of(P)
cx, cy = pane_centre()
check("switch on: the right long axis centred on it (the green point "
      "mid-image)", moved and np.hypot(sx - cx, sy - cy) < 3.0,
      (sx, sy, cx, cy))
check("… the crossing on it too", np.allclose(v._center, P, atol=1e-6),
      (v._center, P))

v.close()
print(("VTK" if VTK else "pygfx") + " —",
      "ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
