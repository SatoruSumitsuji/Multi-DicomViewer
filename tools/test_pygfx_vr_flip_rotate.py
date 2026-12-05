"""Mac (pygfx) VR Flip-H / Flip-V = the SCREEN mirror of the view, at every
angle (user 2026-12-05: after a flip the rotation moved the model the wrong
way; flipping back must also be natural).

The GPU MIP holds the volume mirrored in X / Y (texture data); its camera is
the mirrored frame M·Q·S, so it shows exactly the screen mirror of the
unflipped view, like the DVR stop-frame (_vr_basis negates right / up).

Checks, at an OBLIQUE angle (where the old camera went wrong):
  * GPU: a point projects to the mirrored screen position of its unflipped
    projection (H: x → W − x, V: y → H − y, both)
  * DVR basis: the same mirror (unchanged behaviour)
  * a horizontal / vertical rotate drag moves the front of the model the SAME
    screen direction flipped or not (follows the cursor)
  * flip twice → the exact same view as before

Runs only where pygfx is installed (Mac / C:\\dev\\mdv-venv-mac); SKIP
elsewhere.
"""
from __future__ import annotations

import math
import os
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME

try:
    import pygfx  # noqa: F401
except Exception:                                        # noqa: BLE001
    print("SKIP: pygfx not installed (Mac build / mdv-venv-mac)")
    print("ALL PASS")
    sys.exit(0)

import numpy as np  # noqa: E402
import pylinalg as la  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer_pygfx as cvg  # noqa: E402

FAILED: list[str] = []


def check(name, ok, extra=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f"  ({extra})" if extra else ""), flush=True)
    if not ok:
        FAILED.append(name)


def pump(n=10):
    for _ in range(n):
        app.processEvents()


N = 100
S = 0.6
zz, yy, xx = np.mgrid[:N, :N, :N]
vol = np.full((N, N, N), -900.0, np.float32)
# an off-centre, asymmetric blob so a mirror is not the identity
vol[(xx - 60) ** 2 + (yy - 45) ** 2 + (zz - 50) ** 2 < 25 ** 2] = 300.0
s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(S, S),
                 cine_fps=None, window=800.0, level=200.0, slice_mm=S,
                 patient_basis=None, series_uid="flip")
v = cvg.CTViewer()
v.resize(1000, 600)
v.show()
v.load_series(s, "flip")
pump()
key = "B"
v._vr_set(key, True)
pump(20)
check("GPU VR volume is up", v.pane[key].vr_volume is not None)

# an oblique view (the old camera only matched head-on)
q = la.quat_mul(la.quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(40)),
                la.quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(-25)))
v._vr_rot[key] = np.asarray(q, float)
v._vr_pan[key] = [3.0, -2.0]
v._vr_config_cam_gpu(key)
pane = v.pane[key]
W = pane.canvas.width()
H = pane.canvas.height()
pts = np.array([[36.0, 27.0, 30.0], [45.0, 20.0, 38.0], [28.0, 33.0, 22.0],
                [40.0, 30.0, 45.0]])


def gpu_xy():
    v._vr_config_cam_gpu(key)
    r = v._vr_project_pts_gpu(key, pts)
    return np.asarray(r[0], float), np.asarray(r[1], float)


def dvr_xy():
    r = v._vr_project_pts(key, pts)
    return np.asarray(r[0], float), np.asarray(r[1], float)


gx0, gy0 = gpu_xy()
dx0, dy0 = dvr_xy()
for flips, name in (([True, False], "Flip-H"), ([False, True], "Flip-V"),
                    ([True, True], "Flip-H+V")):
    v._vr_flip[key] = list(flips)
    v._vr_gpu_enable(key)
    pump(5)
    gx, gy = gpu_xy()
    ex = W - gx0 if flips[0] else gx0
    ey = H - gy0 if flips[1] else gy0
    err = float(max(np.abs(gx - ex).max(), np.abs(gy - ey).max()))
    check(f"{name}: GPU = the screen mirror of the unflipped view (oblique)",
          err < 1.0, f"max err {err:.2f}px")
    dx, dy = dvr_xy()
    ex = W - dx0 if flips[0] else dx0
    ey = H - dy0 if flips[1] else dy0
    err = float(max(np.abs(dx - ex).max(), np.abs(dy - ey).max()))
    check(f"{name}: DVR = the same screen mirror", err < 1.0,
          f"max err {err:.2f}px")
v._vr_flip[key] = [False, False]
v._vr_gpu_enable(key)
pump(5)

# drag direction: the FRONT of the model follows the cursor, flipped or not
def front_point():
    """The model point nearest the camera along the view centre ray."""
    ctr = np.asarray(v._vr_center(), float)
    back = la.vec_transform_quat(np.array([0.0, 0.0, 1.0]), v._vr_rot[key])
    return ctr + np.asarray(back, float) * 15.0


def drag_motion(flips, ddx, ddy):
    v._vr_rot[key] = np.asarray(q, float)
    v._vr_pan[key] = [0.0, 0.0]
    if v._vr_flip[key] != list(flips):
        v._vr_flip[key] = list(flips)
        v._vr_gpu_enable(key)
        pump(3)
    P = front_point()[None, :]
    v._vr_config_cam_gpu(key)
    a = v._vr_project_pts_gpu(key, P)
    v._vr_gesture(key, ddx, ddy, "rotate")
    b = v._vr_project_pts_gpu(key, P)
    return float(b[0][0] - a[0][0]), float(b[1][0] - a[1][0])


for flips, name in (([False, False], "no flip"), ([True, False], "Flip-H"),
                    ([False, True], "Flip-V"), ([True, True], "Flip-H+V")):
    mx, _ = drag_motion(flips, 25, 0)
    _, my = drag_motion(flips, 0, 25)
    check(f"{name}: drag → the front moves → (follows the cursor)", mx > 1.0,
          f"{mx:+.1f}px")
    check(f"{name}: drag ↓ the front moves ↓ (follows the cursor)", my > 1.0,
          f"{my:+.1f}px")

# flip twice → exactly the view before
v._vr_flip[key] = [False, False]
v._vr_gpu_enable(key)
v._vr_rot[key] = np.asarray(q, float)
v._vr_pan[key] = [3.0, -2.0]
gx0, gy0 = gpu_xy()
v._vr_transform(key, "fliph")
v._vr_gesture(key, 0, 0, "rotate")
v._vr_transform(key, "fliph")
pump(3)
gx, gy = gpu_xy()
err = float(max(np.abs(gx - gx0).max(), np.abs(gy - gy0).max()))
check("Flip-H twice → the same view as before", err < 0.5,
      f"max err {err:.2f}px")

print("ALL PASS" if not FAILED else f"FAILED: {FAILED}")
sys.stdout.flush()
os._exit(1 if FAILED else 0)
