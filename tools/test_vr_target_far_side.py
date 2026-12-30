# -*- coding: utf-8 -*-
"""VR Target never on the far side (user 2026-12-30, Mac: a dragged Target
jumped onto the CPR line behind the heart, out of sight).

    1. core.vr_occlusion: a point behind the heart (the solid Epi) seen from
       the camera is hidden; the near side, the silhouette's outside and a
       centreline a few mm inside the epicardium are not.
    2. Mac viewer (pygfx; skipped where it is not installed): set / drag /
       grab a Target — the far-side line is never picked, the drag follows
       the near line instead, a marker behind the heart is not grabbed;
       without an Epi the pick is as before.
    3. Windows viewer (VTK; skipped where it is not installed): the same
       for _vr_pick_vessel / _vr_pick_target_marker.

Fake HOME, no dialogs.   python tools/test_vr_target_far_side.py
"""
from __future__ import annotations

import os
import pathlib
import sys
import tempfile

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
# the VTK VR pane needs a real window on Windows (offscreen Qt crashes it)
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from multi_dicomviewer.core import vr_occlusion as vo  # noqa: E402

FAILED: list[str] = []


def check(name, ok, extra=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f"  ({extra})" if extra else ""), flush=True)
    if not ok:
        FAILED.append(name)


# ---- 1. core ---------------------------------------------------------------
N, d = 120, (0.6, 0.6, 0.7)
zz, yy, xx = np.mgrid[:N, :N, :N]
Cc = np.array([36.0, 36.0, 42.0])
sph = ((xx * d[0] - Cc[0]) ** 2 + (yy * d[1] - Cc[1]) ** 2
       + (zz * d[2] - Cc[2]) ** 2) < 28 ** 2
g = vo.heart_grid(sph, d)
check("an occluder grid is made from the heart mask", g is not None)
cam = np.array([0.0, 0.0, 1.0])                       # camera along +z
P = np.array([Cc + [0, 0, 29],                        # near side, on it
              Cc + [0, 0, 25],                        # 3 mm inside, near
              Cc + [0, 0, -29],                       # far side
              Cc + [0, 0, -25],                       # far, inside
              Cc + [29.5, 0, 0],                      # silhouette edge
              Cc + [40, 0, -10]])                     # off the heart
h = vo.hidden(g, P, cam)
check("near side / a centreline 3 mm inside: seen", not h[0] and not h[1],
      str(h))
check("far side (on it / inside): hidden", h[2] and h[3], str(h))
check("silhouette edge and off the heart: seen", not h[4] and not h[5],
      str(h))
camP = Cc + [0, 0, 600.0]                             # a perspective camera
check("per-point directions (perspective) agree",
      np.array_equal(vo.hidden(g, P, camP - P), h))
check("no grid → nothing hidden", not vo.hidden(None, P, cam).any())
check("an empty mask → no grid", vo.heart_grid(np.zeros((4, 4, 4), bool),
                                               d) is None)


class _V:                                              # a viewer stand-in
    pass


fv = _V()
fv._vol = np.zeros(sph.shape, np.int16)
fv._dims = d
made = []
fv._vr_epi_full_mask = lambda: (made.append(1), sph)[1]
check("no Epi loaded → no occluder", vo.viewer_heart_grid(fv) is None)
reg = {"packed": "abc"}
fv._lvv_epi_model_dict = {"region": reg}
g1 = vo.viewer_heart_grid(fv)
g2 = vo.viewer_heart_grid(fv)
check("the viewer's occluder is cached while the Epi stays",
      g1 is not None and g1 is g2 and len(made) == 1)
fv._lvv_epi_model_dict = {"region": {"packed": "abd"}}
vo.viewer_heart_grid(fv)
check("a new Epi region → made again", len(made) == 2)
reg["packed"] = "xyz"                                   # edited in place
fv._lvv_epi_model_dict = {"region": reg}
vo.viewer_heart_grid(fv)
check("the same region, new data → made again", len(made) == 3)

# ---- 2. the Mac viewer -----------------------------------------------------
try:
    import pygfx  # noqa: F401
    HAVE_GFX = True
except Exception:                                        # noqa: BLE001
    HAVE_GFX = False
    print("SKIP Mac viewer part: pygfx not installed")

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: None))
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402


def pump(n=10):
    for _ in range(n):
        app.processEvents()


NZ = NY = NX = 140
S = 0.5
zz, yy, xx = np.mgrid[:NZ, :NY, :NX]
X, Y, Z = (xx - 70) * S, (yy - 70) * S, (zz - 70) * S
r = np.sqrt(X ** 2 + Y ** 2 + (Z * 1.1) ** 2)
vol = np.full((NZ, NY, NX), -900.0, np.float32)
vol[r < 30] = 80.0
heart = r < 28
C = np.array([35.0, 35.0, 35.0])
a = np.linspace(-0.9, 0.9, 30)


def arcs(axis_back):
    """A vessel on the near side and one on the far side of the heart along
    the view direction *axis_back* (unit, centre → camera), the far one moved
    sideways so the two project apart."""
    b = np.asarray(axis_back, float)
    b /= np.linalg.norm(b)
    u = np.cross(b, [0.0, 1.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(b, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(b, u)
    R0 = 29.0
    near = (C + R0 * np.cos(a)[:, None] * b + R0 * np.sin(a)[:, None] * u
            + 6 * a[:, None] * w)
    far = (C - R0 * np.cos(a)[:, None] * b + R0 * np.sin(a)[:, None] * u
           + (6 * a[:, None] + 14.0) * w)
    return near, far


if HAVE_GFX:
    from multi_dicomviewer.viewers import ct_viewer_pygfx as cvg  # noqa: E402
    s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(S, S),
                     cine_fps=None, window=800.0, level=200.0, slice_mm=S,
                     patient_basis=None, series_uid="mac-farside")
    v = cvg.CTViewer()
    v.resize(1100, 640)
    v.show()
    v.load_series(s, "macfar")
    pump()
    key = "B"
    v._vr_set(key, True)
    pump(20)
    v._lvv_epi_model_dict = {"region": {"packed": "mac"}}
    v._vr_epi_full_mask = lambda: heart
    back = v._vr_basis(key)[3]
    near, far = arcs(back)
    mspec = [dict(points=near, color="#4073ff", root="LAD", role="LAD",
                  name="N", vid="near"),
             dict(points=far, color="#ffd933", root="LCX", role="LCX",
                  name="F", vid="far")]
    v.set_vr_coronary(mspec)
    v.set_coronary_overlay(mspec)               # what the pick reads
    pump()
    v._vr_dvr_shown[key] = True                 # the parallel still frame
    fx, fy, _d = v._vr_project_pts(key, far[[15]])
    nx_, ny_, _d = v._vr_project_pts(key, near[[15]])
    fx, fy, nx_, ny_ = float(fx[0]), float(fy[0]), float(nx_[0]), float(ny_[0])
    check("Mac: the two lines project apart (> 20 px)",
          np.hypot(fx - nx_, fy - ny_) > 20, f"{np.hypot(fx - nx_, fy - ny_):.0f}")
    vid, idx = v._coronary_pick_sample_vr(key, fx, fy)
    check("Mac: a click on the far-side line sets nothing there",
          vid != "far", str((vid, idx)))
    vid, idx = v._coronary_pick_sample_vr(key, nx_, ny_)
    check("Mac: a click on the near line picks it", vid == "near",
          str((vid, idx)))
    vid, idx = v._coronary_pick_sample_vr(key, fx, fy, fallback=True)
    check("Mac: dragged over the far line → follows the NEAR line",
          vid == "near", str((vid, idx)))
    moved = []
    v._coro_target_move_cb = lambda n, vd, i, ph: moved.append((n, vd, i, ph))
    v._vr_move_target(key, 1, fx, fy, "preview")
    check("Mac: a Target drag reports the near line, not the far one",
          moved and moved[-1][1] == "near", str(moved[-1:]))
    v._territory_display = True
    v._coro_targets = [dict(n=1, point=far[15], color="#e06666"),
                       dict(n=2, point=near[15], color="#e06666")]
    check("Mac: a Target marker behind the heart is not grabbed",
          v._vr_pick_target_marker(key, fx, fy) is None)
    check("Mac: the near marker is grabbed",
          v._vr_pick_target_marker(key, nx_, ny_) == 2)
    # GPU MIP on screen (rotating): the same
    if v.pane[key].vr_volume is not None and v.pane[key].vr_cam is not None:
        v._vr_dvr_shown[key] = False
        v._vr_config_cam_gpu(key)
        rr = v._vr_project_pts_gpu(key, np.array([far[15], near[15]]))
        gx, gy = float(rr[0][0]), float(rr[1][0])
        vid, _i = v._coronary_pick_sample_vr(key, gx, gy, fallback=True)
        check("Mac GPU MIP: dragged over the far line → the near line",
              vid == "near", str(vid))
        v._vr_dvr_shown[key] = True
    # without an Epi: as before (the far line can be picked)
    v._lvv_epi_model_dict = None
    vid, _i = v._coronary_pick_sample_vr(key, fx, fy)
    check("Mac: no Epi loaded → the pick is as before", vid == "far",
          str(vid))
    v._territory_display = False
    v.close()
    pump()

# ---- 3. the Windows viewer -------------------------------------------------
try:
    import vtkmodules  # noqa: F401
    HAVE_VTK = True
except Exception:                                        # noqa: BLE001
    HAVE_VTK = False
    print("SKIP Windows viewer part: VTK not installed")

if HAVE_VTK:
    from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402
    s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(S, S),
                     cine_fps=None, window=800.0, level=200.0, slice_mm=S,
                     patient_basis=None, series_uid="win-farside")
    w = ctv.CTViewer()
    w.resize(1100, 640)
    w.show()
    w.load_series(s, "winfar")
    w._set_mode("3D")
    pump()
    key = "B"
    w._vr_set(key, True)
    pump(10)
    w._lvv_epi_model_dict = {"region": {"packed": "win"}}
    w._vr_epi_full_mask = lambda: heart
    p = w.pane[key]
    ren = p.ren
    cam = ren.GetActiveCamera()
    cpos = np.asarray(cam.GetPosition(), float)
    M = w._vr_xform.get(key)
    Mm = np.asarray(M, float) if M is not None else np.eye(4)
    cv4 = np.linalg.inv(Mm) @ np.array([*cpos, 1.0])
    cvol = cv4[:3] / cv4[3]
    near, far = arcs(cvol - C)
    w.set_vr_coronary([
        {"points": near, "color": "#3a7bff", "role": "LAD", "vid": "near"},
        {"points": far, "color": "#ffd933", "role": "LCX", "vid": "far"}])
    pump(5)

    def to_screen(P):
        """Where *P* (volume mm) is drawn: lifted, under M, through the camera
        (as _vr_pick_vessel projects) → widget px."""
        dpr = max(1.0, p.canvas.devicePixelRatioF())
        _W, H = ren.GetRenderWindow().GetSize()
        dd = cpos - np.asarray(cam.GetFocalPoint(), float)
        L = np.eye(4)
        L[:3, 3] = dd / np.linalg.norm(dd) * ctv._VR_CORO_LIFT_MM
        q = (L @ Mm) @ np.array([*P, 1.0])
        q = q[:3] / q[3]
        ren.SetWorldPoint(float(q[0]), float(q[1]), float(q[2]), 1.0)
        ren.WorldToDisplay()
        dp = ren.GetDisplayPoint()
        return dp[0] / dpr, (H - dp[1]) / dpr

    fx, fy = to_screen(far[15])
    nx_, ny_ = to_screen(near[15])
    check("Windows: the two lines project apart (> 20 px)",
          np.hypot(fx - nx_, fy - ny_) > 20,
          f"{np.hypot(fx - nx_, fy - ny_):.0f}")
    hit = w._vr_pick_vessel(key, fx, fy)
    check("Windows: a click on the far-side line sets nothing there",
          hit is None or hit[0] != "far", str(hit))
    hit = w._vr_pick_vessel(key, nx_, ny_)
    check("Windows: a click on the near line picks it",
          hit is not None and hit[0] == "near", str(hit))
    hit = w._vr_pick_vessel(key, fx, fy, fallback=True)
    check("Windows: dragged over the far line → follows the NEAR line",
          hit is not None and hit[0] == "near", str(hit))
    w._territory_display = True
    w._coro_targets = [dict(n=1, point=far[15], color="#e06666"),
                       dict(n=2, point=near[15], color="#e06666")]
    fmx, fmy = to_screen(far[15])
    check("Windows: a Target marker behind the heart is not grabbed",
          w._vr_pick_target_marker(key, fmx, fmy) != 1)
    w._lvv_epi_model_dict = None
    hit = w._vr_pick_vessel(key, fx, fy)
    check("Windows: no Epi loaded → the pick is as before",
          hit is not None and hit[0] == "far", str(hit))
    w._territory_display = False
    w.close()
    pump()

print("ALL PASS" if not FAILED else f"FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
