"""Mac (pygfx) VR coronary tubes — lit 3-D tubes like Windows (Plan A).

Runs only where pygfx is installed (the Mac build, or the Mac test venv on
Windows: C:\\dev\\mdv-venv-mac); elsewhere it prints SKIP and passes.

    1. core.vr_tube: closed tube, outward normals / winding, round caps.
    2. Viewer: the tube image lines up with the projection of the image on
       screen — the parallel DVR stop-frame AND the GPU MIP camera — a
       vessel on the near side draws, one behind the heart is hidden by the
       occluder, Flip-H mirrors it, and the overlay's flat lines give way.

Run:  python tools/test_pygfx_vr_coro_tubes.py [out.png]
"""
from __future__ import annotations

import os
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME

import numpy as np

from multi_dicomviewer.core import vr_tube

FAILED: list[str] = []


def check(name, ok, extra=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f"  ({extra})" if extra else ""), flush=True)
    if not ok:
        FAILED.append(name)


# ---- 1. geometry (numpy only) --------------------------------------------
th = np.linspace(0, 1.5, 30)
path = np.column_stack([10 * np.cos(th), 10 * np.sin(th), 3 * th])
pos, nor, idx = vr_tube.tube_mesh(path, np.linspace(1.0, 0.6, len(path)))
tri = pos[idx]
fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
cen = tri.mean(axis=1)
# outward = away from the nearest path point
d = np.linalg.norm(cen[:, None, :] - path[None, :, :], axis=2)
near = path[np.argmin(d, axis=1)]
out = np.einsum("ij,ij->i", fn, cen - near)
check("tube triangles wind outward (lit from outside)",
      float((out > 0).mean()) > 0.99, f"{(out > 0).mean():.3f}")
check("normals are unit and outward",
      np.allclose(np.linalg.norm(nor, axis=1), 1, atol=1e-4)
      and float(np.einsum("ij,ij->i", nor[:16],
                          pos[:16] - path[0]).min()) > 0)
# closed: every edge shared by exactly two triangles
e = np.sort(np.vstack([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]]), 1)
_, cnt = np.unique(e, axis=0, return_counts=True)
check("closed surface with round caps (every edge used twice)",
      bool((cnt == 2).all()))
sp = vr_tube.smooth_path(np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0.0]]))
check("smooth path keeps the end points, fills the bend",
      np.allclose(sp[0], 0) and np.allclose(sp[-1], [10, 10, 0])
      and len(sp) > 20)

try:
    import pygfx  # noqa: F401
except Exception:                                        # noqa: BLE001
    print("SKIP viewer part: pygfx not installed (Mac build / mdv-venv-mac)")
    print("ALL PASS" if not FAILED else f"FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)

# ---- 2. in the Mac viewer -------------------------------------------------
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer_pygfx as cvg  # noqa: E402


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
vol[r < 20] = 400.0
heart = r < 30
s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(S, S),
                 cine_fps=None, window=800.0, level=200.0, slice_mm=S,
                 patient_basis=None, series_uid="mac-tubes")
v = cvg.CTViewer()
v.resize(1100, 640)
v.show()
v.load_series(s, "mactubes")
pump()
v._vr_set("B", True)
pump(20)
v._vr_mask = heart
v._vr_fb_cache = None
v._vr_occ_cache = None
C = np.array([35.0, 35.0, 35.0])                       # volume centre (mm)
a = np.linspace(-0.9, 0.9, 30)
R0 = 29.0
# near side (+z = toward the default camera? decided below) and far side
arc = np.column_stack([C[0] + R0 * np.sin(a), C[1] + 6 * a,
                       C[2] + R0 * np.cos(a)])
arc2 = arc.copy()
arc2[:, 2] = 2 * C[2] - arc2[:, 2]
arc2[:, 1] += 12.0          # projects apart from the near arc, still behind
spec = [dict(points=arc, color="#4073ff", root="LAD", role="LAD", name="A"),
        dict(points=arc2, color="#ffd933", root="LCX", role="LCX", name="B"),
        dict(points=arc + 3, color="#888888", root="", name="grey")]
v.set_vr_coronary(spec)
v._coro_params = dict(v._coro_params or {}, tube_real_size=False)
pump()

key = "B"
# which arc faces the camera in the DVR basis?
ctr, right, up, back, *_ = v._vr_basis(key)
near_arc, far_arc = ((arc, arc2) if float((arc[15] - ctr) @ back) > 0
                     else (arc2, arc))
near_rgb = (0x40, 0x73, 0xff) if near_arc is arc else (0xff, 0xd9, 0x33)


def at(img, x, y):
    c = img.pixelColor(int(x), int(y))
    return c.red(), c.green(), c.blue(), c.alpha()


def tube_hit(img, sx, sy, rgb):
    """Any opaque pixel of the colour family *rgb* within 3 px: the same
    strongest channel AND a colour direction close to *rgb* (a blend of two
    territory colours at their border — e.g. purple between blue and red —
    is not the yellow tube; the surface colours are sampled smoothly since
    2026-12-05)."""
    ref = np.asarray(rgb, float)
    ref /= np.linalg.norm(ref)
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            r_, g_, b_, a_ = at(img, sx + dx, sy + dy)
            c = np.asarray([r_, g_, b_], float)
            nc = float(np.linalg.norm(c)) or 1.0
            if (a_ > 200 and np.argmax(c) == int(np.argmax(rgb))
                    and float(c @ ref) / nc > 0.93):
                return True
    return False


ow = v._overlay[key]
W, H = ow.width(), ow.height()
img = v._vr_coro_render(key, gpu=False, dragging=False)
check("DVR stop-frame: a tube image is made", img is not None)
if img is not None:
    img = img.scaled(W, H)
    sx, sy, _d = v._vr_project_pts(key, near_arc[[15]])
    check("DVR: the near-side vessel draws where it projects",
          tube_hit(img, sx[0], sy[0], near_rgb))
    fx, fy, _d = v._vr_project_pts(key, far_arc[[15]])
    check("DVR: the far-side vessel is hidden behind the heart",
          at(img, fx[0], fy[0])[3] < 30, str(at(img, fx[0], fy[0])))
    # grey / unconnected vessels are not drawn
    gx, gy, _d = v._vr_project_pts(key, (arc + 3)[[2]])
    check("unconnected grey vessel not drawn as a tube",
          len(v._vr_coro_vessels()) == 2)

# GPU MIP camera
if v.pane[key].vr_cam is not None:
    v._vr_config_cam_gpu(key)
    gimg = v._vr_coro_render(key, gpu=True, dragging=False)
    check("GPU MIP: a tube image is made", gimg is not None)
    if gimg is not None:
        gimg = gimg.scaled(W, H)
        r_ = v._vr_project_pts_gpu(key, near_arc[[15]])
        check("GPU MIP: the near-side vessel draws where it projects",
              r_ is not None and tube_hit(gimg, r_[0][0], r_[1][0], near_rgb))
        dimg = v._vr_coro_render(key, gpu=True, dragging=True)
        check("drag frame (lighter) still made", dimg is not None)

# Flip-H: DVR image mirrored with the basis
v._vr_flip[key] = [True, False]
fimg = v._vr_coro_render(key, gpu=False, dragging=False)
if fimg is not None:
    fimg = fimg.scaled(W, H)
    sx, sy, _d = v._vr_project_pts(key, near_arc[[15]])
    check("Flip-H: the tube follows the mirrored projection",
          tube_hit(fimg, sx[0], sy[0], near_rgb))
else:
    check("Flip-H: tube image made", False)
v._vr_flip[key] = [False, False]

# Never rendered inside a paint (Mac crash 2026-12-05): the paint-time
# lookup only schedules; the render happens in the timer slot, and is held
# back while a modal window (the VR-build busy sheet) is up.
import multi_dicomviewer.viewers.ct_viewer_pygfx as _m  # noqa: E402
calls = []
_orig_render = v._vr_coro_render
v._vr_coro_render = lambda *a, **k: (calls.append(a), _orig_render(*a, **k))[1]
v._vr_coro_img = {}
v._vr_coro_pending = set()
first = v._vr_coro_tube_image(key, gpu=False, dragging=False)
check("paint-time lookup does not render (only schedules)",
      first is None and not calls and key in v._vr_coro_pending)
_real_modal = _m.QApplication.activeModalWidget
_m.QApplication.activeModalWidget = staticmethod(lambda: object())
v._vr_coro_flush()
check("held back while a modal window is up", not calls
      and key in v._vr_coro_pending)
_m.QApplication.activeModalWidget = _real_modal
v._vr_coro_flush()
check("rendered in the timer slot once no modal is up", len(calls) == 1)
gpu_now = (v.pane[key].vr_volume is not None
           and not v._vr_dvr_shown.get(key))
second = v._vr_coro_tube_image(key, gpu=gpu_now, dragging=False)
check("the next paint uses the cached image (no new render)",
      second is not None and len(calls) == 1)
v._vr_coro_render = _orig_render

# overlay paints (DVR frame + tubes) without error
v._vr_refresh(key)
pump(5)
shot = ow.grab()
check("overlay paints with the tubes", not shot.isNull())

# ---- 3. the VR 左室 as a smooth lit surface (stage 2, Windows look) -------
lab = np.zeros((NZ, NY, NX), np.uint8)
shell = (r < 29) & (r > 21)
lab[shell & (X >= 0)] = 1
lab[shell & (X < 0)] = 2
tcol = [(0.36, 0.62, 0.94, 0.4), (0.93, 0.35, 0.35, 0.4)]
v.set_territory_mask(lab, tcol)
pump(10)
simg = v._vr_coro_render(key, gpu=False, dragging=False)
rr = v.__dict__.get("_vr_coro_r", {}).get(key)
check("territory pushed → the 左室 surface is built",
      rr is not None and rr.has_surface())
check("a surface + tube image is made", simg is not None)
if simg is not None:
    simg = simg.scaled(W, H)
    # a point inside label 1 (X > 0), away from the 1|2 border
    cx_, cy_, _d = v._vr_project_pts(key, (C + [12.0, 4.0, 0.0])[None, :])
    c0 = at(simg, cx_[0], cy_[0])
    check("the surface is opaque on the heart", c0[3] > 240, str(c0))
    check("the surface shows a territory colour (blue or red)",
          max(c0[2], c0[0]) > 80 and abs(c0[2] - c0[0]) > 40, str(c0))
    sx, sy, _d = v._vr_project_pts(key, near_arc[[15]])
    check("the near-side tube stays visible on the surface (lifted)",
          tube_hit(simg, sx[0], sy[0], near_rgb))
    fx, fy, _d = v._vr_project_pts(key, far_arc[[15]])
    check("the far-side tube is hidden by the surface",
          not tube_hit(simg, fx[0], fy[0], (0xff, 0xd9, 0x33)))
# rotating (GPU MIP on screen) with the surface on: still the PARALLEL
# view, so the model keeps its size (it grew while rotating, user 12-05)
seen = []
_orig_r = v._vr_coro_render
v._vr_coro_render = lambda k, g, d: seen.append(g) or _orig_r(k, g, d)
_dvr_was = v._vr_dvr_shown.get(key)
v._vr_dvr_shown[key] = False
v._vr_coro_img = {}
v._vr_coro_tube_image(key, gpu=True, dragging=True)
v._vr_coro_flush()
v._vr_coro_render = _orig_r
v._vr_dvr_shown[key] = _dvr_was
check("surface on + rotating: rendered with the parallel view (no grow)",
      seen and not any(seen), str(seen))
v._vr_coro_img = {}
v._vr_refresh(key)
pump(5)
ow.grab()                      # the paint schedules the offscreen render
v._vr_coro_flush()
pump(5)
shot = ow.grab()               # … and the next paint draws it
check("overlay paints the surface view",
      bool(v.__dict__.get("_vr_coro_surf_shown", {}).get(key)))
# (user 2026-12-30) a Target added → the new map on the VR surface even when
# the new label volume comes back with the old one's id (it is made right
# after the old one is let go): every id() in the viewer module made equal
lab_t = lab.copy()
lab_t[shell & (X >= 0) & (Z > 8)] = 3                  # the Target's region
tcol_t = tcol + [(0.95, 0.85, 0.1, 0.55)]
ck0 = v._vr_coro_content_key()
sk0 = getattr(v._vr_coro_r[key], "_surf_built_key", None)
cvg.id = lambda _o: 4242                               # an id coming back
try:
    v.set_territory_mask(lab, tcol_t)                  # (colours as later)
    v._vr_coro_render(key, gpu=False, dragging=False)
    ck1 = v._vr_coro_content_key()
    sk1 = v._vr_coro_r[key]._surf_built_key
    v.set_territory_mask(lab_t, tcol_t)                # + the Target
    pump(5)
    ck2 = v._vr_coro_content_key()
    timg = v._vr_coro_render(key, gpu=False, dragging=False)
    sk2 = v._vr_coro_r[key]._surf_built_key
finally:
    del cvg.id
check("Target added, the same id(): the tube/surface image is stale → "
      "made again", ck2 != ck1, (ck1[:6], ck2[:6]))
check("… the 左室 surface is built again from the new map", sk2 != sk1)
if timg is not None:
    timg = timg.scaled(W, H)
    tx, ty, _d = v._vr_project_pts(key, (C + [14.0, 0.0, 18.0])[None, :])
    ct_ = at(timg, tx[0], ty[0])
    check("… and shows the Target's colour (yellow) there",
          ct_[0] > 150 and ct_[1] > 120 and ct_[2] < ct_[0] - 60, str(ct_))
v.set_territory_mask(None)
pump(5)
v._vr_coro_render(key, gpu=False, dragging=False)
check("territory cleared → the surface is removed",
      not v._vr_coro_r[key].has_surface())
if len(sys.argv) > 1:
    shot.save(sys.argv[1])
    print("saved", sys.argv[1])

print("ALL PASS" if not FAILED else f"FAILED: {FAILED}")
sys.stdout.flush()
os._exit(1 if FAILED else 0)
