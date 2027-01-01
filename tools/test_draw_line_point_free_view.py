"""Draw Line/Point with the view free (user 2026-12-20): Paging / Rotation /
Spin / Thick while a series is set (and while トレース再開 / 端点の追加 adds
band points). Each point keeps the image it was set on (a Center-Corrected
point lies in its own slab); between two points set on the same image the
band is that image's, as before; between two set on different images the
band's plane goes over from the one to the other — the line of sight
turned evenly, the slab centre moved evenly, the depth the slab thickness
going over evenly (coronary_drawline.seg_plane). Spin turns the screen
only. The wheel: a sideways scroll (Shift + wheel on macOS) pages too.

    python tools/test_draw_line_point_free_view.py          (VTK viewer)
    MDV_PYGFX=1 python tools/test_draw_line_point_free_view.py   (Mac viewer)
"""
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
ASK = {"info": []}
QMessageBox.information = staticmethod(
    lambda *a, **k: ASK["info"].append(a[2] if len(a) > 2 else "") or
    QMessageBox.StandardButton.Ok)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
QMessageBox.exec = lambda self: 0
QMenu.exec = lambda self, *a, **k: None
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core import coronary_drawline as dl  # noqa: E402
from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

PYGFX = bool(os.environ.get("MDV_PYGFX"))
if not PYGFX:
    try:
        from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa
    except ImportError:
        PYGFX = True
if PYGFX:
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer  # noqa

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- core
H = 0.5
N = 120
SL = 0.2                                     # the vessel's depth slope


def tube(V, dims, c, a, dep, depth_fn, r=1.6, hu=420):
    sx, sy, sz = dims
    zz, yy, xx = np.meshgrid(np.arange(V.shape[0]) * sz,
                             np.arange(V.shape[1]) * sy,
                             np.arange(V.shape[2]) * sx, indexing="ij")
    D = np.stack([xx, yy, zz], -1) - c
    s = D @ a
    off = D - s[..., None] * a - depth_fn(s)[..., None] * dep
    m = (np.linalg.norm(off, axis=-1) < r) & (np.abs(s) < 22)
    V[m] = hu
    return V


dims = (H, H, H)
c0 = np.array([30.0, 30.0, 30.0])
ax = np.array([1.0, 0.0, 0.0])
nz = np.array([0.0, 0.0, 1.0])
# a vessel along x leaving the z = 30 plane (depth = 0.2 · s mm)
Vc = tube(np.full((N, N, N), -40, np.int16), dims, c0, ax, nz,
          lambda s: SL * s)
A = c0 + (-12.0) * ax + (-12.0 * SL) * nz        # on the vessel
B = c0 + 12.0 * ax + (12.0 * SL) * nz
pa = dl.Plane.make(c0 + (-12.0 * SL) * nz, nz, 0.0)   # paged to A
pb = dl.Plane.make(c0 + (12.0 * SL) * nz, nz, 0.0)    # paged to B

check("same_plane: one image / a paged one",
      dl.same_plane(pa, dl.Plane.make(pa.origin + 7.0 * ax, -nz, 0.0))
      and not dl.same_plane(pa, pb))
check("seg_plane: one image → that plane itself",
      dl.seg_plane(pa, pa, A, A + ax, 0.5) is pa)
mid = dl.seg_plane(pa, pb, A, B, 0.5)
check("seg_plane (Paging): the slab centre half-way in depth",
      abs(float((mid.origin - c0) @ nz)) < 1e-6
      and np.allclose(mid.normal, nz) and abs(mid.half - 0.5) < 1e-9,
      (mid.origin, mid.normal, mid.half))
e0 = dl.seg_plane(pa, pb, A, B, 0.0)
e1 = dl.seg_plane(pa, pb, A, B, 1.0)
check("… at each end that click's own slab",
      dl.same_plane(e0, pa) and dl.same_plane(e1, pb))
one = dl.series_line(Vc, dims, [A, B], pa, 3.0)
two = dl.series_line(Vc, dims, [A, B], pa, 3.0, planes=[pa, pb])
check("one image (the first click's, thin slab): the vessel leaves it — "
      "gaps", len(one.gap_idx) >= 3, one.gap_idx)
check("each click's own image (paged): no gap", not two.gap_idx,
      two.gap_idx)
s2 = (two.ctrl - c0) @ ax
off2 = np.linalg.norm(two.ctrl - c0 - s2[:, None] * ax
                      - (SL * s2)[:, None] * nz, axis=1)
check("… every point on the lumen centre (< 0.6 mm)",
      float(off2.max()) < 0.6, np.round(off2, 2))
same = dl.series_line(Vc, dims, [A, B], pa, 3.0, planes=[pa, pa])
check("planes all one image = as before (identical points)",
      np.allclose(same.ctrl, one.ctrl) and same.gap_idx == one.gap_idx)
check("series_has_gap follows the planes",
      dl.series_has_gap(Vc, dims, [A, B], pa, 3.0)
      and not dl.series_has_gap(Vc, dims, [A, B], pa, 3.0,
                                planes=[pa, pb]))
# Rotation: a straight vessel along x, the second click's image turned 60°
# about the vessel (its line of sight); 5 mm slabs
Vr = tube(np.full((N, N, N), -40, np.int16), dims, c0, ax, nz,
          lambda s: 0.0 * s)
ang = math.radians(60.0)
nr = np.array([0.0, -math.sin(ang), math.cos(ang)])
ra = dl.Plane.make(c0, nz, 5.0)
rb = dl.Plane.make(c0 + 1.0 * nr, nr, 5.0)
RA, RB = c0 - 12.0 * ax, c0 + 12.0 * ax
rm = dl.seg_plane(ra, rb, RA, RB, 0.5)
half_ang = math.degrees(math.acos(min(1.0, float(abs(rm.normal @ nz)))))
check("seg_plane (Rotation): the line of sight turned half-way",
      abs(half_ang - 30.0) < 0.5 and abs(rm.half - 2.5) < 1e-9, half_ang)
rot = dl.series_line(Vr, dims, [RA, RB], ra, 3.0, planes=[ra, rb])
sr_ = (rot.ctrl - c0) @ ax
offr = np.linalg.norm(rot.ctrl - c0 - sr_[:, None] * ax, axis=1)
check("Rotation between the clicks: no gap, on the lumen centre",
      not rot.gap_idx and float(offr.max()) < 0.6, (rot.gap_idx,
                                                    np.round(offr, 2)))
P, L, R = dl.band_edges([RA, RB], ra, planes=[ra, rb])
check("band_edges over two images: edges 2.5 mm each side",
      len(P) > 10 and np.allclose(np.linalg.norm(L - P, axis=1), 2.5,
                                  atol=1e-6)
      and np.allclose(np.linalg.norm(R - P, axis=1), 2.5, atol=1e-6))
P1, L1, _R1 = dl.band_edges([A, B], pa, planes=[pa, pa])
P0, L0, _R0 = dl.band_edges([A, B], pa)
check("band_edges, one image: as before", np.allclose(P1, P0)
      and np.allclose(L1, L0))
# the run: each point's image
sers = [{"idx": [0, 1], "plane": (pa.origin, pa.normal, 0.0),
         "planes": [(pa.origin, pa.normal, 0.0),
                    (pb.origin, pb.normal, 0.0)]}]
recs = st._series_lines(Vc, dims, [A, B], sers, st.SeedTraceParams(), [])
check("trace: a series' line uses each point's image (no gap)",
      len(recs) == 1 and not recs[0]["gaps"], recs and recs[0]["gaps"])
fs = st.forced_sets(2, None, sers, per_point=True)
check("Make Line: each point along its own image's line of sight",
      len(fs) == 1 and fs[0][3] is not None and len(fs[0][3]) == 2,
      fs)
f3 = st.forced_sets(2, None, sers)
check("forced_sets as before without per_point (3 items)",
      len(f3) == 1 and len(f3[0]) == 3 and f3[0][0] == [0, 1])

# ---------------------------------------------------------------- viewer
vol = np.full((N, N, N), -40, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(H, H),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=H,
                   patient_basis=None, series_uid="dlp-fv")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "dlpfv")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace()
v._coronary_mode = True
v._coronary_sync_ui()
u, w_, n = (np.asarray(a, float) for a in v._frame["B"])
pc = np.asarray(v._pc["B"], float)
vd = tuple(float(d) for d in v._dims)
tube(v._vol, vd, pc, u, n, lambda s: SL * s)
th = getattr(v, "_thick", None)
if isinstance(th, dict):
    th["B"] = 0.0                                # a thin slab
v._refresh()
app.processEvents()

v._seed_state = "placing"
v._seed_group = "LAD"
v._seed_pts, v._seed_grps = [], []
v._seed_sync()
SHIFT = {"on": True}
v._seed_shift_held = lambda: SHIFT["on"]
v._seed_on_line = lambda P: None


def page_to(dep):
    v._pc["B"] = pc + dep * n
    v._refresh()
    app.processEvents()


def click(P):
    x, y = v._seed_screen("B", np.asarray(P, float))
    return v._seed_press("B", x, y)


QA = pc + (-12.0) * u + (-12.0 * SL) * n
QB = pc + 12.0 * u + (12.0 * SL) * n
page_to(-12.0 * SL)
click(QA)
sid = v._seed_ser_open
check("Shift-click: a series, the view free", sid is not None
      and not v._seed_view_locked())
SHIFT["on"] = False
page_to(12.0 * SL)                               # Paging between the clicks
click(QB)
pts = v._seed_pts_get()
check("paged, clicked: the 2nd point in the same series",
      v._seed_sers_get() == [sid, sid] and len(pts) == 2,
      v._seed_sers_get())
pls = v._seed_ser_planes(sid)
dep = [float((pl.origin - pc) @ n) for pl in pls]
check("each point keeps its own image (two depths)",
      len(pls) == 2 and abs(dep[0] + 2.4) < 0.3 and abs(dep[1] - 2.4) < 0.3,
      dep)
check("the band: no gap between them (each image's slab)",
      not v._seed_ser_has_gap(sid))
check("… while one image only would have had one",
      dl.series_has_gap(v._vol, vd, pts, v._seed_ser_plane(sid),
                        v._seed_ctrl_mm()))
bl = v._seed_band_lines("B")
check("being set: the spline drawn solid on its pane though paged "
      "(no band edges, user 2027-01-02)",
      any(abs(wd - 2.0) < 1e-6 for _c, wd, _xy in bl)
      and not any(abs(wd - 1.2) < 1e-6 for _c, wd, _xy in bl),
      sorted({round(wd, 1) for _c, wd, _xy in bl}))
fr = v._seed_series_for_run()
check("the run gets each point's image",
      len(fr) == 1 and len(fr[0].get("planes") or []) == 2
      and abs(float((np.asarray(fr[0]["planes"][1][0]) - pc) @ n)
              - 2.4) < 0.3, fr)
x, y = v._seed_screen("B", QB)
v._seed_menu("B", v._seed_menu_hit("B", x, y), x, y)   # 確定
check("確定: closed", v._seed_ser_open is None)
page_to(0.0)
check("on neither point's image: off view",
      not v._seed_ser_on_view(sid))
page_to(12.0 * SL)
check("on the 2nd point's image: on view", v._seed_ser_on_view(sid))
# undo / redo keep each point's image
v._seed_undo_step()
v._seed_redo_step()
pls2 = v._seed_ser_planes(sid)
check("Ctrl+Z / Ctrl+Y: each point's image kept",
      len(pls2) == 2 and abs(float((pls2[1].origin - pc) @ n) - 2.4) < 0.3)

# トレース再開 / 端点の追加: each added point's image
v._seed_state = None
d = {"type": "polyline", "pane": "B",
     "pts3d": [list(map(float, QA))],
     "pts": [v._world3d_to_out("B", QA)]}
page_to(-12.0 * SL)
v._draft = d
v._band_resume_begin(d)
check("band points: the start image noted", d.get("_band_n0") == 1
      and len(d.get("_band_pv") or {}) == 1)
page_to(12.0 * SL)
d["pts3d"].append(list(map(float, QB)))
d["pts"].append(v._world3d_to_out("B", QB))
v._band_pv_note(d)
bp = v._band_resume_planes(d, [np.asarray(q) for q in d["pts3d"]])
check("… the added point's own image",
      bp is not None and abs(float((bp[1].origin - pc) @ n) - 2.4) < 0.3
      and abs(float((bp[0].origin - pc) @ n) + 2.4) < 0.3,
      bp and [float((q.origin - pc) @ n) for q in bp])
check("… the view free", not v._seed_view_locked())
v._cpr_finish_trace = lambda *a, **k: None
ok = v._band_resume_apply(d)
p3 = np.asarray(d.get("pts3d") or [], float)
s3 = (p3 - pc) @ u
o3 = np.linalg.norm(p3 - pc - s3[:, None] * u - (SL * s3)[:, None] * n,
                    axis=1)
check("… confirmed: the stretch on the lumen centre, no gap",
      ok and len(p3) >= 8 and float(o3.max()) < 0.6
      and not d.get("_cpr_gap_pts"), (ok, np.round(o3, 2)))
check("… nothing of it left on the line",
      "_band_pv" not in d and "_band_sig0" not in d)
v._draft = None

# the wheel: a sideways scroll pages too
got = []
v._wheel = lambda key, step: got.append((key, step))
if PYGFX:
    v._on_wheel("B", {"dx": 0.0, "dy": -3.0})
    v._on_wheel("B", {"dx": -3.0, "dy": 0.0})
    v._on_wheel("B", {"dx": 3.0, "dy": 0.0})
    v._on_wheel("B", {"dx": 0.0, "dy": 0.0})
    check("wheel: sideways = up / down (macOS Shift + scroll)",
          got == [("B", 1), ("B", 1), ("B", -1)], got)
else:
    from PyQt6.QtCore import QPoint, QPointF, Qt
    from PyQt6.QtGui import QWheelEvent
    cv = v.pane["B"].canvas

    def wheel(dx, dy):
        ev = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(0, 0),
                         QPoint(dx, dy), Qt.MouseButton.NoButton,
                         Qt.KeyboardModifier.ShiftModifier,
                         Qt.ScrollPhase.NoScrollPhase, False)
        cv.wheelEvent(ev)
    wheel(0, 120)
    wheel(120, 0)
    wheel(0, 0)
    check("wheel: sideways = up / down", [s for _k, s in got] == [120, 120],
          got)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
