# -*- coding: utf-8 -*-
"""Epi テンプレート (user 2026-12-23): the first Epi line from the widest
points of each long-axis plane.

core.lv_epi_template (headless):
- the shipped template (resources/lv/epi_template.json): 12 directions, the
  widest point of each wall at r / r_max = 1;
- the generated border of every plane is the MV-AoV tent: point → wall →
  apex → wall → point, 7 points per wall on the white dotted guide levels
  (as Copy Ref Epi Data), all apical of the point;
- a clicked wall keeps its point as its widest; with ≥ 3 points the others
  take their widest radius from a circle through them; one point is enough
  for a whole border;
- the template θ = 0 is the head direction (theta_offset follows radial0).

Both CT viewers (VTK; pygfx where installed — the Mac venv), real clicks
through the Draw Point hooks (user 2026-12-24, plane by plane): the
「テンプレート」 button on the Epi row; on a plane with no line a click is a
point (drag moves it, no line, no step); 「テンプレート」 with both points →
THIS plane's candidate line (tent, the template shape through both clicked
points, the HU補正 band) whose only EDIT points are the two clicked points
(user 2026-12-24: no handles on the guide levels); a click adds an edit point
and the line passes it, changing only between its neighbours (Ctrl+Z / redo:
the handles follow); real mouse: click-and-drag of a new point, drag of a
widest point; F → the next plane; plane by plane gives the same lines as all
at once; 「テンプレート」 on a plane with its line ends the mode (the lines are
ordinary, every vertex a handle); On again starts on the first plane without a
line; SAX builds a plane left with its two points and enters SAX. No real
dialog pops.

    python tools/test_lv_epi_template.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from multi_dicomviewer.core import lv_epi_template as et  # noqa: E402
from multi_dicomviewer.core.lv_axis import LVAxis  # noqa: E402
from multi_dicomviewer.core.lv_epi_transfer import GUIDE_FRACS  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


# ======================================================================= core
tpl = et.load_template()
check("template shipped: 12 directions, from the user's cases",
      tpl is not None and len(tpl["theta"]) == 12 and tpl["cases"] >= 20)
check("template: the widest point is r / r_max = 1 (A ends, B starts at 1)",
      np.allclose(tpl["A"][:, -1], 1.0, atol=1e-3)
      and np.allclose(tpl["B"][:, 0], 1.0, atol=1e-3)
      and float(tpl["A"].max()) <= 1.0 + 1e-3)

APEX = np.array([10.0, 20.0, 30.0])
AXD = np.array([0.0, 0.0, 1.0])
R0 = np.array([1.0, 0.0, 0.0])
L = 80.0
POINT = APEX + L * AXD
ANGS = [i * 30.0 for i in range(6)]
ax = LVAxis.from_frame(APEX, AXD, R0)

clicks = {(i, s): (0.6 * L + 2.0 * i, 30.0 + 3.0 * s + i)
          for i in range(6) for s in (1, -1)}
P = et.build_planes(APEX, AXD, R0, POINT, ANGS, clicks, ref_dir=R0)
okform = len(P) == 6
for phi, poly in P.items():
    poly = np.asarray(poly)
    al = (poly - APEX) @ AXD
    okform &= (np.allclose(poly[0], POINT) and np.allclose(poly[-1], POINT)
               and np.allclose(poly[len(poly) // 2], APEX)
               and len(poly) == 2 * len(GUIDE_FRACS) + 3
               and bool(np.all(al[1:-1] < L - et.TENT_GAP_MM + 1e-9)))
    inner = sorted(round(float(a), 6) for a in al[1:-1] if a > 1e-6)
    want = sorted(round(f * L, 6) for f in GUIDE_FRACS for _ in (0, 1))
    okform &= np.allclose(inner, want)
check("tent per plane: point → 7 → apex → 7 → point, on the guide levels",
      okform, f"{len(P)} planes")
# the plane's walls on the right sides: θ = phi side has s > 0
e0 = ax.meridian_dir(0.0)
p0 = np.asarray(P[0.0])
check("wall A (θ = phi) first, wall B (θ = phi + 180) after the apex",
      float((p0[3] - APEX) @ e0) > 0 and float((p0[-4] - APEX) @ e0) < 0)

pred = et.predict_widest(tpl, [0.0, 30.0], {0.0: (0.6, 33.0)})
check("a clicked wall keeps its point as its widest",
      pred[0.0] == (0.6, 33.0))
w0 = et.template_at(tpl, 0.0)
check("wall profile through the click: r(uk) = rk, max = rk",
      abs(float(et.wall_profile(tpl, w0, 0.6, 33.0, [0.6])[0]) - 33.0) < 1e-6
      and float(et.wall_profile(tpl, w0, 0.6, 33.0,
                                np.linspace(0, 1, 201)).max()) <= 33.0 + 1e-3)

# a circle through 3 clicks predicts the other walls
cx, cy, R = 3.0, -2.0, 28.0
ck = {}
for th in (0.0, 120.0, 240.0):
    ck[th] = (0.6, et._ray_circle(th, cx, cy, R))
thetas = [i * 30.0 for i in range(12)]
pr = et.predict_widest(tpl, thetas, ck)
err = max(abs(pr[th][1] - et._ray_circle(th, cx, cy, R)) for th in thetas)
check("≥ 3 points: the others from the circle through them", err < 1e-6,
      f"max err {err:.2e}")
one = et.build_planes(APEX, AXD, R0, POINT, ANGS, {(2, -1): (45.0, 28.0)},
                      ref_dir=R0)
check("one point → a whole border (12 walls)", len(one) == 6
      and all(len(v) == 2 * len(GUIDE_FRACS) + 3 for v in one.values()))
check("nothing clicked / apex at the point → nothing",
      et.build_planes(APEX, AXD, R0, POINT, ANGS, {}) == {}
      and et.build_planes(APEX, AXD, R0, APEX + 5 * AXD, ANGS, clicks) == {})

# plane_border: the edit points are vertices; an added point bends only its
# stretch of its own wall
ckp = {1: (45.0, 27.0), -1: (50.0, 30.0)}
b0 = et.plane_border(APEX, AXD, R0, POINT, 30.0, ckp, ref_dir=R0)
xp = (1, 20.0, 24.0)
b1 = et.plane_border(APEX, AXD, R0, POINT, 30.0, ckp, [xp], ref_dir=R0)
e30 = np.asarray(ax.meridian_dir(30.0), float)


def _vd(arr, Q):
    return float(np.min(np.linalg.norm(np.asarray(arr) - Q, axis=1)))


def _split(arr):
    arr = np.asarray(arr)
    return arr, (arr - APEX) @ AXD, (arr - APEX) @ e30


Pk = [APEX + a * AXD + s * r * e30 for s, (a, r) in ckp.items()]
Px = APEX + xp[1] * AXD + xp[2] * e30
x0, al0, sd0 = _split(b0)
x1, al1, sd1 = _split(b1)
check("plane_border: tent through both widest points and the added point",
      np.allclose(b0[0], POINT) and np.allclose(b0[-1], POINT)
      and all(_vd(b0, q) < 1e-9 for q in Pk) and _vd(b1, Px) < 1e-9
      and all(_vd(b1, q) < 1e-9 for q in Pk))
check("plane_border: the added point changes only its stretch (other wall, "
      "beyond the widest point unchanged)",
      np.allclose(x0[sd0 < -1e-6], x1[sd1 < -1e-6])
      and np.allclose(x0[(sd0 > 1e-6) & (al0 > 45.5)],
                      x1[(sd1 > 1e-6) & (al1 > 45.5)]))
# (user 2026-12-24) a stretch next to an added point is the plain spline
# through the points (no template vertex there); the others keep the template
xs = [(1, 12.0, 20.0), (1, 25.0, 29.0), (1, 60.0, 30.0), (1, 70.0, 24.0),
      (-1, 10.0, 22.0), (-1, 22.0, 31.0), (-1, 35.0, 34.0),
      (-1, 62.0, 30.0), (-1, 72.0, 22.0)]
b9 = et.plane_border(APEX, AXD, R0, POINT, 30.0, ckp, xs, ref_dir=R0)
edits = ([APEX + a * AXD + s * r * e30 for s, (a, r) in ckp.items()]
         + [APEX + a * AXD + s * r * e30 for s, a, r in xs])
inner = [q for q in b9[1:-1] if np.linalg.norm(q - APEX) > 1e-6]
check("plane_border: every stretch next to an added point → only the points "
      "(9 added: the line's vertices are the edit points)",
      len(inner) == len(edits) and all(_vd(edits, q) < 1e-9 for q in inner),
      f"{len(inner)} vertices, {len(edits)} edit points")


def _inflections(poly):
    from multi_dicomviewer.core.lv_measure import _cr_densify_3d
    D = _cr_densify_3d(np.asarray(poly, float), per_seg=30)
    sg = np.diff(D, axis=0)
    ang = np.arctan2(sg @ AXD, sg @ e30)
    tt = (np.diff(ang) + np.pi) % (2 * np.pi) - np.pi
    tt = tt[np.abs(tt) > 2e-3]
    return int(np.sum(np.sign(tt[1:]) != np.sign(tt[:-1])))


n9 = _inflections(b9)
check("plane_border: smooth through the points (≤ 5 inflections with 9 "
      "added; the old blend made 13)", n9 <= 5, f"{n9}")
x1, al1b, sd1b = _split(b1)
tpl_kept = x0[(sd0 < -1e-6)]
check("plane_border: one added point — the stretches without one keep the "
      "template vertices (other wall, beyond the widest point)",
      np.allclose(tpl_kept, x1[sd1b < -1e-6])
      and np.allclose(x0[(sd0 > 1e-6) & (al0 > 45.5)],
                      x1[(sd1b > 1e-6) & (al1b > 45.5)]))
check("plane_border: needs both widest points",
      et.plane_border(APEX, AXD, R0, POINT, 0.0, {1: (45.0, 27.0)}) is None)

# θ offset: radial0 30° from the head about the axis → template θ = model + 30
H = np.array([1.0, 0.0, 0.0])
r30 = np.array([np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0])
off = et.theta_offset(AXD, r30, H)
a30 = LVAxis.from_frame(APEX, AXD, r30)
okoff = True
for th in (0.0, 45.0, 200.0):
    d = a30.meridian_dir(th)
    ang = np.degrees(np.arctan2(float(np.cross(H, d) @ AXD), float(H @ d)))
    okoff &= abs(((ang - (th + off)) + 180) % 360 - 180) < 1e-6
check("theta_offset: template θ measured from the head", okoff
      and abs(off - 30.0) < 1e-6, f"off {off:.2f}")

# ======================================================================= UI
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

ASK = {"answer": QMessageBox.StandardButton.Yes, "log": []}


def _q(*a, **k):
    ASK["log"].append(("question", str(a[2] if len(a) > 2 else "")))
    return ASK["answer"]


def _i(*a, **k):
    ASK["log"].append(("info", str(a[2] if len(a) > 2 else "")))
    return QMessageBox.StandardButton.Ok


QMessageBox.question = staticmethod(_q)
QMessageBox.information = staticmethod(_i)
QMessageBox.warning = staticmethod(_i)
QMessageBox.exec = lambda self: 0

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as VtkViewer
except Exception:                                        # noqa: BLE001
    VtkViewer = None
try:
    import pygfx  # noqa: F401
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as GfxViewer
except Exception:                                        # noqa: BLE001
    GfxViewer = None

SHAPE = (120, 110, 110)
V_APEX = np.array([55.0, 55.0, 20.0])
V_DIR = np.array([0.0, -np.sin(np.radians(10)), np.cos(np.radians(10))])
V_L = 75.0
V_POINT = V_APEX + V_L * V_DIR


def mk(cls):
    vol = np.full(SHAPE, -100.0, np.float32)
    s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(1.0, 1.0),
                     cine_fps=None, window=800.0, level=200.0, slice_mm=1.0,
                     patient_basis=None, series_uid="1.2.3.tpl")
    v = cls()
    v.resize(1200, 700)
    v.show()
    v.load_series(s, "1.2.3.tpl")
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    return v


def to_screen(v, pane, P):
    """World mm → the pane's widget pixel (the inverse of the click path)."""
    wx, wy = v._world3d_to_out(pane, np.asarray(P, float))
    if hasattr(v, "_world_to_screen"):
        sx, sy = v._world_to_screen(pane, wx, wy)
    else:
        canvas, ren = v.pane[pane].canvas, v.pane[pane].ren
        ren.SetWorldPoint(float(wx), float(wy), 0.0, 1.0)
        ren.WorldToDisplay()
        dx, dy, _dz = ren.GetDisplayPoint()
        dpr = canvas.devicePixelRatioF()
        sx, sy = dx / dpr, canvas.height() - dy / dpr
    return float(sx), float(sy)


def plane_pt(v, idx, side, along, rad):
    m = v._lv["model"]
    a = m.epi_axis
    phi = m.plane_angles()[idx]
    return (np.asarray(a.apex) + along * np.asarray(a.axis)
            + side * rad * np.asarray(a.meridian_dir(phi)))


def click(v, idx, side, along, rad, drag_to=None):
    pane = v._lv["pane"]
    sx, sy = to_screen(v, pane, plane_pt(v, idx, side, along, rad))
    took = v._seed_press(pane, sx, sy)
    if drag_to is not None:
        tx, ty = to_screen(v, pane, plane_pt(v, idx, side, *drag_to))
        v._seed_move(pane, tx, ty)
    v._seed_release()
    app.processEvents()
    return took


def run(cls, tag):
    v = mk(cls)
    v._lv_set_mvaov(V_POINT.copy(), apex=V_APEX.copy(), extra={"manual": True})
    ax_dir, r0 = v._lv_long_axis_from_apex(V_APEX)
    m0 = LVModel(n_planes=6)
    m0.set_axis_from_frame(V_APEX, ax_dir, r0, which="epi")
    m0.set_apex_point("epi", V_APEX)
    v._lvv_prompt = lambda *_a, **_k: None
    v._lv_apply_model(m0, sax=False)
    del v._lvv_prompt
    app.processEvents()
    check(f"{tag}: the Epi trace (contour, epi, MV-AoV)",
          v._lv is not None and v._lv.get("phase") == "contour"
          and v._lv.get("pass") == "epi" and v._lv_mvaov_on())
    b = v._lv_tpl_btn
    v._lv_sync_buttons()
    # (user 2026-12-25) hidden on the Epi row; the mode itself is kept and
    # still tested here through the (hidden) button
    check(f"{tag}: 「テンプレート」 hidden on the Epi row (kept built)",
          b.isHidden())
    check(f"{tag}: 「テンプレート」 (hidden) still enabled inside",
          b.isEnabled() and b.text() and b.isCheckable())
    ASK["log"].clear()
    b.click()
    app.processEvents()
    check(f"{tag}: On — no question for an empty Epi, plane 1",
          v._lv_tpl_on() and b.isChecked() and not ASK["log"]
          and v._lv["plane_idx"] == 0, str(ASK["log"]))
    m = v._lv["model"]
    L_ = float((V_POINT - m.epi_axis.apex) @ m.epi_axis.axis)

    pane = v._lv["pane"]
    angs = m.plane_angles()

    def tpl_marks(visible=None):
        return [x for x in v._measures[pane] if x.get("_lv_tpl")
                and (visible is None or (not x["hidden"]) == visible)]

    def line_of(i):
        return [x for x in v._measures[pane] if x.get("_lv") == (i, "epi")]

    def has(i):
        return any(abs(((float(k) - angs[i]) + 180) % 360 - 180) < 1e-3
                   for k in m.epi_planes)

    used = {}                                # every point set (for the check
    #                                          "plane by plane = all at once")

    def set2(i, ra, rb, ua=0.6, ub=0.6):
        click(v, i, 1, ua * L_, ra)
        click(v, i, -1, ub * L_, rb)
        used[(i, 1)] = v._lv_tpl["clicks"][(i, 1)]
        used[(i, -1)] = v._lv_tpl["clicks"][(i, -1)]

    took = click(v, 0, 1, 0.6 * L_, 26.0)
    check(f"{tag}: the first click → its point only, no Epi line",
          took and len(m.epi_planes) == 0 and len(tpl_marks(True)) == 1,
          f"{len(m.epi_planes)} planes")
    c = v._lv_tpl["clicks"].get((0, 1))
    check(f"{tag}: the click lands where clicked (along, radius)",
          c is not None and abs(c[0] - 0.6 * L_) < 1.0 and abs(c[1] - 26.0) < 1.0,
          str(c))
    b.click()
    app.processEvents()
    check(f"{tag}: 「テンプレート」 with one point → nothing built, still on",
          v._lv_tpl_on() and b.isChecked() and len(m.epi_planes) == 0)
    click(v, 0, -1, 0.55 * L_, 22.0)
    check(f"{tag}: both points → stays on this plane (no line, no step)",
          v._lv["plane_idx"] == 0 and len(m.epi_planes) == 0
          and len(tpl_marks(True)) == 2)
    # a press near a point grabs it: drag → the point moves
    c0 = v._lv_tpl["clicks"][(0, 1)]
    click(v, 0, 1, c0[0], c0[1], drag_to=(c0[0] - 4.0, c0[1] + 5.0))
    c0b = v._lv_tpl["clicks"][(0, 1)]
    check(f"{tag}: drag moves the point (no new point, no line)",
          len(v._lv_tpl["clicks"]) == 2 and abs(c0b[1] - (c0[1] + 5.0)) < 1.0
          and abs(c0b[0] - (c0[0] - 4.0)) < 1.0 and len(m.epi_planes) == 0,
          f"{c0} → {c0b}")
    ok_ref = click(v, 0, 1, 0.01 * L_, 20.0)
    check(f"{tag}: a click outside apex..MV-AoV point adds nothing",
          ok_ref and len(v._lv_tpl["clicks"]) == 2)
    used[(0, 1)] = v._lv_tpl["clicks"][(0, 1)]
    used[(0, -1)] = v._lv_tpl["clicks"][(0, -1)]
    b.click()
    app.processEvents()
    check(f"{tag}: 「テンプレート」 → THIS plane's candidate line only (tent)",
          v._lv_tpl_on() and b.isChecked() and len(m.epi_planes) == 1
          and has(0) and m.epi_tent and not tpl_marks()
          and len(line_of(0)) == 1 and not line_of(0)[0]["hidden"])
    from multi_dicomviewer.core.lv_measure import _cr_densify_3d

    def lm():
        return line_of(0)[0]

    def pts():
        return np.asarray(lm()["pts3d"], float)

    def vdist(arr, P):                      # nearest VERTEX (the line passes)
        return float(np.min(np.linalg.norm(np.asarray(arr) - P, axis=1)))

    def hd():                               # the handles shown (3-D)
        return [np.asarray(v._out_to_world3d(pane, q[0], q[1]), float)
                for q in v._handles(lm())]

    p0 = pts()
    tA = plane_pt(v, 0, 1, *used[(0, 1)])
    tB = plane_pt(v, 0, -1, *used[(0, -1)])
    check(f"{tag}: the line ends at the MV-AoV point and passes both clicked "
          "points (vertices); the template shape (≥ 15 vertices)",
          np.allclose(p0[0], V_POINT, atol=1e-6)
          and np.allclose(p0[-1], V_POINT, atol=1e-6)
          and vdist(p0, tA) < 1e-3 and vdist(p0, tB) < 1e-3 and len(p0) >= 15,
          f"{len(p0)} vertices")
    h = hd()
    check(f"{tag}: edit points = the two clicked points only (user 12-24)",
          len(h) == 2 and min(vdist(h, tA), vdist(h, tB)) < 0.05
          and vdist(h, tA) < 0.05 and vdist(h, tB) < 0.05, f"{len(h)} handles")
    gi = 3 if vdist([p0[3]], tA) > 2.0 else 4
    gx, gy = to_screen(v, pane, p0[gi])
    check(f"{tag}: a guide-level vertex has no handle (not grabbed)",
          v._pick_handle(pane, gx, gy) is None)
    check(f"{tag}: with its HU補正 band", len(v._lv_epi_band_2d(pane)) >= 2)
    check(f"{tag}: unsaved, not HU-corrected",
          v._lv_dirty is True and not m.epi_hu_done)
    # a correction: a click off the line → a new edit point; the line passes
    # it, bending only between its neighbours on that wall
    e0 = np.asarray(m.epi_axis.meridian_dir(angs[0]), float)

    def walls(arr):
        arr = np.asarray(arr, float)
        al = (arr - m.epi_axis.apex) @ m.epi_axis.axis
        sd = (arr - m.epi_axis.apex) @ e0
        return arr, al, sd

    newP = plane_pt(v, 0, 1, 0.3 * L_, 15.0)
    sx, sy = to_screen(v, pane, newP)
    took = v._seed_press(pane, sx, sy)
    v._seed_release()
    app.processEvents()
    p1 = pts()
    a0_, al0, sd0 = walls(p0)
    a1_, al1, sd1 = walls(p1)
    other_same = np.allclose(a0_[sd0 < -1e-6], a1_[sd1 < -1e-6])
    cA = used[(0, 1)][0]
    above_same = np.allclose(a0_[(sd0 > 1e-6) & (al0 > cA + 0.5)],
                             a1_[(sd1 > 1e-6) & (al1 > cA + 0.5)])
    stored = np.asarray(m.epi_planes[[kk for kk in m.epi_planes][0]], float)
    check(f"{tag}: a click → a new edit point, the line passes it",
          took is True and len(hd()) == 3 and vdist(p1, newP) < 0.5
          and vdist(hd(), newP) < 0.5 and np.allclose(stored, p1),
          f"{vdist(p1, newP):.2f} mm, {len(hd())} handles")
    check(f"{tag}: only its stretch changes (other wall, beyond the widest "
          "point: the same)", other_same and above_same)
    v._undo_last()
    app.processEvents()
    check(f"{tag}: Ctrl+Z → the line as before, 2 edit points",
          len(pts()) == len(p0) and np.allclose(pts(), p0) and len(hd()) == 2)
    v._redo_last()
    app.processEvents()
    check(f"{tag}: redo → the new point again (3 edit points)",
          np.allclose(pts(), p1) and len(hd()) == 3)
    # real pointer events: the press adds the point and drags it on
    P_a = plane_pt(v, 0, -1, 0.35 * L_, 14.0)
    P_b = plane_pt(v, 0, -1, 0.35 * L_, 18.0)

    def mouse(P_from, P_to):
        xa, ya = to_screen(v, pane, P_from)
        xb, yb = to_screen(v, pane, P_to)
        if hasattr(v, "_world_to_screen"):                   # pygfx
            v._on_down(pane, {"button": 1, "x": xa, "y": ya, "modifiers": ()})
            for f in (0.33, 0.66, 1.0):
                v._on_move(pane, {"x": xa + f * (xb - xa),
                                  "y": ya + f * (yb - ya),
                                  "buttons": (1,), "modifiers": ()})
            v._on_up(pane, {"button": 1, "x": xb, "y": yb, "modifiers": ()})
        else:                                                # VTK
            from PyQt6.QtCore import QPointF, Qt as _Qt
            from PyQt6.QtGui import QMouseEvent
            from PyQt6.QtCore import QEvent
            cv = v.pane[pane].canvas

            def ev(kind, x, y, btn, btns):
                return QMouseEvent(kind, QPointF(x, y),
                                   cv.mapToGlobal(QPointF(x, y)),
                                   btn, btns, _Qt.KeyboardModifier.NoModifier)
            L_btn = _Qt.MouseButton.LeftButton
            cv.mousePressEvent(ev(QEvent.Type.MouseButtonPress, xa, ya, L_btn,
                                  L_btn))
            for f in (0.33, 0.66, 1.0):
                cv.mouseMoveEvent(ev(QEvent.Type.MouseMove, xa + f * (xb - xa),
                                     ya + f * (yb - ya),
                                     _Qt.MouseButton.NoButton, L_btn))
            cv.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, xb, yb,
                                    L_btn, _Qt.MouseButton.NoButton))
        app.processEvents()

    mouse(P_a, P_b)
    pr = pts()
    check(f"{tag}: real mouse — click adds an edit point, the drag moves it, "
          "the line follows",
          len(hd()) == 4 and vdist(pr, P_b) < 0.8 and vdist(pr, P_a) > 2.0,
          f"{len(hd())} handles, to-target {vdist(pr, P_b):.2f} mm")
    # a widest point drags too (its wall re-placed), the line passes it
    cB = used[(0, -1)]
    P_c = plane_pt(v, 0, -1, cB[0] + 3.0, cB[1] + 2.0)
    mouse(tB, P_c)
    pr2 = pts()
    check(f"{tag}: real mouse — a widest point drags, the line passes it",
          len(hd()) == 4 and vdist(pr2, P_c) < 0.8 and vdist(hd(), P_c) < 0.8
          and vdist(pr2, P_b) < 0.8, f"{vdist(pr2, P_c):.2f} mm")
    n0 = len(hd())
    # a press on a guide-level vertex: no hidden handle → a new edit point
    _a, _al, sdx = walls(pr2)
    gv = next(q for q, sdv in zip(pr2[1:-1], sdx[1:-1])
              if sdv > 1e-6 and min(float(np.linalg.norm(q - hh))
                                    for hh in hd()) > 3.0)
    sx, sy = to_screen(v, pane, gv)
    took = v._seed_press(pane, sx, sy)
    v._seed_release()
    app.processEvents()
    check(f"{tag}: a press on a line vertex (not an edit point) → an edit "
          "point there", took is True and len(hd()) == n0 + 1)
    # F → the next plane: points again
    v.lv_nav_key("next")
    app.processEvents()
    check(f"{tag}: F → plane 2, no line there, a click is a point again",
          v._lv["plane_idx"] == 1 and not has(1)
          and click(v, 1, 1, 0.6 * L_, 26.0) and len(m.epi_planes) == 1
          and len(tpl_marks(True)) == 1)
    click(v, 1, -1, 0.6 * L_, 24.0)
    used[(1, 1)] = v._lv_tpl["clicks"][(1, 1)]
    used[(1, -1)] = v._lv_tpl["clicks"][(1, -1)]
    b.click()
    app.processEvents()
    check(f"{tag}: 「テンプレート」 on plane 2 → its line (2 planes)",
          len(m.epi_planes) == 2 and has(1) and v._lv_tpl_on())
    # 「テンプレート」 on a plane that has its line → the mode ends
    b.click()
    app.processEvents()
    check(f"{tag}: 「テンプレート」 on a plane with its line → ends, lines kept",
          not v._lv_tpl_on() and not b.isChecked() and len(m.epi_planes) == 2)
    l1 = line_of(1)[0]
    check(f"{tag}: ended → an ordinary Epi line (every vertex a handle)",
          len(v._handles(l1)) == len(l1["pts"]) and not v._lv_tpl_locked(l1))
    sx, sy = to_screen(v, pane, plane_pt(v, 1, 1, 0.3 * L_, 15.0))
    check(f"{tag}: Off — a press is not taken by the template",
          v._seed_press(pane, sx, sy) is False
          and len(line_of(1)[0]["pts3d"]) == len(
              np.asarray(m.epi_planes[[kk for kk in m.epi_planes
                                       if abs(((kk - angs[1]) + 180) % 360
                                              - 180) < 1e-3][0]])))
    v._seed_release()
    # On again → the first plane still without a line
    ASK["log"].clear()
    b.click()
    app.processEvents()
    check(f"{tag}: On again → no question, on plane 3 (the first without "
          "a line)", v._lv_tpl_on() and v._lv["plane_idx"] == 2
          and not ASK["log"], str(ASK["log"]))
    for i in range(2, 5):
        if v._lv["plane_idx"] != i:
            v.lv_nav_key("next")
            app.processEvents()
        set2(i, 25.0 + i, 23.0 + i, ua=0.55 + 0.02 * i)
        b.click()
        app.processEvents()
    check(f"{tag}: planes 1–5 have their lines", len(m.epi_planes) == 5
          and all(has(i) for i in range(5)))
    # plane by plane = all at once (planes without hand edits): each line is
    # its own two points' plane_border, and every vertex the all-at-once
    # build_planes gives is on it (but those the clicked point stands for)
    from multi_dicomviewer.core import lv_epi_template as et2
    fr = v._lv_tpl_frame()
    ref = v._lv_head_radial(fr[1].axis)
    allp = et2.build_planes(fr[0], fr[1].axis, fr[1].radial0, fr[2], angs,
                            used, ref_dir=ref)
    diff, cover = 0.0, True
    for i in range(1, 5):
        mine = np.asarray(line_of(i)[0]["pts3d"], float)
        pb = et2.plane_border(fr[0], fr[1].axis, fr[1].radial0, fr[2],
                              angs[i], {1: used[(i, 1)], -1: used[(i, -1)]},
                              ref_dir=ref)
        diff = max(diff, float(np.abs(pb - mine).max()))
        ca = {s_: used[(i, s_)][0] for s_ in (1, -1)}
        for q in np.asarray(allp[angs[i] % 360.0]):
            a_q = float((q - fr[0]) @ fr[1].axis)
            if min(abs(a_q - ca[1]), abs(a_q - ca[-1])) < et2.EDIT_GAP_MM:
                continue
            cover &= vdist(mine, q) < 1e-6
    check(f"{tag}: plane by plane gives the same lines as all at once",
          diff < 1e-6 and cover, f"max diff {diff:.2e}")
    # plane 6: its two points, no 「テンプレート」 — SAX builds it, then SAX
    v.lv_nav_key("next")
    app.processEvents()
    set2(5, 27.0, 26.0)
    ASK["log"].clear()
    v._lv_sax_btn.click()
    app.processEvents()
    check(f"{tag}: SAX — the last plane's line built, template off, SAX entered",
          not v._lv_tpl_on() and not b.isChecked() and not tpl_marks()
          and len(m.epi_planes) == 6 and v._lv.get("sax") is not None,
          f"sax={v._lv.get('sax')} planes={len(m.epi_planes)} "
          f"log={ASK['log']}")
    check(f"{tag}: SAX — no 'trace 3 planes first'",
          not any("3 planes" in txt for _k, txt in ASK["log"]))
    v.close()


for cls, tag in ((VtkViewer, "VTK"), (GfxViewer, "pygfx")):
    if cls is None:
        print(f"SKIP {tag}: not installed here")
        continue
    run(cls, tag)

# both viewers wire it the same way (the Mac viewer is checked here too)
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8").replace("\r\n", "\n")
    check(f"{f}: the mixin first, the button on the Epi row, plane hook",
          "class CTViewer(LVEpiTemplateMixin, LVEpiTrackMixin, "
          "LVSaxSmoothMixin, CPRMixin," in s
          and "self._lv_tpl_btn = self._lv_tpl_make_btn()" in s
          and "self._lv_copyref_btn, self._lv_tpl_btn," in s
          and "self._lv_tpl_plane_changed()" in s
          and "self._lv_tpl_commit(quiet=True)" in s
          and "self._lv_tpl_sync_btn()" in s)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
