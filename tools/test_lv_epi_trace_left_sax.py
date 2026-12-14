# -*- coding: utf-8 -*-
"""Epi trace (user 2026-12-14): the left pane follows the right.

While the Epi border is traced on the right long-axis planes (apex down, the
MV-AoV point up):

* the left = the short axis ⟂ the long axis at the right's yellow level line,
  seen from the apex toward the base, head up (Spin=) — the apex and the
  MV-AoV point fall on the same spot (its centre)
* the level line moves (its ○ dragged, the wheel) and the left follows
* the left's centreline is the right's plane: ◀ ▶ rotate it, its ○ dragged
  picks the plane
* the first plane is the left's vertical line seen from the left (θ = 0 =
  the head direction across the axis, a fresh trace); a traced border keeps
  its θ = 0
* Spin and Spin= greyed while the Epi is set

Real CT viewer (VTK, else pygfx) on a synthetic volume (no patient data),
fake HOME, no real dialogs.

    python tools/test_lv_epi_trace_left_sax.py
"""
import math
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
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
QMessageBox.exec = lambda self: 0
QMenu.exec = lambda self, *a, **k: None
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def unit(a):
    a = np.asarray(a, float)
    return a / np.linalg.norm(a)


# ---- a synthetic 'LV': an ellipsoid of contrast along a tilted axis --------
H = 0.8
NZ, NY, NX = 110, 120, 120
vol = np.full((NZ, NY, NX), -40.0, np.float32)
APEX = np.array([40.0, 60.0, 25.0])
MV = np.array([62.0, 50.0, 70.0])             # the MV-AoV point
A = unit(MV - APEX)
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in (NZ, NY, NX)),
                         indexing="ij")
Q = np.stack([xx, yy, zz], -1) - APEX
al = Q @ A
rr = np.linalg.norm(Q - al[..., None] * A, axis=-1)
vol[(al > 0) & (al < np.linalg.norm(MV - APEX)) & (rr < 14.0)] = 350.0
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(H, H), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=H, patient_basis=None,
                   series_uid="lv-tl-uid")
v = CTViewer()
v.resize(1400, 800)
v.show()
v.load_series(ser, "lv")
v._set_mode("3D")
for _ in range(5):
    app.processEvents()

# ---- into the Epi trace -------------------------------------------------------
check("LV mode entered", v._lv_enter_mode())
v._lv_valves["mitral"] = (MV.copy(), A.copy(), 4.0)
v._lv_mvaov = {"kind": "mv-aov-point"}
v._lv_apex = APEX.copy()
v._lv["pass"] = "epi"
v._center = APEX + 0.5 * (MV - APEX)
v._lv_apply_common_apex_to_pass("epi")
v._lv_enter_contour()
app.processEvents()
lv = v._lv
ax = lv["model"].axis
check("Epi trace: the axis = apex → MV-AoV point",
      np.allclose(ax.axis, A, atol=1e-6))
HEAD = np.array([0.0, 0.0, 1.0])               # patient_basis None: +Z = head
Hp = unit(HEAD - (HEAD @ A) * A)
check("θ = 0 (the first plane) = the head direction across the axis",
      np.allclose(ax.radial0, Hp, atol=1e-6), (ax.radial0, Hp))
check("the left short axis is up", v._lv_tl_active()
      and lv.get("tl_pane") == "A")
uA, vA, nA = (np.asarray(x, float) for x in v._frame["A"])
check("left: ⟂ the long axis, seen from the apex toward the base",
      np.allclose(nA, -A, atol=1e-6))
pa = np.asarray(v._world3d_to_out("A", APEX), float)
pm = np.asarray(v._world3d_to_out("A", MV), float)
check("left: the apex and the MV-AoV point on the same spot",
      np.allclose(pa, pm, atol=1e-6), (pa, pm))


def to_screen(key, P):
    x, y = v._world3d_to_out(key, np.asarray(P, float))
    if hasattr(v, "_world_to_qt"):
        return v._world_to_qt(key, x, y)
    return v._world_to_screen(key, x, y)


o = ax.apex + float(lv["tl"]) * ax.axis
c0 = np.asarray(to_screen("A", o), float)
ch = np.asarray(to_screen("A", o + 10.0 * Hp), float)
check("left: head up on the screen (Spin=)",
      ch[1] < c0[1] - 5 and abs(ch[0] - c0[0]) < 2.0, (c0, ch))
uB, vB, nB = (np.asarray(x, float) for x in v._frame["B"])
right_A = unit(np.asarray(to_screen("A", o + 10.0 * uA), float) - c0)
check("left: its frame's u is the screen right", right_A[0] > 0.99, right_A)
check("right, first plane: the left's vertical line …",
      abs(float(uB @ Hp)) > 0.999 and abs(float(vB @ A)) > 0.999)
check("… seen from the left (looking along the left's screen right)",
      float(-nB @ uA) > 0.999, (nB, uA))
tl0 = float(lv["tl"])
check("the level starts at the crosshair's level along the axis",
      abs(tl0 - 0.5 * np.linalg.norm(MV - APEX)) < 1e-6, tl0)

# ---- the level moves ---------------------------------------------------------
v._wheel("A", 120)
tl1 = float(lv["tl"])
pc1 = np.asarray(v._pc["A"], float)
check("wheel: the level moves, the left re-cut there",
      tl1 > tl0 + 1.0 and np.allclose(pc1, ax.apex + tl1 * ax.axis,
                                       atol=1e-6), (tl0, tl1))
v._wheel("B", -120)
check("… the wheel on the right too (back)",
      abs(float(lv["tl"]) - tl0) < 1e-6, lv["tl"])
def scr(key, x, y):
    return (v._world_to_qt(key, x, y) if hasattr(v, "_world_to_qt")
            else v._world_to_screen(key, x, y))


_, y_lvl = v._world3d_to_out("B", ax.apex + float(lv["tl"]) * ax.axis)
if hasattr(v, "_lv_ring_pos"):                   # VTK: the ○ in plane mm
    hx, hy = v._lv_ring_pos("B", 0.0, y_lvl, 1.0, 0.0)
    sx, sy = scr("B", hx, hy)
    cx, _cy = v._lv_view_center("B")
    far = scr("B", cx + 0.6 * (hx - cx), y_lvl)
else:                                            # pygfx: the ○ on screen
    sx, sy = v._lv_handle_screen("B")
    gcx, gcy = v._lv_line_axis("B")[:2]
    far = (gcx + 0.6 * (sx - gcx), gcy + 0.6 * (sy - gcy))
check("without Alt the ○ is not grabbed (a click places an Epi point)",
      v._lv_line_press("B", sx, sy) is None)
check("Alt+ on the right level line's ○ grabs (\"level\")",
      v._lv_line_press("B", sx, sy, alt=True) == "level")
check("Alt+ elsewhere on the line grabs it too",
      v._lv_line_press("B", far[0], far[1], alt=True) == "level")
check("… without Alt there: not grabbed",
      v._lv_line_press("B", far[0], far[1]) is None)
src_v = (ROOT / "multi_dicomviewer/viewers"
         / ("ct_viewer.py" if VTK else "ct_viewer_pygfx.py")).read_text(
    encoding="utf-8")
_i_line = src_v.find("_lv_line_press(\n" if VTK else "kind = self._lv_line_press(")
_i_alt = src_v.find("ALT/OPTION while measuring temporarily runs")
check("Alt+ near the line: the line before Alt+Zoom / Move (checked first)",
      0 <= _i_line < _i_alt, (_i_line, _i_alt))
v._lv_line_drag = "level"
_wx, _wy = v._disp_to_world("B", sx, sy)
tgt = scr("B", _wx, y_lvl + 12.0)
v._lv_line_move("B", tgt[0], tgt[1])
v._lv_line_drag = None
check("dragging the ○ up 12 mm: the level 12 mm toward the base",
      abs(float(lv["tl"]) - (tl0 + 12.0 * float(np.sign(vB @ A)))) < 0.6,
      (tl0, lv["tl"]))
check("… the left re-cut at the new level",
      np.allclose(v._pc["A"], ax.apex + float(lv["tl"]) * ax.axis,
                  atol=1e-6))

# ---- the planes ↔ the left centreline ---------------------------------------
angs = lv["model"].plane_angles()


def left_line_dir():                    # on the screen
    if hasattr(v, "_lv_tl_meridian_polys"):
        line = v._lv_tl_meridian_polys("A")[0]
        d = np.subtract(scr("A", *line[1]), scr("A", *line[0]))
    else:
        d = np.asarray(v._lv_line_axis("A")[2:], float)
    return d / np.linalg.norm(d)


def want_dir(i):
    oo = ax.apex + float(lv["tl"]) * ax.axis
    d = np.subtract(to_screen("A", oo + 20.0 * ax.meridian_dir(angs[i])),
                    to_screen("A", oo))
    return d / np.linalg.norm(d)


check("plane 1/n: the left centreline vertical on the screen (the plane)",
      abs(float(left_line_dir() @ np.array([0.0, 1.0]))) > 0.999,
      left_line_dir())
check("the crosshair (its line stayed at the first level) is not drawn",
      v._lv_cross_paint_suppressed() is True)


def tri_dir():
    """The left ▶'s pointing direction (output x right, y up)."""
    if VTK:
        v._redraw_lv("A")
        pd = v.pane["A"].lv_epi_mapper.GetInput()
        P = np.array([pd.GetPoint(i) for i in range(pd.GetNumberOfPoints())])
        if len(P) < 3:
            return None
        d = P[0, :2] - 0.5 * (P[1, :2] + P[2, :2])
    else:
        d = None
        src_g = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py"
                 ).read_text(encoding="utf-8")
        if "look = np.cross(ax.axis, md)" not in src_g:
            return None
        ax_ = lv["model"].axis
        md_ = ax_.meridian_dir(angs[lv["plane_idx"] % len(angs)])
        lk = np.cross(ax_.axis, md_)
        d = np.array([lk @ v._frame["A"][0], lk @ v._frame["A"][1]])
    return d / np.linalg.norm(d)


td = tri_dir()
check("left ▶ on the first plane points right (the right image's look)",
      td is not None and td[0] > 0.999, td)
v._lv_step_plane(1)
check("▶: plane 2, the left centreline rotated with it",
      lv["plane_idx"] % len(angs) == 1
      and abs(float(left_line_dir() @ want_dir(1))) > 0.999,
      (lv["plane_idx"], left_line_dir(), want_dir(1)))
uB2 = np.asarray(v._frame["B"][0], float)
check("… the right shows that plane",
      abs(float(uB2 @ ax.meridian_dir(angs[1]))) > 0.999)
nB2 = np.asarray(v._frame["B"][2], float)
lk2 = -nB2
want_t = unit(np.array([lk2 @ v._frame["A"][0], lk2 @ v._frame["A"][1]]))
td = tri_dir()
check("… the ▶ turned with it: still the right image's look",
      td is not None and float(td @ want_t) > 0.999, (td, want_t))
check("… the left still the same short axis",
      np.allclose(v._frame["A"][2], -A, atol=1e-6))
# the left ○ dragged toward plane 4's direction → plane 4
k = 3 % len(angs)
md = ax.meridian_dir(angs[k])
P = ax.apex + float(lv["tl"]) * ax.axis + 20.0 * md
x, y = v._world3d_to_out("A", P)
q = (v._world_to_qt("A", x, y) if hasattr(v, "_world_to_qt")
     else v._world_to_screen("A", x, y))
v._lv_line_drag = "meridian"
v._lv_line_move("A", q[0], q[1])
v._lv_line_drag = None
check("the left centreline's ○ dragged: the right goes to that plane",
      lv["plane_idx"] % len(angs) == k, lv["plane_idx"])

# ---- Spin / Spin= greyed ------------------------------------------------------
v._refresh_tool_availability()
check("Spin greyed while the Epi is set",
      not v._tool_btns["SPIN"].isEnabled())
check("Spin= greyed while the Epi is set", not v._spin_eq_btn.isEnabled())
v._set_tool("SPIN")
check("… S does not select Spin", v._tool != "SPIN")

# ---- a traced border keeps its θ = 0 ----------------------------------------
m = lv["model"]
r_old = np.asarray(m.epi_axis.radial0, float).copy()
m.epi_planes[0.0] = np.array([APEX, APEX + 5 * A])
v._pbasis = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
v._lv_apply_common_apex_to_pass("epi")
check("a border traced already: θ = 0 kept (its planes stay)",
      np.allclose(m.epi_axis.radial0, r_old, atol=1e-6))
m.epi_planes.clear()
v._pbasis = np.eye(3)

# ---- an Epi traced before on another θ = 0 → re-cut at once ----------------
from multi_dicomviewer.core.lv_axis import LVAxis  # noqa: E402
from multi_dicomviewer.core.lv_epi_convert import tent_model  # noqa: E402

L = float(np.linalg.norm(MV - APEX))
other = unit(np.cross(A, Hp))                  # θ = 0 90° off the head
ax_old = LVAxis.from_frame(APEX, A, other)


def R(al):
    return 14.0 * math.sqrt(max(0.0, al) / L) + 0.5


rings = []
for al in np.linspace(0.5, L - 0.5, 40):
    ring = [APEX + al * A + R(al) * (math.cos(a) * other
                                     + math.sin(a) * np.cross(A, other))
            for a in np.linspace(0, 2 * math.pi, 72, endpoint=False)]
    rings.append(np.asarray(ring))
old = tent_model(rings, ax_old, APEX, MV, m.n_planes, L - 1.0)
m.epi_axis = m.axis = old.epi_axis
m.epi_planes = dict(old.epi_planes)
m.epi_contours = dict(old.epi_contours)
m.epi_apex = APEX.copy()
v._lv_dirty = False
msgs = []
QMessageBox.information = staticmethod(lambda *a, **k: msgs.append(
    str(a[2] if len(a) > 2 else "")))
v._lv_enter_contour()
app.processEvents()
ax2 = m.epi_axis
check("an Epi traced on another θ = 0: re-cut at once, θ = 0 = the head",
      np.allclose(ax2.radial0, Hp, atol=1e-6), ax2.radial0)
check("… the same plane count, the same axis",
      len(m.epi_planes) == m.n_planes and np.allclose(ax2.axis, A))
ok_plane = ok_r = True
for phi, arr in m.epi_planes.items():
    nrm = np.cross(ax2.meridian_dir(phi), A)
    P = np.asarray(arr, float).reshape(-1, 3)
    if np.abs((P - APEX) @ nrm).max() > 0.05:
        ok_plane = False
    for Q in P[1:-1]:
        al = float((Q - APEX) @ A)
        rr = float(np.linalg.norm((Q - APEX) - al * A))
        if al > 0.5 and abs(rr - R(al)) > 1.0:
            ok_r = False
check("… each border on its new plane", ok_plane)
check("… the shape kept (the radius at each level)", ok_r)
check("… both basal ends at the MV-AoV point",
      all(np.allclose(np.asarray(a, float).reshape(-1, 3)[0], MV, atol=1e-6)
          and np.allclose(np.asarray(a, float).reshape(-1, 3)[-1], MV,
                          atol=1e-6) for a in m.epi_planes.values()))
check("… unsaved after it", v._lv_dirty is True)
check("… the left short axis head up with plane 1 its vertical line",
      np.allclose(v._frame["A"][1], Hp, atol=1e-6))
check("no message (it has the MV-AoV point)", not msgs, msgs)
r_now = np.asarray(m.epi_axis.radial0, float).copy()
v._lv_enter_contour()
check("entered again: not re-cut (θ = 0 the head already)",
      np.allclose(m.epi_axis.radial0, r_now) and not msgs)
# ---- a right-pane Epi edit: the left's yellow dots follow at once ----------
redrawn = []
if VTK:
    _orig_rd = v._redraw_lv
    v._redraw_lv = lambda k, *a, **kw: (redrawn.append(k), _orig_rd(k, *a, **kw))
else:
    _ov = v._overlay[lv["tl_pane"]]
    _orig_up = _ov.update
    _ov.update = lambda *a: (redrawn.append(lv["tl_pane"]), _orig_up(*a))
v._lv_rebuild_measures()
mm = next(q for q in v._measures["B"] if q.get("_lv") is not None
          and q["_lv"][1] == "epi")
lvl = float(lv["tl"])
before = np.asarray(m.short_axis_border_pts(lvl, "epi", all_walls=True),
                    float).copy()
P3 = [np.asarray(q, float) for q in mm["pts3d"]]
ax_e = m.epi_axis
for i, q in enumerate(P3):            # the border 3 mm outward
    al = float((q - ax_e.apex) @ ax_e.axis)
    r = (q - ax_e.apex) - al * ax_e.axis
    nr = float(np.linalg.norm(r))
    if nr > 1.0:
        P3[i] = q + 3.0 * r / nr
mm["pts3d"] = P3
redrawn.clear()
v._lv_live_recapture("B", mm)
after = np.asarray(m.short_axis_border_pts(lvl, "epi", all_walls=True), float)
check("Epi moved on the right: the left redrawn at once (yellow dots)",
      lv["tl_pane"] in redrawn, redrawn)
check("… its dots at the moved border",
      after.shape == before.shape and not np.allclose(after, before))
if VTK:
    v._redraw_lv = _orig_rd
else:
    _ov.update = _orig_up

# ---- SAX: the short axis head up (Spin=), centred on the axis --------------
m.epi_axis = m.axis = ax2
v._lv_hu_snap_epi = lambda *a, **k: None       # (no HU fit on the phantom)
v._lv_sax_btn.setChecked(True)
v._lv_toggle_sax()
app.processEvents()
sa = lv.get("sax_pane")
check("SAX entered, the short axis on the left", lv.get("sax") is not None
      and sa == "A", (lv.get("sax"), sa))
fu, fv, fn = (np.asarray(x, float) for x in v._frame["A"])
check("SAX left: ⟂ the axis, seen apex → base", np.allclose(fn, -A, atol=1e-6))
check("SAX left: head up (Spin=)", np.allclose(fv, Hp, atol=1e-6), fv)
check("SAX left: right-handed", np.allclose(np.cross(fu, fv), fn, atol=1e-6))
if VTK:
    vu = v.pane["A"].ren.GetActiveCamera().GetViewUp()
    check("SAX left: camera not rolled", np.allclose(vu, (0, 1, 0), atol=1e-6),
          vu)
else:
    check("SAX left: camera not rolled", abs(float(v._roll["A"])) < 1e-9)
c_ap = np.asarray(to_screen("A", APEX), float)
c_mv = np.asarray(to_screen("A", MV), float)
check("SAX left: the apex and the MV-AoV point on one spot",
      np.linalg.norm(c_ap - c_mv) < 1.0, (c_ap, c_mv))
v._lv_sax_btn.setChecked(False)
v._lv_leave_sax()

# without the MV-AoV point
m.epi_axis = m.axis = old.epi_axis
m.epi_planes = dict(old.epi_planes)
m.epi_contours = dict(old.epi_contours)
v._lv_mvaov = None
v._lv.pop("recut_warned", None)
v._lv_enter_contour()
check("no MV-AoV point: 「MV-AoV点のないデータなので最初からやり直してください」",
      msgs == [t("MV-AoV点のないデータなので最初からやり直してください")],
      msgs)
check("… and the Epi left as it was",
      np.allclose(m.epi_axis.radial0, other, atol=1e-6))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
