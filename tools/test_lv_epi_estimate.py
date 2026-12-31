"""Epi 推定点 (user 2026-12-27 spec, 2026-12-31): Shift+left-click on the Epi
long-axis trace places an estimated Epi point at the click's level and side:
the LV cavity's boundary + the median wall thickness of ① the trace's points
on the same side (±10 / ±20 mm), ② the neighbouring finished planes' same
wall, ③ the opposite wall (core.lv_epi_estimate). Core on a synthetic LV (a
thick septum against a bright RV, a papillary muscle in the cavity); the
viewer part on both viewers when they import. Synthetic data, fake HOME, no
dialogs.

NOT IN USE since 2026-12-31 (user: 心筋厚予測は現状あまり有効でない —
Shift+左クリックは非使用): off by default (Shift+click = a plain click, checked
here); the viewer part runs with _LV_EST_ENABLED set on the test's viewer.

    python tools/test_lv_epi_estimate.py
"""
import math
import os
import sys
import tempfile

os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
HOME = tempfile.mkdtemp(prefix="mdv_epiest_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from multi_dicomviewer.core import lv_epi_estimate as ee  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# ---- a synthetic LV: apex (60, 60, 20), axis +z, MV-AoV point 80 mm up;
# the wall 8 mm on the lateral side (+x), 12 mm on the septal side (−x, a
# thick septum) against a bright RV; a papillary muscle in the cavity
R, L = 30.0, 80.0
W_LAT, W_SEP = 8.0, 12.0
APEX = np.array([60.0, 60.0, 20.0])
AX = np.array([0.0, 0.0, 1.0])
MVP = APEX + L * AX


def r_epi(a):
    a = np.clip(a, 0.0, L)
    return R * np.sqrt(np.clip(1.0 - ((L - a) / L) ** 2, 0.0, 1.0))


zz, yy, xx = np.mgrid[0:120, 0:120, 0:120].astype(np.float32)
a_ = zz - APEX[2]
dx, dy = xx - 60.0, yy - 60.0
rr = np.hypot(dx, dy)
re = r_epi(a_)
inside = (a_ >= 0) & (a_ <= L)
# the wall: 8 mm laterally → 12 mm septally (cos of the angle from +x)
cosang = np.where(rr > 0, dx / np.maximum(rr, 1e-6), 1.0)
wall = W_LAT + (W_SEP - W_LAT) * 0.5 * (1.0 - cosang)
vol = np.full(zz.shape, -100.0, np.float32)
vol[inside & (rr <= re)] = 110.0
vol[inside & (rr <= re - wall)] = 320.0
rv = (dx < -re) & (dx > -re - 14) & inside & (a_ > 20)
vol[rv] = 300.0                                        # bright RV, septal
pap = ((np.hypot(dx - 12.0, dy) < 3.0) & (a_ > 30) & (a_ < 40))
vol[pap] = 110.0                                       # papillary (enclosed)
DIMS = (1.0, 1.0, 1.0)
rng = np.random.default_rng(4)
vol += rng.normal(0, 10, vol.shape).astype(np.float32)


def mer(phi):
    a = math.radians(phi)
    return np.array([math.cos(a), math.sin(a), 0.0])


def epi_pt(phi, side, along):
    return APEX + along * AX + side * float(r_epi(along)) * mer(phi)


def wall_at(phi, side):
    """The wall thickness of the phantom in direction φ (+ side)."""
    th = math.radians(phi + (0.0 if side > 0 else 180.0))
    return W_LAT + (W_SEP - W_LAT) * 0.5 * (1.0 - math.cos(th))


def radial(P, phi):
    return float((np.asarray(P, float) - APEX) @ mer(phi))


def est(phi, side, along, trace=(), mask=(), fin=None):
    return ee.estimate(vol, DIMS, APEX, AX, L, phi, mer, along, side,
                       trace_pts3d=trace, est_mask=mask, finished=fin)


# ① the trace's own points on the same side (septal: side −1 on φ = 0)
tr = [epi_pt(0, -1, 60.0), epi_pt(0, -1, 50.0)]
r1 = est(0.0, -1, 45.0, tr)
true45 = float(r_epi(45.0))
check("① same side ±10 mm: the point on the septal Epi (±1.5 mm)",
      r1.point is not None and r1.source == ee.SRC_SAME
      and abs(abs(radial(r1.point, 0.0)) - true45) < 1.5,
      (r1, true45))
check("… its thickness ≈ the septum's 12 mm",
      abs(r1.thick - W_SEP) < 1.5, r1.thick)
check("… at the click's level, on its side",
      r1.point is not None
      and abs(float((r1.point - APEX) @ AX) - 45.0) < 1e-6
      and radial(r1.point, 0.0) < 0)
# ±20 mm when none within ±10
r1b = est(0.0, -1, 35.0, tr)
check("① none within ±10 mm → ±20 mm", r1b.source == ee.SRC_SAME
      and r1b.n == 1, (r1b.source, r1b.n))
# an estimated point is left out
r1c = est(0.0, -1, 45.0, tr + [APEX + 45 * AX - 50.0 * mer(0)],
          mask=[False, False, True])
check("① estimated points left out of the thicknesses",
      r1c.n == r1.n and abs(r1c.thick - r1.thick) < 1e-9, (r1c.n, r1.n))
# the papillary muscle (enclosed) does not move the lateral boundary
r_pap = est(0.0, 1, 35.0, [epi_pt(0, 1, 40.0)])
check("the papillary muscle in the cavity: the lateral point still on the "
      "Epi (holes filled)",
      r_pap.point is not None
      and abs(radial(r_pap.point, 0.0) - float(r_epi(35.0))) < 1.5,
      (r_pap, float(r_epi(35.0))))

# ② the neighbouring finished planes (the plane itself has no points)


def border(phi):
    al = [74, 60, 45, 30, 15]
    return np.array([epi_pt(phi, -1, a) for a in al] + [APEX]
                    + [epi_pt(phi, 1, a) for a in al[::-1]])


fin = {30.0: border(30.0), 150.0: border(150.0)}
r2 = est(0.0, -1, 45.0, (), fin=fin)
check("② no trace points: the neighbouring planes' same wall (±1.5 mm)",
      r2.point is not None and r2.source == ee.SRC_NEIGH
      and abs(abs(radial(r2.point, 0.0)) - true45) < 2.0, (r2, true45))
th_n = 0.5 * (wall_at(30.0, -1) + wall_at(150.0, 1))
check("… their thickness (the septal side's, not the lateral's)",
      abs(r2.thick - th_n) < 1.5, (r2.thick, th_n))
# ③ the opposite wall: lateral points only, a septal click
r3 = est(0.0, -1, 45.0, [epi_pt(0, 1, 50.0), epi_pt(0, 1, 40.0)])
check("③ only the opposite wall: its thickness (8 mm) used",
      r3.source == ee.SRC_OPP and abs(r3.thick - W_LAT) < 1.5,
      (r3.source, r3.thick))
check("… the order: ① before ② before ③",
      est(0.0, -1, 45.0, tr + [epi_pt(0, 1, 45.0)], fin=fin).source
      == ee.SRC_SAME
      and est(0.0, -1, 45.0, [epi_pt(0, 1, 45.0)], fin=fin).source
      == ee.SRC_NEIGH)
# none → nothick; apical of the cavity → noblood
r4 = est(0.0, -1, 45.0, ())
check("no Epi points anywhere → 'nothick' (no point)",
      r4.point is None and r4.reason == "nothick", r4)
r5 = est(0.0, -1, 2.0, tr)
check("apical of the cavity → 'noblood' (no point)",
      r5.point is None and r5.reason == "noblood", r5)

# ---------------------------------------------------------------- viewers
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

for _n in ("question", "information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.ui import pane_toast  # noqa: E402

TOASTS = []
pane_toast.show_pane_toast = lambda w, cap, *a, **k: TOASTS.append(cap)

VIEWERS = []
try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as VtkViewer
    VIEWERS.append((VtkViewer, "VTK"))
except Exception as ex:                                  # noqa: BLE001
    print("SKIP VTK viewer:", ex)
try:
    import pygfx  # noqa: F401
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as GfxV
    VIEWERS.append((GfxV, "pygfx"))
except Exception as ex:                                  # noqa: BLE001
    print("SKIP pygfx viewer:", ex)


def mk(cls):
    s = LoadedSeries(modality=Modality.CT, volume=vol.copy(),
                     spacing_mm=(1.0, 1.0), cine_fps=None, window=800.0,
                     level=200.0, slice_mm=1.0, patient_basis=None,
                     series_uid="1.2.3.est")
    v = cls()
    v.resize(1200, 700)
    v.show()
    v.load_series(s, "1.2.3.est")
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    return v


def run(cls, tag):
    v = mk(cls)
    v._lv_set_mvaov(MVP.copy(), apex=APEX.copy(), extra={"manual": True})
    ax_dir, r0 = v._lv_long_axis_from_apex(APEX)
    m0 = LVModel(n_planes=6)
    m0.set_axis_from_frame(APEX, ax_dir, r0, which="epi")
    m0.set_apex_point("epi", APEX)
    v._lvv_prompt = lambda *_a, **_k: None
    v._lv_apply_model(m0, sax=False)
    del v._lvv_prompt
    app.processEvents()
    v._lv_sync_buttons()
    NOTES = []
    v._lv_at_note = NOTES.append
    lv = v._lv
    pane = lv["pane"]
    m = lv["model"]
    idx = v._lv_at_ref_idx()
    phi = float(m.plane_angles()[lv["plane_idx"]])
    es = np.asarray(m.epi_axis.meridian_dir(phi), float)
    psi = math.degrees(math.atan2(es[1], es[0]))   # e_s's world angle

    def wpt(side, along, r):
        return APEX + along * AX + side * r * es

    def W(side):
        return wall_at(psi, side)

    def rad_s(P):
        return float((np.asarray(P, float) - APEX) @ es)
    proj = getattr(v, "_world_to_qt", None) or v._world_to_screen
    canvas = v.pane[pane].canvas

    def scr(P):
        o = v._world3d_to_out(pane, np.asarray(P, float))
        return proj(pane, float(o[0]), float(o[1]))

    def ev(kind, P, shift=False):
        x, y = scr(P)
        if hasattr(v, "_on_down"):                       # pygfx
            e = {"x": x, "y": y, "button": 1,
                 "buttons": (1,) if kind != "release" else (),
                 "modifiers": ("Shift",) if shift else ()}
            {"press": v._on_down, "release": v._on_up,
             "dbl": v._on_dblclick}[kind](pane, e)
        else:                                            # VTK
            from PyQt6.QtCore import QEvent, QPointF, Qt
            from PyQt6.QtGui import QMouseEvent
            ty = {"press": QEvent.Type.MouseButtonPress,
                  "release": QEvent.Type.MouseButtonRelease,
                  "dbl": QEvent.Type.MouseButtonDblClick}[kind]
            bs = (Qt.MouseButton.NoButton if kind == "release"
                  else Qt.MouseButton.LeftButton)
            mods = (Qt.KeyboardModifier.ShiftModifier if shift
                    else Qt.KeyboardModifier.NoModifier)
            e = QMouseEvent(ty, QPointF(x, y), canvas.mapToGlobal(
                QPointF(x, y)), Qt.MouseButton.LeftButton, bs, mods)
            {"press": canvas.mousePressEvent,
             "release": canvas.mouseReleaseEvent,
             "dbl": canvas.mouseDoubleClickEvent}[kind](e)
        app.processEvents()

    def click(P, shift=False):
        ev("press", P, shift)
        ev("release", P, shift)

    check(f"{tag}: measure armed for the Epi trace (polyline)",
          v._meas_on and v._meas_type == "polyline")
    for sd in (1, -1):
        v._lv_at_ref_set(idx, ("base", sd), 74.0, sd * float(r_epi(74.0)))
    v._lv_at_ref_markers()
    check(f"{tag}: (base ends set → the trace step)",
          v._lv_at_ref_step() == "trace", v._lv_at_ref_step())
    # off by default (user 2026-12-31): Shift+click is a plain click
    check(f"{tag}: Epi 推定 off by default",
          type(v)._LV_EST_ENABLED is False and not v._lv_est_ready(pane))
    plain = []
    v._lv_at_ref_press = lambda *_a: (plain.append(1), True)[1]
    NOTES.clear()
    click(wpt(-1, 45.0, 10.0), shift=True)
    del v._lv_at_ref_press
    check(f"{tag}: off → Shift+click goes the plain click's way, no estimate",
          plain == [1] and v._draft is None and not NOTES, (plain, NOTES))
    v._LV_EST_ENABLED = True                 # the feature itself, switched on
    # no Epi points anywhere → no point, the user's message
    NOTES.clear()
    TOASTS.clear()
    click(wpt(-1, 45.0, 10.0), shift=True)
    msg = t("Endo からの推測ができません。いくつかの Epi 線の点を指定して"
            "ください。")
    check(f"{tag}: Shift+click with no Epi point → nothing, 「Endo からの推測"
          "ができません…」", v._draft is None and any(msg in n for n in NOTES)
          and TOASTS, (v._draft, NOTES, TOASTS))
    # the lateral wall by plain clicks
    click(wpt(1, 64.0, float(r_epi(64.0))))
    click(wpt(1, 54.0, float(r_epi(54.0))))
    d = v._draft
    check(f"{tag}: plain clicks: the trace = base end + 2 points",
          d is not None and len(d["pts3d"]) == 3, None if d is None
          else len(d["pts3d"]))
    # a Shift+click on the septal side, well inside the cavity: the point at
    # the boundary + the lateral wall's thickness (③ the opposite wall)
    NOTES.clear()
    click(wpt(-1, 50.0, 8.0), shift=True)
    exp = float(r_epi(50.0)) - W(-1) + W(1)
    got = -rad_s(d["pts3d"][-1])
    check(f"{tag}: Shift+click → an estimated point (③ the opposite wall's "
          "thickness) at the level clicked, not where clicked",
          len(d["pts3d"]) == 4 and abs(got - exp) < 1.5
          and abs(float((d["pts3d"][-1] - APEX) @ AX) - 50.0) < 1e-6,
          (len(d["pts3d"]), round(got, 2), round(exp, 2)))
    check(f"{tag}: … the note tells the boundary, the thickness, the source",
          any(t("対側の壁") in n for n in NOTES), NOTES)
    check(f"{tag}: … its screen point matches", len(d["pts"]) == 4)
    # a second one: the first estimate is not a thickness (still ③)
    NOTES.clear()
    click(wpt(-1, 42.0, 5.0), shift=True)
    check(f"{tag}: the next Shift+click: the estimated point not used "
          "(still the opposite wall)", len(d["pts3d"]) == 5
          and any(t("対側の壁") in n for n in NOTES), NOTES)
    v._undo_last()
    check(f"{tag}: Ctrl+Z takes the estimated point back",
          len(d["pts3d"]) == 4 and len(d["pts"]) == 4)
    # a plain click on the septum (by hand) → ① the same side from now on
    click(wpt(-1, 36.0, float(r_epi(36.0))))
    NOTES.clear()
    click(wpt(-1, 30.0, 4.0), shift=True)
    exp1 = float(r_epi(30.0))
    check(f"{tag}: with a hand point on the septum: ① its thickness → on the "
          "Epi", len(d["pts3d"]) == 6
          and abs(-rad_s(d["pts3d"][-1]) - exp1) < 1.5
          and any(t("同じ断面") in n for n in NOTES),
          (round(-rad_s(d["pts3d"][-1]), 2), exp1, NOTES))
    # Shift+double-click: two estimated points, no recentre
    n0 = len(d["pts3d"])
    cen0 = None
    try:
        cen0 = np.array(v._center, float).copy()
    except Exception:                                    # noqa: BLE001
        pass
    P2 = wpt(-1, 24.0, 4.0)
    ev("press", P2, True)
    ev("release", P2, True)
    if hasattr(v, "_on_down"):          # pygfx: the second press, then dbl
        ev("press", P2, True)
        ev("release", P2, True)
    ev("dbl", P2, True)
    ev("release", P2, True)
    check(f"{tag}: Shift+double-click → two estimated points, the trace "
          "goes on", v._draft is d and len(d["pts3d"]) == n0 + 2,
          (v._draft is d, len(d["pts3d"]), n0))
    if cen0 is not None:
        check(f"{tag}: … no recentre",
              np.allclose(np.array(v._center, float), cen0))
    # a plain click still places the point where clicked
    Pc = wpt(-1, 18.0, 13.0)
    click(Pc)
    check(f"{tag}: a plain click: where clicked (as before)",
          float(np.linalg.norm(np.asarray(d["pts3d"][-1]) - Pc)) < 1.0,
          np.round(d["pts3d"][-1] - Pc, 2))
    # apical of the cavity → nothing, a note
    NOTES.clear()
    n1 = len(d["pts3d"])
    click(wpt(-1, 2.0, 3.0), shift=True)
    check(f"{tag}: Shift+click apical of the cavity → no point, a note",
          len(d["pts3d"]) == n1 and any(t(
              "Epi 推定：この高さには左室内腔（造影された血液）がありません。"
              "手で点を置いてください。") in n for n in NOTES), NOTES)
    # not on the SAX / not without Measure: Shift+click as before
    v._meas_on = False
    check(f"{tag}: Measure off → no estimate", not v._lv_est_ready(pane))
    v._meas_on = True
    # the start of a new plane by Shift+click: from the base end, ② the
    # finished neighbour (this plane's line finished first)
    v._measure_finish_draft()
    app.processEvents()
    check(f"{tag}: (the plane's line finished)",
          v._lv_has_border(pane, "epi"))
    v._lv["plane_idx"] = 1
    v._lv_show_plane()
    app.processEvents()
    idx2 = v._lv_at_ref_idx()
    phi2 = float(m.plane_angles()[idx2])
    es2 = np.asarray(m.epi_axis.meridian_dir(phi2), float)
    for sd in (1, -1):
        v._lv_at_ref_set(idx2, ("base", sd), 74.0, sd * float(r_epi(74.0)))
    v._lv_at_ref_markers()
    v._draft = None
    NOTES.clear()
    Pn = APEX + 50.0 * AX - 6.0 * es2
    click(Pn, shift=True)
    d2 = v._draft
    check(f"{tag}: Shift+click to start a plane: the trace = its base end + "
          "the estimated point (② the neighbouring plane)",
          d2 is not None and len(d2["pts3d"]) == 2
          and float((np.asarray(d2["pts3d"][0]) - APEX) @ AX) > 73.0
          and any(t("隣の断面") in n for n in NOTES),
          (None if d2 is None else len(d2["pts3d"]), NOTES))
    v.close()


for cls, tag in VIEWERS:
    run(cls, tag)

# i18n: the new texts in every language
from multi_dicomviewer import i18n  # noqa: E402
from multi_dicomviewer.viewers import lv_epi_track_mixin as mx  # noqa: E402

for lang in ("en", "es", "zh"):
    i18n.set_language(lang)
    for s in list(mx.LVEpiTrackMixin._LV_EST_SRC.values()) + [
            "Endo からの推測ができません。いくつかの Epi 線の点を指定して"
            "ください。", "Epi 推定できません"]:
        check(f"i18n {lang}: {s[:12]} translated", t(s) != s, t(s))
i18n.set_language("en")

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
