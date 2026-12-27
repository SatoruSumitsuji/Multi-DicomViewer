"""Epi AutoTrack (user 2026-12-25): from two hand-placed Epi points the
trace is extended along the epicardial edge of the long-axis plane — edit
points every 10 mm (5 mm optional), stopping where the CT difference fades
(the septum against the bright RV), before a stop point (the apex, the
MV-AoV point, a point already set), at the plane's ends.

Core on a synthetic LV (half-ellipsoid Epi in fat, lung lateral, bright RV
on the septal side); the viewer part (the AutoTrack button on the Epi row,
one Ctrl+Z step for a whole run) on both viewers when they import.
Synthetic data, fake HOME, no dialogs.
"""
import os
import sys
import tempfile

# VTK needs a real window on Windows (offscreen → no pixel format, crash)
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
HOME = tempfile.mkdtemp(prefix="mdv_epitrack_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from multi_dicomviewer.core import lv_epi_track as et  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# ---- a synthetic LV: apex (60, 60, 20), axis +z, MV-AoV point 80 mm up ----
R, L, WALL = 30.0, 80.0, 8.0
APEX = np.array([60.0, 60.0, 20.0])
AX = np.array([0.0, 0.0, 1.0])
ES = np.array([1.0, 0.0, 0.0])         # the plane y = 60: +x = lateral wall
MVP = APEX + L * AX


def r_epi(a):
    a = np.clip(a, 0.0, L)
    return R * np.sqrt(np.clip(1.0 - ((L - a) / L) ** 2, 0.0, 1.0))


zz, yy, xx = np.mgrid[0:120, 0:120, 0:120].astype(np.float32)
a = zz - APEX[2]
rr = np.hypot(xx - 60.0, yy - 60.0)
re = r_epi(a)
inside = (a >= 0) & (a <= L)
vol = np.full(zz.shape, -100.0, np.float32)            # pericardial fat
vol[inside & (rr <= re)] = 110.0                        # myocardium
vol[inside & (rr <= re - WALL)] = 320.0                 # LV blood
vol[(xx > 60 + re + 6) & inside] = -800.0               # lung, lateral
rv = (xx < 60 - re) & (xx > 60 - re - 14) & inside & (a > 25)
vol[rv] = 300.0                                         # bright RV, septal
DIMS = (1.0, 1.0, 1.0)
rng = np.random.default_rng(3)
vol += rng.normal(0, 12, vol.shape).astype(np.float32)  # noise


def epi_pt(side, along):
    return APEX + along * AX + side * float(r_epi(along)) * ES


def epi_err(P):
    d = np.asarray(P, float) - APEX
    al = float(d @ AX)
    rad = float(np.hypot(d[0], d[1]))
    return abs(rad - float(r_epi(al)))


_AL = np.linspace(0.0, L, 4001)
_CURVE = np.concatenate([np.column_stack([_AL, r_epi(_AL)]),
                         np.column_stack([_AL, -r_epi(_AL)])])


def epi_dist(P):
    """Distance from the Epi curve in the plane (round the apex the radial
    error of epi_err overstates it: the dome is steep there)."""
    d = np.asarray(P, float) - APEX
    q = np.array([float(d @ AX), float(d @ ES)])
    return float(np.min(np.linalg.norm(_CURVE - q, axis=1)))


def at_apex(P, tol=0.5):
    return float(np.linalg.norm(np.asarray(P, float) - APEX)) <= tol


stops = [APEX, MVP]
# lateral wall, base → apex
seeds = [epi_pt(1, 74.0), epi_pt(1, 64.0)]
res = et.track_epi(vol, DIMS, APEX, AX, ES, L, seeds, stops=stops + seeds)
errs = [epi_err(P) for P in res.points]
check("lateral wall: learned myocardium inside, fat outside",
      80 < res.hu_in < 140 and -140 < res.hu_out < -60,
      (res.hu_in, res.hu_out))
check("lateral wall: points along the Epi edge (≤ 1.5 mm)",
      len(res.points) >= 4 and max(errs) <= 1.5,
      (len(res.points), np.round(errs, 2)))
gaps = [float(np.linalg.norm(q - p)) for p, q in
        zip([seeds[-1]] + res.points[:-1], res.points)]
check("edit points every ~10 mm along the edge",
      all(6.0 <= g <= 10.5 for g in gaps[:-1]), np.round(gaps, 1))
d_apex = float(np.linalg.norm(res.points[-1] - APEX))
check("stops before the apex (it lies within the circle ahead)",
      res.reason == "landmark" and d_apex <= 16.0, (res.reason, d_apex))
check("never past the apex / across the axis",
      all((P - APEX) @ ES > 0 for P in res.points))

res5 = et.track_epi(vol, DIMS, APEX, AX, ES, L, seeds, stops=stops + seeds,
                    prm=et.EpiTrackParams(spacing_mm=5.0))
check("5 mm spacing → about twice the points",
      len(res5.points) >= 2 * len(res.points) - 2,
      (len(res5.points), len(res.points)))

# lateral wall, apex side → base: stops at the MV plane / the MV-AoV point
up = [epi_pt(1, 30.0), epi_pt(1, 40.0)]
ru = et.track_epi(vol, DIMS, APEX, AX, ES, L, up, stops=stops + up)
check("toward the base: stops at the plane's end or the MV-AoV point",
      ru.reason in ("edge", "landmark") and len(ru.points) >= 2
      and max(epi_err(P) for P in ru.points) <= 1.5
      and all(((P - APEX) @ AX) < L for P in ru.points),
      (ru.reason, len(ru.points)))

# lateral wall with the lung right outside (darker than the learned fat)
lung = [epi_pt(1, 79.0), epi_pt(1, 76.0)]
check("darker outside (lung) is fine", et.track_epi(
    vol, DIMS, APEX, AX, ES, L, lung, stops=stops + lung).reason != "seed_weak")

# septal wall against the bright RV: the difference is reversed → no track
sep = [epi_pt(-1, 70.0), epi_pt(-1, 60.0)]
rs = et.track_epi(vol, DIMS, APEX, AX, ES, L, sep, stops=stops + sep)
check("septum (bright RV outside) → not tracked", rs.reason == "seed_weak"
      and not rs.points, (rs.reason, rs.contrast))

# septal wall: tracked from below the RV, it stops where the RV begins
sep2 = [epi_pt(-1, 6.0), epi_pt(-1, 14.0)]
r2 = et.track_epi(vol, DIMS, APEX, AX, ES, L, sep2, stops=stops + sep2)
top = max(float((P - APEX) @ AX) for P in r2.points) if r2.points else 0
check("septal wall: stops where the bright RV begins (≈ 25 mm)",
      r2.reason == "weak" and top <= 30.0, (r2.reason, top))

# a point already set ahead → no extension that way
mid = epi_pt(1, 45.0)
rp = et.track_epi(vol, DIMS, APEX, AX, ES, L, seeds,
                  stops=stops + seeds + [mid])
top_p = min(float((P - APEX) @ AX) for P in rp.points) if rp.points else 99
check("a point already set ahead stops it (before reaching it)",
      rp.reason == "landmark" and top_p >= 45.0 - 1e-6, (rp.reason, top_p))

check("fewer than 2 seeds → nothing", et.track_epi(
    vol, DIMS, APEX, AX, ES, L, seeds[:1]).reason == "seeds")

# Apex通過 (user 2026-12-27): the apex given in *through* is passed — it
# becomes an edit point and the run goes on round onto the other wall
st_t = stops + seeds                 # the apex = index 0
rt = et.track_epi(vol, DIMS, APEX, AX, ES, L, seeds, stops=st_t, through=[0])
ia = [i for i, P in enumerate(rt.points) if at_apex(P, 1e-6)]
check("through: the apex passed (not a stop) and an edit point as it is",
      rt.passed == 0 and len(ia) == 1, (rt.passed, ia))
after = rt.points[ia[0] + 1:] if ia else []
check("through: … on round onto the other wall (septal), along the Epi",
      len(after) >= 2 and all(float((P - APEX) @ ES) < 0 for P in after)
      and max(epi_dist(P) for P in rt.points) <= 1.5,
      (len(after), [round(epi_dist(P), 2) for P in rt.points]))
check("through: … stops where the bright RV begins (≈ 25 mm) on that wall",
      rt.reason == "weak" and max(float((P - APEX) @ AX) for P in after)
      <= 30.0, (rt.reason, [round(float((P - APEX) @ AX), 1) for P in after]))
gaps_t = [float(np.linalg.norm(q - p)) for p, q in
          zip([seeds[-1]] + rt.points[:-1], rt.points)]
check("through: points every ~10 mm, none closer than 4 mm round the apex",
      all(4.0 <= g <= 10.5 for g in gaps_t[:-1]), np.round(gaps_t, 1))
# no RV: on up the other wall to its base end (a stop point there)
vol_n = vol.copy()
vol_n[rv] = -100.0 + rng.normal(0, 12, int(rv.sum())).astype(np.float32)
Bse = epi_pt(-1, 70.0)
rn = et.track_epi(vol_n, DIMS, APEX, AX, ES, L, seeds,
                  stops=st_t + [Bse], through=[0])
check("through: no RV → on up the other wall to its base end (landmark)",
      rn.passed == 0 and rn.reason == "landmark"
      and rn.stop_idx == len(st_t) and max(
          float((P - APEX) @ AX) for P in rn.points if (P - APEX) @ ES < 0)
      > 55.0, (rn.reason, rn.stop_idx))
check("through: … passed once (no second apex point)",
      sum(at_apex(P, 1e-6) for P in rn.points) == 1)
check("through: without it the apex still stops the run (as before)",
      res.reason == "landmark" and res.passed == -1)

# 心基部心筋端 (user 2026-12-27): no point basal of its side's base end
rb = et.track_epi(vol, DIMS, APEX, AX, ES, L, up, stops=stops + up,
                  s_top={1: 60.0})
check("s_top: no point basal of the base end's level; stopped there",
      rb.reason == "base" and rb.stop_side == 1 and rb.points
      and max(float((P - APEX) @ AX) for P in rb.points) <= 60.5,
      (rb.reason, [round(float((P - APEX) @ AX), 1) for P in rb.points]))
check("s_top: the other side's level does not bind this side",
      et.track_epi(vol, DIMS, APEX, AX, ES, L, up, stops=stops + up,
                   s_top={-1: 40.0}).reason == ru.reason)

# ---------------------------------------------------------------- viewers
from pathlib import Path  # noqa: E402

from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

for _n in ("question", "information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
MENUS = []
CHOOSE = []


def _menu_exec(self, *a, **k):
    acts = [x for x in self.actions()]
    if any(x.isCheckable() for x in acts):          # the spacing menu
        MENUS.append([x.text() for x in acts])
        return None
    MENUS.append([(x.text(), x.isEnabled()) for x in acts])
    for x in acts:
        if CHOOSE and x.text() == CHOOSE[0] and x.isEnabled():
            return x
    return None


QMenu.exec = _menu_exec
from multi_dicomviewer.ui import pane_toast  # noqa: E402

TOASTS = []
_real_toast = pane_toast.show_pane_toast


def _toast(w, text, ms, *a, **k):
    TOASTS.append((w, text, ms))
    return _real_toast(w, text, ms, *a, **k)


pane_toast.show_pane_toast = _toast

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as VtkViewer
except Exception:                                        # noqa: BLE001
    VtkViewer = None
try:
    import pygfx  # noqa: F401
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as GfxViewer
except Exception:                                        # noqa: BLE001
    GfxViewer = None


def mk(cls):
    s = LoadedSeries(modality=Modality.CT, volume=vol.copy(),
                     spacing_mm=(1.0, 1.0), cine_fps=None, window=800.0,
                     level=200.0, slice_mm=1.0, patient_basis=None,
                     series_uid="1.2.3.trk")
    v = cls()
    v.resize(1200, 700)
    v.show()
    v.load_series(s, "1.2.3.trk")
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
    b = v._lv_at_btn
    check(f"{tag}: AutoTrack on the Epi row, enabled in the Epi trace",
          b.isEnabled() and b.text() == "AutoTrack")
    lv = v._lv
    pane = lv["pane"]
    m = lv["model"]
    es = np.asarray(m.epi_axis.meridian_dir(
        m.plane_angles()[lv["plane_idx"]]), float)
    check(f"{tag}: plane 1 is the y = 60 plane (the seeds lie on it)",
          abs(abs(float(es @ ES)) - 1.0) < 1e-6, es)
    v._draft = None
    v._lv_epi_autotrack()
    check(f"{tag}: no draft → nothing added", v._draft is None)
    pts3 = [epi_pt(1, 74.0), epi_pt(1, 64.0)]
    # the clicks, as the viewers' click path keeps them
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, P) for P in pts3],
                "pts3d": [P.copy() for P in pts3]}
    v._draft_redo = []
    v._lv_epi_autotrack()
    d = v._draft
    n_run = len(d["pts3d"]) - 2
    errs = [epi_dist(P) for P in d["pts3d"][2:]]
    check(f"{tag}: AutoTrack adds points along the Epi edge",
          n_run >= 4 and max(errs) <= 1.5 and len(d["pts"]) == len(d["pts3d"]),
          (n_run, np.round(errs, 2)))
    check(f"{tag}: …every 10 mm (≥ 4 mm round the apex)", all(
        4.0 <= float(np.linalg.norm(q - p)) <= 10.5
        for p, q in zip(d["pts3d"][1:-2], d["pts3d"][2:-1])))
    check(f"{tag}: … through the apex (a point there) onto the other wall",
          sum(at_apex(P) for P in d["pts3d"]) == 1
          and float((d["pts3d"][-1] - APEX) @ ES) < 0,
          [np.round(P - APEX, 1) for P in d["pts3d"]])
    v._undo_last()
    check(f"{tag}: Ctrl+Z → the whole run back in one step",
          len(d["pts3d"]) == 2 and len(d["pts"]) == 2)
    v._redo_last()
    check(f"{tag}: Ctrl+Y → the run again", len(d["pts3d"]) == 2 + n_run)
    v._undo_last()
    v._undo_last()
    check(f"{tag}: then Ctrl+Z → one clicked point (as before)",
          len(d["pts3d"]) == 1)
    v._redo_last()
    v._redo_last()
    check(f"{tag}: Ctrl+Y ×2 → the point, then the run",
          len(d["pts3d"]) == 2 + n_run, len(d["pts3d"]))
    # 5 mm from the button's right-click menu
    MENUS.clear()
    b.customContextMenuRequested.emit(b.rect().center())
    check(f"{tag}: right-click → the spacing (5 / 10 mm), then the inward "
          "correction (0 / 0.3 / 0.5 / 0.8 / 1.0 mm)",
          MENUS and MENUS[-1] == ["Edit-Point Spacing: 5 mm",
                                  "Edit-Point Spacing: 10 mm", "",
                                  "Inward Correction: 0 mm",
                                  "Inward Correction: 0.3 mm",
                                  "Inward Correction: 0.5 mm",
                                  "Inward Correction: 0.8 mm",
                                  "Inward Correction: 1.0 mm"], MENUS)
    from PyQt6.QtWidgets import QMenu as _QM
    _keep = _QM.exec
    _got = {}

    def _pick(self, *a, **k):
        acts = self.actions()
        _got["chk"] = [x.text() for x in acts if x.isChecked()]
        for x in acts:
            if x.text() == "Inward Correction: 1.0 mm":
                x.trigger()
        return None
    _QM.exec = _pick
    b.customContextMenuRequested.emit(b.rect().center())
    _QM.exec = _keep
    check(f"{tag}: … 10 mm and 0.5 mm checked by default",
          _got.get("chk") == ["Edit-Point Spacing: 10 mm",
                              "Inward Correction: 0.5 mm"], _got)
    check(f"{tag}: choosing 1.0 mm keeps it",
          abs(v._lv_at_inward() - 1.0) < 1e-9
          and settings.load_ui_state("lv_epi_track_inward_mm", None) == 1.0)
    # the correction moves the run's points: 1.0 vs 0 mm → 1 mm apart
    v._undo_last()
    v._lv_epi_autotrack()
    p10 = [np.asarray(P, float) for P in d["pts3d"][2:]]
    settings.save_ui_state("lv_epi_track_inward_mm", 0.0)
    v._undo_last()
    v._lv_epi_autotrack()
    p00 = [np.asarray(P, float) for P in d["pts3d"][2:]]
    check(f"{tag}: inward 1.0 mm vs 0 mm → each point 1 mm to the inside "
          "(the apex passed stays the apex)",
          len(p10) == len(p00) >= 4 and all(
              (at_apex(a, 1e-6) and at_apex(c, 1e-6)) or (
                  abs(float(np.linalg.norm(a - c)) - 1.0) < 1e-6
                  and float(np.hypot(*(c - APEX)[:2])) > float(np.hypot(
                      *(a - APEX)[:2]))) for a, c in zip(p10, p00)),
          (len(p10), len(p00)))
    settings.save_ui_state("lv_epi_track_inward_mm", 0.5)
    v._undo_last()
    v._lv_epi_autotrack()
    settings.save_ui_state("lv_epi_track_spacing_mm", 5.0)
    v._undo_last()
    v._lv_epi_autotrack()
    check(f"{tag}: 5 mm → about twice the points",
          len(d["pts3d"]) - 2 >= 2 * n_run - 2, len(d["pts3d"]))
    settings.save_ui_state("lv_epi_track_spacing_mm", 10.0)
    # the template on → AutoTrack off
    v._lv_tpl_state()["on"] = True
    v._lv_sync_buttons()
    check(f"{tag}: not with the template", not b.isEnabled())
    v._lv_tpl_state()["on"] = False
    v._lv_sync_buttons()
    check(f"{tag}: back on without it", b.isEnabled())
    # ---- (user 2026-12-25) the trace's points before it is finished ----
    proj = getattr(v, "_world_to_qt", None) or v._world_to_screen

    def scr(i):
        p = v._draft["pts"][i]
        return proj(pane, float(p[0]), float(p[1]))

    canvas = v.pane[pane].canvas

    def rbtn(kind, x, y, held=True):
        """A right-button press / move / release, as the viewer gets it."""
        if hasattr(v, "_on_down"):                       # pygfx
            ev = {"x": x, "y": y, "button": 2,
                  "buttons": (2,) if held else (), "modifiers": ()}
            {"press": v._on_down, "move": v._on_move,
             "release": v._on_up}[kind](pane, ev)
        else:                                            # VTK
            from PyQt6.QtCore import QEvent, QPointF, Qt
            ty = {"press": QEvent.Type.MouseButtonPress,
                  "move": QEvent.Type.MouseMove,
                  "release": QEvent.Type.MouseButtonRelease}[kind]
            btn = (Qt.MouseButton.NoButton if kind == "move"
                   else Qt.MouseButton.RightButton)
            bs = (Qt.MouseButton.RightButton if held
                  else Qt.MouseButton.NoButton)
            from PyQt6.QtGui import QMouseEvent
            e = QMouseEvent(ty, QPointF(x, y), canvas.mapToGlobal(
                QPointF(x, y)), btn, bs, Qt.KeyboardModifier.NoModifier)
            {"press": canvas.mousePressEvent,
             "move": canvas.mouseMoveEvent,
             "release": canvas.mouseReleaseEvent}[kind](e)
        app.processEvents()

    def right_click(i, choose=None):
        CHOOSE[:] = [choose] if choose else []
        MENUS.clear()
        x, y = scr(i)
        rbtn("press", x, y)
        rbtn("release", x, y, held=False)
        app.processEvents()

    settings.save_ui_state("lv_epi_track_spacing_mm", 10.0)
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, P) for P in pts3],
                "pts3d": [P.copy() for P in pts3]}
    v._draft_redo = []
    v._lv_epi_autotrack()
    d = v._draft
    n = len(d["pts3d"])
    check(f"{tag}: (again) AutoTrack from the two points", n >= 6, n)
    # right-drag a point → it moves; one Ctrl+Z step
    i = 3
    x0, y0 = scr(i)
    old3 = d["pts3d"][i].copy()
    MENUS.clear()
    rbtn("press", x0, y0)
    rbtn("move", x0 + 3, y0 + 4)
    rbtn("move", x0 + 9, y0 + 14)
    rbtn("release", x0 + 9, y0 + 14, held=False)
    wx, wy = v._disp_to_world(pane, x0 + 9, y0 + 14)
    want = np.asarray(v._out_to_world3d(pane, wx, wy), float)
    check(f"{tag}: right-drag on a point → it moves there, no menu",
          np.linalg.norm(d["pts3d"][i] - want) < 0.6 and not MENUS
          and v._draft is d and len(d["pts3d"]) == n,
          (np.round(d["pts3d"][i], 1), np.round(want, 1), MENUS))
    v._undo_last()
    check(f"{tag}: Ctrl+Z → the point back", np.allclose(d["pts3d"][i], old3)
          and len(d["pts3d"]) == n)
    v._redo_last()
    check(f"{tag}: Ctrl+Y → moved again",
          np.linalg.norm(d["pts3d"][i] - want) < 0.6)
    v._undo_last()
    # right-click (no drag) on a middle point → the menu, AutoTrack off
    right_click(2)
    check(f"{tag}: right-click on a point → its menu (4 items)",
          MENUS and [a for a, _e in MENUS[-1] if a] == [
              "AutoTrack", "Delete This and the Following Points",
              "Delete This Point", "Confirm Epi Line"], MENUS)
    check(f"{tag}: AutoTrack only on an end point",
          MENUS and dict(MENUS[-1])["AutoTrack"] is False)
    right_click(n - 1)
    check(f"{tag}: …on the last point it is on",
          MENUS and dict(MENUS[-1])["AutoTrack"] is True)
    right_click(0)
    check(f"{tag}: …and on the first", MENUS
          and dict(MENUS[-1])["AutoTrack"] is True)
    check(f"{tag}: a right-click on a point does not finish the line",
          v._draft is d and len(d["pts3d"]) == n)
    keep = [q.copy() for q in d["pts3d"]]
    right_click(2, "Delete This Point")
    check(f"{tag}: この点を削除", len(d["pts3d"]) == n - 1
          and np.allclose(d["pts3d"][2], keep[3]))
    v._undo_last()
    check(f"{tag}: Ctrl+Z → it is back", len(d["pts3d"]) == n
          and all(np.allclose(a, b) for a, b in zip(d["pts3d"], keep)))
    right_click(2, "Delete This and the Following Points")
    check(f"{tag}: この点を含め先の点を削除", len(d["pts3d"]) == 2)
    v._undo_last()
    check(f"{tag}: Ctrl+Z → all back", len(d["pts3d"]) == n)
    v._redo_last()
    check(f"{tag}: Ctrl+Y → deleted again", len(d["pts3d"]) == 2)
    # the menu's AutoTrack on the last point = the button
    right_click(1, "AutoTrack")
    check(f"{tag}: menu AutoTrack on the last point extends it",
          len(d["pts3d"]) == n, len(d["pts3d"]))
    # on the first point: the other way, the points go in front
    up2 = [epi_pt(1, 40.0), epi_pt(1, 50.0)]
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, P) for P in up2],
                "pts3d": [P.copy() for P in up2]}
    v._draft_redo = []
    d = v._draft
    right_click(0, "AutoTrack")
    al = [float((P - APEX) @ AX) for P in d["pts3d"]]
    ss = [float((P - APEX) @ ES) for P in d["pts3d"]]
    ia = [i for i, P in enumerate(d["pts3d"]) if at_apex(P)]
    check(f"{tag}: menu AutoTrack on the first point → backward, in front, "
          "through the apex onto the other wall",
          len(al) >= 4 and np.allclose(al[-2:], [40.0, 50.0])
          and len(ia) == 1 and all(s < 0 for s in ss[:ia[0]])
          and all(a > b for a, b in zip(al[ia[0] + 1:], al[ia[0]:-1]))
          and max(epi_dist(P) for P in d["pts3d"]) <= 1.5,
          (np.round(al, 1), np.round(ss, 1)))
    v._undo_last()
    check(f"{tag}: Ctrl+Z → the backward run out", len(d["pts3d"]) == 2
          and np.allclose(d["pts3d"][0], up2[0]))
    # 失敗: a bubble at the button + the status line
    NOTES = []
    v._lv_at_note = NOTES.append          # (no main window → no status bar)
    TOASTS.clear()
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, up2[0])],
                "pts3d": [up2[0].copy()]}
    v._lv_epi_autotrack()
    msg = NOTES[-1] if NOTES else ""
    check(f"{tag}: AutoTrack failed → 「AutoTrack Failed: …」 on the status "
          f"line + 「AutoTrack Failed」 and the reason over the trace pane",
          msg.startswith("AutoTrack Failed:") and TOASTS
          and TOASTS[-1][0] is v._frames[pane]
          and TOASTS[-1][1].startswith("AutoTrack Failed<br>")
          and "Place two points first" in TOASTS[-1][1]
          and TOASTS[-1][2] == 2250, (msg, TOASTS))
    from multi_dicomviewer.ui.pane_toast import _toasts
    check(f"{tag}: …the caption is shown (a top-level label, not hidden by "
          f"the cursor)", any(lab.isVisible() and "AutoTrack Failed"
                              in lab.text() for lab in _toasts))
    # (user 2026-12-27) at the top centre of the two panes, off the trace
    from PyQt6.QtCore import QPoint as _QP
    lab = next((lb for lb in _toasts if lb.isVisible()), None)
    fa, fb = v._frames["A"], v._frames["B"]
    ga, gb = fa.mapToGlobal(_QP(0, 0)), fb.mapToGlobal(_QP(0, 0))
    mid = (min(ga.x(), gb.x()) + max(ga.x() + fa.width(),
                                     gb.x() + fb.width())) // 2
    top = min(ga.y(), gb.y()) + v._LV_AT_FAIL_TOP_PX
    check(f"{tag}: …at the top centre of the left + right panes (not over "
          f"the trace pane's middle)", lab is not None
          and abs(lab.x() + lab.width() // 2 - mid) <= 1
          and abs(lab.y() - top) <= 1,
          (lab and (lab.x(), lab.y(), lab.width()), mid, top))
    # (user 2026-12-27) 75 % of 3 s; the next point placed takes it away
    n0 = len(v._draft["pts"])
    o2 = v._world3d_to_out(pane, up2[1])
    v._measure_left(pane, *proj(pane, float(o2[0]), float(o2[1])))
    app.processEvents()
    check(f"{tag}: …the next point clicked takes the caption away at once",
          len(v._draft["pts"]) == n0 + 1
          and not any(lab.isVisible() for lab in _toasts),
          (n0, len(v._draft["pts"]),
           [lab.isVisible() for lab in _toasts]))
    sep_d = [epi_pt(-1, 70.0), epi_pt(-1, 60.0)]
    TOASTS.clear()
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, P) for P in sep_d],
                "pts3d": [P.copy() for P in sep_d]}
    v._lv_epi_autotrack()
    check(f"{tag}: …also where the CT difference is small (the septum)",
          TOASTS and "Small CT difference" in TOASTS[-1][1]
          and NOTES[-1].startswith("AutoTrack Failed:")
          and len(v._draft["pts3d"]) == 2, TOASTS)
    # an error inside the tracking → still 「AutoTrack失敗」
    import multi_dicomviewer.core.lv_epi_track as _et
    _real_track = _et.track_epi
    _et.track_epi = lambda *a, **k: 1 / 0
    TOASTS.clear()
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, P) for P in pts3],
                "pts3d": [P.copy() for P in pts3]}
    v._lv_epi_autotrack()
    _et.track_epi = _real_track
    check(f"{tag}: an error while tracking → 「AutoTrack Failed」 too",
          TOASTS and "An error occurred" in TOASTS[-1][1]
          and len(v._draft["pts3d"]) == 2, TOASTS)
    # off the points the right-click still finishes the line
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, P) for P in pts3],
                "pts3d": [P.copy() for P in pts3]}
    v._lv_epi_autotrack()
    xs, ys = scr(0)
    MENUS.clear()
    rbtn("press", xs + 60, ys - 60)
    rbtn("release", xs + 60, ys - 60, held=False)
    check(f"{tag}: a right-click off the points finishes the line",
          v._draft is None and not MENUS, (v._draft is None, MENUS))
    v.close()


for cls, tag in ((VtkViewer, "VTK"), (GfxViewer, "pygfx")):
    if cls is None:
        print(f"SKIP {tag}: not installed here")
        continue
    run(cls, tag)

ROOT = Path(__file__).resolve().parents[1]
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8").replace("\r\n", "\n")
    check(f"{f}: the mixin, the button on the Epi row, one-step undo",
          "class CTViewer(LVEpiTemplateMixin, LVEpiTrackMixin, "
          "LVSaxSmoothMixin, CPRMixin," in s
          and "self._lv_at_btn = self._lv_at_make_btn()" in s
          and "self._lv_tpl_btn, self._lv_at_btn," in s
          and "if self._lv_at_pop_run(d):" in s
          and "if self._lv_at_push_run(d):" in s
          and s.count("_lv_at_dragging()") == 2
          and "_lv_at_rpress(" in s)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
