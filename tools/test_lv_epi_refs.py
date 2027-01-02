"""Epi trace start (user 2026-12-25): on a plane with no Epi line (MV-AoV
method) the user sets 1. the two base ends of the myocardium, 2. a click
from a base end starts the trace (the base end + the clicked point →
AutoTrack can run). AutoTrack stops at the other base end and puts it as
the trace's end. The Epi範囲極限 step (the two points farthest from the long
axis) is gone (user 2026-12-31): AutoTrack gets the plane's predicted Epi
line instead (大外れ防止, core.lv_epi_guide — its own test:
test_lv_epi_guide) — the core's s_limit is still checked here.

Core on a synthetic LV (as test_lv_epi_track); the viewer part on both
viewers when they import. Synthetic data, fake HOME, no dialogs.
"""
import os
import sys
import tempfile

# VTK needs a real window on Windows (offscreen → no pixel format, crash)
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
HOME = tempfile.mkdtemp(prefix="mdv_epirefs_")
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


def rad(P):
    return float((np.asarray(P, float) - APEX) @ ES)


# ---------------------------------------------------------------- core
up = [epi_pt(1, 30.0), epi_pt(1, 40.0)]
free = et.track_epi(vol, DIMS, APEX, AX, ES, L, up, stops=[APEX, MVP] + up)
top_free = max(rad(P) for P in free.points)
check("core: without a limit the lateral wall is followed out to r > 28.5",
      top_free > 28.5, top_free)
lim = et.track_epi(vol, DIMS, APEX, AX, ES, L, up, stops=[APEX, MVP] + up,
                   s_limit={1: 27.0})
check("core: with the limit no point lies outside it (+ 1.5 mm)",
      lim.points and max(rad(P) for P in lim.points) <= 28.5 + 1e-6,
      [round(rad(P), 1) for P in lim.points])
check("core: … stopped there (limit)", lim.reason == "limit", lim.reason)
other = et.track_epi(vol, DIMS, APEX, AX, ES, L, up, stops=[APEX, MVP] + up,
                     s_limit={-1: 5.0})
check("core: the other side's limit does not bind this side",
      len(other.points) == len(free.points), (len(other.points),
                                              len(free.points)))
B = epi_pt(1, 70.0)
st = [APEX, MVP] + up + [B]
rb = et.track_epi(vol, DIMS, APEX, AX, ES, L, up, stops=st)
check("core: a stop point ahead → landmark with its index",
      rb.reason == "landmark" and rb.stop_idx == len(st) - 1,
      (rb.reason, rb.stop_idx))

# 0.5 mm to the brighter side (user 2026-12-25: they sat on the dark side)
seeds = [epi_pt(1, 74.0), epi_pt(1, 64.0)]
r0 = et.track_epi(vol, DIMS, APEX, AX, ES, L, seeds, stops=[APEX, MVP] + seeds,
                  prm=et.EpiTrackParams(inward_mm=0.0))
r5 = et.track_epi(vol, DIMS, APEX, AX, ES, L, seeds, stops=[APEX, MVP] + seeds)
check("core: default inward_mm is 0.5", et.EpiTrackParams().inward_mm == 0.5)
dd = [float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
      for a, b in zip(r0.points, r5.points)]
inward = [rad(a) - rad(b) for a, b in zip(r0.points, r5.points)]
check("core: each point 0.5 mm off the edge path, toward the LV (inside)",
      len(r0.points) == len(r5.points) >= 4
      and all(abs(x - 0.5) < 1e-6 for x in dd)
      and all(x > 0.3 for x in inward), (np.round(dd, 3), np.round(inward, 2)))
from multi_dicomviewer.core.lv_epi_autocontour import sample_hu  # noqa: E402
h0 = float(np.mean(sample_hu(vol, DIMS, np.asarray(r0.points))))
h5 = float(np.mean(sample_hu(vol, DIMS, np.asarray(r5.points))))
check("core: … on higher CT values", h5 > h0, (h0, h5))

# why a run stopped (user 2026-12-26): the last step's candidates counted
sep2 = [epi_pt(-1, 6.0), epi_pt(-1, 14.0)]
rw = et.track_epi(vol, DIMS, APEX, AX, ES, L, sep2, stops=[APEX, MVP] + sep2)
dg = rw.diag or {}
check("core: a weak stop tells its candidates (each counted once)",
      rw.reason == "weak" and dg.get("n") == et.EpiTrackParams().arc_n
      and sum(dg.get(k, 0) for k in ("nan", "heart", "contrast", "inside",
                                     "outside"))
      == dg.get("n") and "hu_in" in dg and "hu_out" in dg, dg)
check("core: no diag when it stopped otherwise",
      lim.diag is None and rb.diag is None)

# lung just outside a thin fat layer (user 2026-12-26): the track kept to the
# lung's edge (learned outside ≈ −850 HU) and ran off past the apex
def lung_case(fat, prm):
    R_, L_, W_ = 30.0, 80.0, 8.0
    A_ = np.array([60.0, 60.0, 20.0]); X_ = np.array([0., 0., 1.])
    E_ = np.array([1., 0., 0.])
    def re_(al):
        al = np.clip(al, 0.0, L_)
        return R_ * np.sqrt(np.clip(1.0 - ((L_ - al) / L_) ** 2, 0.0, 1.0))
    zz, yy, xx = np.mgrid[0:120, 0:120, 0:120].astype(np.float32)
    al = zz - A_[2]; rr = np.hypot(xx - 60.0, yy - 60.0); rv = re_(al)
    ins = (al >= 0) & (al <= L_)
    v = np.full(zz.shape, -90.0, np.float32)
    v[ins & (rr <= rv)] = 120.0
    v[ins & (rr <= rv - W_)] = 420.0
    v[(xx > 60 + rv + fat) & (al > 15)] = -850.0
    v[(xx > 60 + 18 + fat) & (al <= 15)] = -850.0
    v += np.random.default_rng(3).normal(0, 15, v.shape).astype(np.float32)
    sd = [A_ + 74 * X_ + re_(74) * E_, A_ + 64 * X_ + re_(64) * E_]
    r = et.track_epi(v, (1, 1, 1), A_, X_, E_, L_, sd,
                     stops=[A_, A_ + L_ * X_] + sd, prm=prm)
    err = [abs(float(np.hypot(*(P - A_)[:2]) - re_(float((P - A_) @ X_))))
           for P in r.points]
    return r, err
check("core: lung outside is read as fat by default (floor −100 HU)",
      et.EpiTrackParams().floor_hu == -100.0)
for fat in (1.0, 2.0, 6.0):
    r, err = lung_case(fat, et.EpiTrackParams(inward_mm=0.0))
    check(f"core: lung {fat:.0f} mm outside the epicardium → the epicardium "
          "tracked (learned outside ≈ fat, within 1 mm, to the apex)",
          r.hu_out > -200 and r.hu_in > 80 and len(err) >= 5
          and max(err) < 1.0 and r.reason == "landmark",
          (r.reason, r.hu_in, r.hu_out, err))
r, err = lung_case(2.0, et.EpiTrackParams(inward_mm=0.0, floor_hu=None,
                                          heart_hu=None))
check("core: … without the floor (and the heart region) it followed the lung "
      "(the reported fault)",
      r.hu_out < -500 and max(err) > 5.0, (r.reason, r.hu_out, err))
r, err = lung_case(2.0, et.EpiTrackParams(inward_mm=0.0, floor_hu=None))
check("core: … the heart region alone keeps it off the lung's far run "
      "(user 2026-12-26)", max(err) < 5.0, (r.reason, err))

# ---------------------------------------------------------------- viewers
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.viewers import lv_epi_track_mixin as mx  # noqa: E402

for _n in ("question", "information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.ui import pane_toast  # noqa: E402

pane_toast.show_pane_toast = lambda *a, **k: None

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
                     series_uid="1.2.3.refs")
    v = cls()
    v.resize(1200, 700)
    v.show()
    v.load_series(s, "1.2.3.refs")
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
    es = np.asarray(m.epi_axis.meridian_dir(
        m.plane_angles()[lv["plane_idx"]]), float)
    sgn = 1 if float(es @ ES) > 0 else -1      # plane side of the lateral wall
    check(f"{tag}: measure armed for the Epi trace (polyline)",
          v._meas_on and v._meas_type == "polyline",
          (v._meas_on, v._meas_type))
    proj = getattr(v, "_world_to_qt", None) or v._world_to_screen

    def scr(P):
        o = v._world3d_to_out(pane, np.asarray(P, float))
        return proj(pane, float(o[0]), float(o[1]))

    def click(P, real=False):
        x, y = scr(P)
        if real:
            left_event("press", x, y)
            left_event("release", x, y, held=False)
        else:
            v._seed_press(pane, x, y)
            v._seed_release()
        app.processEvents()

    canvas = v.pane[pane].canvas

    def left_event(kind, x, y, held=True):
        if hasattr(v, "_on_down"):                       # pygfx
            ev = {"x": x, "y": y, "button": 1,
                  "buttons": (1,) if held else (), "modifiers": ()}
            {"press": v._on_down, "move": v._on_move,
             "release": v._on_up}[kind](pane, ev)
        else:                                            # VTK
            from PyQt6.QtCore import QEvent, QPointF, Qt
            from PyQt6.QtGui import QMouseEvent
            ty = {"press": QEvent.Type.MouseButtonPress,
                  "move": QEvent.Type.MouseMove,
                  "release": QEvent.Type.MouseButtonRelease}[kind]
            btn = (Qt.MouseButton.NoButton if kind == "move"
                   else Qt.MouseButton.LeftButton)
            bs = (Qt.MouseButton.LeftButton if held
                  else Qt.MouseButton.NoButton)
            e = QMouseEvent(ty, QPointF(x, y), canvas.mapToGlobal(
                QPointF(x, y)), btn, bs, Qt.KeyboardModifier.NoModifier)
            {"press": canvas.mousePressEvent,
             "move": canvas.mouseMoveEvent,
             "release": canvas.mouseReleaseEvent}[kind](e)
        app.processEvents()

    def markers():
        return sorted(mm["_lv_at_ref"][1:] for mm in v._measures[pane]
                      if mm.get("_lv_at_ref") is not None)

    def head_has(key):
        return any(t(mx._STEP_TEXT[key]) in ln for ln in v._lv_status_lines())

    def guide():
        """(shown, text, top-centre offset) of the step's floating window."""
        v._lv_at_guide_sync()
        app.processEvents()
        g = getattr(v, "_lv_at_guide", None)
        if g is None or not g.visible():
            return False, "", None
        lab = g.label()
        fr = v._frames[pane]
        from PyQt6.QtCore import QPoint
        top = fr.mapToGlobal(QPoint(fr.width() // 2, 0))
        c = lab.mapToGlobal(QPoint(lab.width() // 2, 0))
        return True, g.text(), (c.x() - top.x(), c.y() - top.y())

    def guide_has(key, sub=""):
        on, txt, off = guide()
        from html import escape
        return (on and escape(t(mx._STEP_TEXT[key])) in txt
                and (not sub or escape(sub) in txt))

    v._draft = None
    check(f"{tag}: step 1 — 「心筋の心基部端を2点設定してください」",
          v._lv_at_ref_step() == "base" and head_has("base"),
          (v._lv_at_ref_step(), v._lv_status_lines()))
    on, txt, off = guide()
    check(f"{tag}: the step in a window over the top centre of the trace "
          "pane (as the CPR Auto-Track's)",
          guide_has("base", t("断面 {i}/{n}　設定済み {k}/2", i=1, n=6, k=0))
          and off is not None and abs(off[0]) <= 2 and 30 <= off[1] <= 50,
          (on, txt, off))
    g = v._lv_at_guide
    from PyQt6.QtCore import Qt as _Qt
    check(f"{tag}: … the CPR Auto-Track's yellow box, click-through",
          "#fff3c4" in g.label().styleSheet()
          and bool(g.label().windowFlags()
                   & _Qt.WindowType.WindowTransparentForInput)
          and g.label().testAttribute(
              _Qt.WidgetAttribute.WA_TransparentForMouseEvents))
    check(f"{tag}: … wrapped to the pane's width",
          g.label().width() <= v._frames[pane].width())
    check(f"{tag}: … on the status line too",
          any(t(mx._STEP_TEXT["base"]) in n for n in NOTES)
          or v._lv_at_ref_st.get("shown") is not None, NOTES)
    # base end of the lateral wall by a REAL left click on the pane
    BL, BS = epi_pt(1, 74.0), epi_pt(-1, 74.0)
    click(BL, real=True)
    check(f"{tag}: a real left click sets the lateral base end (marker)",
          markers() == [("base", sgn)] and v._draft is None,
          (markers(), v._draft))
    check(f"{tag}: the marker has no 「#id」 label",
          all(mm.get("_lv_at_ref") is None or v._lv_at_ref_hit
              for mm in v._measures[pane]))
    check(f"{tag}: the window counts the points (1/2)",
          guide_has("base", t("断面 {i}/{n}　設定済み {k}/2", i=1, n=6, k=1)))
    cols = {mm["_lv_at_ref"][1]: mm.get("color") for mm in v._measures[pane]
            if mm.get("_lv_at_ref") is not None}
    check(f"{tag}: the base end's ＋ is green (not the MV-AoV point's cyan)",
          cols.get("base") == "#40ff40", cols)
    check(f"{tag}: no Epi範囲極限 step any more (user 2026-12-31)",
          "ext" not in mx._STEP_TEXT and "ext" not in v._LV_AT_REF_COLOR)
    # out of range (above the MV-AoV level) → nothing set
    click(APEX + 90.0 * AX - 25.0 * ES * sgn)
    check(f"{tag}: a click past the MV-AoV level sets nothing",
          markers() == [("base", sgn)] and v._lv_at_ref_step() == "base",
          markers())
    click(BS)
    check(f"{tag}: the window → 「Epi線を設定してください。1点設定したら"
          "AutoTrackが使用可能となります」",
          guide_has("trace", t("断面 {i}/{n}", i=1, n=6)), guide())
    check(f"{tag}: both base ends → step 2 (click from a base end)",
          v._lv_at_ref_step() == "trace" and head_has("trace")
          and len(markers()) == 2, (v._lv_at_ref_step(), markers()))
    # the trace from the base end on the click's side
    P1 = epi_pt(1, 64.0)
    click(P1)
    d = v._draft
    check(f"{tag}: step 3 click → the trace = the base end + the point",
          d is not None and len(d["pts3d"]) == 2
          and np.linalg.norm(np.asarray(d["pts3d"][0]) - BL) < 1.0
          and np.linalg.norm(np.asarray(d["pts3d"][1]) - P1) < 1.0
          and len(d["pts"]) == 2,
          None if d is None else np.round(d["pts3d"], 1))
    check(f"{tag}: the trace begun → the window goes", not guide()[0])
    check(f"{tag}: markers stay while the trace is drawn",
          len(markers()) == 2 and v._lv_at_ref_step() == "draw")
    seen = {}
    real_track = et.track_epi

    def spy(*a, **k):
        seen.update(k)
        return real_track(*a, **k)
    et.track_epi = spy
    try:
        v._lv_epi_autotrack()
    finally:
        et.track_epi = real_track
    from multi_dicomviewer.core import lv_epi_guide as eg
    check(f"{tag}: AutoTrack gets the plane's predicted Epi line (大外れ防止), "
          "no limits", isinstance(seen.get("guide"), eg.EpiGuide)
          and not seen.get("s_limit"), seen.keys())
    n1 = len(d["pts3d"])
    check(f"{tag}: AutoTrack runs at once from those two",
          n1 >= 5 and len(d["pts"]) == n1, n1)
    # no point basal of a base end (user 2026-12-27)
    NOTES.clear()
    click(APEX + 78.0 * AX - 20.0 * ES * sgn, real=True)
    check(f"{tag}: a click basal of the base end places nothing (a note)",
          len(d["pts3d"]) == n1 and any(t(
              "Epi 線の点は心基部心筋端より心基部側には置けません（もう一方の"
              "心基部心筋端は確定時に自動で加わります）。") in n
              for n in NOTES), (len(d["pts3d"]), NOTES))
    click(epi_pt(-sgn, 50.0), real=True)
    check(f"{tag}: … a click apical of it does (as usual)",
          len(d["pts3d"]) == n1 + 1, len(d["pts3d"]))
    xq, yq = scr(d["pts3d"][-1])
    v._lv_at_rpress(pane, xq, yq)
    xb, yb = scr(APEX + 79.0 * AX - 25.0 * ES * sgn)
    v._lv_at_rmove(pane, xb, yb)
    v._lv_at_rrelease(pane, xb, yb)
    al_d = float((np.asarray(d["pts3d"][-1]) - APEX) @ AX)
    check(f"{tag}: … a point dragged past it stops at its level",
          abs(al_d - 74.0) < 0.6, al_d)
    v._undo_last()
    v._undo_last()
    # the next click goes on as usual (the measure path), not a marker
    nm = len(markers())
    v._undo_last()
    check(f"{tag}: Ctrl+Z takes the run back", len(d["pts3d"]) == 2)
    v._undo_last()
    v._undo_last()
    check(f"{tag}: Ctrl+Z ×2 more → no trace, step 3 again",
          v._draft is None or not v._draft.get("pts"),
          None if v._draft is None else len(v._draft["pts"]))
    v._draft = None
    check(f"{tag}: … markers kept", len(markers()) == nm
          and v._lv_at_ref_step() == "trace")
    tm = v._lv_at_guide_timer
    check(f"{tag}: the window is polled while the Epi trace is on",
          tm.isActive() and tm.interval() <= 300)
    v._lv_at_guide_timer.timeout.emit()
    app.processEvents()
    check(f"{tag}: the trace taken back (Ctrl+Z) → the window again",
          guide_has("trace"))
    # a click ON a base end → the trace starts there (that point only)
    click(BS)
    d = v._draft
    check(f"{tag}: a click on a base end starts the trace from it",
          d is not None and len(d["pts3d"]) == 1
          and np.linalg.norm(np.asarray(d["pts3d"][0]) - BS) < 1.0,
          None if d is None else np.round(d["pts3d"], 1))
    v._draft = None
    v._redraw_meas(pane)
    # the other base end: a trace come round the apex up the lateral wall
    pts = [BS, APEX, epi_pt(1, 30.0), epi_pt(1, 40.0)]
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, P) for P in pts],
                "pts3d": [np.asarray(P, float).copy() for P in pts]}
    v._draft_redo = []
    v._lv_epi_autotrack()
    d = v._draft
    check(f"{tag}: AutoTrack reaching the other base end ends on it",
          np.linalg.norm(np.asarray(d["pts3d"][-1]) - BL) < 0.5
          and len(d["pts3d"]) > 5,
          np.round(d["pts3d"][-3:], 1))
    # a base-end marker still drags while no trace is drawn
    xe, ye = scr(BL)
    v._seed_press(pane, xe, ye)
    check(f"{tag}: (no grab while a trace is drawn)",
          getattr(v, "_lv_at_ref_drag", None) is None)
    # the guard refusing every candidate → stopped with its reason
    class _Refuse:
        def fit(self, *_a, **_k):
            pass

        def check(self, *_a, **_k):
            return "far"
    orig_mg = v._lv_at_make_guide
    v._lv_at_make_guide = lambda *_a, **_k: _Refuse()
    pts = [BS, APEX, epi_pt(1, 30.0), epi_pt(1, 40.0)]
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, P) for P in pts],
                "pts3d": [np.asarray(P, float).copy() for P in pts]}
    v._draft_redo = []
    NOTES.clear()
    v._lv_epi_autotrack()
    v._lv_at_make_guide = orig_mg
    d = v._draft
    check(f"{tag}: the guard refusing → nothing added",
          len(d["pts3d"]) == 4, len(d["pts3d"]))
    check(f"{tag}: … the note says why (予想形状から大きく外れるため停止)",
          any(t("予想形状から大きく外れるため停止") in n for n in NOTES), NOTES)
    check(f"{tag}: … with the numbers (learned HU, the settings)",
          any("learned: inside" in n and "spacing 10 mm" in n
              and "inward correction 0.5 mm" in n for n in NOTES), NOTES)
    # a weak stop: the candidates' counts in the note
    pts = [epi_pt(-1, 6.0), epi_pt(-1, 14.0)]
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, P) for P in pts],
                "pts3d": [np.asarray(P, float).copy() for P in pts]}
    v._draft_redo = []
    NOTES.clear()
    v._lv_epi_autotrack()
    check(f"{tag}: a weak stop → the note counts the candidates",
          any("candidates where it stopped 19" in n for n in NOTES), NOTES)
    v._draft = None
    # another plane: its own steps; back: this plane's markers again
    v._lv["plane_idx"] = 1
    v._lv_show_plane()
    app.processEvents()
    check(f"{tag}: the next plane starts at step 1, no markers",
          v._lv_at_ref_step() == "base" and markers() == [], markers())
    check(f"{tag}: … its window says plane 2, step 1",
          guide_has("base", t("断面 {i}/{n}　設定済み {k}/2", i=2, n=6, k=0)))
    v._lv["plane_idx"] = 0
    v._lv_show_plane()
    app.processEvents()
    check(f"{tag}: back: this plane's two markers",
          len(markers()) == 2 and v._lv_at_ref_step() == "trace", markers())
    # the template on → no steps, no markers
    v._lv_tpl_state()["on"] = True
    v._lv_sync_buttons()
    check(f"{tag}: not with the template",
          v._lv_at_ref_step() is None and markers() == [])
    check(f"{tag}: … nor its window", not guide()[0])
    v._lv_tpl_state()["on"] = False
    v._lv_sync_buttons()
    check(f"{tag}: back without it", len(markers()) == 2)
    # the plane gets its line → the steps / markers go
    pts = ([epi_pt(-1, a) for a in (74, 60, 45, 30, 15)] + [APEX]
           + [epi_pt(1, a) for a in (15, 30, 45, 60, 74)])
    v._draft = {"type": "polyline", "pane": pane,
                "pts": [v._world3d_to_out(pane, P) for P in pts],
                "pts3d": [np.asarray(P, float).copy() for P in pts]}
    v._draft_redo = []
    v._measure_finish_draft()
    app.processEvents()
    check(f"{tag}: the plane's line finished → no steps, no markers",
          v._lv_has_border(pane, "epi") and v._lv_at_ref_step() is None
          and markers() == [], (v._lv_at_ref_step(), markers()))
    check(f"{tag}: … nor the window", not guide()[0])
    # not the MV-AoV method → the trace starts as before (no steps)
    v._lv["plane_idx"] = 2
    v._lv_show_plane()
    orig = v._lv_tpl_frame
    v._lv_tpl_frame = lambda: None
    check(f"{tag}: without the MV-AoV frame: no steps",
          v._lv_at_ref_step() is None)
    v._lv_tpl_frame = orig
    v._lv["plane_idx"] = 2
    v._lv_show_plane()
    check(f"{tag}: (plane 3: the window again)", guide()[0])
    # Epi線確定 (user 2026-12-27): the trace converges onto the OTHER base
    # end, then onto the MV-AoV point
    def finish_on(pi, sides_alongs, start_side):
        v._lv["plane_idx"] = pi
        v._lv_show_plane()
        app.processEvents()
        ii = v._lv_at_ref_idx()
        for key, al_ in ((("base", 1), 74.0), (("base", -1), 74.0)):
            v._lv_at_ref_set(ii, key, al_, key[1] * float(r_epi(al_)))
        Bp = {s: np.asarray(v._lv_at_ref_p3(ii, "base", s), float)
              for s in (1, -1)}
        pts_ = [Bp[start_side]] + [
            APEX.copy() if a_ == 0 else np.asarray(v._lv_tpl_point3d(
                ii, s_, a_, float(r_epi(a_))), float)
            for s_, a_ in sides_alongs]
        v._draft = {"type": "polyline", "pane": pane,
                    "pts": [v._world3d_to_out(pane, q) for q in pts_],
                    "pts3d": [np.asarray(q, float).copy() for q in pts_]}
        v._draft_redo = []
        v._measure_finish_draft()
        app.processEvents()
        phi_ = float(m.plane_angles()[ii]) % 360.0
        return Bp, np.asarray(m.epi_planes[phi_], float), pts_

    def dist(a_, b_):
        return float(np.linalg.norm(np.asarray(a_) - np.asarray(b_)))
    Bp, Pl, src = finish_on(3, [(1, 60), (1, 45), (1, 30), (1, 15), (1, 0),
                                (-1, 15), (-1, 30)], 1)
    check(f"{tag}: Epi線確定 → on to the other base end, then the MV-AoV "
          "point (the start: the MV-AoV point, the base end)",
          len(Pl) == len(src) + 3 and dist(Pl[-2], Bp[-1]) < 1.0
          and dist(Pl[-1], MVP) < 1.0 and dist(Pl[1], Bp[1]) < 1.0
          and dist(Pl[0], MVP) < 1.0 and dist(Pl[-3], src[-1]) < 1.0,
          (len(Pl), len(src), np.round(Pl[[0, 1, -3, -2, -1]] - APEX, 1)))
    Bp, Pl, src = finish_on(4, [(-1, 60), (-1, 45), (-1, 30), (-1, 0),
                                (1, 20), (1, 35)], -1)
    check(f"{tag}: … begun at the other base end: on to the first one",
          dist(Pl[-2], Bp[1]) < 1.0 and dist(Pl[-1], MVP) < 1.0
          and dist(Pl[1], Bp[-1]) < 1.0,
          np.round(Pl[[0, 1, -2, -1]] - APEX, 1))
    Bp, Pl, src = finish_on(5, [(1, 45), (1, 0), (-1, 45), (-1, 78)], 1)
    check(f"{tag}: … a point basal of the base end is dropped, the line "
          "ends on the base end, then the MV-AoV point",
          all(dist(q, src[-1]) > 1.0 for q in Pl)
          and dist(Pl[-2], Bp[-1]) < 1.0 and dist(Pl[-1], MVP) < 1.0
          and dist(Pl[-3], src[-2]) < 1.0, np.round(Pl[-4:] - APEX, 1))
    n_be = [sum(dist(q, b_) < 1.0 for q in m.epi_planes[
        float(m.plane_angles()[0]) % 360.0]) for b_ in (BL, BS)]
    check(f"{tag}: … a trace with both base ends gets no second one",
          n_be == [1, 1], n_be)
    # Ctrl+Z right after a plane's line was finished (user 2027-01-02: a
    # slip finished it; back to the trace as it was, no question)
    src6 = [np.asarray(q, float) for q in src]
    check(f"{tag}: plane 6 finished → no markers", markers() == []
          and v._lv_has_border(pane, "epi"), markers())
    asked = []

    def ask(_parent, _title, text, *_a, **_k):
        asked.append(text)
        return QMessageBox.StandardButton.Yes

    def undo(n=1):
        QMessageBox.question = staticmethod(ask)
        try:
            for _ in range(n):
                v._undo_last()
        finally:
            QMessageBox.question = staticmethod(
                lambda *a, **k: QMessageBox.StandardButton.Ok)

    def is_src6():
        d_ = v._draft
        return (d_ is not None and len(d_["pts3d"]) == len(src6)
                and len(d_["pts"]) == len(src6)
                and all(dist(a_, b_) < 1e-6
                        for a_, b_ in zip(d_["pts3d"], src6)))
    NOTES.clear()
    undo()
    check(f"{tag}: Ctrl+Z → no question, the line goes, the trace is back "
          "as before the finish (no added base end / MV-AoV point)",
          not asked and not v._lv_has_border(pane, "epi") and is_src6(),
          (asked, None if v._draft is None else len(v._draft["pts3d"])))
    check(f"{tag}: … markers shown (drawing step), a note",
          len(markers()) == 2 and v._lv_at_ref_step() == "draw"
          and any(t("Epi 線の確定を取り消しました（描きかけに戻しました）。")
                  in n for n in NOTES), (markers(), NOTES))
    v._redo_last()
    Pl6 = np.asarray(m.epi_planes[float(m.plane_angles()[5]) % 360.0], float)
    check(f"{tag}: Ctrl+Y → finished again, converged as before",
          v._draft is None and v._lv_has_border(pane, "epi")
          and markers() == [] and dist(Pl6[0], MVP) < 1.0
          and dist(Pl6[-1], MVP) < 1.0, np.round(Pl6[[0, -1]] - APEX, 1))
    undo()
    undo(len(src6))
    check(f"{tag}: … back again, then one point per Ctrl+Z → no trace",
          not asked and (v._draft is None or not v._draft.get("pts"))
          and v._lv_at_ref_step() == "trace" and len(markers()) == 2,
          (asked, v._lv_at_ref_step()))
    check(f"{tag}: … the step's window", guide_has("trace"))
    n_lines = len(m.epi_planes)
    NOTES.clear()
    undo(2)
    check(f"{tag}: … more Ctrl+Z → no question, the other planes' lines kept",
          not asked and len(m.epi_planes) == n_lines, (asked, n_lines))
    check(f"{tag}: … a note says so", any(t(
        "この断面の Epi 候補点はすべて取り消しました（他の断面の Epi 線は"
        "消えません）。") in n for n in NOTES), NOTES)
    # a plain double-click does not finish the Epi line (right-click does)
    v._draft = None
    click(epi_pt(1, 60.0))
    click(epi_pt(1, 45.0))
    n_pts = len(v._draft["pts"])
    xd, yd = scr(epi_pt(1, 30.0))
    if hasattr(v, "_on_dblclick"):                       # pygfx
        v._on_dblclick(pane, {"x": xd, "y": yd, "button": 1,
                              "buttons": (), "modifiers": ()})
    else:                                                # VTK
        from PyQt6.QtCore import QEvent, QPointF, Qt
        from PyQt6.QtGui import QMouseEvent
        canvas.mouseDoubleClickEvent(QMouseEvent(
            QEvent.Type.MouseButtonDblClick, QPointF(xd, yd),
            canvas.mapToGlobal(QPointF(xd, yd)), Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    app.processEvents()
    check(f"{tag}: a double-click → the trace goes on (not finished)",
          v._draft is not None and len(v._draft["pts"]) == n_pts
          and not v._lv_has_border(pane, "epi"),
          (v._draft is None, v._lv_has_border(pane, "epi")))
    check(f"{tag}: … the pane text says right-click finishes",
          any(t("tracing Epi (green) — right-click to finish") in ln
              for ln in v._lv_status_lines())
          and not any(t("tracing Epi (green) — double-click to finish") in ln
                      for ln in v._lv_status_lines()),
          v._lv_status_lines())
    # a line not finished from a trace: Ctrl+Z asks, with the plane's number
    v._draft = None
    orig_snap = v._lv_draft_snap
    v._lv_draft_snap = lambda: None
    try:
        finish_on(5, [(1, 45), (1, 0), (-1, 45)], 1)
    finally:
        v._lv_draft_snap = orig_snap
    undo()
    check(f"{tag}: a line not from a trace: Ctrl+Z asks with the plane's "
          "number", len(asked) == 1 and asked[0] == t(
              "この断面（{p}）の {k} 線を全て消去しますか？\n"
              "（他の断面の線と設定点は消えません）", p="6/6", k="Epi"),
          asked)
    check(f"{tag}: … Yes → the line goes, its 心基部心筋点 markers back",
          not v._lv_has_border(pane, "epi") and len(markers()) == 2
          and v._lv_at_ref_step() == "trace",
          (markers(), v._lv_at_ref_step()))
    v.hide()
    app.processEvents()
    check(f"{tag}: the viewer hidden → the window goes", not guide()[0])
    v.close()


for cls, tag in VIEWERS:
    run(cls, tag)

# i18n: the guidance in every language
from multi_dicomviewer import i18n  # noqa: E402

for lang in ("en", "es", "zh"):
    i18n.set_language(lang)
    for k, s in mx._STEP_TEXT.items():
        check(f"i18n {lang}: step {k} translated", t(s) != s, t(s))
    check(f"i18n {lang}: the limit stop translated",
          t(mx._WHY["limit"]) != mx._WHY["limit"])
i18n.set_language("en")

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
