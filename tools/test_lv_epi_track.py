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
QMenu.exec = lambda self, *a, **k: MENUS.append(
    [x.text() for x in self.actions()])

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
    errs = [epi_err(P) for P in d["pts3d"][2:]]
    check(f"{tag}: AutoTrack adds points along the Epi edge",
          n_run >= 4 and max(errs) <= 1.5 and len(d["pts"]) == len(d["pts3d"]),
          (n_run, np.round(errs, 2)))
    check(f"{tag}: …every 10 mm", all(
        6.0 <= float(np.linalg.norm(q - p)) <= 10.5
        for p, q in zip(d["pts3d"][1:-2], d["pts3d"][2:-1])))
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
    check(f"{tag}: right-click → the spacing menu (5 / 10 mm)",
          MENUS and MENUS[-1] == ["Edit-Point Spacing: 5 mm",
                                  "Edit-Point Spacing: 10 mm"], MENUS)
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
          "class CTViewer(LVEpiTemplateMixin, LVEpiTrackMixin, CPRMixin," in s
          and "self._lv_at_btn = self._lv_at_make_btn()" in s
          and "self._lv_tpl_btn, self._lv_at_btn," in s
          and "if self._lv_at_pop_run(d):" in s
          and "if self._lv_at_push_run(d):" in s)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
