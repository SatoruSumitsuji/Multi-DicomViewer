"""Draw Line/Point stage 3 (user 2026-12-16): one button 「Draw Line/Point」;
the old Draw Line is no longer armed — its button is shown only with a
short axis open, as 側枝候補; トレース再開: the points added (no Shift) get
the line's band shown and the view locked until confirmed, and on the
confirm the added stretch becomes the band's 3 mm lumen points (a stretch
with no lumen in the band → gap points).

    python tools/test_draw_line_point_resume.py          (VTK viewer)
    MDV_PYGFX=1 python tools/test_draw_line_point_resume.py   (Mac viewer)
"""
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
QMessageBox.information = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Ok)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
QMessageBox.exec = lambda self: 0
QMenu.exec = lambda self, *a, **k: None
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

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


# ---- the buttons -------------------------------------------------------------
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8")
    # (user 2026-12-19: that button is ManualTrack now)
    check(f"{f}: the old Draw Line button made as ManualTrack",
          "self._cpr_draw_btn = self._coro_manual_make_btn(row)" in src
          and "self._coro_draw_line_may_arm()" in src)

H = 0.5
N = 120
vol = np.full((N, N, N), -40, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(H, H),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=H,
                   patient_basis=None, series_uid="dlp-res-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "dlpres")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace()
v._coronary_mode = True
v._coro_ao_local = [1.0, 2.0, 3.0]              # the AoRoute点 set
v._coronary_sync_ui()
app.processEvents()
check("one button 「AutoTrack」 (was Draw Line/Point)",
      getattr(v._cpr_pt_btn, "_full_text", "") == t("AutoTrack")
      and v._cpr_pt_btn.isVisible() and v._cpr_pt_btn.isEnabled())
check("no short axis: the old Draw Line button is ManualTrack (12-19)",
      getattr(v._cpr_draw_btn, "_full_text", "") == t("ManualTrack"))
v._coronary_draw()
app.processEvents()
check("the old Draw Line is not armed any more",
      not getattr(v, "_coronary_mpr_pending", False) and not v._meas_on)

# ---- a vessel in pane B's image, with an occluded stretch --------------------
u, w_, n = (np.asarray(a, float) for a in v._frame["B"])
pc = np.asarray(v._pc["B"], float)
V = v._vol
sx, sy, sz = (float(d) for d in v._dims)
zz, yy, xx = np.meshgrid(np.arange(V.shape[0]) * sz,
                         np.arange(V.shape[1]) * sy,
                         np.arange(V.shape[2]) * sx, indexing="ij")
D = np.stack([xx, yy, zz], -1) - pc
along = D @ u
dist = np.linalg.norm(D - along[..., None] * u, axis=-1)
lumen = (dist < 1.6) & (np.abs(along) < 24)
V[lumen] = 420
V[lumen & (np.abs(along - 10.0) < 1.5)] = 30
del zz, yy, xx, D, along, dist

# a CPR line on pane B along the vessel's first half (−20 … −6 mm)
P3 = [pc + s * u for s in (-20.0, -13.0, -6.0)]
v._meas_seq = 40
m = {"id": 41, "type": "polyline", "_cpr_src": True, "smooth": True,
     "pts": [v._world3d_to_out("B", P) for P in P3],
     "pts3d": [[float(c) for c in P] for P in P3]}
v._measures["B"].append(m)
if not v._meas_on:
    v._meas_btn.setChecked(True)
    v._toggle_measure()
v._set_tool("ZOOM")
v._resume_trace("B", len(v._measures["B"]) - 1, 2)
app.processEvents()
d = v._draft
check("トレース再開: the draft knows where its own points end",
      d is not None and d.get("_band_n0") == 3, d and d.get("_band_n0"))
check("… no point added yet: no band, the view not locked",
      not v._band_resume_active() and not v._seed_view_locked())


def add(P):
    d = v._draft
    d["pts"].append(v._world3d_to_out("B", P))
    d.setdefault("pts3d", []).append([float(c) for c in P])
    v._redraw_meas("B")
    app.processEvents()


add(pc + 4.0 * u)
check("a point added: the band shown, the view locked",
      v._band_resume_active() and v._seed_view_locked())
v._seed_lock_changed()
app.processEvents()
check("… Paging greyed, Zoom still usable",
      not v._tool_btns["PAGING"].isEnabled()
      and v._tool_btns["ZOOM"].isEnabled())
check("… the crosshair cannot be grabbed",
      v._cross_press("B", *v._seed_screen("B", pc)) is False)
add(pc + 18.0 * u)
bl = v._band_resume_draw("B")
check("… the band's edges drawn on pane B (dashed, both sides)",
      len(bl) >= 4 and all(w == 1.2 for _c, w, _xy in bl), len(bl))
check("… not on pane A", v._band_resume_draw("A") == [])
check("… and among pane B's lines", any(x in v._seed_band_lines("B")
                                        for x in bl))
# confirm (the short axis / save is not under test here)
FIN = {}
v._cpr_finish_trace = lambda pane, mm: FIN.update(pane=pane, m=mm)
v._commit_draft()
app.processEvents()
mm = FIN.get("m")
check("confirmed: the line handed on as before", mm is not None
      and mm.get("id") == 41, FIN)
p3 = np.asarray((mm or {}).get("pts3d") or [], float)
s = (p3 - pc) @ u if len(p3) else np.zeros(0)
off = (np.linalg.norm((p3 - pc) - s[:, None] * u, axis=1)
       if len(p3) else np.zeros(0))
check("… its own 3 points kept as they were",
      len(p3) > 5 and np.allclose(p3[:3], np.asarray(P3), atol=1e-6))
added = s[3:]
check("… the added stretch: points every ≤ 3 mm up to the last click",
      len(added) >= 7 and abs(added[-1] - 18.0) < 0.6
      and np.all(np.diff(s) > 0) and np.max(np.diff(s[2:])) <= 3.05,
      np.round(s, 1))
gp = np.asarray(mm.get("_cpr_gap_pts") or [], float)
gs = (gp - pc) @ u if len(gp) else np.zeros(0)
check("… a gap point where the band holds no lumen (the occlusion)",
      len(gp) >= 1 and np.all(np.abs(gs - 10.0) < 2.0), np.round(gs, 1))
ok_pts = [i for i in range(3, len(p3)) if abs(s[i] - 10.0) > 2.5]
check("… the others on the lumen centre",
      ok_pts and float(np.max(off[ok_pts])) < 0.6,
      np.round(off[ok_pts], 2))
check("… the view unlocked again",
      not v._seed_view_locked() and v._draft is None)
v._seed_lock_changed()
app.processEvents()
check("… Paging usable again", v._tool_btns["PAGING"].isEnabled())

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
