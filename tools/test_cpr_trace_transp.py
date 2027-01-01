"""CPR 「トレース透過度」 (user 2027-01-02): a slider at the right end of the
CPR row (CoronaryTreeモード's 2nd row, right of the short-axis buttons) sets
the transparency of what is drawn while a CPR line is being set — the
AutoTrack points (dots + numbers), a Shift series' line, and the
line ManualTrack / 端点の追加 draws (its points too). Steps of 5 %.

    python tools/test_cpr_trace_transp.py          (VTK viewer)
    MDV_PYGFX=1 python tools/test_cpr_trace_transp.py   (Mac viewer)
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
from multi_dicomviewer.ui.measure_style_menu import transp_to_alpha  # noqa

PYGFX = bool(os.environ.get("MDV_PYGFX"))
if not PYGFX:
    try:
        from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa
    except ImportError:
        PYGFX = True
if PYGFX:
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer  # noqa
TAG = "pygfx" if PYGFX else "VTK"

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + f"{TAG}: {name}", "" if ok else info)
    if not ok:
        fails.append(name)


H = 0.5
N = 100
vol = np.full((N, N, N), -40, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(H, H),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=H,
                   patient_basis=None, series_uid="cpr-transp-uid")
v = CTViewer()
v.resize(1500, 800)
v.show()
v.load_series(ser, "cpr-transp")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace()
v._coronary_mode = True
v._coronary_sync_ui()
app.processEvents()

# ---- the slider: right end of the CPR row ---------------------------------
sl, lab, val = v._cpr_transp_sl, v._cpr_transp_lbl, v._cpr_transp_val
row = v._cpr_wrap.layout().itemAt(0).layout()
idx = [row.indexOf(w) for w in (v._cpr_exit_btn, v._cpr_scrub, lab, sl, val)]
check("slider at the right end of the CPR row (after Exit / short-axis)",
      idx[0] >= 0 and idx[0] < idx[1] < idx[2] < idx[3] < idx[4]
      and idx[4] == row.count() - 1, idx)
check("label 「トレース透過度」, 0 %, shown with the row",
      lab.text() == t("トレース透過度") and sl.value() == 0
      and val.text() == "0 %" and v._cpr_trace_alpha() == 255
      and v._cpr_wrap.isVisible() and not sl.isHidden(),
      (lab.text(), sl.value(), val.text()))

# ---- AutoTrack points + a Shift series (spline + band) on pane B -----------
u = np.asarray(v._frame["B"][0], float)
pc = np.asarray(v._pc["B"], float)
V = v._vol                              # a contrast vessel along u in B
sx_, sy_, sz_ = (float(d) for d in v._dims)
zz, yy, xx = np.meshgrid(np.arange(V.shape[0]) * sz_,
                         np.arange(V.shape[1]) * sy_,
                         np.arange(V.shape[2]) * sx_, indexing="ij")
D = np.stack([xx, yy, zz], -1) - pc
along = D @ u
dist = np.linalg.norm(D - along[..., None] * u, axis=-1)
V[(dist < 1.6) & (np.abs(along) < 20)] = 420
v._seed_state = "placing"
v._seed_group = "LAD"
v._seed_pts, v._seed_grps = [], []
v._seed_sync()
v._seed_shift_held = lambda: True
v._seed_on_line = lambda P: None
for s in (-12.0, 0.0, 12.0):
    x, y = v._seed_screen("B", pc + s * u)
    v._seed_press("B", x, y)
app.processEvents()
check("three AutoTrack points in one Shift series, its line drawn",
      len(v._seed_pts) == 3 and len(v._seed_band_lines("B")) >= 1,
      (len(v._seed_pts), len(v._seed_band_lines("B"))))

SEEN = []
if PYGFX:
    from PyQt6.QtGui import QImage, QPainter
    from multi_dicomviewer.viewers import ct_viewer_pygfx as G
    _orig = G._Overlay._paint_coro_seeds_at

    def _spy(self, p, key, pts, bands):
        SEEN.append((round(p.opacity(), 3), len(pts), len(bands)))
        return _orig(self, p, key, pts, bands)
    G._Overlay._paint_coro_seeds_at = _spy


def seed_opacities():
    """The opacities the AutoTrack marks are drawn with on pane B."""
    if PYGFX:
        SEEN.clear()
        img = QImage(400, 300, QImage.Format.Format_ARGB32)
        p = QPainter(img)
        v._overlay["B"]._paint_coro_seeds(p, "B")
        p.end()
        return {o for o, _n, _b in SEEN}, (SEEN[0][1:] if SEEN else None)
    v._draw_coro_seeds(render=False)
    ops, n_pts, n_lines = set(), 0, 0
    for a in v.pane["B"].seed_marks:
        if hasattr(a, "GetTextProperty"):
            ops.add(round(a.GetTextProperty().GetOpacity(), 3))
            n_pts += 1
        else:
            ops.add(round(a.GetProperty().GetOpacity(), 3))
            n_lines += 1
    return ops, (n_pts, n_lines)


ops, info = seed_opacities()
check("the marks opaque at 0 %", ops == {1.0}, (ops, info))
sl.setValue(43)                                # → 45 (steps of 5)
app.processEvents()
want = round(transp_to_alpha(45) / 255.0, 3)
ops, info = seed_opacities()
check("slider 43 → 45 %: value label, the stored value",
      v._cpr_trace_transp() == 45 and val.text() == "45 %",
      (v._cpr_trace_transp(), val.text()))
check("… the AutoTrack points (dots + numbers) and the series' line at "
      "45 %", ops == {want} and info and info[0] >= 3, (ops, info))

# ---- the ManualTrack line being drawn (the draft) + its points -------------
v._seed_state = None
v._seed_pts, v._seed_grps = [], []
p3 = [pc + s * u for s in (-10.0, 0.0, 10.0)]
v._draft = {"type": "polyline", "pane": "B",
            "pts": [v._world3d_to_out("B", P) for P in p3], "pts3d": p3}
v._redraw_meas("B")
app.processEvents()
if not PYGFX:
    pb = v.pane["B"]
    sc = pb.meas_draft_mapper.GetInput().GetCellData().GetScalars()
    seen = ([sc.GetNumberOfComponents(),
             int(sc.GetComponent(0, sc.GetNumberOfComponents() - 1))]
            if sc is not None and sc.GetNumberOfTuples() else [])
    n_dp = pb.meas_draft_pts_mapper.GetInput().GetNumberOfPoints()
    op = round(pb.meas_draft_pts_actor.GetProperty().GetOpacity(), 3)
    check("the ManualTrack line (draft) at 45 % (RGBA cells)",
          seen == [4, transp_to_alpha(45)], seen)
    check("… its 3 points at 45 % (their own actor)",
          n_dp == 3 and op == want, (n_dp, op))
    v._coronary_mode = False                  # outside CoronaryTreeモード
    v._redraw_meas("B")
    sc = pb.meas_draft_mapper.GetInput().GetCellData().GetScalars()
    op = round(pb.meas_draft_pts_actor.GetProperty().GetOpacity(), 3)
    check("outside CoronaryTreeモード a draft stays opaque",
          sc is not None and sc.GetNumberOfComponents() == 3 and op == 1.0,
          (sc.GetNumberOfComponents() if sc is not None else None, op))
    v._coronary_mode = True
else:
    src = open(os.path.join(ROOT, "multi_dicomviewer", "viewers",
                            "ct_viewer_pygfx.py"), encoding="utf-8").read()
    check("the ManualTrack line (draft) and its points: pen / dots at the "
          "transparency (source)",
          "QColor(244, 208, 63, _da)" in src
          and "QColor(255, 217, 0, _da)" in src)
v._draft = None

# ---- back to 0 % ------------------------------------------------------------
v._seed_state = "placing"
v._seed_pts, v._seed_grps = [], []
for s in (-12.0, 12.0):
    x, y = v._seed_screen("B", pc + s * u)
    v._seed_press("B", x, y)
sl.setValue(0)
app.processEvents()
ops, info = seed_opacities()
check("slider back to 0 % → opaque again",
      v._cpr_trace_transp() == 0 and val.text() == "0 %" and ops == {1.0},
      (v._cpr_trace_transp(), ops))
v.close()

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
