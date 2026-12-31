# -*- coding: utf-8 -*-
"""端点の追加(Auto)'s AutoTrack draws no step (user 2026-12-31: 各点の状況の
表示は不要 — it runs, without redrawing the image, to where it stops, and
only that is shown):

* _cpr_autotrack with _cpr_at_quiet: no step view (_cpr_autotrack_view /
  the live short-axis look never drawn), no 「AutoTrack描画停止・計算継続」
  box; it still runs to its end, and pane B ends centred on the distal
  point (the stop shown);
* the usual run (not quiet) still draws its steps.

Real VTK CTViewer (else pygfx) on a synthetic curved vessel; dialogs mocked.

    python tools/test_cpr_autotrack_quiet.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import autotrack_progress as atp  # noqa: E402
try:
    from multi_dicomviewer.viewers import ct_viewer as ctv
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# a straight then curving vessel (380 HU, r 1.5 mm) in -80 HU
sx, sy, sz = 0.4, 0.4, 0.5
nz, ny, nx = 160, 200, 200
z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
X, Y, Z = x * sx, y * sy, z * sz
vol = np.full((nz, ny, nx), -80.0, np.float32)
cen = [(10 + s_, 40, 30) for s_ in np.arange(0, 30, 0.2)]
cen += [(40 + 15 * np.sin(a), 40 + 15 * (1 - np.cos(a)), 30 + 6 * a)
        for a in np.arange(0, 2.0, 0.2 / 15)]
for c in cen:
    r = 1.5
    sl = (slice(int((c[2] - r - 1) / sz), int((c[2] + r + 1) / sz) + 1),
          slice(int((c[1] - r - 1) / sy), int((c[1] + r + 1) / sy) + 1),
          slice(int((c[0] - r - 1) / sx), int((c[0] + r + 1) / sx) + 1))
    msk = ((X[sl] - c[0]) ** 2 + (Y[sl] - c[1]) ** 2
           + (Z[sl] - c[2]) ** 2 <= r * r)
    vol[sl][msk] = 380
vol += np.random.default_rng(0).normal(0, 25, vol.shape).astype(np.float32)
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(0.4, 0.4), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=0.5, patient_basis=None,
                   series_uid="quiet-uid")
ctv.CTViewer._AUTOTRACK_STEP_S = 0.0
v = ctv.CTViewer()
v.resize(1400, 800)
v.load_series(ser, "quiet")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
P3 = [[15.0, 40, 30], [22.0, 40, 30]]


def add_line(lid):
    pts = [tuple(map(float, v._world3d_to_out("B", np.array(q)))) for q in P3]
    v._measures["B"].append({"id": lid, "type": "polyline", "pts": pts,
                             "pts3d": [list(q) for q in P3],
                             "color": "#ffff00"})
    return len(v._measures["B"]) - 1


def mi_of(lid):
    return next(i for i, q in enumerate(v._measures["B"])
                if q.get("id") == lid)


views, looks, boxes = [], [], []
_view0 = v._cpr_autotrack_view


def _view_rec(*a, **k):
    views.append(1)
    looks.append(getattr(v, "_cpr_at_look", None) is not None)
    return _view0(*a, **k)


_enter0 = atp.AutoTrackProgress.__enter__


def _enter_rec(self):
    out = _enter0(self)
    boxes.append(self._draw_chk is not None)
    return out


atp.AutoTrackProgress.__enter__ = _enter_rec
v._cpr_autotrack_view = _view_rec


def run(lid, quiet):
    views.clear()
    looks.clear()
    boxes.clear()
    if v._cpr is not None:
        v._exit_cpr(keep_view=True)
    mi = add_line(lid)
    v._enter_cpr("B", mi)
    app.processEvents()
    v._cpr_at_quiet = quiet
    try:
        out = v._cpr_autotrack("B", mi_of(lid))
    finally:
        v._cpr_at_quiet = False
    app.processEvents()
    tip = np.asarray(v._measures["B"][mi_of(lid)]["pts3d"][-1], float)
    return out, tip


out, tip = run(81, True)
check("quiet (端点の追加 Auto): no step drawn on the way",
      not views and not any(looks), (len(views), looks))
check("quiet: no 「AutoTrack描画停止・計算継続」 box (nothing to stop drawing)",
      bool(boxes) and not any(boxes), boxes)
check("quiet: it still runs to the vessel's end",
      out is not None and out["trunk_mm"] > 20, out and out["trunk_mm"])
check("quiet: the stop shown — pane B centred on the distal point",
      np.linalg.norm(v._pc["B"] - tip) < 1e-6, (v._pc["B"], tip))
check("quiet: the flag is put back after the run",
      not getattr(v, "_cpr_at_quiet", False))

out2, tip2 = run(82, False)
check("the usual run (not quiet) still draws its steps", len(views) > 0
      and bool(boxes) and all(boxes), (len(views), boxes))
check("… and reaches as far", out2 is not None
      and abs(out2["trunk_mm"] - out["trunk_mm"]) < 1.0,
      (out2 and out2["trunk_mm"], out["trunk_mm"]))

v._cpr_autotrack_view = _view0
atp.AutoTrackProgress.__enter__ = _enter0
v.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
