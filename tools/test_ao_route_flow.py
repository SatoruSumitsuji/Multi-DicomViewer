# -*- coding: utf-8 -*-
"""AoRoute点 flow + CoronaryTreeモード 軽量化 (user 2026-12-03).

AoRoute点: once set (green + / button green), the cursor over the green +
says how to move it (the button first); the button pressed → red, the +
hidden, no dialog. Set like the MV-AoV point (user 2026-12-11): a click on
the image does NOT set it any more — the centreline crossing is put on the
aortic root and the red 「AortaRoute」 pressed → set at the crossing, the +
back, the button green again.

軽量化: a refresh paints each pane ONCE (it painted the Coronary Tree panes
2-3×: the reslice, the traces, the AoRoute +); the tree overlay / its
dashes are built from numpy (same dashes as before); the line pick on a
click maps the lines in one go (same pick as before).
Real VTK CTViewer, made-up volume, fake HOME, no dialogs.

    python tools/test_ao_route_flow.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox, QToolTip  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
infos = []
QMessageBox.information = staticmethod(lambda *a, **k: infos.append(a))
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.exec = lambda self, *a, **k: 0   # no real window (LMend 12-15)
tips = []
QToolTip.showText = staticmethod(lambda *a, **k: tips.append(a[1]))
import multi_dicomviewer.core.bg_precompute as BG  # noqa: E402


class _PC:
    def submit(self, *a):
        pass


BG.get_precompute = lambda: _PC()
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# ---- the dashes: the same as the old point-by-point builder -------------
def old_dashes(segments, colors):
    out = []
    for (p0, p1), rgb in zip(segments, colors):
        a = np.asarray(p0, float)
        b = np.asarray(p1, float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            continue
        d = (b - a) / L
        dash = max(0.4, L / 44.0)
        s = 0.0
        while s < L:
            e = min(s + dash, L)
            out.append((*(a + d * s), *(a + d * e), *ctv._rgba(rgb)))
            s = e + dash
    out = np.asarray(out, float).reshape(-1, 8)
    # (float drift made a last dash of ~0 length — not drawn, not kept now)
    return out[np.hypot(out[:, 2] - out[:, 0], out[:, 3] - out[:, 1]) > 1e-9]


rng = np.random.default_rng(3)
segs = [(tuple(rng.uniform(-50, 50, 2)), tuple(rng.uniform(-50, 50, 2)))
        for _ in range(300)]
segs += [((1.0, 1.0), (1.0, 1.0)), ((0.0, 0.0), (0.3, 0.0)),
         ((0.0, 0.0), (17.6, 0.0))]               # zero / short / exact
cols = [(int(c[0]), int(c[1]), int(c[2]), 90)
        for c in rng.integers(0, 255, (len(segs), 3))]
ref = old_dashes(segs, cols)
pd = ctv._colored_dashed_rgba_pd(segs, cols)
from vtkmodules.util.numpy_support import vtk_to_numpy  # noqa: E402
P = vtk_to_numpy(pd.GetPoints().GetData())[:, :2].reshape(-1, 4)
C = vtk_to_numpy(pd.GetCellData().GetScalars())
new = np.hstack([P, C]).astype(float)
check("dashes: the same count as before", len(new) == len(ref),
      (len(new), len(ref)))
check("dashes: the same ends and colours",
      len(new) == len(ref) and np.allclose(new, ref, atol=1e-6))
check("dashes: 2-point cells", pd.GetNumberOfLines() == len(ref))
pd3 = ctv._colored_dashed_pd(segs, [c[:3] for c in cols])
check("dashes (RGB): same count, 3 components",
      pd3.GetNumberOfLines() == len(ref)
      and pd3.GetCellData().GetScalars().GetNumberOfComponents() == 3)
# any VTK build (user 2026-12-03: VTK 9.6.1 lacked the private
# numpy_support._vtk_np → every Epi click failed): public API only, and the
# point-by-point fallback gives the same cells
src = (ROOT / "multi_dicomviewer" / "viewers" / "ct_viewer.py").read_text(
    encoding="utf-8")
check("no private numpy_support API (_vtk_np)", "_vtk_np" not in src)
sg = np.asarray([[[0, 0], [3, 4]], [[1, 1], [2, 5]]], float)
cl = np.asarray([[10, 20, 30, 40], [50, 60, 70, 80]], np.uint8)
fa, sl = ctv._segs_pd_fast(sg, cl, 0.6), ctv._segs_pd_slow(sg, cl, 0.6)
check("fast and fallback builders give the same polydata",
      np.allclose(vtk_to_numpy(fa.GetPoints().GetData()),
                  vtk_to_numpy(sl.GetPoints().GetData()))
      and np.array_equal(vtk_to_numpy(fa.GetCellData().GetScalars()),
                         vtk_to_numpy(sl.GetCellData().GetScalars()))
      and fa.GetNumberOfLines() == sl.GetNumberOfLines() == 2)
_fast0 = ctv._segs_pd_fast


def _broken(*a, **k):
    raise AttributeError("no _vtk_np in this VTK")


ctv._segs_pd_fast = _broken
pdb = ctv._colored_dashed_pd([((0, 0), (5, 0)), ((0, 1), (0, 9))],
                             [(46, 139, 87)] * 2)
ctv._segs_pd_fast = _fast0
check("fast path failing (another VTK): the dashes still drawn",
      pdb.GetNumberOfLines() > 0
      and pdb.GetCellData().GetScalars().GetNumberOfComponents() == 3)
check("no lines (empty arrays): an empty polydata, no error",
      ctv._segs_pd_np(np.zeros((0, 2, 2)), np.zeros((0, 4), np.uint8),
                      0.6).GetNumberOfPoints() == 0)
check("dashes: none → an empty polydata",
      ctv._colored_dashed_rgba_pd([], []).GetNumberOfPoints() == 0)

# ---- a CT viewer in CoronaryTreeモード --------------------------------------
n = 160
vol = (rng.integers(-100, 300, (n, n, n))).astype(np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="ao-flow-uid")
v = ctv.CTViewer()
v.resize(1400, 800)
v.load_series(ser, "ao")
v._set_mode("3D")
v.show()
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: None
c0 = np.asarray(v._pc["B"], float)
spec = []
for i in range(12):
    tt = np.linspace(0, 1, 100)
    pts = np.stack([c0[0] + 20 * np.cos(tt * 3 + i),
                    c0[1] + 20 * np.sin(tt * 3 + i),
                    c0[2] - 10 + 20 * tt], 1)
    spec.append({"vid": f"v{i}", "name": f"{i:02d}", "points": pts.tolist(),
                 "root": "LAD", "role": "branch", "color": "#ffaa00",
                 "selected": i == 3})
v._coronary_mode = True
v.set_coronary_overlay(spec)
app.processEvents()

cnt = {"A": 0, "B": 0}
for k in ("A", "B"):
    p = v.pane[k]
    orig = p.render

    def wrap(_o=orig, _k=k):
        cnt[_k] += 1
        return _o()
    p.render = wrap
v._coro_ao_set(c0)                               # AoRoute点 set
app.processEvents()
cnt.update(A=0, B=0)
v._refresh()
check("refresh: each pane painted once (tree + AoRoute + shown)",
      cnt == {"A": 1, "B": 1}, cnt)
t0 = time.perf_counter()
for _ in range(5):
    v._redraw_coronary("B")
dt = (time.perf_counter() - t0) / 5
check("tree overlay: built fast (< 25 ms for 12 lines × 100 points)",
      dt < 0.025, f"{dt*1000:.1f} ms")
check("tree overlay: solid + dashed + selected cells built",
      v.pane["B"].coro_mapper.GetInput().GetNumberOfLines() > 0
      and v.pane["B"].coro_sel_mappers[0].GetInput().GetNumberOfLines() > 0)


# the pick: the same vessel as a point-by-point check
def brute_pick(which, sx, sy, tol=6.0):
    best, bv = tol, None
    for ves in spec:
        scr = [v._world_to_qt(which, *v._world3d_to_out(which, np.asarray(
            q, float))) for q in ves["points"]]
        for i in range(len(scr) - 1):
            d = ctv._seg_dist(sx, sy, scr[i], scr[i + 1])
            if d < best:
                best, bv = d, ves["vid"]
    return bv


ok_all, tried, hits = True, 0, 0
for ves in spec[:6]:
    for q in ves["points"][::17]:
        sx, sy = v._world_to_qt("B", *v._world3d_to_out(
            "B", np.asarray(q, float)))
        for dx, dy in ((0, 0), (3, -2), (9, 9)):
            a = v._coronary_pick("B", sx + dx, sy + dy)
            b = brute_pick("B", sx + dx, sy + dy)
            tried += 1
            hits += a is not None
            ok_all &= a == b
check("pick: the same line as before (on / near / off a line)",
      ok_all and hits > 0, (tried, hits))

# ---- AoRoute点 flow ---------------------------------------------------------
btn = v._coro_ao_btn2
mk = v._coro_ao_mark_pt("B")
check("set: the green + shown, the button green 「AortaRoute」",
      mk is not None and v.pane["B"].ao_mark.GetVisibility()
      and btn.text() == t("AortaRoute") and "2e8b57" in btn.styleSheet()
      and not btn.isChecked())
sx, sy = v._world_to_qt("B", *mk)
tips.clear()
v._coro_ao_hover("B", sx + 40, sy + 40)
check("hover: away from the + → nothing", tips == [])
v._coro_ao_hover("B", sx + 3, sy - 2)
msg = t("AoRoute点の位置を変更するには、AortaRouteボタンをクリックして赤に"
        "し、センターライン交点を大動脈基部に合わせてから、もう一度ボタンを"
        "押してください。")
check("hover: over the + → how to move it", tips == [msg], tips)
v._coro_ao_hover("B", sx + 4, sy - 1)
check("hover: shown once per visit", len(tips) == 1)
v._coro_ao_hover("B", sx + 60, sy)
v._coro_ao_hover("B", sx, sy)
check("hover: again after leaving", len(tips) == 2)
infos.clear()
v._coro_ao_btn_clicked()                         # → red, + hidden
app.processEvents()
check("button: red (checked, waiting)",
      btn.isChecked() and v._coro_ao_pick)
check("button: the green + hidden",
      v._coro_ao_mark_pt("B") is None
      and not v.pane["B"].ao_mark.GetVisibility())
check("button: no dialog (a change, the hint only)", infos == [], infos)
tips.clear()
v._coro_ao_hover("B", sx, sy)
check("hover: no hint while it is hidden", tips == [])
qx, qy = v._world_to_qt("B", *v._world3d_to_out("B", c0 + [8.0, 0, 0]))
used = v._coro_ao_pick_click("B", qx, qy)
app.processEvents()
check("click on the image: NOT used, nothing set (still red)",
      not used and v._coro_ao_pick and np.allclose(v._coro_ao_root(), c0))
v._center = c0 + [8.0, 0, 0]                     # the crossing moved there
v._coro_ao_btn_clicked()                         # the red button pressed
app.processEvents()
P = v._coro_ao_root()
check("red button: set at the centreline crossing", P is not None
      and np.linalg.norm(P - (c0 + [8.0, 0, 0])) < 1e-6, P)
check("… the + back, the button green (not red)",
      v.pane["B"].ao_mark.GetVisibility() and not btn.isChecked()
      and "2e8b57" in btn.styleSheet() and not v._coro_ao_pick)
v._coro_ao_local = None
v._coro_ao_sync_btn()
infos.clear()
v._coro_ao_require()
check("not set yet: the first ask still explains with a dialog",
      len(infos) == 1)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
