# -*- coding: utf-8 -*-
"""A crossing dot on the LEFT short axis → its plane on the right (user
2026-12-24: the Epi line is corrected on the right; the left's dots are not
always edit points, so a click on one shows the plane that holds it). No
point is made anywhere.

Both CT viewers (VTK; pygfx where installed — the Mac venv), real pointer
events on the left pane:
- the Epi trace (left short axis at the level): a dot of another plane → the
  right shows that plane (the dot lies on it, on its wall), the level stays,
  no point added, no draft;
- a click away from the dots is not taken by it;
- SAX: the same from the SAX pane; Ctrl+Z → the plane before.

    python tools/test_lv_dot_plane.py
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
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core import lv_epi_template as et  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


for _n in ("question", "information", "warning"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
QMenu.exec = lambda self, *a, **k: None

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
V_POINT = V_APEX + 75.0 * V_DIR


def screen(v, pane, Q):
    wx, wy = v._world3d_to_out(pane, np.asarray(Q, float))
    if hasattr(v, "_world_to_screen"):
        return v._world_to_screen(pane, wx, wy)
    return v._world_to_qt(pane, wx, wy)


def press(v, pane, x, y):
    """A real left click (press + release) at (x, y) on *pane*."""
    if hasattr(v, "_world_to_screen"):                   # pygfx
        v._on_down(pane, {"button": 1, "x": x, "y": y, "modifiers": ()})
        v._on_up(pane, {"button": 1, "x": x, "y": y, "modifiers": ()})
    else:                                                # VTK
        from PyQt6.QtCore import QEvent, QPointF, Qt as _Qt
        from PyQt6.QtGui import QMouseEvent
        cv = v.pane[pane].canvas
        b = _Qt.MouseButton.LeftButton
        for kind, btns in ((QEvent.Type.MouseButtonPress, b),
                           (QEvent.Type.MouseButtonRelease,
                            _Qt.MouseButton.NoButton)):
            e = QMouseEvent(kind, QPointF(x, y), cv.mapToGlobal(QPointF(x, y)),
                            b, btns, _Qt.KeyboardModifier.NoModifier)
            (cv.mousePressEvent if kind == QEvent.Type.MouseButtonPress
             else cv.mouseReleaseEvent)(e)
    app.processEvents()


def npts(m):
    return sum(len(np.asarray(v_).reshape(-1, 3)) for v_ in m.epi_planes.values())


def clear_hi(v, pane):
    """The left's green dot cleared (VTK) before a click: what is drawn
    after it comes from the click."""
    if hasattr(v.pane[pane], "lv_hi_mapper"):
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        v.pane[pane].lv_hi_mapper.SetInputData(vtkPolyData())


def left_green(v, tag, pane, Q, where):
    """(user 2026-12-30) the clicked dot on the left is drawn green and big
    as the right's selected point: the selection names that dot's wall and
    the left draws exactly that crossing green."""
    m = v._lv["model"]
    mu_q = v._lv_mu_of(Q)
    sm = v._lv_dot_sel_mu()
    check(f"{tag}: {where} — the selection names the clicked dot's wall",
          sm is not None and min(abs(sm[1] - mu_q), 360 - abs(sm[1] - mu_q))
          < 1e-6, (sm, mu_q))
    kinds = [sm[0]] if sm else ["epi"]
    along0 = float(v._lv["sax"] if v._lv_sax_active() else v._lv["tl"])
    pts = m.short_axis_border_pts(along0, kinds[0], all_walls=True)
    gi = v._lv_cross_pick(pts, sm[1] if sm else None)
    check(f"{tag}: {where} — …that crossing is the one picked",
          gi >= 0 and np.allclose(pts[gi], Q), gi)
    x, y = screen(v, pane, Q)
    if hasattr(v.pane[pane], "lv_hi_mapper"):                # VTK
        # (no _redraw_lv here — user 2026-12-31: the click itself must
        # redraw the left's dots; the green came only with the next redraw)
        hi = v.pane[pane].lv_hi_mapper.GetInput()
        n = hi.GetNumberOfPoints()
        ok = n >= 1
        if ok:
            q = v._world3d_to_out(pane, np.asarray(Q, float))
            b = hi.GetBounds()
            ok = (b[0] - 1 <= q[0] <= b[1] + 1 and b[2] - 1 <= q[1] <= b[3] + 1)
        check(f"{tag}: {where} — …drawn green (2×) on the left", ok, n)
    else:                                                    # pygfx overlay
        from PyQt6.QtWidgets import QApplication as _QA
        ov = v._overlay[pane]

        def greens():
            ov.update()
            _QA.processEvents()
            img = ov.grab().toImage()
            dpr = img.devicePixelRatio() or 1.0
            n = 0
            for dx in range(-5, 6):
                for dy in range(-5, 6):
                    c = img.pixelColor(int((x + dx) * dpr),
                                       int((y + dy) * dpr))
                    if c.green() > 180 and c.red() < 120 and c.blue() < 120:
                        n += 1
            return n
        g1 = greens()
        keep = v._lv_dot_sel
        v._lv_dot_sel = None                 # (the Epi line itself is green)
        g0 = greens()
        v._lv_dot_sel = keep
        check(f"{tag}: {where} — …drawn green (2×) on the left",
              g1 - g0 >= 40, (g1, g0))


def other_dot(v, pane, along0, kinds):
    """A crossing dot on the left whose plane is not the current one:
    (screen x, y, plane index, side, Q)."""
    m = v._lv["model"]
    ax = m.axis
    angs = m.plane_angles()
    cur = v._lv["plane_idx"] % len(angs)
    for k in kinds:
        pts = m.short_axis_border_pts(along0, k, all_walls=True)
        for Q in pts if pts is not None else []:
            d = np.asarray(Q, float) - ax.apex
            for i in range(len(angs)):
                if i == cur:
                    continue
                md = np.asarray(ax.meridian_dir(angs[i]), float)
                nrm = np.cross(np.asarray(ax.axis, float), md)
                if abs(float(d @ nrm)) < 1.0 and abs(float(d @ md)) > 5.0:
                    x, y = screen(v, pane, Q)
                    return x, y, i, (1 if float(d @ md) > 0 else -1), Q
    return None


def run(cls, tag):
    vol = np.full(SHAPE, -100.0, np.float32)
    s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(1.0, 1.0),
                     cine_fps=None, window=800.0, level=200.0, slice_mm=1.0,
                     patient_basis=None, series_uid="1.2.3.dot")
    v = cls()
    v.resize(1200, 700)
    v.show()
    v.load_series(s, "1.2.3.dot")
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    v._lv_set_mvaov(V_POINT.copy(), apex=V_APEX.copy(), extra={"manual": True})
    ax_dir, r0 = v._lv_long_axis_from_apex(V_APEX)
    m0 = LVModel(n_planes=6)
    m0.set_axis_from_frame(V_APEX, ax_dir, r0, which="epi")
    m0.set_apex_point("epi", V_APEX)
    a = m0.epi_axis
    for i, phi in enumerate(m0.plane_angles()):
        poly = et.plane_border(V_APEX, a.axis, a.radial0, V_POINT, phi,
                               {1: (45.0, 26.0 + i), -1: (42.0, 22.0 + i)})
        m0.set_long_axis_contour(phi, poly, which="epi")
    m0.epi_tent = True
    v._lvv_prompt = lambda *_a, **_k: None
    v._lv_apply_model(m0, sax=False)
    del v._lvv_prompt
    app.processEvents()
    lv = v._lv
    m = lv["model"]
    check(f"{tag}: the Epi trace with its left short axis",
          lv.get("pass") == "epi" and v._lv_tl_active()
          and not v._lv_sax_active(), f"tl={lv.get('tl')}")
    sp = lv["tl_pane"]
    lv["tl"] = 40.0
    v._lv_tl_reslice()
    app.processEvents()
    hit = other_dot(v, sp, 40.0, ["epi"])
    check(f"{tag}: a crossing dot of another plane on the left", hit is not None)
    if hit is None:
        v.close()
        return
    x, y, i, side, Q = hit
    n0, cur0 = npts(m), lv["plane_idx"] % 6
    clear_hi(v, sp)
    press(v, sp, x, y)
    check(f"{tag}: Epi trace — the click → the right shows that dot's plane, "
          "the level stays, no point made",
          lv["plane_idx"] % 6 == i and abs(float(lv["tl"]) - 40.0) < 1e-6
          and npts(m) == n0 and v._draft is None and v._lv_tl_active(),
          f"plane {cur0} → {lv['plane_idx'] % 6} (want {i}), points {n0} → "
          f"{npts(m)}")
    check(f"{tag}: the hit names the wall too (side)",
          v._lv_dot_planes(sp, *screen(v, sp, Q)) == (i, side))
    left_green(v, tag, sp, Q, "Epi trace's left")
    xs = [x + dx for dx in (-14.0, 14.0)]
    check(f"{tag}: Epi trace's left — still 10 px (14 px off: only when "
          "another dot is that near)",
          all(v._lv_dot_hit(sp, xx, y) is None
              or float(np.hypot(*(np.asarray(screen(v, sp, v._lv_dot_hit(
                  sp, xx, y)[3])) - (xx, y)))) <= 10.0 for xx in xs))
    # away from every dot (the pane corner) → not taken by it
    check(f"{tag}: a click away from the dots → not a dot",
          v._lv_dot_press(sp, 6.0, 6.0) is False
          and v._lv_dot_planes(lv["pane"], x, y) is None)
    # SAX
    v._lv_sax_btn.click()
    app.processEvents()
    check(f"{tag}: SAX entered", v._lv_sax_active(), f"sax={lv.get('sax')}")
    if not v._lv_sax_active():
        v.close()
        return
    sa = lv["sax_pane"]
    # (user 2026-12-27) the axis crossing on the left short axis: no apex
    # dot (it read as the selected edit point) — the Apex / MV-AoV "+"
    # (no "#id" label) marks it; the right keeps its apex dot
    if hasattr(v.pane[sa], "lv_apex_mapper"):                # VTK
        v._redraw_lv(sa)
        v._redraw_lv(lv["pane"])
        n_l = v.pane[sa].lv_apex_mapper.GetInput().GetNumberOfPoints()
        n_r = v.pane[lv["pane"]].lv_apex_mapper.GetInput() \
            .GetNumberOfPoints()
        check(f"{tag}: SAX — no apex dot on the left (the right keeps it)",
              n_l == 0 and n_r == 1, (n_l, n_r))
    mod = sys.modules[type(v).__module__]
    pm = [mm for mm in v._measures[sa] if mm.get("type") == "point"
          and (mm.get("_lv_apex") or mm.get("_lv_valve") == "mitral")]
    c = v._world3d_to_out(sa, m.axis.apex + float(lv["sax"]) * m.axis.axis)
    # (pygfx draws the common apex as its own dot, not a point measure)
    check(f"{tag}: SAX — the Apex / MV-AoV point's + at the axis crossing, "
          "no #id label",
          any(mm.get("_lv_valve") == "mitral" for mm in pm)
          and len(pm) == (2 if hasattr(v.pane[sa], "lv_apex_mapper") else 1)
          and all(not mm.get("hidden") and mod._internal_marker(mm)
                  and np.hypot(mm["pts"][0][0] - c[0],
                               mm["pts"][0][1] - c[1]) < 0.01 for mm in pm),
          [(mm.get("color"), mm["pts"][0]) for mm in pm])
    hit = other_dot(v, sa, float(lv["sax"]), list(v._lv_sax_borders()))
    check(f"{tag}: SAX — a crossing dot of another plane", hit is not None)
    if hit is not None:
        x, y, i, side, Q = hit
        n0, cur0 = npts(m), lv["plane_idx"] % 6
        sax0 = float(lv["sax"])
        # (user 2026-12-27) caught 1.5× as far in SAX: 15 px, not 10
        check(f"{tag}: SAX — caught 14 px from the dot (1.5 × 10 px)",
              v._lv_dot_planes(sa, x + 14.0, y) is not None
              or v._lv_dot_planes(sa, x - 14.0, y) is not None)
        check(f"{tag}: SAX — the catch radius 15 px (the Epi trace 10 px)",
              v._LV_DOT_HIT_SAX_PX == 15.0 and v._LV_DOT_HIT_PX == 10.0)
        clear_hi(v, sa)
        press(v, sa, x, y)
        check(f"{tag}: SAX — the click → that dot's plane on the right, the "
              "level stays, no point made",
              lv["plane_idx"] % 6 == i and abs(float(lv["sax"]) - sax0) < 1e-6
              and npts(m) == n0,
              f"plane {cur0} → {lv['plane_idx'] % 6} (want {i})")
        # (user 2026-12-25) the right's point nearest the dot → selected,
        # drawn green
        rp = lv["pane"]
        sel = getattr(v, "_lv_dot_sel", None)
        kind = sel["tag"][1] if sel else None
        ms = [mm for mm in v._measures[rp]
              if mm.get("_lv") == (i, kind) and not mm.get("hidden")]
        q = v._world3d_to_out(rp, np.asarray(Q, float))
        ok = False
        if sel and ms:
            hs = v._handles(ms[0])
            dd = [float(np.hypot(h[0] - q[0], h[1] - q[1])) for h in hs]
            ok = (sel["key"] == rp and sel["tag"][0] == i
                  and v._lv_dot_sel_vi(rp, ms[0]) == int(np.argmin(dd)))
        check(f"{tag}: SAX — the right's point nearest the dot is selected",
              ok, sel)
        left_green(v, tag, sa, Q, "SAX left")
        if hasattr(v.pane[rp], "meas_pts_edit_mapper"):        # VTK
            npg = v.pane[rp].meas_pts_edit_mapper.GetInput() \
                .GetNumberOfPoints()
            check(f"{tag}: SAX — …drawn green (the edit-point dot)",
                  npg == 1, npg)
        if ms:
            v._lv_dot_sel_follow(rp, ms[0], 0)
            check(f"{tag}: SAX — a grabbed point takes the selection",
                  v._lv_dot_sel_vi(rp, ms[0]) == 0)
        v._undo_last()
        app.processEvents()
        check(f"{tag}: SAX — Ctrl+Z → the plane before",
              lv["plane_idx"] % 6 == cur0, f"{lv['plane_idx'] % 6}")
        check(f"{tag}: SAX — …no green on the other plane's line",
              all(v._lv_dot_sel_vi(rp, mm) == -1 for mm in v._measures[rp]
                  if not mm.get("hidden")))
    v.close()


for cls, tag in ((VtkViewer, "VTK"), (GfxViewer, "pygfx")):
    if cls is None:
        print(f"SKIP {tag}: not installed here")
        continue
    run(cls, tag)

# both viewers hand a left-pane press to it (after the SAX line grab)
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8")
    check(f"{f}: the press goes to _lv_dot_press; the selected point is "
          f"drawn green and follows a grabbed point",
          "_lv_dot_press(" in s and "_lv_dot_sel_vi(key, m)" in s
          and "self._lv_dot_sel_follow(" in s)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
