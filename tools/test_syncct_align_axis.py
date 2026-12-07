# -*- coding: utf-8 -*-
"""SyncCT 位置合わせ on the MV-AoV point / the Apex point (user 2026-12-07):
each CT's right pane becomes the long axis with ITS Apex→MV-AoV line
vertical and its left pane the short axis ⟂ that line through the chosen
point; paging then runs straight along that line.

- mm: the same mm from the reference plane on both — aligned on the Apex,
  the left MV-AoV plane puts the right OFF its MV-AoV plane (by the length
  difference).
- 按分: Apex plane ↔ Apex plane and MV-AoV plane ↔ MV-AoV plane.

Before, the alignment only centred the point (the obliquely cut short axis
and the Epi long axis stayed), so mm and 按分 both looked shifted.

Two real CT viewers (VTK; the pygfx viewer too where pygfx is installed —
the Mac test venv), synthetic volumes, no dialog.

    python tools/test_syncct_align_axis.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core import lv_level  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_axis import LVAxis  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import sync_view as sv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as VtkViewer
except Exception:                                        # noqa: BLE001
    VtkViewer = None
try:
    import pygfx  # noqa: F401
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as GfxViewer
except Exception:                                        # noqa: BLE001
    GfxViewer = None


def mk(cls, uid, shape, px, sl):
    vol = np.full(shape, -100.0, np.float32)
    s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(px, px),
                     cine_fps=None, window=800.0, level=200.0, slice_mm=sl,
                     patient_basis=None, series_uid=uid)
    v = cls()
    v.resize(1200, 700)
    v.show()
    v.load_series(s, uid)
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    return v


def unit(x):
    x = np.asarray(x, float)
    return x / np.linalg.norm(x)


def A_(v):
    return np.asarray(v._lv_apex, float)


def M_(v):
    return np.asarray(v._lv_valves["mitral"][0], float)


def oblique(v, tilt_deg):
    """An obliquely cut short axis / long axis (the user's views before the
    alignment), centred off the points."""
    ax = unit(M_(v) - A_(v))
    e1 = unit(np.cross(ax, [0.0, 1.0, 0.0]))
    t = np.radians(tilt_deg)
    n = unit(np.cos(t) * ax + np.sin(t) * e1)
    u = unit(np.cross([0.0, 1.0, 0.0], n))
    w = np.cross(n, u)
    v._frame["A"] = (u, w, n)
    v._frame["B"] = (u, -n, w)
    c = 0.5 * (A_(v) + M_(v)) + np.array([2.0, -1.0, 0.5])
    v._center = c.copy()
    v._pc = {"A": c.copy(), "B": c.copy()}
    v._refresh()


def off(v, P):
    """Signed distance (mm) of point *P* from the left (short-axis) plane,
    + = P lies on the base side."""
    n = unit(v._frame["A"][2])
    if float(n @ (M_(v) - A_(v))) < 0:
        n = -n
    return float((np.asarray(P, float) - np.asarray(v._pc["A"], float)) @ n)


def line_dist(v):
    """Distance (mm) of the centre from the Apex→MV-AoV line."""
    ax = unit(M_(v) - A_(v))
    d = np.asarray(v._center, float) - A_(v)
    return float(np.linalg.norm(d - (d @ ax) * ax))


def run(cls, tag):
    # left = mid-diastole (long LV), right = end-systole (shorter), each its
    # own position / slant / voxel size
    a = mk(cls, tag + "-md", (110, 100, 100), 0.5, 0.8)
    b = mk(cls, tag + "-es", (95, 80, 80), 0.7, 1.0)
    a._lv_apex = np.array([24.0, 22.0, 16.0])
    a._lv_valves = {"mitral": (np.array([28.0, 30.0, 74.0]),), "aortic": None}
    b._lv_apex = np.array([28.0, 26.0, 18.0])
    b._lv_valves = {"mitral": (np.array([31.0, 33.0, 62.0]),), "aortic": None}
    La = float(np.linalg.norm(M_(a) - A_(a)))
    Lb = float(np.linalg.norm(M_(b) - A_(b)))
    # an Epi long axis (from the basal points) a few degrees off the line
    for v, tilt in ((a, 6.0), (b, -5.0)):
        ax0 = unit(M_(v) - A_(v))
        e1 = unit(np.cross(ax0, [1.0, 0.0, 0.0]))
        t = np.radians(tilt)
        ax = LVAxis.from_frame(A_(v) + np.array([1.5, -1.0, 0.0]),
                               np.cos(t) * ax0 + np.sin(t) * e1, e1)
        ax.length_mm = float(np.linalg.norm(M_(v) - A_(v)))
        v._lvv_epi_surf = SimpleNamespace(axis=ax)
        oblique(v, 9.0 if v is a else -7.0)
    app.processEvents()
    old_u = {id(v): np.asarray(v._frame["B"][0], float).copy() for v in (a, b)}

    for which in ("mv", "apex"):
        for v in (a, b):
            oblique(v, 9.0 if v is a else -7.0)
        check(f"{tag}/{which}: aligned on the point",
              sv.center_on_point([a, b], which))
        app.processEvents()
        for v, nm in ((a, "left CT"), (b, "right CT")):
            ax = unit(M_(v) - A_(v))
            P = A_(v) if which == "apex" else M_(v)
            check(f"{tag}/{which}: {nm}: long axis (right pane) — the "
                  f"Apex→MV-AoV line is vertical (base up)",
                  float(unit(v._frame["B"][1]) @ ax) > 1 - 1e-9
                  and abs(float(unit(v._frame["B"][0]) @ ax)) < 1e-9)
            check(f"{tag}/{which}: {nm}: … keeps the right pane's across "
                  f"direction (only turned upright)",
                  float(unit(v._frame["B"][0]) @ old_u[id(v)]) > 0.9)
            check(f"{tag}/{which}: {nm}: short axis (left pane) ⟂ the line",
                  abs(abs(float(unit(v._frame["A"][2]) @ ax)) - 1) < 1e-9)
            check(f"{tag}/{which}: {nm}: … through the point",
                  abs(off(v, P)) < 1e-6
                  and float(np.linalg.norm(v._center - P)) < 1e-6,
                  off(v, P))
            check(f"{tag}/{which}: {nm}: paging runs along the line",
                  float(unit(v._lv_cosync_axis()[1]) @ ax) > 1 - 1e-9)
            if hasattr(v, "_roll"):
                check(f"{tag}/{which}: {nm}: no in-plane roll",
                      all(abs(v._roll[k]) < 1e-9 for k in ("A", "B")))
            else:
                vu = v.pane["B"].ren.GetActiveCamera().GetViewUp()
                check(f"{tag}/{which}: {nm}: no in-plane roll",
                      np.allclose(vu, (0.0, 1.0, 0.0)), vu)

        for v in (a, b):
            v._lvv = {}
        link = sv.SyncViewLink(a, b)
        check(f"{tag}/{which}: the level link is on", link.level_link_active())
        link.set_mm_ref(which)
        link.set_level_fraction(False)                 # mm
        app.processEvents()
        P = A_ if which == "apex" else M_
        check(f"{tag}/{which}: mm: both still on their {which} plane",
              abs(off(a, P(a))) < 1e-6 and abs(off(b, P(b))) < 1e-6,
              (off(a, P(a)), off(b, P(b))))
        # page the left (wheel / drag) → the same mm on the right, both along
        # their lines
        for step in range(5):
            a._wheel("A", 1 if which == "mv" else -1)
        a._drag("A", 0, -8 if which == "mv" else 8, tool="PAGING")
        app.processEvents()
        da, db = off(a, P(a)), off(b, P(b))
        check(f"{tag}/{which}: mm: paging → the same mm from each "
              f"{which} plane", abs(da) > 1.0 and abs(da - db) < 1e-6,
              (da, db))
        check(f"{tag}/{which}: mm: … both centres stay on their line",
              line_dist(a) < 1e-6 and line_dist(b) < 1e-6,
              (line_dist(a), line_dist(b)))
        # the far landmark: the left at its other point's plane → the right
        # is OFF its own (by the length difference)
        Q = M_ if which == "apex" else A_
        a.lv_cosync_set_level_fraction(1.0 if which == "apex" else 0.0,
                                       silent=False)
        app.processEvents()
        check(f"{tag}/{which}: mm: the left at its "
              f"{'MV-AoV' if which == 'apex' else 'Apex'} plane",
              abs(off(a, Q(a))) < 1e-6, off(a, Q(a)))
        # right plane − its own point, + toward the base: aligned on the
        # MV-AoV (left longer) the right goes PAST its Apex (apical, −);
        # aligned on the Apex it goes past its MV-AoV (basal, +)
        want = (Lb - La) if which == "mv" else (La - Lb)
        got = -off(b, Q(b))
        check(f"{tag}/{which}: mm: … the right is OFF its own "
              f"{'Apex' if which == 'mv' else 'MV-AoV'} plane by the length "
              f"difference (ずれる)", abs(got) > 5.0 and abs(got - want) < 1e-6,
              (got, want))
        # 按分: Apex ↔ Apex, MV-AoV ↔ MV-AoV
        link.set_level_fraction(True)
        for f, R, nm in ((0.0, A_, "Apex"), (1.0, M_, "MV-AoV")):
            a.lv_cosync_set_level_fraction(f, silent=False)
            app.processEvents()
            check(f"{tag}/{which}: 按分: the left {nm} plane → the right "
                  f"{nm} plane", abs(off(a, R(a))) < 1e-6
                  and abs(off(b, R(b))) < 1e-6, (off(a, R(a)), off(b, R(b))))
        b._drag("A", 0, 10, tool="PAGING")
        app.processEvents()
        fa, fb = (lv_level.landmark_fraction(a),
                  lv_level.landmark_fraction(b))
        check(f"{tag}/{which}: 按分: paging the right → the same 按分 level",
              abs(fb - 1.0) > 0.02 and abs(fa - fb) < 1e-6, (fa, fb))
        # user 2026-12-07 (Windows @bb29041, shifted within the heart too):
        # dragging the long-axis pane's cross-section line (or a recentre)
        # was mirrored as the same mm, not by 按分 / mm level
        def line_drag(v, dv):          # the source gesture + its SyncCT emit
            v._sync_view_applying = True
            v.apply_cross_delta("B", 0.0, dv, 0.0)
            v._sync_view_applying = False
            v.sync_view_op.emit("cross", {"which": "B", "du": 0.0, "dv": dv,
                                          "dang": 0.0, "mode": "move"})
            app.processEvents()

        for frac_mode in (True, False):
            link.set_level_fraction(frac_mode)
            a.lv_cosync_set_level_fraction(1.0, silent=False)
            app.processEvents()
            nm = "按分" if frac_mode else "mm"
            for src in (a, b):
                dst = b if src is a else a
                for dv in (-20.0, 7.0):
                    line_drag(src, dv)
                    if frac_mode:
                        fs, fd = (lv_level.landmark_fraction(src),
                                  lv_level.landmark_fraction(dst))
                        ok = abs(fs - fd) < 1e-6 and abs(fs - 1.0) > 0.05
                    else:
                        fs = lv_level.landmark_offset_mm(src, link.mm_ref)
                        fd = lv_level.landmark_offset_mm(dst, link.mm_ref)
                        ok = abs(fs - fd) < 1e-6 and abs(fs) > 1.0
                    check(f"{tag}/{which}: {nm}: the long-axis cross-section "
                          f"line dragged {dv:+.0f} mm on the "
                          f"{'left' if src is a else 'right'} → the same "
                          f"{nm} level on both", ok, (fs, fd))
                    check(f"{tag}/{which}: {nm}: … the peer's line stays on "
                          f"its plane", abs(float(
                              (np.asarray(dst._center) - dst._pc["A"])
                              @ unit(dst._frame["A"][2]))) < 1e-6)
        link.set_level_fraction(True)
        line_drag(a, -15.0)
        a.lv_cosync_set_level_fraction(1.0, silent=False)   # paged back up
        app.processEvents()
        check(f"{tag}/{which}: 按分: line dragged, paged back to the MV-AoV "
              f"plane → both on their MV-AoV point",
              float(np.linalg.norm(a._center - M_(a))) < 1e-6
              and float(np.linalg.norm(b._center - M_(b))) < 1e-6,
              float(np.linalg.norm(b._center - M_(b))))

        # user 2026-12-07 (Windows @24dfe7f, 按分 still shifted): paged past
        # the volume edge (beyond the Apex) and back, the centre — the
        # long-axis pane's cross-section line — stayed a few mm off the
        # plane, so back at the MV-AoV plane the line was not on the point
        def gap(v):
            n = unit(v._frame["A"][2])
            return float((np.asarray(v._center, float)
                          - np.asarray(v._pc["A"], float)) @ n)

        for src in (a, b):
            for _ in range(70):
                src._wheel("A", -1 if which == "mv" else 1)
            src._drag("A", 0, 400 if which == "mv" else -400, tool="PAGING")
            for _ in range(70):
                src._wheel("A", 1 if which == "mv" else -1)
            app.processEvents()
        check(f"{tag}/{which}: paged past the volume edges and back — the "
              f"cross-section line stays on the plane",
              abs(gap(a)) < 1e-6 and abs(gap(b)) < 1e-6, (gap(a), gap(b)))
        a.lv_cosync_set_level_fraction(1.0, silent=False)
        app.processEvents()
        check(f"{tag}/{which}: … back at the MV-AoV plane the line is on the "
              f"MV-AoV point on both",
              abs(off(a, M_(a))) < 1e-6 and abs(off(b, M_(b))) < 1e-6
              and float(np.linalg.norm(a._center - M_(a))) < 1e-6
              and float(np.linalg.norm(b._center - M_(b))) < 1e-6,
              (off(a, M_(a)), off(b, M_(b)),
               float(np.linalg.norm(b._center - M_(b)))))
        link.teardown()
        check(f"{tag}/{which}: SyncCT off → back to the Epi long axis",
              not getattr(a, "_sync_lv_axis", False)
              and not getattr(b, "_sync_lv_axis", False))
        for v in (a, b):
            v._lvv = None

    # only one point → just centred (orientation untouched)
    b._lv_apex = None
    fr_b = tuple(np.asarray(x).copy() for x in b._frame["A"])
    check(f"{tag}: the Apex point missing → no alignment on it",
          not sv.center_on_point([a, b], "apex"))
    check(f"{tag}: … the frame untouched",
          all(np.allclose(x, y) for x, y in zip(fr_b, b._frame["A"])))
    for v in (a, b):
        v._lvv_epi_surf = None
        v.close()
    app.processEvents()


if VtkViewer is not None:
    run(VtkViewer, "Windows (VTK)")
else:
    print("SKIP VTK viewer (vtk not installed)")
if GfxViewer is not None:
    run(GfxViewer, "Mac (pygfx)")
else:
    print("SKIP Mac viewer (pygfx not installed: the Mac test venv runs it)")

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
