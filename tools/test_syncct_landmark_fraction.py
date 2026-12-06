# -*- coding: utf-8 -*-
"""SyncCT 按分 (user 2026-12-07): two phases (end-systole / mid-diastole)
with different LV lengths, paged on the short axis — the MV-AoV plane of
the left CT shows with the MV-AoV plane of the right CT, the Apex plane
with the Apex plane, the levels between in proportion. 0 = the plane
through the Apex point, 1 = through the MV-AoV point (core/lv_level.py),
not the Epi border's extent (which did not line them up).

Two real CT viewers (VTK; the pygfx viewer too where pygfx is installed —
the Mac test venv), synthetic volumes, no dialog.

    python tools/test_syncct_landmark_fraction.py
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
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core import lv_level  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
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


def sax(v, tilt_deg):
    """Pane A = a short axis tilted *tilt_deg* off ⟂ the apex→MV line (an
    oblique short axis), pane B = its companion; centre on the axis mid."""
    A, M = v._lv_apex, v._lv_valves["mitral"][0]
    ax = unit(M - A)
    e1 = unit(np.cross(ax, [0.0, 1.0, 0.0]) if abs(ax[1]) < 0.9
              else np.cross(ax, [1.0, 0.0, 0.0]))
    t = np.radians(tilt_deg)
    n = unit(np.cos(t) * ax + np.sin(t) * e1)
    u = unit(np.cross([0.0, 1.0, 0.0], n))
    w = np.cross(n, u)
    v._frame["A"] = (u, w, n)
    v._frame["B"] = (u, -n, w)
    c = 0.5 * (A + M)
    v._center = c.copy()
    v._pc = {"A": c.copy(), "B": c.copy()}


def off(v, P):
    """Signed distance (mm) of point *P* from pane A's plane."""
    n = unit(v._frame["A"][2])
    return float((np.asarray(P, float) - np.asarray(v._pc["A"], float)) @ n)


def run(cls, tag):
    # left = end-systole (short LV, 0.7 mm voxels), right = mid-diastole
    # (long LV, 0.5 mm voxels, another position and slant)
    a = mk(cls, tag + "-es", (70, 80, 80), 0.7, 1.0)
    b = mk(cls, tag + "-md", (110, 100, 100), 0.5, 0.8)
    a._lv_apex = np.array([28.0, 26.0, 18.0])
    a._lv_valves = {"mitral": (np.array([30.0, 30.0, 60.0]),), "aortic": None}
    b._lv_apex = np.array([24.0, 22.0, 16.0])
    b._lv_valves = {"mitral": (np.array([28.0, 30.0, 74.0]),), "aortic": None}
    for v, tilt in ((a, 8.0), (b, -6.0)):
        sax(v, tilt)
    # as in a real LV analysis: the Epi long axis (from the basal points) is
    # not exactly the Apex→MV-AoV line, and the Epi border reaches past the
    # Apex point and short of / past the MV-AoV point — by different amounts
    # on the two phases (the old 按分 = that Epi extent)
    for v, tilt, lo, hi in ((a, 4.0, -7.0, -3.0), (b, -5.0, -11.0, 4.0)):
        A, M = v._lv_apex, v._lv_valves["mitral"][0]
        L = float(np.linalg.norm(M - A))
        ax0 = unit(M - A)
        e1 = unit(np.cross(ax0, [1.0, 0.0, 0.0]))
        t = np.radians(tilt)
        ax = unit(np.cos(t) * ax0 + np.sin(t) * e1)
        ap = A + np.array([1.5, -1.0, 0.0])
        v._lv_cosync_axis = (lambda ap=ap, ax=ax, lo=lo, hi=hi, L=L:
                             (ap.copy(), ax.copy(), lo, L + hi))
    for v in (a, b):
        v._lvv = {}
    link = sv.SyncViewLink(a, b)
    check(f"{tag}: the level link is on", link.level_link_active())
    link.set_level_fraction(True)
    app.processEvents()
    for v in (a, b):
        sax(v, 8.0 if v is a else -6.0)

    # MV-AoV plane on the left → the MV-AoV plane on the right
    lv_level.set_landmark_fraction(a, 1.0)          # left at its MV-AoV plane
    app.processEvents()
    check(f"{tag}: left at its MV-AoV plane (the plane through the point)",
          abs(off(a, a._lv_valves["mitral"][0])) < 1e-6,
          off(a, a._lv_valves["mitral"][0]))
    check(f"{tag}: … the right shows ITS MV-AoV plane",
          abs(off(b, b._lv_valves["mitral"][0])) < 1e-6,
          off(b, b._lv_valves["mitral"][0]))
    lv_level.set_landmark_fraction(a, 0.0)
    app.processEvents()
    check(f"{tag}: Apex plane on the left → the Apex plane on the right",
          abs(off(a, a._lv_apex)) < 1e-6 and abs(off(b, b._lv_apex)) < 1e-6,
          (off(a, a._lv_apex), off(b, b._lv_apex)))
    lv_level.set_landmark_fraction(a, 0.5)
    app.processEvents()
    fb = lv_level.landmark_fraction(b)
    check(f"{tag}: half-way on the left → half-way on the right (按分)",
          abs(fb - 0.5) < 1e-6, fb)

    # the user's gesture: paging on the short axis (drag, wheel), from the
    # MV-AoV plane down, stays matched; back up lands on both MV-AoV planes
    lv_level.set_landmark_fraction(a, 1.0)
    app.processEvents()
    for step in range(5):
        a._drag("A", 0, -9 if step % 2 == 0 else 4, tool="PAGING")
        a._wheel("A", 1 if step % 3 else -1)
    app.processEvents()
    fa, fb = a.lv_cosync_level_fraction(), b.lv_cosync_level_fraction()
    check(f"{tag}: paging the short axis → the same 按分 level on both",
          abs(fa - 1.0) > 0.05 and abs(fa - fb) < 1e-6, (fa, fb))
    a.lv_cosync_set_level_fraction(1.0, silent=False)  # e.g. paged back up
    app.processEvents()
    check(f"{tag}: back at the left MV-AoV plane → the right at its own",
          abs(off(b, b._lv_valves["mitral"][0])) < 1e-6,
          off(b, b._lv_valves["mitral"][0]))
    # paging the RIGHT CT mirrors to the left the same way
    b._drag("A", 0, -12, tool="PAGING")
    app.processEvents()
    fa, fb = a.lv_cosync_level_fraction(), b.lv_cosync_level_fraction()
    check(f"{tag}: paging the right CT → the left follows by 按分",
          abs(fb - 1.0) > 0.02 and abs(fa - fb) < 1e-6, (fa, fb))

    # mm (user 2026-12-07): the MV-AoV planes matched, then mm — the default
    # reference is the MV-AoV point; the left Apex plane must put the right
    # (shorter LV) PAST its own Apex (apical), by the length difference — it
    # was ~7 mm BASAL of it
    def basal(v):                     # + = toward the base from its Apex
        n = unit(v._frame["A"][2])
        if float(n @ (v._lv_valves["mitral"][0] - v._lv_apex)) < 0:
            n = -n
        return float((np.asarray(v._pc["A"], float) - v._lv_apex) @ n), n

    check(f"{tag}: mm counts from the MV-AoV point by default",
          link.mm_ref == "mv", link.mm_ref)
    lv_level.set_landmark_fraction(a, 1.0)            # both on MV-AoV (按分)
    app.processEvents()
    link.set_level_fraction(False)                     # → mm
    app.processEvents()
    check(f"{tag}: mm: both still on their MV-AoV planes",
          abs(off(a, a._lv_valves["mitral"][0])) < 1e-6
          and abs(off(b, b._lv_valves["mitral"][0])) < 1e-6)
    _, na = basal(a)
    _, nb = basal(b)
    La = float((a._lv_valves["mitral"][0] - a._lv_apex) @ na)
    Lb = float((b._lv_valves["mitral"][0] - b._lv_apex) @ nb)
    lv_level.set_landmark_fraction(a, 0.0)            # left to its Apex plane
    app.processEvents()
    hb, _ = basal(b)
    if La > Lb:
        check(f"{tag}: mm: left Apex plane → right PAST its Apex "
              f"(apical, by the length difference)",
              hb < -1.0 and abs(hb - (Lb - La)) < 1e-6, (hb, Lb - La))
    else:
        check(f"{tag}: mm: left Apex plane → right short of its Apex "
              f"(basal, by the length difference)",
              hb > 1.0 and abs(hb - (Lb - La)) < 1e-6, (hb, Lb - La))
    # the user's case: the LONGER LV (here the right) shown at its Apex
    # plane → the shorter one goes PAST its own Apex
    lv_level.set_landmark_fraction(b if La < Lb else a, 1.0)
    app.processEvents()
    lv_level.set_landmark_fraction(b if La < Lb else a, 0.0)
    app.processEvents()
    short = a if La < Lb else b
    hs, _ = basal(short)
    check(f"{tag}: mm: the longer LV at its Apex plane → the shorter PAST "
          f"its Apex (apical, by the length difference)",
          hs < -1.0 and abs(hs + abs(La - Lb)) < 1e-6, (hs, -abs(La - Lb)))
    for step in range(4):
        a._drag("A", 0, 9 if step % 2 == 0 else -4, tool="PAGING")
    app.processEvents()
    da, db = (lv_level.landmark_offset_mm(a, "mv"),
              lv_level.landmark_offset_mm(b, "mv"))
    check(f"{tag}: mm: paging → the same mm from each MV-AoV plane",
          abs(da - db) < 1e-6, (da, db))
    link.set_mm_ref("apex")                            # aligned on the Apex
    app.processEvents()
    da, db = (lv_level.landmark_offset_mm(a, "apex"),
              lv_level.landmark_offset_mm(b, "apex"))
    check(f"{tag}: mm from the Apex: the same mm from each Apex plane",
          abs(da - db) < 1e-6, (da, db))
    link.set_mm_ref("mv")
    link.set_level_fraction(True)

    # a landmark missing → the Epi extent as before (still a fraction)
    mv_b = b._lv_valves
    b._lv_valves = {"mitral": None, "aortic": None}
    check(f"{tag}: MV-AoV point missing → no landmark 按分",
          lv_level.landmark_fraction(b) is None)
    b._lv_valves = mv_b
    link.teardown()
    for v in (a, b):
        v._lvv = None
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

for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (ROOT / "multi_dicomviewer/viewers" / f).read_text("utf-8")
    check(f"{f}: 按分 uses the Apex / MV-AoV points",
          "lv_level.landmark_fraction(self)" in src
          and "lv_level.set_landmark_fraction(self, frac" in src)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
