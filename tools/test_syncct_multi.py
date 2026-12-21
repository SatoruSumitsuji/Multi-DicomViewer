# -*- coding: utf-8 -*-
"""SyncCT with 3 and 4 CTs (user 2026-12-21: up to the live-3DCT-pane count,
the same behaviour as with 2):

* an operation in ANY linked CT (paging wheel / drag, zoom) is mirrored to
  every other one the same way; no echo back
* the LV level link (按分) reaches every CT
* one Undo puts all of them back; 縮尺合わせ gives every CT the first one's
  scale; teardown leaves SyncCT on none
* the shell links up to the live-3DCT count (at least 2); SyncViewLink(a, b)
  still works

Real CT viewers (VTK on Windows, else pygfx), synthetic volumes; fake HOME;
no dialogs.

    python tools/test_syncct_multi.py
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
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import sync_view as sv  # noqa: E402

PYGFX = bool(os.environ.get("MDV_PYGFX"))
if PYGFX:
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
else:
    try:
        from multi_dicomviewer.viewers.ct_viewer import CTViewer
    except Exception:                                    # noqa: BLE001
        from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
        PYGFX = True

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


def mk(uid):
    vol = np.full((60, 64, 64), -100, np.int16)
    s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.7, 0.7),
                     cine_fps=None, window=800.0, level=200.0, slice_mm=1.5,
                     patient_basis=None, series_uid=uid)
    v = CTViewer()
    v.resize(700, 450)
    v.show()
    v.load_series(s, uid)
    return v


V = [mk(u) for u in ("p1", "p2", "p3", "p4")]
for v in V:
    v._set_mode("3D")
app.processEvents()
import copy  # noqa: E402

INIT = {id(v): (v._center.copy(), copy.deepcopy(v._pc)) for v in V}


def home(vs=V):
    """Every CT back at its start (mid-volume: no edge stops a paging)."""
    for v in vs:
        c, pc = INIT[id(v)]
        v._center, v._pc = c.copy(), copy.deepcopy(pc)
    app.processEvents()


def centres(vs):
    return [v._center.copy() for v in vs]


def moved(before, vs):
    return [float(np.linalg.norm(v._center - c)) for v, c in zip(vs, before)]


for n in (3, 4):
    vs = V[:n]
    link = sv.SyncViewLink(list(vs))
    check(f"{n} CTs: all linked", link.viewers() == vs
          and all(getattr(v, "_sync_view_on", True) for v in vs))
    for src in (0, n - 1):
        home()
        c0 = centres(vs)
        vs[src]._wheel("A", 1)
        app.processEvents()
        d = moved(c0, vs)
        check(f"{n} CTs: paging in CT {src + 1} → every CT the same "
              f"({[round(x, 2) for x in d]})",
              d[src] > 0.5 and all(abs(x - d[src]) < 1e-6 for x in d), d)
    home()
    c0 = centres(vs)
    vs[1]._tool = "PAGING"
    vs[1]._drag("A", 0, -30)
    app.processEvents()
    d = moved(c0, vs)
    check(f"{n} CTs: a Paging drag in CT 2 → every CT the same",
          d[1] > 0.5 and all(abs(x - d[1]) < 1e-6 for x in d), d)
    vs[1]._tool = "PAGING"
    # one Undo: every CT back
    link._settle.stop()
    link._push_snapshot()
    snap = [v.capture_view_state() for v in vs]
    vs[0]._wheel("A", 3)
    app.processEvents()
    link._settle.stop()
    link._push_snapshot()
    link.undo()
    app.processEvents()
    back = [np.allclose(np.asarray(v.capture_view_state().get("center",
                                                               v._center)),
                        np.asarray(s.get("center", v._center)))
            for v, s in zip(vs, snap)]
    check(f"{n} CTs: one Undo puts every CT back", all(back), back)
    # same scale: every CT the first one's
    if hasattr(vs[0], "sync_view_get_scale_pane"):
        vs[0].sync_view_set_scale_pane("A", 0.5)
        link.match_scale()
        sc = [round(float(v.sync_view_get_scale_pane("A") or 0), 4)
              for v in vs]
        check(f"{n} CTs: 縮尺合わせ → every CT the first one's scale",
              all(abs(x - sc[0]) < 1e-3 for x in sc), sc)
    link.teardown()
    home()
    c0 = centres(vs)
    vs[0]._wheel("A", 1)
    app.processEvents()
    d = moved(c0, vs)
    check(f"{n} CTs: after teardown nothing mirrored",
          d[0] > 0.5 and all(x < 1e-6 for x in d[1:]), d)

# ---- the LV level link (按分) over 3 CTs ----------------------------------
vs = V[:3]
home()
for k, v in enumerate(vs):
    v._lv_apex = np.array([22.0, 22.0, 20.0])
    v._lv_valves = {"mitral": (np.array([22.0, 22.0, 70.0 - 8 * k]),),
                    "aortic": None}
    v._lvv = {}
link = sv.SyncViewLink(list(vs))
if link.level_link_active():
    link.set_level_fraction(True)
    vs[2]._tool = "PAGING"
    vs[2]._drag("A", 0, -10)
    app.processEvents()
    fr = [v.lv_cosync_level_fraction() for v in vs]
    check("LV level link (按分) over 3 CTs: the same fraction on every CT "
          f"({[round(f or 0, 3) for f in fr]})",
          all(f is not None for f in fr)
          and all(abs(f - fr[2]) < 1e-6 for f in fr), fr)
else:
    check("LV level link available on 3 CTs", False)
link.teardown()
for v in vs:
    v._lvv = None
    v._lv_apex = None
    v._lv_valves = {"mitral": None, "aortic": None}

# ---- two the old way --------------------------------------------------------
link = sv.SyncViewLink(V[0], V[1])
home()
c0 = centres(V[:2])
V[0]._wheel("A", 1)
app.processEvents()
d = moved(c0, V[:2])
check("SyncViewLink(a, b): two as before", d[0] > 0.5
      and abs(d[0] - d[1]) < 1e-6 and len(link.viewers()) == 2, d)
link.teardown()

# ---- the shell: how many it links ------------------------------------------
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

for cap, want in ((1, 2), (2, 2), (3, 3), (4, 4)):
    settings.save_live_caps({"CT": cap})
    check(f"the shell links up to the live-3DCT count ({cap} → {want})",
          MainWindow._syncview_max() == want, MainWindow._syncview_max())
src = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text("utf-8")
check("the shell passes every linked CT to the link",
      "viewers = viewers[:self._syncview_max()]" in src
      and "_sv.SyncViewLink(list(viewers), self)" in src)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
