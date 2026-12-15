# -*- coding: utf-8 -*-
"""Endo/Blood entry: the image behind its first note is already the first
image (user 2026-12-15) — Spin= on the left pane BEFORE the modal note
「Epi loaded …」 (it was queued after it: the left shown unrolled until the
note was closed).

Synthetic CT + an Epi on a tilted axis (so Spin= turns the left pane);
the note recorded, never shown. VTK, else pygfx.

    python tools/test_lvv_note_spin_first.py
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
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


v = None
SEEN = []


def frame_a():
    """The left pane's look: the patient's feet direction on screen (deg;
    Spin= puts it straight down) — VTK display y up, pygfx screen y down."""
    import math
    d = v._spin_eq_foot_dir("A")
    if d is None:
        return None
    ccx, ccy = v._cc("A")
    if VTK:
        ren = v.pane["A"].ren
        out = []
        for x, y in ((ccx, ccy), (ccx + d[0], ccy + d[1])):
            ren.SetWorldPoint(x, y, 0.5, 1.0)
            ren.WorldToDisplay()
            out.append(ren.GetDisplayPoint())
        a = math.degrees(math.atan2(out[1][1] - out[0][1],
                                    out[1][0] - out[0][0]))
        return round(((-a - 90.0 + 180.0) % 360.0) - 180.0, 2)
    s0 = v._world_to_screen("A", ccx, ccy)
    s1 = v._world_to_screen("A", ccx + d[0], ccy + d[1])
    a = math.degrees(math.atan2(s1[1] - s0[1], s1[0] - s0[0]))
    return round(((a - 90.0 + 180.0) % 360.0) - 180.0, 2)


def _info(*a, **k):                     # the note: what is behind it now
    SEEN.append((str(a[2] if len(a) > 2 else ""), frame_a()))
    return QMessageBox.StandardButton.Ok


QMessageBox.information = staticmethod(_info)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.exec = lambda self: 0

# ---- a CT and an Epi on an axis tilted from z (Spin= has work to do) ---------
H = 1.0
vol = np.full((90, 120, 120), -50.0, np.float32)
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in vol.shape),
                         indexing="ij")
apex = np.array([60.0, 60.0, 15.0])
ax_ = np.array([0.45, 0.3, 1.0])
ax_ /= np.linalg.norm(ax_)
r0 = np.cross(ax_, [0.0, 1.0, 0.0])
r0 /= np.linalg.norm(r0)
Q = np.stack([xx, yy, zz], -1) - apex
al = Q @ ax_
rad = np.linalg.norm(Q - al[..., None] * ax_, axis=-1)
vol[(al > 0) & (al < 60) & (rad < 18 * np.sqrt(np.clip(
    1 - ((al - 60) / 60) ** 2, 0, 1)))] = 120.0
m = LVModel(n_planes=8)
m.set_axis_from_frame(apex, ax_, r0, which="epi")
m.set_apex_point("epi", apex)
for phi in m.plane_angles():
    e_s = m.epi_axis.meridian_dir(phi)
    pts = []
    for sgn in (1.0, -1.0):
        lvs = (np.linspace(55.0, 2.0, 12) if sgn > 0
               else np.linspace(2.0, 55.0, 12))
        for L in lvs:
            r = 18.0 * np.sqrt(max(0.0, 1 - ((L - 60) / 60) ** 2))
            pts.append(apex + L * ax_ + r * sgn * e_s)
        if sgn > 0:
            pts.append(apex)
    m.set_long_axis_contour(phi, np.array(pts), which="epi")
m.build()

ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(H, H), cine_fps=None, window=800.0,
                   level=100.0, slice_mm=H, patient_basis=None,
                   series_uid="lvv-note-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "lvv")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._lv_stash_epi_for_blood(m)
check("the Epi stashed for Blood", v._lvv_epi_surf is not None)
RAW = {}
_setup = v._lvv_setup_axis_views


def _spy_setup():
    _setup()
    RAW["A"] = frame_a()                 # the plain short axis (before Spin=)


v._lvv_setup_axis_views = _spy_setup
v._lvv_toggle()                          # enter Blood: its note
for _ in range(10):                      # (the deferred Spin= / zoom too)
    app.processEvents()
note = [s for s in SEEN if "Epi" in s[0]]
check("Blood entered with its note", v._lvv is not None and len(note) == 1,
      SEEN)
if note:
    behind = note[0][1]
    check("Spin= has work here (the plain short axis: feet not down)",
          RAW.get("A") is not None and abs(RAW["A"]) > 5.0, RAW.get("A"))
    check("behind the note: the left pane already Spin= (feet down)",
          behind is not None and abs(behind) < 0.5, behind)
    check("… and so after the note (the same look)",
          frame_a() is not None and abs(frame_a()) < 0.5, frame_a())

print("VTK" if VTK else "pygfx", "—", "ALL PASS" if not fails
      else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
