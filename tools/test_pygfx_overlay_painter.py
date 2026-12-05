"""Mac (pygfx) crash 2026-12-05 ×4 (Territory VR): the overlay's QPainter
stayed ACTIVE after paintEvent — the recursive _block closure in
_paint_vr_readouts formed a reference cycle holding `p` until the cyclic
GC ran → "QBackingStore::endPaint() called with active painter" ×3 →
"QPainter::begin: A paint device can only be painted by one painter at a
time" → SIGSEGV in QBackingStore::flush.

Checks (VR on, readouts drawn): after each overlay paint the painter is
ended (inactive) and Qt reports no painter warnings — with the cyclic GC
OFF, so a leak cannot hide behind a lucky collection.

Runs only where pygfx is installed (Mac / C:\\dev\\mdv-venv-mac); SKIP
elsewhere.
"""
from __future__ import annotations

import gc
import os
import pathlib
import sys
import tempfile
import weakref

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME

try:
    import pygfx  # noqa: F401
except Exception:                                        # noqa: BLE001
    print("SKIP: pygfx not installed (Mac build / mdv-venv-mac)")
    print("ALL PASS")
    sys.exit(0)

import numpy as np  # noqa: E402
from PyQt6.QtCore import qInstallMessageHandler  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
MSGS: list[str] = []
qInstallMessageHandler(lambda _t, _c, m: MSGS.append(m))
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer_pygfx as cvg  # noqa: E402

FAILED: list[str] = []


def check(name, ok, extra=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f"  ({extra})" if extra else ""), flush=True)
    if not ok:
        FAILED.append(name)


vol = np.full((60, 80, 80), -900.0, np.float32)
vol[20:40, 25:55, 25:55] = 300.0
s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.7, 0.7),
                 cine_fps=None, window=800.0, level=200.0, slice_mm=1.0,
                 patient_basis=None, series_uid="painter")
v = cvg.CTViewer()
v.resize(900, 520)
v.show()
v.load_series(s, "painter")
for _ in range(10):
    app.processEvents()
v._vr_set("B", True)
for _ in range(20):
    app.processEvents()
check("VR on (the readouts path is painted)", bool(v._vr_on.get("B")))

refs = []
_orig = cvg._Overlay._paint_vr_readouts


def spy(self, p, *a, **k):
    refs.append(weakref.ref(p))
    return _orig(self, p, *a, **k)


cvg._Overlay._paint_vr_readouts = spy
gc.disable()
try:
    MSGS.clear()
    ow = v._overlay["B"]
    shots = [ow.grab() for _ in range(3)]
    app.processEvents()
finally:
    cvg._Overlay._paint_vr_readouts = _orig
check("the VR readouts were painted", len(refs) == 3, str(len(refs)))
active = [r() is not None and r().isActive() for r in refs]
check("the painter is ended after every paint (none left active)",
      not any(active), str(active))
bad = [m for m in MSGS if "active painter" in m or "being painted" in m
       or "one painter at a time" in m]
check("no Qt painter warnings", not bad, str(bad[:2]))
gc.enable()

print("ALL PASS" if not FAILED else f"FAILED: {FAILED}")
sys.stdout.flush()
os._exit(1 if FAILED else 0)
