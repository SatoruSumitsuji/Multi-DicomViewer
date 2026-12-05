"""Mac (pygfx) crash 2026-12-05: territory.json drop → VR-build busy sheet
→ rendercanvas's draw cycle emitted "resize" → _on_resize → pane.render()
→ force_draw → a synchronous repaint of the canvas being drawn ("QPainter::
begin: A paint device can only be painted by one painter at a time") →
SIGSEGV in QBackingStore::flush.

Checks: inside the resize handler, and while a modal window is up,
_PygfxPane.render() only REQUESTS a draw; otherwise it still force-draws
(the synchronous Zoom / MOVE tracking is kept).

Runs only where pygfx is installed (Mac / C:\\dev\\mdv-venv-mac); SKIP
elsewhere.
"""
from __future__ import annotations

import os
import pathlib
import sys
import tempfile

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
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer_pygfx as cvg  # noqa: E402

FAILED: list[str] = []


def check(name, ok, extra=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f"  ({extra})" if extra else ""), flush=True)
    if not ok:
        FAILED.append(name)


vol = np.full((40, 60, 60), -900.0, np.float32)
vol[10:30, 20:40, 20:40] = 300.0
s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.7, 0.7),
                 cine_fps=None, window=800.0, level=200.0, slice_mm=1.0,
                 patient_basis=None, series_uid="defer")
v = cvg.CTViewer()
v.resize(900, 520)
v.show()
v.load_series(s, "defer")
for _ in range(10):
    app.processEvents()

calls = {"force": 0, "request": 0}
for k in ("A", "B"):
    c = v.pane[k].canvas
    c.force_draw = lambda: calls.__setitem__("force", calls["force"] + 1)
    c.request_draw = (lambda *a, **kw:
                      calls.__setitem__("request", calls["request"] + 1))


def reset():
    calls["force"] = calls["request"] = 0


reset()
v.pane["A"].render()
check("normal render still force-draws (synchronous tracking kept)",
      calls["force"] == 1 and calls["request"] == 0, str(calls))

reset()
v._on_resize("A", None)
check("resize handler (inside rendercanvas's draw) only requests a draw",
      calls["force"] == 0 and calls["request"] >= 1, str(calls))
check("defer counter back to 0 after the handler", cvg._PygfxPane._DEFER == 0)

reset()
real = cvg.QApplication.activeModalWidget
cvg.QApplication.activeModalWidget = staticmethod(lambda: object())
try:
    v.pane["B"].render()
finally:
    cvg.QApplication.activeModalWidget = real
check("under a modal window (busy sheet) render only requests a draw",
      calls["force"] == 0 and calls["request"] == 1, str(calls))

reset()
try:
    cvg._PygfxPane._DEFER += 1
    raise_ = False
    v.pane["A"].render()
finally:
    cvg._PygfxPane._DEFER -= 1
check("explicit defer scope honoured", calls["force"] == 0)

# A render while a painter is already active on the canvas (inside its
# paint) must not repaint it again.
reset()
c = v.pane["A"].canvas
c.paintingActive = lambda: True
v.pane["A"].render()
del c.paintingActive
check("inside the canvas's own paint render only requests a draw",
      calls["force"] == 0 and calls["request"] == 1, str(calls))

# The busy sheet: timers fire inside dlg.exec() — simulate one render there.
from PyQt6.QtWidgets import QProgressDialog  # noqa: E402
seen = {}
_orig_exec = QProgressDialog.exec


def fake_exec(self_):
    reset()
    v.pane["B"].render()                     # a timer tick under the sheet
    seen.update(calls)
    seen["defer"] = cvg._PygfxPane._DEFER
    return 0


QProgressDialog.exec = fake_exec
cvg.QApplication.activeModalWidget = staticmethod(lambda: None)  # a sheet
try:
    r = v._run_busy("t", "m", lambda: 42)
finally:
    QProgressDialog.exec = _orig_exec
    cvg.QApplication.activeModalWidget = real
check("busy sheet: renders inside exec() only request a draw (even when "
      "the sheet is not reported as modal)",
      seen.get("force") == 0 and seen.get("request") == 1
      and seen.get("defer", 0) >= 1, str(seen))
check("busy result returned and the defer scope closed",
      r == 42 and cvg._PygfxPane._DEFER == 0)

print("ALL PASS" if not FAILED else f"FAILED: {FAILED}")
sys.stdout.flush()
os._exit(1 if FAILED else 0)
