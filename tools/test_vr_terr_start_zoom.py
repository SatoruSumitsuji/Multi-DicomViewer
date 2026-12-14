# -*- coding: utf-8 -*-
"""The Territory review's VR (after Territory Calc) starts 1.2x larger than
the plain VR (user 2026-12-13 1.5x, 2026-12-14 → 1.2x: only the 左室 is drawn in the framed heart
crop, so it looked small). The plain VR start is unchanged. Both viewers
(whichever can be imported here: VTK on Windows, pygfx on the Mac venv).
No dialogs, fake HOME.

    python tools/test_vr_terr_start_zoom.py
"""
import inspect
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


mods = []
for mod in ("ct_viewer", "ct_viewer_pygfx"):
    try:
        mods.append((mod, __import__("multi_dicomviewer.viewers." + mod,
                                     fromlist=["CTViewer"])))
    except Exception as exc:                         # noqa: BLE001
        print(f"(skip {mod}: {type(exc).__name__})")
check("at least one viewer imports", bool(mods))

for mod, m in mods:
    check(f"{mod}: _VR_TERR_ZOOM is 1.2", getattr(m, "_VR_TERR_ZOOM", None) == 1.2)
    src = inspect.getsource(getattr(m.CTViewer, "_vr_set_impl", None)
                            or m.CTViewer._vr_set)
    check(f"{mod}: the VR start uses _VR_TERR_ZOOM",
          "_VR_TERR_ZOOM" in src or "_vr_start_zoom" in src)

    if mod == "ct_viewer":
        # Windows: the fresh camera is Zoom(0.8) for the plain VR and
        # Zoom(0.8 * 1.2) in the Territory review — the expression itself.
        check(f"{mod}: plain start stays Zoom(0.8)",
              "cam.Zoom(0.8 * (_VR_TERR_ZOOM if getattr(" in src)
    else:
        # Mac: the start zoom helper (fresh start + double-click reset).
        class H:
            pass
        h = H()
        f = m.CTViewer._vr_start_zoom
        check(f"{mod}: plain VR starts at 1.0", f(h) == 1.0)
        h._territory_display = False
        check(f"{mod}: plain VR (flag off) starts at 1.0", f(h) == 1.0)
        h._territory_display = True
        check(f"{mod}: Territory VR starts at 1.2", f(h) == 1.2)
        dbl = inspect.getsource(m.CTViewer._on_dblclick)
        check(f"{mod}: double-click reset returns to the start zoom",
              "self._vr_zoom[key] = self._vr_start_zoom()" in dbl)

print("OK" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
