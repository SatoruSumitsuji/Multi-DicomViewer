"""While the VR is being built (the crop behind the busy window) the right
pane still shows its MPR with the LV-Blood fill — depth peeling must stay OFF
until the 2-D props are hidden (user 2026-12-14: on during the build, it
peeled the blood fill and a quarter of the pane had no blood colour until
the VR came up). On with the VR, off again after it. Windows (VTK) viewer.

    python tools/test_vr_build_keeps_blood.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM", "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((40, 48, 48), -100.0, np.float32)
vol[10:30, 15:35, 15:35] = 400.0
s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.7, 0.7),
                 cine_fps=None, window=800.0, level=200.0, slice_mm=1.5,
                 patient_basis=None, series_uid="vbb-ct")
v = ctv.CTViewer()
v.resize(1400, 800)
v.show()
v.load_series(s, "vbb")
v._set_mode("3D")
app.processEvents()
pB = v.pane["B"]

seen = {}
real_busy = v._run_busy


def busy(title, text, fn, *a, **k):
    seen.setdefault("peel", []).append(bool(pB.ren.GetUseDepthPeeling()))
    seen.setdefault("mask", []).append(bool(pB.actor_mask.GetVisibility()))
    return real_busy(title, text, fn, *a, **k)


v._run_busy = busy
pB.actor_mask.SetVisibility(True)
check("before: no depth peeling on the MPR pane",
      not pB.ren.GetUseDepthPeeling())
v._vr_set("B", True)
app.processEvents()
check("the VR build ran behind the busy window", bool(seen.get("peel")), seen)
check("during the build: depth peeling OFF (the blood fill not peeled)",
      seen.get("peel") and not any(seen["peel"]), seen)
check("during the build: the blood fill still shown",
      seen.get("mask") and all(seen["mask"]), seen)
check("VR up: depth peeling ON", bool(pB.ren.GetUseDepthPeeling()))
check("VR up: the 2-D blood fill hidden", not pB.actor_mask.GetVisibility())
v._vr_set("B", False)
app.processEvents()
check("VR off: depth peeling OFF again", not pB.ren.GetUseDepthPeeling())

# a second VR on (the parts already built) behaves the same
seen.clear()
v._vr_set("B", True)
app.processEvents()
check("second VR: depth peeling OFF during the build",
      seen.get("peel") and not any(seen["peel"]), seen)
check("second VR: ON once up", bool(pB.ren.GetUseDepthPeeling()))
v._vr_set("B", False)
app.processEvents()

print("OK" if not fails else f"FAILED: {fails}")
v.close()
sys.exit(1 if fails else 0)
