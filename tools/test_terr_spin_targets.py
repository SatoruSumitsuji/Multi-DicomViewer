# -*- coding: utf-8 -*-
"""Territory review (user 2026-11-30):
- when the VR model is shown, the left pane (the LV short axis) gets Spin=
  at once (head up / feet down) — every review entry goes through
  _terr_vr_rotate, and every click of the Territoryモード button again;
  never in the other modes;
- Territory Calc keeps the Targets (set by hand / loaded from a
  .territory.json) — it used to drop them, so a Calc after loading a saved
  Territory gave the three trunks only.
Synthetic data, fake HOME, no dialogs.

    python tools/test_terr_spin_targets.py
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
from multi_dicomviewer.core import full_lv as full_lv_mod  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# ---- Spin= on the left pane when the review's VR is up ---------------------
ser = LoadedSeries(modality=Modality.CT,
                   volume=np.zeros((40, 60, 60), np.int16),
                   spacing_mm=(0.5, 0.5), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=0.5, patient_basis=None,
                   series_uid="spin-uid")
v = ctv.CTViewer()
v.load_series(ser, "spin")
v._set_mode("3D")
app.processEvents()
spun, refreshed = [], []
v._spin_eq_snap_pane = lambda key: spun.append(key) or True
v._spin_eq_refresh = lambda keys: refreshed.append(tuple(keys))
v._territory_display = True
v._vr_on = {"A": False, "B": True}            # the VR up on the right pane
v._terr_vr_rotate()
check("review VR up: Spin= on the left pane (A) only, then redrawn",
      spun == ["A"] and refreshed == [("A",)], (spun, refreshed))
spun.clear()
refreshed.clear()
v._vr_on = {"A": True, "B": True}             # a VR on the left too
v._terr_vr_rotate()
check("… not on a VR left pane", spun == [], spun)
spun.clear()
v._territory_display = False
v._vr_on = {"A": False, "B": True}
v._terr_vr_rotate()
check("… not outside the review", spun == [], spun)
# every click of the Territoryモード button while in the review: Spin= again
v._territory_display = True
v._vr_on = {"A": False, "B": True}
spun.clear()
v._ct_mode_clicked("territory")
v._ct_mode_clicked("territory")
check("Territoryモード clicked (in the review): Spin= on A each time",
      spun == ["A", "A"], spun)
# the other modes' buttons never Spin=
v._territory_display = False
for k in ("standard", "lv", "coronary"):
    spun.clear()
    v._ct_mode_sel = k
    v._ct_mode_clicked(k)
    check(f"{k} button: no Spin=", spun == [], spun)
    v._terr_spin_left()
    check(f"… _terr_spin_left is a no-op in {k}", spun == [], spun)

# ---- Territory Calc keeps the Targets --------------------------------------
w = ctw.CoronaryTreeWindow(None)
w._use_uid("calc-uid")
w._compute_territory = lambda calc=False: None    # (no engine here)
TG = [{"vid": "lad", "idx": 5, "hidden": False, "name": "T1"}]
full = {"format": full_lv_mod.FORMAT, "src": {"series_uid": "calc-uid"}}
w._targets = [dict(x) for x in TG]
w.load_full_lv(full, keep_targets=True)
check("Calc (keep_targets): the Targets stay", w._targets == TG, w._targets)
w.load_full_lv(full)
check("a new FullLv loaded (not Calc): the Targets cleared as before",
      w._targets == [], w._targets)
src = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text(
    encoding="utf-8")
i = src.index("    def ct_territory_compute(")
check("ct_territory_compute loads the FullLv with keep_targets=True",
      "keep_targets=True" in src[i:i + 4000])

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
