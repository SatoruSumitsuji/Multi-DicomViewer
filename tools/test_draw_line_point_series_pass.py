"""D9 (user 2026-12-16): the Shift series must reach the calculation through
the real MainWindow.coronary_seed_trace — its `series` was overwritten by
the DICOM series meta, so every point ran as a single point (a single LAD
point grew into D9). The DICOM meta still goes to the registration; a
malformed series is logged, never dropped silently.

    python tools/test_draw_line_point_series_pass.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.core import settings  # noqa: E402
from multi_dicomviewer.ui import autotrack_progress  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


class FakeProgress:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, *a, **k):
        pass

    def set_status(self, *a, **k):
        pass

    def cancelled(self):
        return False

    def run(self, fn, status=""):
        return fn()


autotrack_progress.AutoTrackProgress = FakeProgress
GOT = {}


def fake_trace(vol, dims, seeds, **kw):
    GOT["trace"] = kw
    return "RES"


st.trace_from_seeds = fake_trace
META = {"series_uid": "dicom-uid", "desc": "x"}
fself = SimpleNamespace(
    _viewer_next_dir=lambda viewer: HOME,
    _seed_trace_prep=lambda viewer, seeds: ("W", dict(META), "src", [], [],
                                            None, None),
    _seed_trace_finish=lambda *a, **k: GOT.update(finish=a, fin_kw=k)
    or {"ok": 1})
viewer = SimpleNamespace(_vol=np.zeros((4, 4, 4), np.int16),
                         _dims=(0.5, 0.5, 0.5), pane={},
                         _cc_on=lambda: True)
seeds = [np.array([1.0, 1.0, 1.0]), np.array([2.0, 1.0, 1.0]),
         np.array([3.0, 1.0, 1.0])]
SER = [{"idx": [0, 1, 2],
        "plane": (np.zeros(3), np.array([0.0, 0.0, 1.0]), 5.0)}]
out = MainWindow.coronary_seed_trace(fself, viewer, seeds,
                                     groups=["LAD"] * 3, series=SER)
check("the Shift series reaches trace_from_seeds unchanged",
      GOT.get("trace", {}).get("series") is SER,
      GOT.get("trace", {}).get("series"))
fin = GOT.get("finish") or ()
check("… and the DICOM series meta still goes to the registration",
      len(fin) == 10 and fin[8] == META and fin[9] == "src", fin[8:])
check("… the run's result handed on", out == {"ok": 1}, out)
check("… and the series too (Make Line, 12-17)",
      (GOT.get("fin_kw") or {}).get("run_series") is SER, GOT.get("fin_kw"))
GOT.clear()
MainWindow.coronary_seed_trace(fself, viewer, seeds, groups=["LAD"] * 3)
check("no series: None passed (single points)",
      GOT.get("trace", {}).get("series") is None)

# a malformed series: logged, not dropped silently
log = []
r = st._series_lines(np.zeros((4, 4, 4)), (1.0, 1.0, 1.0), seeds,
                     dict(META), st.SeedTraceParams(), log)
check("a dict for the series: nothing made, logged",
      r == [] and log and log[0].get("error") == "not a list", log)
log = []
st._series_lines(np.zeros((4, 4, 4)), (1.0, 1.0, 1.0), seeds,
                 ["x", {"idx": [0]}, {"idx": [0, 1], "plane": None}],
                 st.SeedTraceParams(), log)
check("bad entries each logged (idx / < 2 points / plane)",
      [e.get("error") for e in log] == ["bad idx", "< 2 points",
                                         "bad plane"], log)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
