# -*- coding: utf-8 -*-
"""Memory budget in the real main window (user 2026-12-09).

A real MainWindow (2 × 3 panes) with a small 1.5 GB budget and the 3DCT
count cap at 4; synthetic 150-slice CTs and 200-frame angio runs are put
through the real load-finish path (_finish_open_series):
- each pane records its ESTIMATED RAM (raw × factor + overhead), not the raw
  bytes;
- the newest pane is always live; a 3DCT is never made a still by the
  budget (user 2026-12-21: the 3DCT count cap alone decides) — its memory
  counts, so the least-recently-used angio runs give way;
- a CT mid-LV-analysis is never frozen — over the budget the status bar says
  so;
- raising the budget in Settings (saved + applied) lets more stay live.

    python tools/test_mem_budget_mainwindow.py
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
from multi_dicomviewer.core import mem_budget as mb  # noqa: E402
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries, XAPlane  # noqa: E402
from multi_dicomviewer.core.study_model import Modality, Series  # noqa: E402

for _n in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, _n,
            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


settings.save_live_caps({"CT": 4})
settings.save_mem_budget(False, 1.5)
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402
from multi_dicomviewer.viewers.xa_viewer import XAViewer  # noqa: E402

# The panes of this test window are not visible on screen, and the angio
# viewer's snapshot takes the VISIBLE canvases only (None here) — so an
# angio pane could never become a still in this test. Grab the viewer
# instead (what the real, visible pane gives).
XAViewer.snapshot = lambda self: self.grab()

m = MainWindow()
m.resize(1400, 900)
m.show()
app.processEvents()
m._apply_layout("2x3")
app.processEvents()
GB = mb.GB
check("budget read at start", m._mem_budget == int(1.5 * GB))


def ct(uid, n=150):
    vol = np.full((n, 512, 512), -100.0, np.float32)
    s = Series(series_uid=uid, modality=Modality.CT, description=uid)
    ld = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.4, 0.4),
                      cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                      patient_basis=None, series_uid=uid)
    return s, ld


def xa(uid, f=200):
    vol = np.zeros((f, 512, 512), np.uint8)
    pl = XAPlane("A", "", None, f, vol)
    pl._ready[:] = True
    s = Series(series_uid=uid, modality=Modality.XA, description=uid)
    ld = LoadedSeries(modality=Modality.XA, volume=vol, spacing_mm=(0.3, 0.3),
                      cine_fps=15.0, window=255.0, level=128.0, slice_mm=None,
                      patient_basis=None, series_uid=uid, xa_planes=[pl])
    return s, ld


def live_total():
    return sum(m._pane_mem(p) for p in m._live_panes())


def load(pane, pair):
    s, ld = pair
    m._finish_open_series(pane, s, ld)
    for _ in range(5):
        app.processEvents()


P = m._panes
est_ct = mb.footprint_bytes(150 * 512 * 512 * 4, "CT")
over = []
for i in range(3):
    load(P[i], ct(f"ct{i}"))
    over.append(live_total() <= m._mem_budget)
check("pane records the estimated RAM (not raw bytes)",
      m._pane_mem(P[0]) == est_ct or P[0].is_still(),
      f"{m._pane_mem(P[0]) / 1e6:.0f} MB vs est {est_ct / 1e6:.0f} MB")
live_ct = [p for p in P[:3] if not p.is_still()]
check("3 CTs, the 3DCT count cap 4: all 3 live",
      len(live_ct) == 3, str([p.is_still() for p in P[:3]]))

load(P[3], xa("xa0"))
load(P[4], xa("xa1"))
check("angio shares the budget: over it the older angio gives way, the "
      "3DCTs never; the newest live",
      P[3].is_still() and not P[4].is_still()
      and not any(p.is_still() for p in P[:3]),
      f"{live_total() / GB:.2f} GB "
      + str([p.is_still() for p in P[:5]]))

# an LV session is protected
P[2]._cur_viewer.lv_active = lambda: True
load(P[5], ct("ct_big", 400))
check("a CT mid-LV-analysis is never frozen", not P[2].is_still())
check("…newest live", not P[5].is_still())
check("…4 3DCTs (the cap) all live though over the budget",
      not any(p.is_still() for p in (P[0], P[1], P[2], P[5])),
      f"{live_total() / GB:.2f} GB")
for _ in range(5):
    app.processEvents()
msg = m.statusBar().currentMessage()
check("…over the budget → the status bar says so",
      live_total() <= m._mem_budget or "GB" in msg, msg)
P[2]._cur_viewer.lv_active = lambda: False

# raising the budget in Settings lets more stay live
settings.save_mem_budget(False, 6.0)
m._apply_saved_settings()
check("Settings → budget re-read", m._mem_budget == int(6.0 * GB))
load(P[0], ct("ct_again"))
load(P[1], ct("ct_again2"))
live_now = [p for p in P if not p.is_still() and p.current_viewer() is not None]
check("with 6 GB, more panes stay live",
      len(live_now) >= 4 and live_total() <= m._mem_budget,
      f"{len(live_now)} live, {live_total() / GB:.2f} GB")

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
