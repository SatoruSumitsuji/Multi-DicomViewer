# -*- coding: utf-8 -*-
"""SyncCT starts with Spin= on the left pane of BOTH CTs (user 2026-12-11).

In the usual SyncCT use the left pane is the short axis and the right pane
the long axis; the first SyncCT view now shows both short axes head up / feet
down (as the Spin= button does), the long axes untouched. The same after the
bar's 位置合わせ (re-alignment). The roll is applied once per CT (not
mirrored onto the other CT a second time by the link).

Two real CT viewers (VTK; pygfx where installed — the Mac test venv) in the
main window's SyncCT start (Tools ▸ SyncCT) with the MV-AoV alignment and
the same-scale lock; synthetic volumes, no dialog.

    python tools/test_syncct_start_spin_left.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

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
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_axis import LVAxis  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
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


def unit(x):
    x = np.asarray(x, float)
    return x / np.linalg.norm(x)


def mk(cls, uid, shape, px, sl, apex, mv, tilt):
    s = LoadedSeries(modality=Modality.CT,
                     volume=np.full(shape, -100.0, np.float32),
                     spacing_mm=(px, px), cine_fps=None, window=800.0,
                     level=200.0, slice_mm=sl, patient_basis=None,
                     series_uid=uid)
    v = cls()
    v.resize(1200, 700)
    v.show()
    v.load_series(s, uid)
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    v._lv_apex = np.asarray(apex, float)
    v._lv_valves = {"mitral": (np.asarray(mv, float),), "aortic": None}
    ax0 = unit(v._lv_valves["mitral"][0] - v._lv_apex)
    e1 = unit(np.cross(ax0, [1.0, 0.0, 0.0]))
    t = np.radians(tilt)
    ax = LVAxis.from_frame(v._lv_apex, np.cos(t) * ax0 + np.sin(t) * e1, e1)
    ax.length_mm = float(np.linalg.norm(v._lv_valves["mitral"][0]
                                        - v._lv_apex))
    v._lvv_epi_surf = SimpleNamespace(axis=ax)
    return v


def view_state(v, key):
    if hasattr(v, "_roll"):
        return float(v._roll[key])
    return tuple(round(x, 9) for x in
                 v.pane[key].ren.GetActiveCamera().GetViewUp())


def run(cls, tag):
    # an apex → MV-AoV line slanted like a heart (not along the body axis),
    # so the short axis has a head-foot direction to turn upright
    a = mk(cls, tag + "-md", (110, 100, 100), 0.5, 0.8,
           [24.0, 22.0, 16.0], [52.0, 40.0, 60.0], 6.0)
    b = mk(cls, tag + "-es", (95, 80, 80), 0.7, 1.0,
           [28.0, 26.0, 18.0], [50.0, 42.0, 52.0], -5.0)
    w = MainWindow()
    w._syncview_ct_viewers = lambda: [a, b]
    w._sv_ask_start_mode = lambda pts: "mv"
    w._toggle_syncview()
    app.processEvents()
    check(f"{tag}: SyncCT on", w._syncview_link is not None)
    for v, nm in ((a, "left CT"), (b, "right CT")):
        check(f"{tag}: {nm}: the left pane has a head-foot direction",
              v._spin_eq_foot_dir("A") is not None)
        b_before = view_state(v, "B")
        check(f"{tag}: {nm}: left pane already Spin= (a 2nd Spin= changes "
              f"nothing)", v._spin_eq_snap_pane("A") is False)
        check(f"{tag}: {nm}: right pane (long axis) not rolled",
              view_state(v, "B") == b_before)
    # 位置合わせ again (the bar) → Spin= on the left again
    w._sv_realign()
    app.processEvents()
    for v, nm in ((a, "left CT"), (b, "right CT")):
        check(f"{tag}: 位置合わせ again: {nm}: left pane Spin=",
              v._spin_eq_snap_pane("A") is False)
    w._stop_syncview()
    for x in (a, b, w):
        x.close()
    app.processEvents()


# The same view without the new step would need a roll (the check is real).
ran = 0
for cls, tag in ((VtkViewer, "VTK"), (GfxViewer, "pygfx")):
    if cls is None:
        print(f"SKIP {tag} (not installed)")
        continue
    v0 = mk(cls, tag + "-pre", (110, 100, 100), 0.5, 0.8,
            [24.0, 22.0, 16.0], [52.0, 40.0, 60.0], 6.0)
    from multi_dicomviewer.ui import sync_view as sv
    sv.center_on_point([v0, v0], "mv")
    app.processEvents()
    check(f"{tag}: (control) after the alignment alone the left pane is "
          f"NOT upright", v0._spin_eq_snap_pane("A") is True)
    v0.close()
    run(cls, tag)
    ran += 1
check("at least one viewer ran", ran >= 1)

mw = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text("utf-8")
i_spin = mw.index("        self._sv_spin_left(viewers)\n"
                  .replace("\n", "\r\n" if "\r\n" in mw else "\n"))
i_link = mw.index("self._syncview_link = _sv.SyncViewLink(")
check("Spin= runs before the link is made (not mirrored twice)",
      i_spin < i_link)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
