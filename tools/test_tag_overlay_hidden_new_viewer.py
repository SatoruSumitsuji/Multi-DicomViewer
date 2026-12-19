"""DICOM tag overlay on a CT dropped onto an image pane while 「DICOM情報」 is
OFF (user 2026-12-19, Mac): the new pygfx CT viewer got only the empty
keyword list — which it can't take as 'hidden': it fell back to its default
6 tags (Patient's Name … Series Description) although the overlay was off;
DICOM情報 on then showed the user's whole selection. Now every new /
re-shown viewer gets the shown-hidden state too:

- dropped with DICOM情報 off → no tags; DICOM情報 on → the saved selection;
- dropped with DICOM情報 on → the saved selection at once.

pygfx (the Mac viewer) — skipped where pygfx is not installed.
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_tagov_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QFileDialog, QMenu,  # noqa: E402
                             QMessageBox)

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
QMenu.exec = lambda *a, **k: None
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


src = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text(
    encoding="utf-8")
check("every keyword push to a viewer also pushes the shown / hidden state",
      src.count("self._push_overlay_hidden(") == 3
      and "def _push_overlay_hidden(self, viewer)" in src)

try:
    import multi_dicomviewer.viewers.ct_viewer_pygfx as cvp
except Exception as exc:                                 # noqa: BLE001
    print(f"(skip the viewer part: no pygfx here — {type(exc).__name__})")
    print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
    sys.stdout.flush()
    os._exit(1 if fails else 0)

USER_KW = ["PatientName", "PatientID", "StudyDate", "SeriesDescription",
           "SeriesNumber", "InstanceNumber", "Manufacturer", "Modality",
           "SliceThickness", "StudyDescription"]
by = settings.load_tag_keywords_by_modality()
by["CT"] = list(USER_KW)
settings.save_tag_keywords_by_modality(by)

import make_test_data as mk  # noqa: E402
from multi_dicomviewer.ui import main_window as mwmod  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

mwmod._CTViewer = cvp.CTViewer          # the Mac viewer
D = os.path.join(HOME, "data")
mk.make_ct(D, slices=30, size=64)


def wait(cond, ms=30000):
    for _ in range(ms // 50):
        if cond():
            return True
        QTest.qWait(50)
    return cond()


def drop_ct(m, pane):
    m._load_paths([os.path.join(D, "ct")], pane)
    ok = wait(lambda: pane.shown_series_uid() is not None)
    QTest.qWait(300)
    return ok, pane.current_viewer()


# ---- dropped while DICOM情報 is off ------------------------------------------
m = MainWindow()
m.resize(1400, 900)
m.show()
app.processEvents()
m._set_overlay_shown(False)                      # DICOM情報 off
pane = m._panes[0]
ok, v = drop_ct(m, pane)
check("DICOM情報 off, a CT dropped onto the empty pane: shown",
      ok and isinstance(v, cvp.CTViewer), type(v).__name__)
check("… no tags drawn (was: the default 6)",
      v is not None and not v._tags_on, (v._tags_on, v._tag_keywords))
m._set_overlay_shown(True)                       # DICOM情報 on
app.processEvents()
check("… DICOM情報 on → the saved selection, shown",
      v._tags_on and v._tag_keywords == USER_KW, v._tag_keywords)
m.close()
app.processEvents()

# ---- dropped while DICOM情報 is on -------------------------------------------
m2 = MainWindow()
m2.resize(1400, 900)
m2.show()
app.processEvents()
pane2 = m2._panes[0]
ok, v2 = drop_ct(m2, pane2)
check("DICOM情報 on, a CT dropped: the saved selection at once",
      ok and v2 is not None and v2._tags_on
      and v2._tag_keywords == USER_KW, (ok, getattr(v2, "_tag_keywords", 0)))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
