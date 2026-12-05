# -*- coding: utf-8 -*-
"""No 「元の3DCTデータが見つかりません」 while the CT is still being read
(user 2026-11-30): a dropped FullLv.json came up with its CT and LV data,
yet the folder dialog popped — coronary_show_ct gave the folder scan only
~4.5 s, and a big CT takes longer. Now it waits while a scan is running,
and never asks when the CT is there by then. A CT really missing is still
asked for (once). Fake shell, real timers, the dialog patched.

    python tools/test_show_ct_slow_scan.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for _n in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("unexpected dialog"))))
asked = []
QFileDialog.getExistingDirectory = staticmethod(
    lambda *a, **k: asked.append(a[1] if len(a) > 1 else "") or "")
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


SRC = tempfile.mkdtemp(dir=HOME)


def shell(scan_s, found):
    """A fake shell whose folder scan takes *scan_s* seconds; the CT is
    there afterwards when *found*."""
    mw = type("FakeShell", (), {
        "coronary_show_ct": MainWindow.coronary_show_ct,
        # the CT not found: said first, then 探す (user 2026-12-02)
        "_coro_ct_missing_ask": lambda self: True,
        "_coro_drop_cancel_forget": MainWindow._coro_drop_cancel_forget,
        "_coro_drop_cancel_run": MainWindow._coro_drop_cancel_run})()
    st = {"t0": None, "shown": False}
    mw._scans = {}

    def case_open_folders(folders, dicom_only=False, series_uid=""):
        st["t0"] = time.monotonic()
        mw._scans["w"] = (None, None, None, None)

        def done():
            mw._scans.clear()
            st["done"] = True
        QTimer.singleShot(int(scan_s * 1000), done)

    def display(uid):
        if found and st.get("done"):
            st["shown"] = True
            return True
        return False
    mw.case_open_folders = case_open_folders
    mw.case_series_loaded = lambda uid: bool(found and st.get("done"))
    mw._coronary_display_uid = display
    mw.coronary_overlay_refresh = lambda: None
    return mw, st


def run_for(sec):
    t_end = time.monotonic() + sec
    while time.monotonic() < t_end:
        app.processEvents()
        time.sleep(0.02)


# a big CT: the scan takes 7 s (longer than the old 4.5 s)
mw, st = shell(7.0, True)
asked.clear()
mw.coronary_show_ct("uid-slow", SRC, "", prompt=True)
run_for(9.5)
check("a slow scan: no folder dialog while it runs, the CT shown after",
      asked == [] and st["shown"], (asked, st))

# the CT is really not in the folder: asked once after the scan
mw2, st2 = shell(1.0, False)
asked.clear()
mw2.coronary_show_ct("uid-missing", SRC, "", prompt=True)
run_for(6.5)
check("a CT really missing: asked for its folder (once)",
      len(asked) == 1, asked)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
