# -*- coding: utf-8 -*-
"""Error records (user 2026-12-03): an uncaught Python error in a Qt mouse
handler no longer ends the app (PyQt6 → qFatal, Qt6Core 0xc0000409); it is
written to ~/.multi-dicomviewer/crash_logs (the traceback + versions), the
same error again is only counted, other threads too, a crash below Python
goes to native_crash.log. Fake HOME, no dialogs.

    python tools/test_crash_log.py
"""
import os
import sys
import tempfile
import threading
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QWidget  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import crash_log, settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


notes = []
crash_log.install()
crash_log.set_notify(notes.append)
D = crash_log.log_dir()
check("folder: under the settings folder (fake HOME)",
      D.startswith(HOME) and D.endswith("crash_logs"), D)
check("hook: sys.excepthook replaced", sys.excepthook is crash_log._hook)


class Boom(QWidget):
    def mousePressEvent(self, e):                # noqa: N802
        raise ValueError("test click error")


w = Boom()
w.resize(100, 100)
w.show()
app.processEvents()
sys.stderr, _err = open(os.devnull, "w"), sys.stderr   # (quiet traceback)
QTest.mouseClick(w, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
app.processEvents()
sys.stderr = _err


def records():
    return sorted(n for n in os.listdir(D) if n.startswith("crash_"))


check("click error: the app goes on (we are still here)", True)
recs = records()
check("click error: one record written", len(recs) == 1, recs)
txt = open(os.path.join(D, recs[0]), encoding="utf-8").read() if recs else ""
check("record: the traceback, the error, where",
      "ValueError: test click error" in txt and "mousePressEvent" in txt
      and "Traceback" in txt, txt[:300])
check("record: versions (Python / Qt / app)",
      "Python " in txt and "Qt " in txt and "Multi-DICOMviewer" in txt)
check("notify: told once with the path",
      len(notes) == 1 and notes[0].endswith(recs[0]), notes)

sys.stderr = open(os.devnull, "w")
for _ in range(5):
    QTest.mouseClick(w, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    app.processEvents()
sys.stderr = _err
check("the same error again: at most 3 records, then only counted",
      len(records()) == 3, records())

done = threading.Event()


def worker():
    try:
        raise KeyError("worker error")
    finally:
        done.set()


sys.stderr = open(os.devnull, "w")
th = threading.Thread(target=worker, name="mdv-test")
th.start()
th.join(5)
sys.stderr = _err
recs = records()
txt = "".join(open(os.path.join(D, n), encoding="utf-8").read()
              for n in recs)
check("thread error: recorded with its thread",
      "KeyError: 'worker error'" in txt and "thread mdv-test" in txt)
check("native crashes: native_crash.log open (faulthandler)",
      os.path.isfile(os.path.join(D, "native_crash.log")))

for i in range(40):                              # only the newest KEEP kept
    crash_log._prune(D)
    open(os.path.join(D, f"crash_2000{i:04d}.txt"), "w").close()
crash_log._prune(D)
check("only the newest 30 records kept", len(records()) == crash_log.KEEP,
      len(records()))
src = (ROOT / "multi_dicomviewer" / "app.py").read_text(encoding="utf-8")
check("app: installed at start, a status-bar note",
      "crash_log.install()" in src and "crash_log.set_notify(" in src)

# ---- VTK / Qt messages kept in session_*.log (user 2026-12-05) -------------
import glob  # noqa: E402

from multi_dicomviewer import app as app_mod  # noqa: E402

app_mod._install_vtk_log_filter()
app_mod._install_qt_message_filter()
vpath = crash_log.vtk_log_start()
from vtkmodules.vtkImagingCore import vtkImageReslice  # noqa: E402

vtkImageReslice().Update()          # a real VTK error: no input
vtxt = open(vpath, encoding="utf-8", errors="replace").read() if vpath else ""
check("VTK's own errors (C++) kept in crash_logs/vtk_*.log",
      os.path.basename(vpath).startswith("vtk_") and "ERR|" in vtxt
      and "vtkImageReslice" in vtxt, vtxt[-300:])
crash_log.VTK_LOG_MAX = 10
crash_log.vtk_log_check()
check("… stopped once over its size limit", crash_log._vtk["path"] == ""
      and "log full" in open(vpath, encoding="utf-8",
                             errors="replace").read())
asrc = (ROOT / "multi_dicomviewer/app.py").read_text("utf-8")
check("app: the VTK log started, size-checked by a timer",
      "crash_log.vtk_log_start()" in asrc
      and "crash_log.vtk_log_check" in asrc)
from PyQt6.QtCore import qWarning  # noqa: E402

qWarning("mdv test qt message")
for _ in range(500):
    crash_log.note("vtk", "the same GL error")
logs = glob.glob(os.path.join(crash_log.log_dir(), "session_*.log"))
txt = open(logs[0], encoding="utf-8").read() if logs else ""
check("a session log in crash_logs", len(logs) == 1, logs)
check("… a Qt message too", "[qt]" in txt and "mdv test qt message" in txt)
check("… the same message 500×: a few lines, counted",
      3 <= txt.count("the same GL error") <= 6 and "(×400)" in txt)
crash_log._note["size"] = crash_log.NOTE_MAX
crash_log.note("vtk", "one more")
crash_log.note("vtk", "and more")
txt = open(logs[0], encoding="utf-8").read()
check("… stops at its size limit", "log full" in txt and "and more" not in txt)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
