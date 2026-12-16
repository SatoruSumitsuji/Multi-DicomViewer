"""The Draw Line/Point run's progress window (user 2026-12-16): under the
red 「■ Auto-Track 停止」 button at the image centre-top, not at the main
window's top-left; the other Auto-Tracks keep the top-left (their trace is
watched step by step).

    python tools/test_progress_below_stop.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import (QApplication, QHBoxLayout,  # noqa: E402
                             QMainWindow, QWidget)

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.ui.autotrack_progress import (  # noqa: E402
    AutoTrackProgress)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


mw = QMainWindow()
mw.resize(1200, 800)
mw.move(60, 60)
cw = QWidget()
lay = QHBoxLayout(cw)
a, b = QWidget(), QWidget()
lay.addWidget(a)
lay.addWidget(b)
mw.setCentralWidget(cw)
mw.show()
for _ in range(5):
    app.processEvents()

with AutoTrackProgress(mw, name="x", anchor=[a, b], below_stop=True) as pg:
    app.processEvents()
    box = pg._stop_box.frameGeometry()
    dg = pg._dlg.frameGeometry()
    check("below_stop: the window just under the stop button",
          box.bottom() < dg.top() <= box.bottom() + 30, (box, dg))
    check("… centred under it", abs(dg.center().x() - box.center().x()) <= 3,
          (dg.center().x(), box.center().x()))
with AutoTrackProgress(mw, name="x", anchor=[a, b]) as pg:
    app.processEvents()
    g = mw.frameGeometry()
    dg = pg._dlg.frameGeometry()
    check("default: the main window's top-left, as before",
          abs(dg.left() - (g.left() + 24)) <= 2
          and abs(dg.top() - (g.top() + 60)) <= 2, (g, dg))
src = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text("utf-8")
check("Draw Line/Point's run uses it",
      'name=t("Draw Point"),\n                                   anchor=anchor,'
      ' below_stop=True)' in src.replace("\r\n", "\n"))

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
