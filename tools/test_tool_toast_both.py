# -*- coding: utf-8 -*-
"""A tool key's caption ("Rotate適応") always shows on BOTH CT panes (user
2026-12-01: with a short-axis / VR open it showed on the active pane only).
Fake HOME; two plain widgets as the panes' frames.

    python tools/test_tool_toast_both.py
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

from PyQt6.QtWidgets import QApplication, QWidget  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui import pane_toast  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


class V:
    pass


v = V()
fa, fb = QWidget(), QWidget()
for w, x in ((fa, 100), (fb, 600)):
    w.setGeometry(x, 100, 400, 400)
    w.show()
app.processEvents()
v._frames = {"A": fa, "B": fb}
v._active_pane = "A"


def shown():
    return sum(1 for lab in pane_toast._toasts if lab.isVisible())


for case, setup in (("plain MPR", {}),
                    ("a short-axis open", {"_cpr": {"idx": 0}}),
                    ("a VR on one pane", {"_vr_on": {"A": True, "B": False}})):
    for k in ("_cpr", "_vr_on"):
        if hasattr(v, k):
            delattr(v, k)
    for k, val in setup.items():
        setattr(v, k, val)
    for tool in ("ROTATE", "PAGING", "ZOOM"):
        pane_toast.show_tool_toast(v, tool)
        app.processEvents()
        check(f"{case}: {tool} caption on both panes", shown() == 2, shown())

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
