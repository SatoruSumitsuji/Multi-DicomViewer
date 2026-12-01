# -*- coding: utf-8 -*-
"""A tool key's caption ("Rotate適応") always shows on BOTH CT panes (user
2026-12-01: with a short-axis / VR open it showed on the active pane only);
on a pane where the key does nothing it is 75 % transparent.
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


def ops():
    """{pane: opacity} of the captions shown (by position: A left)."""
    labs = sorted((lab for lab in pane_toast._toasts if lab.isVisible()),
                  key=lambda lab: lab.x())
    return {k: round(lab.windowOpacity(), 2) for k, lab in zip("AB", labs)}


D = pane_toast.DIM_OPACITY
# (case, setup, tool, expected opacity per pane): faint ONLY where the key
# really does nothing; acting differently = solid
for case, setup, tool, want in (
        ("plain MPR", {}, "ROTATE", (1.0, 1.0)),
        ("plain MPR", {}, "THICK", (1.0, 1.0)),
        ("a short-axis open", {"_cpr": {"idx": 0}}, "ROTATE", (1.0, 1.0)),
        ("a short-axis open", {"_cpr": {"idx": 0}}, "PAGING", (1.0, 1.0)),
        ("a short-axis open", {"_cpr": {"idx": 0}}, "THICK", (D, 1.0)),
        ("a VR on pane A", {"_vr_on": {"A": True, "B": False}}, "PAGING",
         (D, 1.0)),
        ("a VR on pane A", {"_vr_on": {"A": True, "B": False}}, "THICK",
         (D, 1.0)),
        ("a VR on pane A", {"_vr_on": {"A": True, "B": False}}, "ZOOM",
         (1.0, 1.0)),
        ("a VR on pane A", {"_vr_on": {"A": True, "B": False}}, "ROTATE",
         (1.0, 1.0)),
        ("Epi tracing on B", {"_lv": {"pass": "epi", "sax": None,
                                      "pane": "B"}}, "MOVE", (D, 1.0)),
        ("LV short-axis", {"_lv_sax_active": lambda: True}, "PAGING", (D, D)),
        ("LV short-axis", {"_lv_sax_active": lambda: True}, "SPIN",
         (1.0, 1.0))):
    for k in ("_cpr", "_vr_on", "_lv", "_lv_sax_active"):
        if hasattr(v, k):
            delattr(v, k)
    for k, val in setup.items():
        setattr(v, k, val)
    pane_toast.show_tool_toast(v, tool)
    app.processEvents()
    got = ops()
    check(f"{case}: {tool} caption on both panes "
          f"({'faint' if D in want else 'solid'} where it does nothing)",
          shown() == 2 and (got.get("A"), got.get("B")) == want, got)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
