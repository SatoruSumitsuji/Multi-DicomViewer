# -*- coding: utf-8 -*-
"""自動延長 ends with SaveNext (user 2026-11-30): the line open in the
short-axis is saved + registered and Draw armed for the next line. A line
that 自動延長 itself just rewrote is not saved over with its older open
copy — its short-axis is only left and Draw armed. Fake viewer, fake HOME.

    python tools/test_batch_save_next.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


class FakeViewer:
    def __init__(self, path, can=True, edit_vid=""):
        self.calls = []
        self._cpr = object()
        self._m = {"_cpr_saved": path}
        self._can = can
        self._coro_edit_vid = edit_vid
        self._coronary_mpr_pending = False

    def _cpr_can_save(self):
        return self._can

    def _cpr_source_measure(self):
        return self._m

    def _cpr_register_to_tree(self, *a, **k):
        self.calls.append("savenext")
        return True

    def _exit_cpr(self, keep_view=False):
        self.calls.append("exit")
        self._cpr = None

    def _coro_edit_end(self):
        self.calls.append("edit_end")

    def _coronary_draw(self):
        self.calls.append("draw")


d = tempfile.mkdtemp()
pa, pb = os.path.join(d, "01.cpr.json"), os.path.join(d, "02.cpr.json")

v = FakeViewer(pa)
f = MainWindow._cpr_open_file(v)
check("the open line's file is found", f == pa, f)
MainWindow._batch_save_next(None, v, {"changed": {"x": pb}}, f)
check("an open line 自動延長 did not touch: SaveNext (saved + Draw armed)",
      v.calls == ["savenext"], v.calls)

v = FakeViewer(pa)
MainWindow._batch_save_next(None, v, {"changed": {"x": pa}},
                            MainWindow._cpr_open_file(v))
check("an open line 自動延長 rewrote: not saved over, left + Draw armed",
      v.calls == ["exit", "edit_end", "draw"], v.calls)

v = FakeViewer(pa, edit_vid="lad")
MainWindow._batch_save_next(None, v, {"changed": {"lad": pb}}, "")
check("… also when known by its tree vessel id", "savenext" not in v.calls
      and "draw" in v.calls, v.calls)

v = FakeViewer(pa, can=False)
MainWindow._batch_save_next(None, v, {"changed": {}}, "")
check("nothing to save: nothing done", v.calls == [], v.calls)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
