# -*- coding: utf-8 -*-
"""SaveEdit (user 2026-11-30): a button LEFT of SaveNext on the CPR row
(both viewers) — the line is saved + registered as SaveNext does, then the
SAME line is selected and opened for editing again (its short axis kept
where it was) so more can be changed. A cancelled save changes nothing.
No image / patient data needed; fake HOME.

    python tools/test_cpr_save_edit.py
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
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# ---- the button: left of SaveNext, both viewers, the Save outline ---------
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8")
    a = s.find("row.addWidget(self._cpr_save_edit_btn)")
    b = s.find("row.addWidget(self._cpr_register_btn)")
    check(f"{f}: SaveEdit just left of SaveNext, Save outline, wired",
          0 < a < b and 'FitButton(t("SaveEdit"))' in s
          and 'self._cpr_save_edit_btn.setStyleSheet(self._save_exit_sty('
              '"save"))' in s
          and "self._cpr_save_edit()" in s
          and "self._cpr_save_edit_btn.setEnabled(self._cpr_can_save())" in s)

v = CTViewer()
check("SaveEdit button built", v._cpr_save_edit_btn is not None
      and v._cpr_save_edit_btn.text() == "SaveEdit")

# ---- the flow (save stubbed; the shell a stand-in) ------------------------
calls = []


class Shell:
    _corotree_win = None

    def coronary_resume_edit(self, vid, state=None):
        calls.append(("resume", vid, state))


class TW:
    def vid_for_path(self, path):
        return {"/x/01.cpr.json": "v01"}.get(path, "")


sh = Shell()
v.window = lambda: sh
v._coronary_sync_ui = lambda: None
ST = {"ctrl": [[0, 0, 0], [1, 0, 0]], "ref_up": [0, 0, 1],
      "state": {"idx": 7, "rot": 30.0}}
v._cpr_state_dict = lambda: ST
SAVED = {"ok": True}


def _reg(save_as=False, rearm=True):
    calls.append(("save", rearm))
    return SAVED["ok"]


v._cpr_register_to_tree = _reg

# a line being edited (resumed from the tree)
v._coro_edit_vid = "lad"
calls.clear()
v._cpr_save_edit()
check("edited line: saved (no re-arm: the line stays) then reopened for "
      "editing with the short axis' state",
      calls == [("save", False), ("resume", "lad", ST)], calls)

# a new line: registered → its vid found by its file
v._coro_edit_vid = ""
v._cpr_last_path = "/x/01.cpr.json"
sh._corotree_win = TW()
calls.clear()
v._cpr_save_edit()
check("new line: its new vid (by file) reopened for editing",
      calls == [("save", False), ("resume", "v01", ST)], calls)

SAVED["ok"] = False
calls.clear()
v._cpr_save_edit()
check("save cancelled / failed: nothing reopened",
      calls == [("save", False)], calls)

# ---- the tree: vid_for_path across CTs ------------------------------------
w = ctw.CoronaryTreeWindow(None)
w._use_uid("se-ct")
tree = w._bundle()["tree"]
tree.add_root("lad", "LAD", "LAD", CenterLine.from_points(
    np.array([[0, 0, 0], [10, 0, 0]], float), step_mm=0.5).points)
p = os.path.join(HOME, "LAD.cpr.json")
w._bundle()["paths"]["lad"] = p
check("vid_for_path: the file → its vid; unknown → ''",
      w.vid_for_path(p) == "lad" and w.vid_for_path(p + "x") == ""
      and w.vid_for_path("") == "")

# ---- the shell passes the state on to apply_cpr_data ----------------------
mw = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text(encoding="utf-8")
check("coronary_resume_edit(vid, state=None): the state + ref_up applied",
      "def coronary_resume_edit(self, vid: str, state=None)" in mw
      and '_ad["state"] = state["state"]' in mw
      and "v.apply_cpr_data(_ad, keep_view=True)" in mw)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
