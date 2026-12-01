# -*- coding: utf-8 -*-
"""Blood/Endo Exit warns only when something would be lost (user 2026-12-01:
「保存せず Exit したら…」 came up even right after BldLv.json was saved —
Blood always warned, while Epi / Endo compare with what was saved).
The Exit now compares the BldLv.json content (save time and display
toggles left out) with the one at the last Save.
Fake host on the real CTViewer methods; fake HOME; no dialogs.

    python tools/test_bldlv_exit_saved.py
"""
import os
import sys
import tempfile
import types
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import (QApplication, QFileDialog,  # noqa: E402
                             QMessageBox)

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


asked = []
QMessageBox.exec = lambda self: asked.append(self.text()) or 0
QMessageBox.clickedButton = lambda self: None          # = Cancel
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.warning = staticmethod(lambda *a, **k: None)
OUT = os.path.join(HOME, "case.BldLv.json")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (OUT, ""))


class Host:
    pass


h = Host()
h.data = {"type": "lvvol", "apex": [1.0, 2.0, 3.0], "volume_ml": 120.0,
          "view": {"all_blood": True}, "saved_at": "20261201;1000"}
h._lvv = {"apex": [1.0, 2.0, 3.0]}
h._lvv_build_dict = lambda warn=True: dict(h.data)
h._lv_current_submode = lambda: "blood"
h.window = lambda: None
h.left = []
h._lvv_observe_exit = lambda: h.left.append(True)
h._lv_update_submode_ui = lambda: None
h._lv_save_dir = lambda: HOME
h._lv_default_stem = lambda: "case"
h._unlink_case_variant = lambda p: None
for nm in ("_lvv_content_sig", "_lvv_do_save", "_lv_submode_exit"):
    setattr(h, nm, types.MethodType(getattr(CTViewer, nm), h))


def exit_asks():
    asked.clear()
    h._lv_submode_exit()
    return bool(asked)


check("not saved yet: Exit asks", exit_asks())
h._lvv_do_save()
check("… saved (the file is written)", os.path.isfile(OUT))
check("saved just now: Exit does NOT ask (and leaves)",
      not exit_asks() and h.left == [True], (asked, h.left))
h.data["view"] = {"all_blood": False}
h.data["saved_at"] = "20261201;1100"
check("only a display toggle / the time differs: still no ask",
      not exit_asks())
h.data["volume_ml"] = 125.0
check("changed after the Save: Exit asks", exit_asks())
h._lvv_do_save()
check("saved again: no ask", not exit_asks())

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
