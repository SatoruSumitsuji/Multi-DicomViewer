# -*- coding: utf-8 -*-
"""A single dropped .cpr.json shows the Coronary Tree tab too (user
2026-11-30: a CPR line on screen = the Studies AND the Coronary Tree tab).

The dropped file used to be opened as a short-axis only — the Coronary Tree
panel stayed closed. Now it is loaded into the tree (its source CT's), the
panel opened (tabbed with Studies), and the line on screen is that tree
vessel being edited (no second overlay line, Save writes the same file).
A file already in the tree is not added twice. Temp files only (made-up
names), fake shell / viewer, no real dialog.

    python tools/test_cpr_drop_tree.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for _n in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("unexpected dialog"))))
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


UID = "drop-tree-ct"
D = tempfile.mkdtemp(prefix="mdv_drop_", dir=HOME)


def write(name, x):
    p = os.path.join(D, name + ".cpr.json")
    ctrl = [[x, 0.0, z] for z in (0.0, 10.0, 20.0, 30.0)]
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"format": "MDV-CPR", "version": 1, "type": "cpr",
                   "series": {"series_uid": UID}, "ctrl": ctrl}, f)
    return p


p_lad = write("LAD", 0.0)
p_d1 = write("D1", 20.0)

w = ctw.CoronaryTreeWindow(None)
w._show_source_ct = lambda *a, **k: ""
opened = []


class FakeViewer:
    _vol = object()
    _image = None

    def __init__(self):
        self.applied = []
        self.modes = []

    def apply_cpr_data(self, data, keep_view=False):
        self.applied.append(data)
        return True

    def _ct_mode_auto(self, m):
        self.modes.append(m)


vw = FakeViewer()
mw = MainWindow.__new__(MainWindow)
mw._corotree_win = w
mw._open_coronary_tree = lambda: opened.append(1) or w
mw._coronary_display_uid = lambda uid: True
mw._active = type("P", (), {"current_viewer": lambda self: vw})()
mw.case_series_loaded = lambda uid: True
mw.coronary_overlay_refresh = lambda: None
mw.refresh_ct_mode_bars = lambda: None

MainWindow._open_cpr_files(mw, [p_lad])
app.processEvents()
names = {v.name: vid for vid, v in w._tree.vessels.items()}
check("a dropped .cpr.json: the Coronary Tree panel opened",
      bool(opened))
check("… the line loaded into the tree (its CT's)",
      "LAD" in names and w._bundle()["paths"].get(names.get("LAD"))
      == p_lad, names)
check("… shown on the CT as before (the short-axis of that file)",
      len(vw.applied) == 1 and "_drop_path" not in vw.applied[0]
      and vw.applied[0]["ctrl"][0] == [0.0, 0.0, 0.0])
vid = names.get("LAD")
check("… and it is that tree vessel being edited (no 2nd overlay line, "
      "Save writes the same file under its name)",
      getattr(mw, "_coro_editing_vid", "") == vid
      and getattr(vw, "_coro_edit_vid", "") == vid
      and getattr(vw, "_cpr_last_path", "") == p_lad
      and getattr(vw, "_cpr_suggested_name", "") == "LAD"
      and vw.modes == ["coronary"])
check("… the overlay (the other lines on the CT) on", w._overlay_on)

# dropped again: not added twice
MainWindow._open_cpr_files(mw, [p_lad])
check("dropped again: still one LAD in the tree",
      [v.name for v in w._tree.vessels.values()].count("LAD") == 1
      and getattr(vw, "_coro_edit_vid", "") == vid)

# a second line of the same CT: into the same tree, now the one edited
MainWindow._open_cpr_files(mw, [p_d1])
names = {v.name: vid for vid, v in w._tree.vessels.items()}
check("another line of that CT: same tree, now the one edited",
      set(names) == {"LAD", "D1"}
      and getattr(vw, "_coro_edit_vid", "") == names["D1"], names)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
