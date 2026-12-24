# -*- coding: utf-8 -*-
"""LV: Load (Simple View's LV row, user 2026-12-24): every LV file a drop
opens, not only .FullLv.json — .MVAoVLv.json (old .MVLv.json) / .AoVLv.json /
.ApxLv.json / .EpiLv.json / .BldLv.json too, several at once.

- the dialog: multi-select, its first filter lists all those suffixes;
- a .FullLv.json → the shell's _open_full_lv_files (as before);
- part files → _open_lv_analysis_files, ALL in one call (one analysis on one
  CT, as a drop); a FullLv chosen with parts → both, as a drop;
- a .json that is no LV file → nothing opened, a note (no real dialog);
- cancel → nothing;
- both viewers (VTK / Mac pygfx) wire the button to it (source check).

    python tools/test_lv_load_any.py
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

from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import full_lv, settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


D = tempfile.mkdtemp()


def put(name, data):
    p = os.path.join(D, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return p


SER = {"series_uid": "1.2.3.lvload"}
F_FULL = put("case.FullLv.json", {"format": full_lv.FORMAT, "src": SER})
F_MV = put("case.MVAoVLv.json", {"type": "valve", "valve": "mitral",
                                 "series": SER})
F_AOV = put("case.AoVLv.json", {"type": "valve", "valve": "aortic",
                                "series": SER})
F_APX = put("case.ApxLv.json", {"type": "apex", "series": SER})
F_EPI = put("case.EpiLv.json", {"kind": "mdv-lvef", "series": SER})
F_BLD = put("case.BldLv.json", {"type": "lvvol", "series": SER})
F_OLD = put("case.MVLv.json", {"type": "valve", "valve": "mitral",
                               "series": SER})
F_NO = put("other.json", {"hello": 1})

_md = MainWindow.__dict__


class Shell:
    _is_full_lv_json = _md["_is_full_lv_json"]
    _is_lv_analysis_json = _md["_is_lv_analysis_json"]
    _lv_analysis_kind = _md["_lv_analysis_kind"]

    def __init__(self):
        self.full, self.parts = [], []

    def _open_full_lv_files(self, paths, *a, **k):
        self.full.append(list(paths))

    def _open_lv_analysis_files(self, paths, *a, **k):
        self.parts.append(list(paths))


class V:
    _LV_LOAD_FILTER = CPRMixin._LV_LOAD_FILTER
    _lv_load_full_file = CPRMixin._lv_load_full_file

    def __init__(self, shell):
        self._shell = shell

    def window(self):
        return self._shell

    def _lv_series_dir(self):
        return D


DLG = {"ret": [], "log": []}


def _open(parent, title, d, flt, *a, **k):
    DLG["log"].append((title, d, flt))
    return list(DLG["ret"]), ""


NOTES = []
QFileDialog.getOpenFileNames = staticmethod(_open)
QFileDialog.getOpenFileName = staticmethod(
    lambda *a, **k: (_ for _ in ()).throw(AssertionError("single dialog")))
QMessageBox.information = staticmethod(
    lambda *a, **k: NOTES.append(a[2] if len(a) > 2 else "") or 0)


def run(paths):
    sh = Shell()
    DLG["ret"] = paths
    NOTES.clear()
    V(sh)._lv_load_full_file()
    return sh


sh = run([F_FULL])
first = DLG["log"][-1][2].split(";;")[0]
check("the dialog: multi-select, the first filter lists every LV suffix, "
      "from the series folder",
      all(s in first for s in ("*.FullLv.json", "*.MVAoVLv.json",
                               "*.MVLv.json", "*.AoVLv.json", "*.ApxLv.json",
                               "*.EpiLv.json", "*.BldLv.json"))
      and DLG["log"][-1][1] == D, first)
check("a .FullLv.json → _open_full_lv_files (as before)",
      sh.full == [[F_FULL]] and sh.parts == [] and not NOTES)
sh = run([F_EPI])
check("an .EpiLv.json alone → _open_lv_analysis_files",
      sh.parts == [[F_EPI]] and sh.full == [] and not NOTES)
parts = [F_MV, F_AOV, F_APX, F_EPI, F_BLD]
sh = run(parts)
check("MV-AoV + AoV + Apex + Epi + Blood-Endo → ONE call (one analysis)",
      sh.parts == [parts] and sh.full == [])
sh = run([F_OLD])
check("an old .MVLv.json → the parts path", sh.parts == [[F_OLD]])
sh = run([F_FULL, F_EPI])
check("FullLv with a part → both (as a drop)",
      sh.full == [[F_FULL]] and sh.parts == [[F_EPI]])
sh = run([F_NO])
check("a .json that is no LV file → nothing opened, a note",
      sh.full == [] and sh.parts == [] and len(NOTES) == 1)
sh = run([F_NO, F_APX])
check("a non-LV file among LV files → left out, the rest opened",
      sh.parts == [[F_APX]] and not NOTES)
sh = run([])
check("cancel → nothing", sh.full == [] and sh.parts == [] and not NOTES)

for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8").replace("\r\n", "\n")
    check(f"{f}: LV Load wired to _lv_load_full_file, tooltip names the parts",
          "self._lv_full_load_btn.clicked.connect(\n"
          "            lambda _=False: self._lv_load_full_file())" in s
          and "MV-AoV / AoV / Apex / Epi / Blood-Endo の .json" in s)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
