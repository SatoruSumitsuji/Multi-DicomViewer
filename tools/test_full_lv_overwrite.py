# -*- coding: utf-8 -*-
"""A FullLv overwrite keeps what was changed in LVモード (user 2026-11-30).

The FullLv bundled the BldLv snapshot taken on Blood/Endo Exit (or the
loaded BldLv) — from BEFORE the 壁厚 method was switched (3D → 短軸) or 血流
turned off in LVモード — so an overwrite wrote the old state (its .bak held
the version before, as meant). Now the 壁厚 field / mode, the shown overlays
and the LVD are taken from the viewer at save time.

The real CTViewer._full_lv_save on a minimal stand-in (no GL), temp files
only, dialogs patched.

    python tools/test_full_lv_overwrite.py
"""
import base64
import json
import os
import sys
import tempfile
import zlib
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.warning = staticmethod(lambda *a, **k: (_ for _ in ()).throw(
    AssertionError("save failed")))
from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


D = tempfile.mkdtemp(dir=HOME)
PATH = os.path.join(D, "case.FullLv.json")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (PATH, ""))
VOL_SHAPE = (20, 30, 40)


def thick_field(val):
    sub = np.full((4, 5, 6), float(val), np.float32)
    return {"sub": sub, "bbox": (1, 2, 3, 5, 7, 9), "stats": {"max": val}}


def packed_thick(mode, val):
    sub = thick_field(val)["sub"]
    return {"mode": mode, "bbox": [1, 2, 3, 5, 7, 9], "shape": [4, 5, 6],
            "vol_shape": list(VOL_SHAPE),
            "packed": base64.b64encode(zlib.compress(sub.tobytes(), 6))
            .decode("ascii"), "stats": {"max": float(val)}}


# the BldLv snapshot taken on Blood/Endo Exit: 壁厚3D shown, 血流 shown
SNAP = {"type": "lvvol", "series": {"series_uid": "fl-ct"}, "src_dir": "",
        "endo": {"packed": "x"}, "blood": {"packed": "y"},
        "thick": packed_thick("3d", 9.0),
        "view": {"all_blood": False, "lv_blood": True, "epi_border": True,
                 "endo_auto": False}}


class V:
    _full_lv_save = CTViewer._full_lv_save
    _full_lv_bld_current = CTViewer._full_lv_bld_current
    _vol = np.zeros(VOL_SHAPE, np.int16)

    def __init__(self):
        self._full_lv_bld_snapshot = json.loads(json.dumps(SNAP))
        self._lvv_thick_mode = "3d"
        self._lvv_thick_cache = {"3d": thick_field(9.0)}
        self._lvv_mask_on, self._lvv_hl_on = True, False
        self._lvv_epi_show, self._lvv_endo_show = True, False
        self.saved_marks = 0

    def window(self):
        return None

    def _full_lv_missing(self):
        return []

    def _lv_save_dir(self):
        return D

    def _lv_default_stem(self):
        return "case"

    def _full_lv_bld_for_save(self):
        return self._full_lv_bld_snapshot

    def _full_lv_epi_dict(self):
        return {"region": {"packed": "z"}}

    def _unlink_case_variant(self, p):
        pass

    def _full_lv_mark_clean(self):
        self.saved_marks += 1

    def _full_lv_refresh_btn(self):
        pass

    def refresh_ct_mode_bar(self):
        pass


v = V()
v._full_lv_save()
first = json.load(open(PATH, encoding="utf-8"))
check("first save: 壁厚3D, 血流 shown",
      first["bld"]["thick"]["mode"] == "3d"
      and first["bld"]["view"]["lv_blood"])

# in LVモード afterwards: 壁厚 3D → 短軸, 血流 off — then overwrite
v._lvv_thick_mode = "sax"
v._lvv_thick_cache["sax"] = thick_field(7.5)
v._lvv_mask_on = False
v._full_lv_save()
new = json.load(open(PATH, encoding="utf-8"))
bak = json.load(open(PATH + ".bak", encoding="utf-8"))
check("overwrite: the file holds the 壁厚短軸 field (mode sax, its values)",
      new["bld"]["thick"]["mode"] == "sax"
      and new["bld"]["thick"]["stats"]["max"] == 7.5, new["bld"]["thick"])
check("… and 血流 off", not new["bld"]["view"]["lv_blood"]
      and not new["bld"]["view"]["all_blood"])
check("… the masks / valves the snapshot's (unchanged)",
      new["bld"]["endo"] == SNAP["endo"] and new["bld"]["blood"]
      == SNAP["blood"])
check("… the .bak holds the version before (as meant)",
      bak["bld"]["thick"]["mode"] == "3d" and bak["bld"]["view"]["lv_blood"])
check("… the snapshot itself not changed (a copy is bundled)",
      v._full_lv_bld_snapshot["thick"]["mode"] == "3d")

# no wall thickness shown now: none saved
v._lvv_thick_mode = None
v._full_lv_save()
check("壁厚 off at save: no thick in the file",
      "thick" not in json.load(open(PATH, encoding="utf-8"))["bld"])

# read back: the 短軸 field comes back as the shown mode
v._lvv_thick_mode = "sax"
v._full_lv_save()
data = json.load(open(PATH, encoding="utf-8"))


class R:
    _lvv_restore_thick = CTViewer._lvv_restore_thick
    _vol = np.zeros(VOL_SHAPE, np.int16)

    def _lvv_thick_vol_from_sub(self, sub, bbox):
        return sub


r = R()
ok = r._lvv_restore_thick(data["bld"].get("thick"))
check("read back: 壁厚短軸 restored as the shown mode, its values",
      ok and r._lvv_thick_mode == "sax"
      and float(r._lvv_thick_cache["sax"]["sub"].max()) == 7.5)

for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8")
    check(f"{f}: the FullLv save bundles the up-to-date BldLv",
          "bld = self._full_lv_bld_current(" in src
          and "def _full_lv_bld_current(self, bld):" in src)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
