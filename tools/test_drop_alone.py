# -*- coding: utf-8 -*-
"""A .corotree.json or a .FullLv.json dragged & dropped ALONE shows only
itself + its 3-D CT (user 2026-11-30: the other one was loaded by itself):
- corotree drop: the CT's FullLv (still held in the session) is NOT brought
  back, no Territory;
- FullLv drop: a corotree already loaded for the CT is Unloaded (kept, ↻),
  no Territory; dropped TOGETHER with its corotree → Territory as before;
- the Territoryモード button (not a drop) still pairs them;
- a .territory.json drop loads everything (unchanged).
MainWindow's methods on a stand-in shell; no dialogs, fake HOME.

    python tools/test_drop_alone.py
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
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


UID = "1.2.3"
FULL = {"format": "MDV-FullLv", "src": {"series_uid": UID}}


class Tree:
    def __init__(self, n):
        self.vessels = {f"v{i}": object() for i in range(n)}


class Dock:
    def __init__(self, full=None, tree_n=0):
        self._by_uid = {UID: {"full_lv": full, "full_lv_path": "c.FullLv.json"
                              if full else ""}}
        self._full_lv_data = full
        self._tree = Tree(tree_n)
        self.calls = []

    def load_file(self, p):
        self.calls.append(("load_file", p))
        self._full_lv_data = None            # as the real one: FullLv dropped
        self._by_uid[UID]["full_lv"] = None
        return True

    def active_uid(self):
        return UID

    def _set_overlay(self, on):
        self.calls.append(("overlay", on))

    def full_lv_for_series(self, uid):
        return self._full_lv_data

    def load_full_lv(self, d, src_path=""):
        self.calls.append(("load_full_lv", src_path))
        self._full_lv_data = d
        return True

    def set_territory_color(self, on):
        self.calls.append(("terr_color", on))

    def unload_for_series(self, uid, kind):
        self.calls.append(("unload", kind))
        return True


class Shell:
    def __init__(self, dock):
        self.w = dock
        self.calls = []
        self._full_lv_edit_pending = set()

    def _open_coronary_tree(self):
        return self.w

    def _poll_full_lv_apply(self, uid, data, n):
        self.calls.append("territory")

    def _poll_set_bottom_ctx(self, uid, ctx, name, n):
        self.calls.append(("ctx", ctx))

    def coronary_show_ct(self, *a, **k):
        self.calls.append("show_ct")

    def refresh_ct_mode_bars(self):
        pass

    def _full_lv_to_files(self, d):
        return {"epi": {}}

    def _poll_full_lv_edit(self, uid, files, fname, n):
        self.calls.append(("lv_edit", fname))

    # a drop can be taken back if its CT is not found (user 2026-12-02)
    _coro_drop_snapshot = MainWindow._coro_drop_snapshot
    _coro_drop_register = MainWindow._coro_drop_register
    _coro_drop_cancel_add = MainWindow._coro_drop_cancel_add


open_coro = MainWindow._open_coronary_tree_file
open_full = MainWindow._open_full_lv_files

# ---- corotree dropped alone, the CT's FullLv still in the session ---------
sh = Shell(Dock(full=FULL, tree_n=3))
open_coro(sh, os.path.join(HOME, "c.corotree.json"), drop=True)
check("corotree drop: the FullLv not brought back",
      not any(c[0] == "load_full_lv" for c in sh.w.calls)
      and sh.w._full_lv_data is None, sh.w.calls)
check("… no Territory; the coronary screen, 領域色 off",
      "territory" not in sh.calls and ("ctx", "coronary") in sh.calls
      and ("terr_color", False) in sh.w.calls, (sh.calls, sh.w.calls))

# ---- the Territoryモード button (not a drop) still pairs them ------------
sh = Shell(Dock(full=FULL, tree_n=3))
open_coro(sh, os.path.join(HOME, "c.corotree.json"), to_territory=True)
check("Territoryモード (not a drop): the FullLv back → Territory",
      any(c[0] == "load_full_lv" for c in sh.w.calls)
      and "territory" in sh.calls, (sh.calls, sh.w.calls))

# ---- FullLv dropped alone, a corotree loaded for the CT earlier -----------
p_full = os.path.join(HOME, "c.FullLv.json")
import json  # noqa: E402
with open(p_full, "w", encoding="utf-8") as f:
    json.dump(FULL, f)
sh = Shell(Dock(full=None, tree_n=3))
open_full(sh, [p_full], drop=True, tree_dropped=False)
check("FullLv drop alone: the loaded corotree Unloaded (kept), not shown",
      ("unload", "tree") in sh.w.calls and ("overlay", True) not in sh.w.calls,
      sh.w.calls)
check("… no Territory: the editable LV screen",
      "territory" not in sh.calls
      and any(isinstance(c, tuple) and c[0] == "lv_edit" for c in sh.calls),
      sh.calls)

# ---- FullLv dropped TOGETHER with its corotree → Territory ----------------
sh = Shell(Dock(full=None, tree_n=3))
open_full(sh, [p_full], drop=True, tree_dropped=True)
check("FullLv + corotree dropped together: both → Territory",
      "territory" in sh.calls and ("unload", "tree") not in sh.w.calls,
      (sh.calls, sh.w.calls))

# ---- the FullLv Load button (not a drop): unchanged ------------------------
sh = Shell(Dock(full=None, tree_n=3))
open_full(sh, [p_full])
check("FullLv Load button (not a drop): unchanged (tree kept → Territory)",
      "territory" in sh.calls and ("unload", "tree") not in sh.w.calls,
      (sh.calls, sh.w.calls))

# ---- the drop entry passes drop=True; territory.json drop unchanged --------
src = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text(
    encoding="utf-8")
check("drop entry: corotree / FullLv opened as drops",
      "self._open_coronary_tree_file(p, drop=True)" in src
      and "self._open_full_lv_files(full_files, drop=True," in src
      and "tree_dropped=bool(ct_files))" in src)
check(".territory.json drop: still loads the corotree + Territory",
      "self._open_coronary_tree_file(coro_path, to_territory=False)" in src
      and "self._poll_territory_load(uid, path, 0)" in src)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
