# -*- coding: utf-8 -*-
"""A rename onto the name of a line taken off the Coronary Tree list (user
2026-12-20: LAD 「リストから消去」, then another line renamed 「LAD」 was told
the name was taken — the list showed no LAD — and then showed 「LAD」 though
its file kept the old name).

* 「リストから消去」 / 全消去 keep the files; a rename onto such a file this
  session moves it to _deleted (as 上書き) without asking, the line's file
  becomes LAD.cpr.json.
* a file no listed line uses and not taken off the list → asked as before;
  「変更しない」 → the line keeps its OLD name (list = file).
* the name of another listed line → 名前が重複 (as before), the old name back.
* 全消去 forgets the lines' paths: their files are no longer "used".
* 役割 ▸ LAD with the name → the same.
Temp files only (made-up names), no real dialog.

    python tools/test_rename_after_list_remove.py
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

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def line(a, b, n=41):
    return np.linspace(np.asarray(a, float), np.asarray(b, float), n)


def setup(extra=()):
    d = tempfile.mkdtemp(prefix="mdv_rlr_")

    def write(name):
        p = os.path.join(d, name + ".cpr.json")
        json.dump({"format": "MDV-CPR", "ctrl": [[0, 0, 0], [0, 0, 9]]},
                  open(p, "w", encoding="utf-8"))
        return p
    w = ctw.CoronaryTreeWindow(None)
    w._warns = []
    w._warn = lambda m: w._warns.append(m)
    w._clash = []
    w._clash_answer = None
    w._ask_name_clash = lambda f, can_overwrite=True: (
        w._clash.append((f, can_overwrite)), w._clash_answer)[1]
    w._use_uid("1.2.9")
    b = w._bundle()
    tr = b["tree"]
    tr.add_root("a", "LAD", "LAD", line([0, 0, 0], [0, 0, 40]))
    tr.add_vessel("x", "02", "branch", line([5, 0, 0], [5, 0, 40]))
    b["paths"]["a"] = write("LAD")
    b["paths"]["x"] = write("02")
    for nm in extra:
        write(nm)
    w._populate()
    return w, b, tr, d


def rename(w, vid, name):
    w._rename_commit(vid, name)
    for _ in range(5):
        app.processEvents()


def remove(w, vid, mode):
    w._ask_delete_mode = lambda *a, **k: mode
    w._tree_w.clearSelection()
    w._item_for_vid(vid).setSelected(True)
    w._delete_selected()


def base(p):
    return os.path.basename(p or "")


# 1) リストから消去 LAD → rename 02 → LAD: no question, LAD's file to _deleted
w, b, tr, d = setup()
remove(w, "a", "list")
check("list removal keeps LAD.cpr.json",
      os.path.isfile(os.path.join(d, "LAD.cpr.json")))
rename(w, "x", "LAD")
check("no name-clash question", not w._clash, w._clash)
check("no warning", not w._warns, w._warns)
check("renamed line named LAD", tr.vessels["x"].name == "LAD",
      tr.vessels["x"].name)
check("its file is LAD.cpr.json", base(b["paths"]["x"]) == "LAD.cpr.json",
      b["paths"]["x"])
check("02.cpr.json gone", not os.path.exists(os.path.join(d, "02.cpr.json")))
dd = os.path.join(d, ctw.CoronaryTreeWindow.DELETED_DIR)
check("the old LAD file kept in _deleted",
      os.path.isdir(dd) and "LAD.cpr.json" in os.listdir(dd),
      os.listdir(d))
check("LAD.cpr.json is the renamed line's (ctrl kept)",
      json.load(open(os.path.join(d, "LAD.cpr.json"),
                     encoding="utf-8")).get("detail_name") == "LAD")

# 2) 元ファイルごと削除 → rename: no question (as before)
w, b, tr, d = setup()
remove(w, "a", "file")
rename(w, "x", "LAD")
check("file removal: no question", not w._clash, w._clash)
check("file removal: renamed", base(b["paths"]["x"]) == "LAD.cpr.json")

# 3) an unknown file of that name (never listed) → asked; 変更しない → old name
w, b, tr, d = setup(extra=("RCA",))
dn0 = tr.vessels["x"].detail_name
rename(w, "x", "RCA")
check("unknown file: asked, 上書き offered",
      w._clash == [("RCA.cpr.json", True)], w._clash)
check("変更しない: the old name back", tr.vessels["x"].name == "02"
      and tr.vessels["x"].detail_name == dn0,
      (tr.vessels["x"].name, tr.vessels["x"].detail_name))
check("変更しない: file unchanged", base(b["paths"]["x"]) == "02.cpr.json")
check("変更しない: the list shows the old name",
      w._item_for_vid("x").text(ctw._C_NAME).startswith("02"),
      w._item_for_vid("x").text(ctw._C_NAME))
check("変更しない: RCA.cpr.json untouched",
      os.path.isfile(os.path.join(d, "RCA.cpr.json")))

# 4) the name of a listed line → 名前が重複 (as before), the old name back
w, b, tr, d = setup()
rename(w, "x", "LAD")
check("listed owner: 名前が重複, not asked",
      not w._clash and any("LAD" in m for m in w._warns),
      (w._clash, w._warns))
check("listed owner: old name back", tr.vessels["x"].name == "02")
check("listed owner: LAD line untouched",
      base(b["paths"]["a"]) == "LAD.cpr.json"
      and tr.vessels["a"].name == "LAD")

# 5) 「-1 を付ける」 still works (the new name stays)
w, b, tr, d = setup(extra=("RCA",))
w._clash_answer = "suffix"
rename(w, "x", "RCA")
check("suffix: RCA-1", tr.vessels["x"].name == "RCA-1"
      and base(b["paths"]["x"]) == "RCA-1.cpr.json",
      (tr.vessels["x"].name, b["paths"]["x"]))

# 6) 全消去 forgets the paths: a later line renamed onto an old file is not
#    told another line uses it, and the file goes to _deleted unasked
w, b, tr, d = setup()
w._clear_all()
check("全消去 forgets the paths", "a" not in b["paths"]
      and "x" not in b["paths"], dict(b["paths"]))
check("全消去: no owner for LAD.cpr.json",
      w._file_owner(os.path.join(d, "LAD.cpr.json")) is None)
tr = b["tree"]
tr.add_vessel("y", "03", "branch", line([9, 0, 0], [9, 0, 40]))
p3 = os.path.join(d, "03.cpr.json")
json.dump({"format": "MDV-CPR", "ctrl": [[0, 0, 0], [0, 0, 9]]},
          open(p3, "w", encoding="utf-8"))
b["paths"]["y"] = p3
w._populate()
rename(w, "y", "LAD")
check("after 全消去: no question", not w._clash, w._clash)
check("after 全消去: renamed", base(b["paths"]["y"]) == "LAD.cpr.json")

# 7) 役割 ▸ LAD (with the name) after LAD taken off the list
w, b, tr, d = setup()
remove(w, "a", "list")
w._apply_role("x", "LAD")
for _ in range(5):
    app.processEvents()
check("role: no question", not w._clash, w._clash)
check("role: named LAD, file follows", tr.vessels["x"].name == "LAD"
      and base(b["paths"]["x"]) == "LAD.cpr.json",
      (tr.vessels["x"].name, b["paths"]["x"]))

# 8) a line not yet saved (no file) keeps the typed name
w, b, tr, d = setup()
tr.add_vessel("n", "05", "branch", line([20, 0, 0], [20, 0, 40]))
w._populate()
rename(w, "n", "D1")
check("unsaved line keeps the new name", tr.vessels["n"].name == "D1")

print("\nALL PASS" if not fails else f"\n{len(fails)} FAILED: {fails}")
sys.stdout.flush()
# os._exit: the Qt windows torn down at interpreter exit crashed now and
# then (segfault AFTER "ALL PASS" — the full suite counted it a failure)
os._exit(1 if fails else 0)
