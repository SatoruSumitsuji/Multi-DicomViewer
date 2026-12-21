# -*- coding: utf-8 -*-
"""One name per line, and 親を変更's list in two parts (user 2026-12-21):

* the same name on two lines (e.g. in 親を変更's list) was very confusing:
  a name typed (名前を変更) that another line uses is refused with a
  message; names made by the program get "-2", "-3" … (登録, the shell's
  name prompt, serial names); a name after a role (役割 ▸ LAD …, Draw
  Point / LM lines) that another line has becomes 「役割-2」, -3 … as
  other names do; letter case and the FixName are ignored
* 親を変更: the lines it can be connected to first (変更可能 — the nearer end
  within the connecting distance), a separator, then every line (its own
  branches greyed); the current parent chosen at first
* the real 親を変更 window (a combo box) built — headers and the separator
  not selectable — without being shown

Fake HOME, no real dialogs.

    python tools/test_unique_names_reparent.py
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
from PyQt6.QtWidgets import (QApplication, QComboBox, QDialog,  # noqa: E402
                             QMessageBox)

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
WARN = []
QMessageBox.warning = staticmethod(lambda *a, **k: WARN.append(a))
QMessageBox.information = staticmethod(lambda *a, **k: WARN.append(a))
ASKED = []
QMessageBox.question = staticmethod(
    lambda *a, **k: ASKED.append(a) or QMessageBox.StandardButton.No)
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.coronary_tree_window import (  # noqa: E402
    CoronaryTreeWindow)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


UID = "names-ct"
D = tempfile.mkdtemp(dir=HOME)
w = CoronaryTreeWindow(None)
w._use_uid(UID)
b = w._bundle()
tree = b["tree"]
w._warn = lambda msg: WARN.append(msg)
lad = np.c_[np.linspace(0, 40, 9), np.zeros(9), np.zeros(9)]
tree.add_root("lad", "LAD", "LAD",
              CenterLine.from_points(lad, step_mm=0.5).points)
tree.vessels["lad"].ctrl = lad
LINES = {
    "d1": ("D1", [[20.0, 1.0, 0.0], [20.0, 12.0, 0.0], [20.0, 22.0, 0.0]]),
    "d1a": ("D1a", [[20.0, 22.5, 0.0], [26.0, 30.0, 0.0]]),      # on D1's end
    "far": ("FAR", [[0.0, 60.0, 0.0], [10.0, 70.0, 0.0]]),     # nowhere near
    "d2": ("D2", [[30.0, 2.0, 0.0], [30.0, 14.0, 0.0]]),
}
for vid, (nm, c) in LINES.items():
    c = np.asarray(c, float)
    tree.add_vessel(vid, nm, "branch",
                    CenterLine.from_points(c, step_mm=0.5).points, ctrl=c)
tree.set_parent("d1", "lad")
tree.set_parent("d1a", "d1")
w._populate()

# ---- one name per line --------------------------------------------------
check("a name another line uses: found (case ignored)",
      w._name_owner("d2", "d1") == "d2" and w._name_owner("lad", "d1")
      == "lad")
check("… its own name is not 'another line'",
      w._name_owner("D1", "d1") is None)
check("a free name: nobody", w._name_owner("OM1") is None)
check("program names: taken → -2, -3",
      w._unique_name("D2") == "D2-2" and w._unique_name("OM1") == "OM1")
tree.add_vessel("x", "D2-2", "branch",
                CenterLine.from_points(np.asarray(LINES["d2"][1]),
                                       step_mm=0.5).points)
check("… -2 taken too → -3", w._unique_name("D2") == "D2-3")
del tree.vessels["x"]
tree.fix_name = "_A"
tree.vessels["d2"].name = "D2_A"                 # full name (with FixName)
tree.vessels["d2"].detail_name = "D2"
check("the FixName ignored: 'D2' and 'D2_A' both used by D2",
      w._name_owner("D2", "d1") == "d2" and w._name_owner("d2_a", "d1")
      == "d2")

WARN.clear()
w._rename_commit("d1", "D2")
app.processEvents()
check("名前を変更 to a name another line uses: refused, a message",
      w._display_name(tree.vessels["d1"]) == "D1" and WARN
      and "D2" in str(WARN[-1]), (w._display_name(tree.vessels["d1"]), WARN))
w.rename_vessel("d1", "LAD")
check("the shell's name prompt: a taken name → made unique (LAD-2)",
      tree.vessels["d1"].name == "LAD-2", tree.vessels["d1"].name)
tree.vessels["d1"].name = "D1"
tree.vessels["d1"].detail_name = ""

check("role name: free → the role itself", w._role_name("RCA") == "RCA")
check("role name: taken → 「役割-2」 (as other names)",
      w._role_name("LAD") == "LAD-2")
with open(os.path.join(D, "LAD-2_A.cpr.json"), "w", encoding="utf-8") as f:
    f.write("{}")
check("… a file LAD-2<FixName> there too → LAD-3",
      w._role_name("LAD", None, D, "_A") == "LAD-3")
ASKED.clear()
w._apply_role("far", "LAD")
check("役割 ▸ LAD while another line is named LAD: asked with 「LAD-2」",
      len(ASKED) == 1 and "LAD-2" in str(ASKED[-1])
      and tree.vessels["far"].name == "FAR", ASKED)
tree.set_role("far", "branch")
QMessageBox.question = staticmethod(
    lambda *a, **k: ASKED.append(a) or QMessageBox.StandardButton.Yes)
w._batch_rename = lambda *a, **k: None           # (no files for these)
w._apply_role("far", "LAD")
check("… Yes → named LAD-2", tree.vessels["far"].name == "LAD-2",
      tree.vessels["far"].name)
ASKED.clear()
tree.set_role("far", "branch")
w._apply_role("far", "LAD")
check("… its own LAD-2 again: not asked once more", not ASKED, ASKED)
QMessageBox.question = staticmethod(
    lambda *a, **k: ASKED.append(a) or QMessageBox.StandardButton.No)
tree.set_role("far", "branch")
tree.vessels["far"].name = "FAR"
tree.vessels["far"].detail_name = ""
ASKED.clear()
w._apply_role("far", "RCA")
check("役割 ▸ RCA (a free name): asked as before", len(ASKED) == 1)
tree.set_role("far", "branch")

with open(os.path.join(D, "01.cpr.json"), "w", encoding="utf-8") as f:
    json.dump({"format": "MDV-CPR"}, f)
tree.vessels["far"].name = "02"                  # a line named like a serial
check("serial name: past the folder's files AND the tree's names (03)",
      w._serial_name(D) == "03", w._serial_name(D))
tree.vessels["far"].name = "FAR"

data = {"format": "MDV-CPR", "version": 1, "type": "cpr",
        "series": {"series_uid": UID}, "src_dir": "",
        "ctrl": [[0.0, -10.0, 0.0], [10.0, -20.0, 0.0]]}
w.register_cpr(data, "d2")
names = sorted(v.name for v in tree.vessels.values())
check("登録 with a taken name (case ignored): made unique",
      "d2-2" in names, names)

# ---- 親を変更: connectable first, then every line --------------------------
top, rest = w._reparent_choices("d1a")
tk = [k for _l, k, _ok in top]
rk = [k for _l, k, _ok in rest]
check("top: only lines within the connecting distance (D1 here)",
      "d1" in tk and "far" not in tk and "d1a" not in tk, top)
check("rest: every other line (itself not)",
      set(rk) == set(tree.vessels) - {"d1a"}, rest)
check("rest: roots first", rk[0] == "lad", rk)
top, rest = w._reparent_choices("d1")
check("D1's own branch (D1a): greyed in the list, never in the top",
      ("d1a" not in [k for _l, k, _ok in top])
      and any(k == "d1a" and not ok for _l, k, ok in rest), rest)
labels = [lab for lab, _k, _ok in rest]
check("labels unique", len(labels) == len(set(labels)), labels)

# the real window, built but not shown
SEEN = {}


def _exec(self):
    cb = self.findChild(QComboBox)
    mdl = cb.model()
    items = []
    for i in range(cb.count()):
        it = mdl.item(i)
        sep = cb.itemData(i) is None and cb.itemText(i) == ""
        items.append((cb.itemText(i).strip(), cb.itemData(i),
                      bool(it is not None and it.isEnabled()), sep))
    SEEN["items"] = items
    SEEN["cur"] = cb.currentData()
    want = SEEN.get("choose")
    if want is not None:
        for i in range(cb.count()):
            if cb.itemData(i) == want:
                cb.setCurrentIndex(i)
        return QDialog.DialogCode.Accepted
    return QDialog.DialogCode.Rejected


QDialog.exec = _exec
top, rest = w._reparent_choices("d1a")
got = w._reparent_pick(top, rest, "d1")
it = SEEN["items"]
check("window: cancelled → None", got is None)
check("window: a header first (not selectable), then the connectable lines",
      it[0][0] == t("変更可能な血管（接続できる距離）") and not it[0][2]
      and it[1][1] == "d1", it[:3])
i_sep = next(i for i, x in enumerate(it) if x[3])
check("window: a separator, then the 「すべての線」 header, then every line",
      it[i_sep + 1][0] == t("すべての線") and not it[i_sep + 1][2]
      and [x[1] for x in it[i_sep + 2:]] == rk, it[i_sep:])
check("window: the current parent chosen at first", SEEN["cur"] == "d1",
      SEEN["cur"])
SEEN["choose"] = "lad"
check("window: a line chosen → its vid", w._reparent_pick(top, rest, "d1")
      == "lad")
SEEN["choose"] = None
w._reparent_pick([], rest, None)
check("window: nothing connectable → a greyed note, the first selectable "
      "line of the list chosen",
      SEEN["items"][1][0] == t("（変更可能な血管はありません）")
      and not SEEN["items"][1][2] and SEEN["cur"] == rk[0], SEEN["items"][:3])

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
