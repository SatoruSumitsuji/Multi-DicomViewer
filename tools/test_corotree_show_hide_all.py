# -*- coding: utf-8 -*-
"""CPR tab: 「全表示」「全非表示」 right of 保存, before 全消去 (user
2026-12-19) — every listed CPR line of every loaded CT shown / hidden at
once (each row's 表示 check follows); 全表示 also turns the tree overlay
on. 全消去 comes right after 全非表示 (user 2027-01-02: no gap — it asks
first, the question saying the .cpr.json files are not deleted).
Fake HOME, made-up lines, no dialogs.

    python tools/test_corotree_show_hide_all.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_shall_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for _n in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("unexpected dialog"))))
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


D = tempfile.mkdtemp(prefix="mdv_tree_", dir=HOME)


def cpr(name, uid, x=0.0):
    p = os.path.join(D, name + ".cpr.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"format": "MDV-CPR", "series": {"series_uid": uid},
                   "ctrl": [[x, 0.0, z] for z in (0.0, 10.0, 20.0)]}, f)
    return p


w = ctw.CoronaryTreeWindow(None)
w._show_source_ct = lambda *a, **k: ""
pushed = []
w._push_overlay = lambda: pushed.append(1)
emitted = []
w.visibilityChanged.connect(lambda vid, on: emitted.append((vid, on)))
w._load_cpr_paths([cpr("LAD", "ct-a"), cpr("LCX", "ct-a", 30.0)])
w._load_cpr_paths([cpr("RCA", "ct-b", 60.0)])
w.show()
app.processEvents()

# ---- the row: 保存 → 全表示 → 全非表示 → 全消去 (no gap) ---------------------
row = None
lay = w._clear_all_btn.parentWidget().layout()
for i in range(lay.count()):
    it = lay.itemAt(i)
    if it.layout() is not None and it.layout().indexOf(w._clear_all_btn) >= 0:
        row = it.layout()
seq = []
if row is not None:
    for i in range(row.count()):
        it = row.itemAt(i)
        if it.widget() is not None:
            seq.append(it.widget().text())
        elif it.spacerItem() is not None:
            sz = it.spacerItem().sizeHint().width()
            seq.append(("gap", sz) if sz else "stretch")
want = [t("保存"), t("全表示"), t("全非表示"), t("全消去")]
k = seq.index(t("保存")) if t("保存") in seq else -1
check("保存 → 全表示 → 全非表示 → 全消去, no gap before 全消去",
      k >= 0 and seq[k:k + 4] == want, seq)
check("tooltips", w._show_all_btn.toolTip() and w._hide_all_btn.toolTip())


def all_vids():
    return [(u, v) for u, b in w._by_uid.items() for v in b["tree"].vessels]


def row_checks():
    out = {}
    root = w._tree_w.invisibleRootItem()
    stack = [root.child(i) for i in range(root.childCount())]
    while stack:
        it = stack.pop()
        vid = it.data(0, ctw._UID_ROLE)
        if vid:
            out[vid] = it.checkState(0) == Qt.CheckState.Checked
        stack += [it.child(i) for i in range(it.childCount())]
    return out


V = all_vids()
check("(setup) 3 lines in 2 CTs", len(V) == 3 and len({u for u, _v in V}) == 2, V)

# one line hidden by hand, then 全非表示
u0, v0 = V[0]
w._by_uid[u0]["hidden"].add(v0)
w._populate()
emitted.clear()
pushed.clear()
w._hide_all_btn.click()
app.processEvents()
check("全非表示: every line of every CT hidden",
      all(v in w._by_uid[u]["hidden"] for u, v in V))
check("… every row's 表示 unchecked", row_checks()
      and not any(row_checks().values()), row_checks())
check("… only the shown lines reported hidden, overlay pushed",
      sorted(emitted) == sorted((v, False) for _u, v in V[1:]) and pushed,
      emitted)

# 全表示 with the tree overlay off and a CT row unchecked
w._overlay_on = False
w._by_uid[V[-1][0]]["visible"] = False
emitted.clear()
pushed.clear()
w._show_all_btn.click()
app.processEvents()
check("全表示: every line shown", not any(
    v in w._by_uid[u]["hidden"] for u, v in V))
check("… every row's 表示 checked", row_checks()
      and all(row_checks().values()), row_checks())
check("… the CT rows' check on too",
      all(b.get("visible", True) for b in w._by_uid.values()))
check("… the tree overlay turned on", w._overlay_on)
check("… all reported shown, overlay pushed",
      sorted(emitted) == sorted((v, True) for _u, v in V) and pushed, emitted)
check("nothing removed (not 全消去)", len(all_vids()) == 3)

# 全消去 asks first, saying the .cpr.json files are not deleted; No = kept
asked = []


def _q(_parent, _title, text, *a, **k):
    asked.append(str(text))
    return QMessageBox.StandardButton.No


QMessageBox.question = staticmethod(_q)
w._clear_all()
check("全消去 asks: 「元の .cpr.json ファイルは削除されません」 in it",
      len(asked) == 1 and asked[0] == t(
          "全ての血管を消去しますか?\n（元の .cpr.json ファイルは削除されません）")
      and ".cpr.json" in asked[0], asked)
check("… No: nothing removed", len(all_vids()) == 3)

# empty list: no-op, no error
w2 = ctw.CoronaryTreeWindow(None)
w2._push_overlay = lambda: (_ for _ in ()).throw(AssertionError("pushed"))
try:
    w2._set_all_shown(True)
    w2._set_all_shown(False)
    ok = True
except Exception as exc:                                 # noqa: BLE001
    ok = False
    print(exc)
check("no lines: nothing happens", ok)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
