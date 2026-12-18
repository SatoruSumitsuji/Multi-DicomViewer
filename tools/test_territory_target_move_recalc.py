"""Territory: a Target dragged to a new point + 「再計算」 — that target's
colour goes off (なし) first, the territory is computed, then the new colour
shows (user 2026-12-18: the old colour stayed while the new one was
computed). A target the user had hidden stays hidden; 「元の位置に戻る」
recomputes nothing.
"""
import os
import sys
import tempfile
from types import SimpleNamespace

HOME = tempfile.mkdtemp(prefix="mdv_tgt_recalc_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import multi_dicomviewer.ui.coronary_tree_window as ctw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


ANSWER = {"which": "calc"}


class FakeBox:
    class Icon:
        Question = 0

    class ButtonRole:
        AcceptRole = 0
        RejectRole = 1

    def __init__(self, *a, **k):
        self._btns = []

    def setWindowTitle(self, *_a):
        pass

    def setIcon(self, *_a):
        pass

    def setText(self, *_a):
        pass

    def addButton(self, text, role):
        b = SimpleNamespace(text=text, role=role)
        self._btns.append(b)
        return b

    def setDefaultButton(self, *_a):
        pass

    def exec(self):
        return 0

    def clickedButton(self):
        return self._btns[0] if ANSWER["which"] == "calc" else self._btns[1]


ctw.QMessageBox = FakeBox
EV = []


def make(hidden=False):
    EV.clear()
    s = SimpleNamespace()
    s._targets = [{"vid": "v1", "idx": 5, "ml": 1.0, "pct": 1.0,
                   "hidden": hidden},
                  {"vid": "v2", "idx": 3, "ml": 2.0, "pct": 2.0}]
    s._target_drag = {"n": 1, "orig": dict(s._targets[0])}
    s._myo_ml = 100.0

    def terr(vid, idx):
        EV.append(("calc", vid, idx))
        return None, 7.5

    s._territory = SimpleNamespace(territory=terr)
    s._refresh_targets_table = lambda: EV.append(("table",))
    s._push_territory = lambda: EV.append(
        ("terr", bool(s._targets[0].get("hidden"))))
    s._push_overlay = lambda: EV.append(("overlay",))
    s._push_targets_only = lambda: EV.append(("markers",))
    s._run_busy = lambda msg, fn: fn()
    return s


# ---- 再計算 ----------------------------------------------------------------
s = make()
s._targets[0].update({"vid": "v1", "idx": 9})        # the drop
ctw.CoronaryTreeWindow._confirm_target_move(s, 1, "v1", 9)
kinds = [e[0] for e in EV]
check("the colour off (hidden) BEFORE the compute",
      kinds.index("terr") < kinds.index("calc") and EV[kinds.index("terr")]
      == ("terr", True), EV)
check("the territory computed at the new point", ("calc", "v1", 9) in EV)
last_terr = [e for e in EV if e[0] == "terr"][-1]
check("… then shown again with the new colour (not hidden)",
      kinds[-1] == "terr" and last_terr == ("terr", False)
      and kinds.index("calc") < len(kinds) - 1, EV)
check("… the target's result updated, its show flag back off",
      s._targets[0]["ml"] == 7.5 and abs(s._targets[0]["pct"] - 7.5) < 1e-9
      and not s._targets[0].get("hidden"), s._targets[0])
check("… the other target untouched", s._targets[1]["ml"] == 2.0)
check("… the drag state cleared", s._target_drag is None)

# ---- a target the user had hidden -------------------------------------------
s = make(hidden=True)
ctw.CoronaryTreeWindow._confirm_target_move(s, 1, "v1", 9)
check("a hidden target: computed, stays hidden",
      ("calc", "v1", 9) in EV and s._targets[0].get("hidden") is True
      and all(e[1] is True for e in EV if e[0] == "terr"), EV)

# ---- 元の位置に戻る -----------------------------------------------------------
ANSWER["which"] = "undo"
s = make()
s._targets[0].update({"vid": "v1", "idx": 9})
ctw.CoronaryTreeWindow._confirm_target_move(s, 1, "v1", 9)
check("元の位置に戻る: nothing computed, the marker back",
      not any(e[0] == "calc" for e in EV) and s._targets[0]["idx"] == 5
      and ("markers",) in EV, EV)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
