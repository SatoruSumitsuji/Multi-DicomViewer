"""Resume trace of a saved CPR line (2026-11-16): the re-committed line used to
lose its .cpr.json → SaveNext wrote a 2nd serial file and registered a 2nd
tree vessel ("二重保存"). Now its save replaces the original file (same file /
tree vessel, only the new line remains) — with no question (user 2026-12-02:
SaveNext / Save&Exit / SaveEdit alike; it used to ask Yes / No). Once per
Resume: a later save of a new line goes to a new serial file.

    python tools/test_cpr_resume_replace.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM", "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


DIR = tempfile.mkdtemp(dir=HOME)
ORIG = os.path.join(DIR, "01.cpr.json")
with open(ORIG, "w", encoding="utf-8") as f:
    json.dump({"format": "MDV-CPR", "ctrl": [[0, 0, 0], [1, 1, 1]]}, f)

v = CTViewer()
v._coronary_mode = True
v._coronary_sync_ui = lambda: None
v._redraw_meas = lambda which: None
v._cpr_next_dir = lambda: DIR
asked = []
answer = {"a": QMessageBox.StandardButton.Yes}


def fake_q(*a, **k):
    asked.append(a[2] if len(a) > 2 else "")
    return answer["a"]


QMessageBox.question = staticmethod(fake_q)


def resume_and_recommit(extra=None):
    m = {"type": "polyline", "id": 7, "pane": "A",
         "pts": [(0.0, 0.0), (5.0, 5.0)]}
    m.update(extra or {})
    v._measures["A"] = [m]
    v._cpr_resume_capture("A", 0)
    v._resume_trace("A", 0, 1)
    new = {"type": "polyline", "id": 7, "pane": "A",
           "pts": [(0.0, 0.0), (5.0, 5.0), (9.0, 9.0)]}
    v._measures["A"] = [new]
    v._draft = None
    v._cpr_source_measure = lambda: new
    return new


# the original file is the target (replaced in place) — not asked
answer["a"] = QMessageBox.StandardButton.No      # (would keep it if asked)
resume_and_recommit({"_cpr_file": ORIG})
tgt = v._cpr_next_target()
check("resumed line: not asked (user 2026-12-02)", asked == [], asked)
check("… the save replaces the original file", tgt == (ORIG, False), tgt)
tgt2 = v._cpr_next_target()
check("once per Resume (then a new line → new serial)",
      asked == [] and tgt2[1] is True, tgt2)
resume_and_recommit({"_cpr_saved": ORIG})
tgt = v._cpr_next_target()
check("a saved line (no own file key): its original replaced too",
      asked == [] and tgt == (ORIG, False), tgt)

# Through SaveNext: Yes → registered with the ORIGINAL path (tree dedupes by
# path → that vessel is updated in place, no 2nd vessel)
reg = []


class Shell:
    def coronary_register_cpr(self, data, name, path):
        reg.append(path)
        return True

    def statusBar(self):
        raise AttributeError


v.window = lambda: Shell()
v._cpr_build_data = lambda: {"format": "MDV-CPR",
                             "ctrl": [[0, 0, 0], [1, 1, 1], [2, 2, 2]]}


def fake_write(path, data, quiet=False):
    v._cpr_last_path = path
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return True


v._cpr_write = fake_write
v._cpr_hide_all_results = lambda: None
resume_and_recommit({"_cpr_file": ORIG})
before = sorted(os.listdir(DIR))
v._cpr = None
v._cpr_register_to_tree()
with open(ORIG, encoding="utf-8") as f:
    now = json.load(f)
check("SaveNext: not asked; the original file now holds the new line, "
      "no new file", asked == [] and len(now["ctrl"]) == 3
      and sorted(os.listdir(DIR)) == before, (asked, os.listdir(DIR)))
check("SaveNext: registered under the original file (vessel updated)",
      reg == [ORIG], reg)

# Save&Exit: the same, not asked
reg.clear()
resume_and_recommit({"_cpr_file": ORIG})
v._cpr = None
v._coronary_exit = lambda: None
v._cpr_save_and_exit()
check("Save&Exit: not asked, the original replaced (registered under it)",
      asked == [] and reg == [ORIG] and sorted(os.listdir(DIR)) == before,
      (asked, reg, os.listdir(DIR)))

# SaveEdit (user 2026-12-02: fewer clicks): no question — the original's
# file is replaced at once (as Yes), no new file
asked.clear()
reg.clear()
new = resume_and_recommit({"_cpr_file": ORIG})
new["pts"].append((12.0, 12.0))
v._cpr_build_data = lambda: {"format": "MDV-CPR",
                             "ctrl": [[0, 0, 0], [1, 1, 1], [2, 2, 2],
                                      [3, 3, 3]]}
answer["a"] = QMessageBox.StandardButton.No      # (would keep it if asked)
before = sorted(os.listdir(DIR))
v._cpr = None
v._cpr_state_dict = lambda: None
ok_se = v._cpr_save_edit()
with open(ORIG, encoding="utf-8") as f:
    now = json.load(f)
check("SaveEdit on a resumed line: not asked",
      ok_se and asked == [], (ok_se, asked))
check("… the original file now holds the new line, no new file",
      len(now["ctrl"]) == 4 and sorted(os.listdir(DIR)) == before,
      os.listdir(DIR))
check("… registered under the original file", reg == [ORIG], reg)

# A line never saved: no question
asked.clear()
resume_and_recommit()
# トレース再開 (user 2026-12-16): the CPR line stays on the images — the
# tree overlay draws the resumed line in place of its saved one
v._measures["A"] = [{"type": "polyline", "id": 31, "pane": "A",
                     "pts": [(0.0, 0.0), (5.0, 5.0)],
                     "pts3d": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]}]
v._cpr_resume_origin = {"path": ORIG, "vid": "v9", "id": 31}
check("resumed line committed: its points for the overlay",
      v._coro_resume_live_pts() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
v._measures["A"] = []
v._draft = {"type": "polyline", "pane": "A", "resume_id": 31,
            "pts": [(0, 0), (1, 1), (2, 2)],
            "pts3d": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]}
check("… while being extended (the draft): the draft's points",
      len(v._coro_resume_live_pts() or []) == 3)
v._draft = None
check("… nothing resumed on screen: None", v._coro_resume_live_pts() is None)
v._cpr_resume_origin = None
_mw = open(os.path.join(ROOT, "multi_dicomviewer", "ui", "main_window.py"),
           encoding="utf-8").read()
check("main window: the hidden vessel's entry gets the live points "
      "(dropped only without them)", "dict(e, points=live)" in _mw)
tgt = v._cpr_next_target()
check("unsaved line: no question, new serial", asked == [] and tgt[1] is True)

# Edited from the tree: the vessel's file (via _coro_edit_vid) is the origin
asked.clear()
m = {"type": "polyline", "id": 9, "pane": "A", "pts": [(0.0, 0.0), (5.0, 5.0)]}
v._measures["A"] = [m]
v._cpr = {"src": "A", "src_mi": 0}
v._coro_edit_vid = "v3"
v._cpr_last_path = ORIG
v._cpr_resume_capture("A", 0)
check("tree-vessel edit: origin = the vessel's file",
      (v._cpr_resume_origin or {}).get("path") == ORIG)
v._cpr = None

src = (ROOT / "multi_dicomviewer/viewers/ct_viewer.py").read_text(encoding="utf-8")
mac = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text(encoding="utf-8")
mix = (ROOT / "multi_dicomviewer/viewers/cpr_mixin.py").read_text(encoding="utf-8")
check("both viewers + the line menu capture before leaving the short-axis",
      src.count("self._cpr_resume_capture(which, mi)") == 1
      and mac.count("self._cpr_resume_capture(which, mi)") == 1
      # (the line menu's トレース再開 + 「遠位点の追加」, 2026-12-19)
      and mix.count("self._cpr_resume_capture(which, mi)") == 2)
check("Exit forgets an unsaved Resume",
      src.count("self._cpr_resume_origin = None") == 1
      and mac.count("self._cpr_resume_origin = None") == 1)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
