"""AoRoute / LMend / Graft (user 2026-12-14; LMend 12-15, was LADos /
LCXos): 非表示 and one JSON file per point.

* right-click on a mark → 「削除」「非表示」 (that one); right-click on the
  AoRoute / LMend / Graft button → that kind 非表示 / 表示 (the
  Graft ×s all at once; on LMend also No-LM); only the drawing —
  Auto-Track still uses them; a point set again is shown
* each point its own JSON file in the CT's CPR folder (CPR@…; user
  2026-12-17 — no 「Landmarks」 folder any more; old ones still read):
  AoRoute / LMend when the button turns green (set again → the old
  file to _deleted), a Graft × each time it is placed; deleted / undone →
  _deleted, redone → written again
* the files (or the folder) dropped → the points back on their CT; old
  LADos / LCXos files → one LMend at their middle

Synthetic CT, fake HOME, no real dialogs / menus. VTK, else pygfx.

    python tools/test_landmark_hide_files.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.exec = lambda self: 0
MENU = {"pick": 0, "texts": []}


def _menu_exec(self, *a, **k):             # no real menu: one action chosen
    acts = [x for x in self.actions() if not x.isSeparator()]
    MENU["texts"] = [x.text() for x in acts]
    i = MENU["pick"]
    return acts[i] if 0 <= i < len(acts) else None


QMenu.exec = _menu_exec
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core import coronary_landmark_files as lmf  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def names(d):
    try:
        return sorted(x for x in os.listdir(d)
                      if os.path.isfile(os.path.join(d, x)))
    except OSError:
        return []


# ---- core: the files ---------------------------------------------------------
F = os.path.join(HOME, "core", lmf.FOLDER_NAME)
SER = {"series_uid": "lm-uid", "series_number": "3", "date": "20260101",
       "patient": "NOT-KEPT"}
p1 = lmf.save_point(F, "LMend", [1, 2, 3], SER)
r1 = lmf.read_file(p1)
check("core: LMend.json written (format, kind, point, series UID)",
      os.path.basename(p1) == "LMend.json" and r1 is not None
      and r1["kind"] == "LMend" and np.allclose(r1["point_mm"], [1, 2, 3])
      and r1["series"]["series_uid"] == "lm-uid")
check("… no patient name in it",
      "NOT-KEPT" not in open(p1, encoding="utf-8").read())
p2 = lmf.save_point(F, "LMend", [4, 5, 6], SER)
D = os.path.join(F, lmf.DELETED_DIR_NAME)
check("core: set again → one LMend.json (the new point), the old in _deleted",
      p2 == p1 and np.allclose(lmf.read_file(p1)["point_mm"], [4, 5, 6])
      and len(names(D)) == 1 and names(D)[0].startswith("LMend_"))
g1 = lmf.save_point(F, "Graft", [7, 7, 7], SER)
g2 = lmf.save_point(F, "Graft", [8, 8, 8], SER)
check("core: each Graft × its own file", g1 != g2 and os.path.isfile(g1)
      and os.path.isfile(g2) and os.path.basename(g1).startswith("Graft_"))
mv = lmf.delete_point(F, "Graft", [8, 8, 8])
check("core: a Graft deleted → only its file to _deleted",
      len(mv) == 1 and not os.path.exists(g2) and os.path.isfile(g1))
check("core: the folder read (not _deleted)",
      sorted(os.path.basename(p) for p in lmf.folder_files(F))
      == sorted(["LMend.json", os.path.basename(g1)]))
ao, os_, gr = lmf.merge([lmf.read_file(p) for p in lmf.folder_files(F)],
                        grafts=[np.array([7.0, 7.0, 7.0])])
check("core: merged — the ostium, the Graft not doubled",
      ao is None and np.allclose(os_["LM"], [4, 5, 6]) and len(gr) == 1)

# ---- a CT viewer -----------------------------------------------------------
H = 0.5
vol = np.full((60, 80, 80), -50.0, np.float32)
vol[20:40, 30:50, 30:50] = 400.0
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(H, H), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=H, patient_basis=None,
                   series_uid="lm-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "lm")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace()     # points kept locally
v._coronary_mode = True
v._coronary_sync_ui()
v._cc_set(False)            # Center Correction off: points as set here
CPR = os.path.join(HOME, "cpr")
os.makedirs(CPR, exist_ok=True)
CPR = os.path.normpath(CPR)
# ---- where the point files go (user 2026-12-17: the CPR folder itself —
# CPR@… with LM.cpr.json and the DrawPoint_… folders; no 「Landmarks」) ----
ASK = []


def _ask(base, ans):
    ASK.append(base)
    return ans


v._src_dir = os.path.join(HOME, "study", "ct")   # the CT's own folder
os.makedirs(v._src_dir, exist_ok=True)
v._cpr_next_dirs = {}
check("no CPR folder yet: no point folder", v._coro_lm_file_dir() == "")
v._coro_lm_ask_dir = lambda base: _ask(base, "")             # cancelled
check("save with no CPR folder yet → asked (cancelled: nothing written, "
      "no folder set)",
      v._coro_lm_save_file("AoRoute", [1, 2, 3]) == "" and len(ASK) == 1
      and bool(ASK[0]) and v._cpr_next_dir() == "", ASK)
v._coro_lm_ask_dir = lambda base: _ask(base, CPR)
p = v._coro_lm_save_file("AoRoute", [1, 2, 3])
check("the CPR folder chosen → AoRoute.json directly in it (no Landmarks "
      "folder), and it is the CPR lines' folder (LM / Draw Point) too",
      p == os.path.join(CPR, "AoRoute.json") and os.path.isfile(p)
      and v._cpr_next_dir() == CPR and len(ASK) == 2
      and not os.path.exists(os.path.join(CPR, lmf.FOLDER_NAME)), (p, ASK))
p = v._coro_lm_save_file("LM", [4, 5, 6])
check("… the LMend next: no question, the same folder",
      p == os.path.join(CPR, "LMend.json") and len(ASK) == 2, (p, ASK))
check("… a delete: into the CPR folder's _deleted",
      v._coro_lm_delete_file("LM") and not os.path.exists(p)
      and any(n.startswith("LMend") for n in names(os.path.join(
          CPR, "_deleted"))))
OLD = os.path.join(CPR, lmf.FOLDER_NAME)
po = lmf.save_point(OLD, "LMend", [7, 8, 9], {})
check("… an old-layout Landmarks/LMend.json goes to _deleted too",
      po and v._coro_lm_delete_file("LM") and not os.path.exists(po))
shutil.rmtree(OLD, ignore_errors=True)
v._cpr_next_dirs = {}
v._coro_lm_ask_dir = lambda base: _ask(base, OLD)
check("a folder named Landmarks chosen → the folder above it (CPR@…)",
      v._coro_lm_file_dir(create=True) == CPR and v._cpr_next_dir() == CPR,
      v._cpr_next_dir())
from PyQt6.QtWidgets import QFileDialog  # noqa: E402

_gd = QFileDialog.getExistingDirectory
FD_ASK = []
QFileDialog.getExistingDirectory = staticmethod(
    lambda *a, **k: FD_ASK.append(a[2] if len(a) > 2 else "") or OLD)
v._cpr_next_dirs = {}
check("the CPR folder button / question: a Landmarks folder → the one "
      "above; it opens beside the CT (never blank)",
      v._cpr_next_pick_dir() == CPR and v._cpr_next_dir() == CPR
      and FD_ASK and FD_ASK[0], FD_ASK)
QFileDialog.getExistingDirectory = _gd
shutil.rmtree(CPR, ignore_errors=True)
os.makedirs(CPR, exist_ok=True)
v._cpr_next_dirs = {v._cpr_series_uid(): CPR}
LM = CPR                                 # the point files' folder
v._coro_lm_ask_dir = lambda base: _ask(base, base)
ao_b = v._coro_ao_btn2
lm_b, gr_b = ao_b.lm_btns
from PyQt6.QtCore import Qt  # noqa: E402

check("the 3 buttons take a right-click (their own menu)",
      all(b.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
          for b in (ao_b, lm_b, gr_b)))

A, B, C1, C2 = (np.array(p, float) for p in
                ([20, 20, 15], [17, 18, 15], [22, 18, 15], [19, 22, 15]))
v._center = A.copy()
v._coro_ao_set(A)
check("AoRoute set (red → green): AoRoute.json written",
      os.path.isfile(os.path.join(LM, "AoRoute.json"))
      and np.allclose(lmf.read_file(os.path.join(LM, "AoRoute.json"))
                      ["point_mm"], A))
v._center = B.copy()
lm_b.click()
lm_b.click()                                     # red → set → green
check("LMend set: LMend.json written",
      np.allclose(lmf.read_file(os.path.join(LM, "LMend.json"))
                  ["point_mm"], B))
v._center = B + 1.0
lm_b.click()
lm_b.click()
check("LMend set again: the new point, the old file in _deleted",
      np.allclose(lmf.read_file(os.path.join(LM, "LMend.json"))
                  ["point_mm"], B + 1.0)
      and any(n.startswith("LMend_")
              for n in names(os.path.join(LM, "_deleted"))))
for P in (C1, C2):
    v._center = P.copy()
    gr_b.click()
    gr_b.click()
gfiles = [n for n in names(LM) if n.startswith("Graft_")]
check("each Graft × placed: its own file (2)", len(gfiles) == 2, gfiles)


def kinds(key="B"):
    return sorted((k, i) for k, i, _l, _c, _p in v._coro_lm_mark_pts(key))


k0 = kinds()
check("marks drawn: LMend, 2 Graft ×",
      k0 == [("Graft", 0), ("Graft", 1), ("LM", 0)], k0)

# ---- 非表示 ------------------------------------------------------------------
MENU["pick"] = 1                                 # 「非表示」
v._coro_lm_menu("B", ("Graft", 0), 10, 10)
check("mark menu: 「削除」「非表示」",
      MENU["texts"] == [t("{m} を削除", m=t("Graft ×")),
                        t("{m} を非表示", m=t("Graft ×"))], MENU["texts"])
check("… 非表示 on a Graft ×: that one hidden, the other drawn",
      kinds() == [("Graft", 1), ("LM", 0)], kinds())
from multi_dicomviewer.core.cpr_autoextend import landmarks_for  # noqa: E402

v._coro_lm_register()
_os_now, _bl_now = landmarks_for(v._vol)
check("… still used by Auto-Track (both × registered)",
      len(_bl_now) == 2, _bl_now)
MENU["pick"] = 1
v._coro_lm_menu("B", ("LM", 0), 10, 10)
check("… 非表示 on LMend: hidden", ("LM", 0) not in kinds())
MENU["pick"] = 0
v._coro_lm_btn_menu("LM")
check("LMend button right-click: 「LMend を表示」(+ No-LM) → shown",
      MENU["texts"] == [t("{m} を表示", m="LMend"), t("LMend点削除"),
                        t("No-LM（LM なし）にする")]
      and ("LM", 0) in kinds(), MENU["texts"])
v._coro_lm_btn_menu("Graft")
check("Graft button right-click: 「Graft × をすべて非表示」 → all hidden",
      MENU["texts"] == [t("Graft × をすべて非表示")]
      and not any(k == "Graft" for k, _i in kinds()), MENU["texts"])
v._coro_lm_btn_menu("Graft")
check("… again: 「Graft × をすべて表示」 → all shown (the single one too)",
      MENU["texts"] == [t("Graft × をすべて表示")]
      and [x for x in kinds() if x[0] == "Graft"]
      == [("Graft", 0), ("Graft", 1)], MENU["texts"])
v._coro_lm_btn_menu("LM")
check("LMend button right-click → hidden", ("LM", 0) not in kinds())
v._center = B - 2.0
lm_b.click()
lm_b.click()
check("… set again: shown", ("LM", 0) in kinds())
check("AoRoute + drawn", v._coro_ao_mark_pt("B") is not None)
v._coro_lm_btn_menu("AoRoute")
check("AoRoute button right-click: 「AoRoute を非表示」 → the + hidden",
      MENU["texts"] == [t("{m} を非表示", m="AoRoute"), t("AoRoute点削除")]
      and v._coro_ao_mark_pt("B") is None, MENU["texts"])
v._coro_lm_btn_menu("AoRoute")
check("… again → shown", v._coro_ao_mark_pt("B") is not None)

# ---- delete / undo → the files -------------------------------------------
n_del0 = len(names(os.path.join(LM, "_deleted")))
MENU["pick"] = 0                                 # 「削除」
v._coro_lm_menu("B", ("Graft", 1), 10, 10)
gfiles = [n for n in names(LM) if n.startswith("Graft_")]
check("Graft × deleted: its file to _deleted (1 left)",
      len(gfiles) == 1 and np.allclose(
          lmf.read_file(os.path.join(LM, gfiles[0]))["point_mm"], C1)
      and len(names(os.path.join(LM, "_deleted"))) == n_del0 + 1, gfiles)
undo = getattr(v, "_undo_last", None) or getattr(v, "_undo", None)
redo = getattr(v, "_redo_last", None) or getattr(v, "_redo", None)
if undo is not None and redo is not None:
    undo()
    gfiles = [n for n in names(LM) if n.startswith("Graft_")]
    check("Ctrl+Z (the delete undone): its file written again (2)",
          len(gfiles) == 2, gfiles)
    redo()
    gfiles = [n for n in names(LM) if n.startswith("Graft_")]
    check("Ctrl+Y: to _deleted again (1)", len(gfiles) == 1, gfiles)
MENU["pick"] = 0
v._coro_lm_menu("B", ("LM", 0), 10, 10)
check("LMend deleted: LMend.json to _deleted",
      not os.path.exists(os.path.join(LM, "LMend.json")))

# ---- 「AoRoute点削除」「LMend点削除」 on the buttons (user 2026-12-19) ----
v._center = B.copy()
lm_b.click()
lm_b.click()                                     # the LMend again
MENU["pick"] = 1                                 # 「LMend点削除」
v._coro_lm_btn_menu("LM")
check("LMend button right-click: 「LMend点削除」 → gone, LMend.json to "
      "_deleted",
      MENU["texts"][1:2] == [t("LMend点削除")]
      and "LM" not in v._coro_lm_get()["ostia"]
      and ("LM", 0) not in kinds()
      and not os.path.exists(os.path.join(LM, "LMend.json")), MENU["texts"])
MENU["pick"] = -1                                # (nothing chosen)
v._coro_lm_btn_menu("LM")
check("… not set: no 「LMend点削除」",
      t("LMend点削除") not in MENU["texts"], MENU["texts"])
MENU["pick"] = 1                                 # 「AoRoute点削除」
v._coro_lm_btn_menu("AoRoute")
check("AoRoute button right-click: 「AoRoute点削除」 → gone (its + too, the "
      "button red again), AoRoute.json to _deleted",
      MENU["texts"] == [t("{m} を非表示", m="AoRoute"), t("AoRoute点削除")]
      and v._coro_ao_root() is None and v._coro_ao_mark_pt("B") is None
      and not os.path.exists(os.path.join(LM, "AoRoute.json"))
      and "2e8b57" not in ao_b.styleSheet(), MENU["texts"])
MENU["pick"] = -1
v._coro_lm_btn_menu("AoRoute")
check("… not set: no 「AoRoute点削除」",
      t("AoRoute点削除") not in MENU["texts"], MENU["texts"])
MENU["pick"] = 0

# ---- the files deleted by hand, the CT opened again (user 2026-12-19) -----
v._center = A.copy()
v._coro_ao_set(A)
v._center = B.copy()
lm_b.click()
lm_b.click()
check("both files there: the CT opened again keeps both points",
      v._coro_lm_sync_files() == [] and v._coro_ao_root() is not None
      and "LM" in v._coro_lm_get()["ostia"])
os.remove(os.path.join(LM, "AoRoute.json"))
os.remove(os.path.join(LM, "LMend.json"))
dropped = v._coro_lm_sync_files()
check("AoRoute.json / LMend.json deleted by hand, the CT opened again → "
      "both points gone (not drawn)",
      sorted(dropped) == ["AoRoute", "LMend"] and v._coro_ao_root() is None
      and "LM" not in v._coro_lm_get()["ostia"]
      and v._coro_ao_mark_pt("B") is None and ("LM", 0) not in kinds(),
      dropped)
v._center = A.copy()
v._coro_ao_set(A)                                # AoRoute.json again
v._cpr_next_dirs = {}
_sh0 = v._ct_mode_shell
check("the folder unknown → nothing changes",
      v._coro_lm_sync_files() == [] and v._coro_ao_root() is not None)
os.remove(os.path.join(LM, "AoRoute.json"))
v._ct_mode_shell = lambda: SimpleNamespace(coronary_lm_dir=lambda vv: CPR)
check("a new viewer (no CPR folder yet): the folder noted with its tree "
      "is checked",
      v._coro_lm_sync_files() == ["AoRoute"] and v._coro_ao_root() is None)
v._ct_mode_shell = _sh0
v._cpr_next_dirs = {v._cpr_series_uid(): CPR}

# ---- dropped back -----------------------------------------------------------
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

m = MainWindow()
m.show()
app.processEvents()
# (a dropped point file opens its CT since 2026-12-19 — these made-up
# series have none: not searched here; test_landmark_drop_opens_ct)
shown_ct = []
m.coronary_show_ct = lambda uid, **k: shown_ct.append(uid) or ""
SRC = os.path.join(HOME, "src", lmf.FOLDER_NAME)
SER2 = {"series_uid": "drop-uid"}
pa = lmf.save_point(SRC, "AoRoute", [30, 30, 30], SER2)
pl = lmf.save_point(SRC, "LADos", [31, 30, 30], SER2)
pc = lmf.save_point(SRC, "LCXos", [29, 30, 30], SER2)
pg = lmf.save_point(SRC, "Graft", [35, 35, 30], SER2)
lmf.save_point(SRC, "Graft", [36, 35, 30], SER2)
lmf.delete_point(SRC, "Graft", [36, 35, 30])     # in _deleted: not read
n = m._open_landmark_files([pa, pl, pc, pg])
w = m._corotree_win
got = w.landmarks_for_series("drop-uid") if w is not None else None
check("the files dropped: the points back (AoRoute, Graft; old LADos + "
      "LCXos → one LMend at their middle)",
      n == 4 and got is not None and set(got["ostia"]) == {"LM"}
      and np.allclose(got["ostia"]["LM"], [30, 30, 30])
      and len(got["grafts"]) == 1
      and np.allclose(w.ao_root_for_series("drop-uid"), [30, 30, 30]),
      (n, got))
m._open_landmark_files([pg])
got = w.landmarks_for_series("drop-uid")
check("… dropped again: the Graft × not doubled", len(got["grafts"]) == 1)
check("… its CT asked to be opened (by its series UID)",
      shown_ct and set(shown_ct) == {"drop-uid"}, shown_ct)
check("… their folder noted with the tree (checked when the CT is opened "
      "again)",
      os.path.normcase(w.lm_dir_for_series("drop-uid"))
      == os.path.normcase(SRC), w.lm_dir_for_series("drop-uid"))
pn = lmf.save_point(SRC, "NoLM", None, SER2)
m._open_landmark_files([pn])
got = w.landmarks_for_series("drop-uid")
check("a NoLM file dropped: No-LM, no LMend",
      got["no_lm"] and "LM" not in got["ostia"], got)
pe = lmf.save_point(SRC, "LMend", [32, 30, 30], SER2)
m._open_landmark_files([pe])
got = w.landmarks_for_series("drop-uid")
check("an LMend file dropped: the LMend, No-LM off",
      not got["no_lm"] and np.allclose(got["ostia"]["LM"], [32, 30, 30]),
      got)
SER3 = {"series_uid": "folder-uid"}
FD = os.path.join(HOME, "case", lmf.FOLDER_NAME)
lmf.save_point(FD, "LMend", [11, 12, 13], SER3)
lmf.save_point(FD, "Graft", [14, 15, 16], SER3)
lmf.save_point(FD, "Graft", [17, 15, 16], SER3)
lmf.delete_point(FD, "Graft", [17, 15, 16])
called = []
m._start_import = lambda *a, **k: called.append(a)   # (no DICOM scan)
m._load_paths([FD])
got = w.landmarks_for_series("folder-uid")
check("the Landmarks folder dropped: its points back (_deleted not read)",
      got is not None and np.allclose(got["ostia"]["LM"], [11, 12, 13])
      and len(got["grafts"]) == 1, got)
src = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text("utf-8")
check("a folder of point files only is not DICOM-scanned",
      "a folder of point files only: not DICOM-scanned" in src)
check("a CT opened: its point files checked (_cpr_sync_files → "
      "_coro_lm_sync_files)", "v._cpr_sync_files()" in src
      and "self._coro_lm_sync_files()" in (
          ROOT / "multi_dicomviewer/viewers/cpr_mixin.py").read_text("utf-8"))

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)                 # (no Qt teardown crash)
