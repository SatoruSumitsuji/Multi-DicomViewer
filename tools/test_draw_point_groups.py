# -*- coding: utf-8 -*-
"""Draw Point groups and the LM check (user 2026-12-12).

- Draw Point starts once the LMend is set or No-LM chosen (user 12-15; was
  LADos + LCXos); 「AortaRoute」「LMend」「Graft」 buttons: set at the
  centreline crossing, the LMend moved when set again, several Graft ×
  (Ctrl+Z / Ctrl+Y, right-click delete); registered for Auto-Track
- [LAD] [LCX] [RCA] right of Draw Point, shown only while it is on; none
  chosen at first (a click sets no point then); one at a time
- only the chosen group's points are drawn (its colour, numbered 1, 2 … in
  the group) and grabbed; Ctrl+Z / Ctrl+Y within the group
- a right-click on a shown point → 「グループを … に変更」 / 「この点を削除」,
  both undone by Ctrl+Z (a change also redone by Ctrl+Y)
- the run gets each point's group; drawpoint_log.json records them
- CoronaryTreeWindow.has_role_for_series / MainWindow.coronary_has_role
Synthetic CT, fake HOME, no real dialogs. VTK, else pygfx.

    python tools/test_draw_point_groups.py
"""
import os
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
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)

app = QApplication.instance() or QApplication([])
ASK = {"answers": [], "log": [], "warn": []}


def _q(*a, **k):
    ASK["log"].append(str(a[2] if len(a) > 2 else ""))
    return (ASK["answers"].pop(0) if ASK["answers"]
            else QMessageBox.StandardButton.No)


QMessageBox.question = staticmethod(_q)
QMessageBox.warning = staticmethod(
    lambda *a, **k: ASK["warn"].append(str(a[2] if len(a) > 2 else "")))
QMessageBox.information = staticmethod(lambda *a, **k: None)
BOXES = []


def _exec(self):                     # no real dialog: recorded, not shown
    BOXES.append(self)
    ASK["warn"].append(self.text())
    return 0


QMessageBox.exec = _exec
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import multi_dicomviewer.ui.autotrack_progress as atp  # noqa: E402

atp.show_result = lambda *a, **k: ASK["log"].append(
    "result: " + str(a[1] if len(a) > 1 else ""))
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
Y, N, C = (QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No,
           QMessageBox.StandardButton.Cancel)
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# ---- a synthetic CT: an 'aorta' ball and a curved vessel ------------------
H = 0.5
NZ, NY, NX = 120, 140, 140
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in (NZ, NY, NX)),
                         indexing="ij")
vol = np.full((NZ, NY, NX), -50.0, np.float32)
AO = np.array([20.0, 35.0, 30.0])
vol[np.linalg.norm(np.stack([xx, yy, zz], -1) - AO, axis=-1) <= 11.0] = 420.0
s = np.linspace(0, 1, 60)
trunk = np.stack([30.0 + 30 * s, 35.0 + 8 * np.sin(np.pi * s),
                  30.0 + 0.0 * s], -1)
for a, b in zip(trunk[:-1], trunk[1:]):
    Q = np.stack([xx, yy, zz], -1)
    ab = b - a
    tt = np.clip(((Q - a) @ ab) / float(ab @ ab), 0, 1)
    d = np.linalg.norm(Q - (a + tt[..., None] * ab), axis=-1)
    vol[d <= 1.6] = 420.0
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(H, H), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=H, patient_basis=None,
                   series_uid="draw-point-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "dp")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
runs = []
HAS_LM = {"v": False}
shell = SimpleNamespace(
    coronary_seed_trace=lambda viewer, pts, groups=None: runs.append(
        (len(pts), list(groups or []))) or {"lines": 1},
    coronary_has_role=lambda viewer, role: role == "LM" and HAS_LM["v"])
v._ct_mode_shell = lambda: shell
v._coronary_mode = True
v._coro_ao_local = AO.copy()                     # the AoRoute点 set
v._coronary_sync_ui()
G = v._seed_grp_btns

PICK = {"text": None}
LMBOX = []


def _exec_pick(self):                            # click the wanted button
    LMBOX.append(self.text())
    for b in self.buttons():
        if b.text() == PICK["text"]:
            b.click()
    return 0


QMessageBox.exec = _exec_pick
# ---- LMend / Graft (user 2026-12-14; LMend 12-15) -----------------------------
INFO = []
QMessageBox.information = staticmethod(
    lambda *a, **k: INFO.append(str(a[2] if len(a) > 2 else "")))
check("the AoRoute button reads 「AortaRoute」",
      all(getattr(b, "_full_text", b.text()) == t("AortaRoute")
          for b in v._coro_ao_btns),
      [b.text() for b in v._coro_ao_btns])
LB = v._coro_lm_btns[-2:]                        # the detail row's
check("「LMend」「Graft」 right of AortaRoute, never elided",
      [b.text() for b in LB] == ["LMend", "Graft"],
      [b.text() for b in LB])
check("group buttons hidden while Draw Point is off",
      all(not b.isVisible() for b in G.values()))
v._cpr_pt_btn.click()
app.processEvents()
check("no LMend / No-LM: Draw Point does not start, a note says so",
      not v._seed_on() and INFO and "LMend" in INFO[-1]
      and "No-LM" in INFO[-1], INFO[-1:])
OS_LM = trunk[12].copy()                 # on the vessel's centre, off the ball
v._center = OS_LM.copy()
LB[0].click()                                    # red: waiting
check("LMend pressed: red (waiting)", LB[0].isChecked()
      and v._coro_lm_pick == "LM")
LB[0].click()                                    # set at the crossing
check("LMend pressed again: set at the centreline crossing (centre-"
      "corrected, stays on the centre), green",
      not LB[0].isChecked()
      and np.linalg.norm(v._coro_lm_get()["ostia"]["LM"] - OS_LM) < 0.8
      and "2e8b57" in LB[0].styleSheet(), v._coro_lm_get()["ostia"])
OS_LM2 = trunk[10].copy()
v._center = OS_LM2.copy()
LB[0].click()
LB[0].click()
d = v._coro_lm_get()
check("LMend set again: moved (one point)",
      np.linalg.norm(d["ostia"]["LM"] - OS_LM2) < 0.8
      and len(d["ostia"]) == 1)
from multi_dicomviewer.core import cpr_autoextend as _ax  # noqa: E402
o_reg, _b = _ax.landmarks_for(v._vol)
check("registered for Auto-Track on this volume",
      set(o_reg) == {"LM"} and np.allclose(o_reg["LM"], d["ostia"]["LM"]))
# Graft ×: several, Ctrl+Z / Ctrl+Y, right-click delete
G1, G2 = trunk[30].copy(), trunk[40].copy()
for P in (G1, G2):
    v._center = P.copy()
    LB[1].click()
    LB[1].click()
check("Graft: two ×", len(v._coro_lm_get()["grafts"]) == 2)
check("… the marks drawn (the LMend + 2 ×)",
      len(v._coro_lm_mark_pts("B")) == 3, v._coro_lm_mark_pts("B"))
v._undo_last()
check("Ctrl+Z: the last × undone", len(v._coro_lm_get()["grafts"]) == 1
      and np.allclose(v._coro_lm_get()["grafts"][0], G1))
v._redo_last()
check("Ctrl+Y: back", len(v._coro_lm_get()["grafts"]) == 2)
v._coro_lm_delete(("Graft", 0))
check("right-click delete: that × gone", len(v._coro_lm_get()["grafts"]) == 1
      and np.allclose(v._coro_lm_get()["grafts"][0], G2))
v._undo_last()
check("… Ctrl+Z brings it back", len(v._coro_lm_get()["grafts"]) == 2)
from PyQt6.QtWidgets import QMenu  # noqa: E402
_menu_exec = QMenu.exec
QMenu.exec = lambda self, *a, **k: next(
    (x for x in self.actions() if x.text()), None)
v._coro_lm_menu("B", ("LM", 0), 10, 10)         # 「LMend を削除」
QMenu.exec = _menu_exec
check("right-click the LMend → delete", "LM" not in
      v._coro_lm_get()["ostia"])
v._coro_lm_set_no_lm(True)                       # No-LM instead
check("No-LM: the button reads No-LM", LB[0].text() == "No-LM"
      and v._coro_lm_get()["no_lm"])
for P in list(v._coro_lm_get()["grafts"]):
    v._coro_lm_delete(("Graft", 0))
n_info = len(INFO)
v._cpr_pt_btn.click()
app.processEvents()
check("No-LM: Draw Point on without a note",
      len(INFO) == n_info and v._seed_on(), INFO[n_info:])

# ---- the group buttons ----------------------------------------------------------
check("Draw Point on: [LM] [LAD] [LCX] [RCA] shown right of it (never "
      "elided), none chosen",
      all(b.isVisible() and not b.isChecked() for b in G.values())
      and [b.text() for b in G.values()]
      == ["LM", "LAD", "LCX", "RCA"],
      [(b.isVisible(), b.isChecked(), b.text(), b.width()) for b in G.values()])
P1 = trunk[40]
v.sync_center_on(P1)
app.processEvents()


def scr(P, key="B"):
    return v._seed_screen(key, P)


x1, y1 = scr(P1)
PICK["text"] = t("キャンセル")
n_box = len(LMBOX)
v._seed_press("B", x1, y1)
app.processEvents()
check("no group chosen: a click sets no point", v._seed_pts_get() == [])
check("… a warning window asks for LM / LAD / LCX / RCA (its buttons + "
      "キャンセル); キャンセル → still none (the click dropped)",
      len(LMBOX) == n_box + 1 and "LM / LAD / LCX / RCA" in LMBOX[-1]
      and v._seed_group_cur() is None and v._seed_pts_get() == []
      and getattr(v, "_seed_pending", None) is None, LMBOX[n_box:])
check("… the window says the point becomes the group's first point",
      t("LM / LAD / LCX / RCA のどれかを選んでください。"
        "置いた点は、選んだグループの最初の点になります。") == LMBOX[-1],
      LMBOX[-1])
PICK["text"] = "LCX"
v._seed_press("B", x1, y1)
app.processEvents()
pts_l = v._seed_pts_get()
check("… LCX in the window → LCX chosen (its button checked) and the "
      "clicked point kept as LCX's first point (user 2026-12-14)",
      v._seed_group_cur() == "LCX" and G["LCX"].isChecked()
      and v._seed_grps_get() == ["LCX"] and len(pts_l) == 1
      and float(np.linalg.norm(pts_l[0] - P1)) < 2.0
      and [n for n, _ in v._seed_mark_pts("B")] == [1],
      (v._seed_group_cur(), v._seed_grps_get()))
check("… the left pane shows its section",
      abs(float(np.dot(pts_l[0] - np.asarray(v._pc["A"], float),
                       np.asarray(v._frame["A"][2], float)))) < 0.6)
v._undo_last()
check("… Ctrl+Z takes that point away (one step)",
      v._seed_pts_get() == [] and v._seed_grps_get() == [])
# a click with no lumen and no group: the no-lumen warning, no window
v._seed_group = None
n_box = len(LMBOX)
nw = len(ASK["warn"]) if "ASK" in globals() else None
PICK["text"] = t("キャンセル")              # (if it came: dropped)
xb, yb = scr(np.array([P1[0], P1[1], P1[2] + 15.0]))
v._seed_press("B", xb, yb)
app.processEvents()
check("no group, no lumen there: the no-lumen warning only, nothing kept, "
      "no group window",
      v._seed_pts_get() == []
      and LMBOX[n_box:] == [t("この点は内腔が選択されていません。"
                              "再設定してください。")]
      and getattr(v, "_seed_pending", None) is None, LMBOX[n_box:])
G["LCX"].click()
app.processEvents()
G["LAD"].click()
app.processEvents()
v._seed_press("B", x1, y1)
P2 = trunk[15]
v.sync_center_on(P2)
app.processEvents()
x2, y2 = scr(P2)
v._seed_press("B", x2, y2)
app.processEvents()
check("LAD: two points, numbered 1, 2, in the LAD colour",
      v._seed_grps_get() == ["LAD", "LAD"]
      and [n for n, _ in v._seed_mark_pts("B")] == [1, 2]
      and v._seed_rgb() == v._SEED_GRP_RGB["LAD"], v._seed_grps_get())
G["RCA"].click()
app.processEvents()
check("RCA chosen: only it checked (one at a time), the LAD points hidden",
      G["RCA"].isChecked() and not G["LAD"].isChecked()
      and v._seed_mark_pts("B") == [])
v._seed_press("B", x2, y2)                       # where a LAD point is
app.processEvents()
check("… a hidden LAD point is not grabbed: a new RCA point instead",
      not v._seed_dragging() and v._seed_grps_get().count("RCA") == 1
      and [n for n, _ in v._seed_mark_pts("B")] == [1])
v._undo_last()
check("Ctrl+Z in RCA: the RCA point removed, the LAD points kept",
      v._seed_grps_get() == ["LAD", "LAD"])
v._redo_last()
check("Ctrl+Y: back", v._seed_grps_get().count("RCA") == 1
      and len(v._seed_pts_get()) == 3)
G["LAD"].click()
app.processEvents()
v._undo_last()
check("Ctrl+Z in LAD: the LAD 2nd point removed, the RCA point kept",
      sorted(v._seed_grps_get()) == ["LAD", "RCA"])
v._redo_last()

# ---- right-click on a point: group change / delete ---------------------------------
from PyQt6.QtWidgets import QMenu  # noqa: E402

MENU = {"want": None, "seen": []}


def _menu_exec(self, *a, **k):
    MENU["seen"].append([x.text() for x in self.actions()])
    for x in self.actions():
        if x.text() == MENU["want"]:
            return x
    return None


QMenu.exec = _menu_exec
src = (ROOT / "multi_dicomviewer/viewers/ct_viewer.py").read_text("utf-8")
srcg = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text(
    "utf-8")
check("both viewers route a right press on a point to its menu",
      "_seed_menu_hit(" in src and "_seed_menu_hit(" in srcg)
xa, ya = scr(v._seed_grp_pts("LAD")[0])
k = v._seed_menu_hit("B", xa, ya)
check("a right press on a shown LAD point hits it",
      k is not None and v._seed_grps_get()[k] == "LAD")
xr, yr = scr(v._seed_grp_pts("RCA")[0])
check("… not on a hidden RCA point (the right-click goes on as before)",
      v._seed_menu_hit("B", xr + 40, yr + 40) is None
      or v._seed_grps_get()[v._seed_menu_hit("B", xr + 40, yr + 40)]
      == "LAD")
MENU["want"] = t("グループを {g} に変更", g="LCX")
v._seed_menu("B", k, xa, ya)
check("menu: LM / LAD / LCX / RCA (its own greyed) + 「この点を削除」; → "
      "LCX: the point now LCX and hidden",
      MENU["seen"][-1][:4] == [t("グループを {g} に変更", g=g)
                               for g in ("LM", "LAD", "LCX", "RCA")]
      and MENU["seen"][-1][-1] == t("この点を削除")
      and sorted(v._seed_grps_get()) == ["LAD", "LCX", "RCA"]
      and len(v._seed_mark_pts("B")) == 1, MENU["seen"][-1])
v._undo_last()
check("Ctrl+Z: back to LAD", sorted(v._seed_grps_get()) == ["LAD", "LAD",
                                                            "RCA"])
v._redo_last()
check("Ctrl+Y: LCX again", sorted(v._seed_grps_get()) == ["LAD", "LCX",
                                                          "RCA"])
v._undo_last()
k = v._seed_menu_hit("B", xa, ya)
MENU["want"] = t("この点を削除")
v._seed_menu("B", k, xa, ya)
check("「この点を削除」: the LAD point removed",
      sorted(v._seed_grps_get()) == ["LAD", "RCA"])
v._undo_last()
check("Ctrl+Z: it is back", sorted(v._seed_grps_get()) == ["LAD", "LAD",
                                                           "RCA"])
# a real right press on the point (VTK: the canvas event; pygfx: _on_down)
from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402

xa, ya = scr(v._seed_grp_pts("LAD")[0])
MENU["want"] = t("グループを {g} に変更", g="RCA")
n0 = len(MENU["seen"])
if VTK:
    QTest.mousePress(v.pane["B"].canvas, Qt.MouseButton.RightButton,
                     Qt.KeyboardModifier.NoModifier, QPoint(int(xa), int(ya)))
    QTest.mouseRelease(v.pane["B"].canvas, Qt.MouseButton.RightButton,
                       Qt.KeyboardModifier.NoModifier,
                       QPoint(int(xa), int(ya)))
else:
    v._on_down("B", {"button": 2, "x": xa, "y": ya, "modifiers": ()})
for _ in range(20):
    app.processEvents()
check("a right press on a point opens its menu (→ RCA)",
      len(MENU["seen"]) == n0 + 1
      and sorted(v._seed_grps_get()) == ["LAD", "RCA", "RCA"])
v._undo_last()
ASK["answers"] = [Y]
runs.clear()
v._cpr_pt_btn.click()
app.processEvents()
check("Yes: the run gets every point with its group; Draw Point off, the "
      "buttons hidden",
      len(runs) == 1 and runs[0][0] == 3
      and sorted(runs[0][1]) == ["LAD", "LAD", "RCA"]
      and not v._seed_on() and all(not b.isVisible() for b in G.values()),
      runs)

# ---- the tree / MainWindow side -----------------------------------------------------
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

m = MainWindow()
m.show()
app.processEvents()
out_dir = os.path.join(HOME, "cpr")
os.makedirs(out_dir, exist_ok=True)
fake = SimpleNamespace(
    _vol=vol, _dims=(H, H, H), _coro_ao_root=lambda: AO.copy(),
    _lv_series_meta=lambda: {"series_uid": "draw-point-uid"},
    _lv_series_dir=lambda: "", _cpr_next_dir=lambda: out_dir,
    pane={}, _full_lv_epi_dict=lambda: None)
m._pane_of_viewer = lambda _v: None
check("no tree yet: coronary_has_role(LM) False",
      m.coronary_has_role(fake, "LM") is False)
w = m._open_coronary_tree()
res = m.coronary_seed_trace(fake, [trunk[40]], groups=["LAD"])
import json  # noqa: E402

lg = json.load(open(os.path.join(os.path.dirname(res["paths"][0]),
                                 "drawpoint_log.json"), encoding="utf-8"))
check("drawpoint_log.json: the groups (per point and per line)",
      lg.get("groups") == ["LAD"] and lg["lines"][0].get("group") == "LAD",
      (lg.get("groups"), lg["lines"]))
check("lines but none with the role LM: False",
      m.coronary_has_role(fake, "LM") is False
      and w.has_role_for_series("draw-point-uid", "LM") is False)
w._tree.add_vessel("lm1", "LM", "LM", trunk[:10].copy())
check("a line with the role LM: True",
      m.coronary_has_role(fake, "LM") is True
      and w.has_role_for_series("draw-point-uid", "LM") is True)
v.close()
m.hide()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
