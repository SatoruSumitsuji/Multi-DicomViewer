# -*- coding: utf-8 -*-
"""LMend / No-LM, the LM traced from it, Center Correction as a switch,
manual points, Draw Point centred (user 2026-12-15).

core
- normalize_ostia: an old LADos + LCXos pair → ONE LMend at its middle;
  ostium_owned: the LMend is the LAD / LCX (/ LM) lines' own end, not RCA's
- Landmarks files: LMend ↔ NoLM replace each other (the other to
  _deleted); merge / no_lm_of read old LADos / LCXos files as an LMend
- an LAD / LCX Auto-Track ends ON the LMend; an RCA one stops before it
- trace_lm: from the LMend toward the AoRoute点, stopped at the aorta and
  walked on to the ostium (≤ 2 mm off the aortic wall), aorta end first
- depth_run_centre: the LONGEST stretch over the tier (a separate, brighter
  calcification on the line is not taken)
- CoronaryTree keeps no_lm / manual_pts; an old file's LAD / LCX ostia
  load as one LMend
- CoronaryTreeWindow: an LAD / LCX Draw Point line ending on the LMend →
  role and name LAD / LCX (only when no line has it); install_lm_line →
  role LM, an older LM line back to 枝
viewer (VTK, else pygfx)
- 「LMend」「Graft」 right of AoRoute; Auto hidden; 中心点補正 a switch
  (on by default, remembered)
- CPR線設定 entry: the AoRoute点 asked first, then the LMend window
  (「LMend設定」 / 「No-LM」); LMend設定 → the button waits (red); set at
  the crossing → Center-Corrected, the LM trace asked of the shell
- No-LM: the button reads 「No-LM」 (green), Draw Point may start; without
  either Draw Point does not start
- manual points: right-click 「手動補正」 (MPR point menu and short-axis
  menu), a dragged point; kept in the .cpr.json meta; drawn as ◇
- Center Correction off → a Draw Point is the click as it is
- a Draw Point set → the crossing on it; the pane is NOT moved (user
  2026-12-22 — the point stays where it was on the screen); the old
  pan to the pane middle (user 2026-12-15) behind _SEED_PAN_CLICKED
Synthetic CT, fake HOME, no real dialogs.

    python tools/test_lmend_center_correction.py
"""
import json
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
from scipy import ndimage  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)

app = QApplication.instance() or QApplication([])
LOG = {"info": [], "boxes": []}
PICK = {"text": None}


def _exec(self):                     # no real dialog: the wanted button
    LOG["boxes"].append(self.text())
    for b in self.buttons():
        if PICK["text"] is not None and b.text() == PICK["text"]:
            b.click()
    return 0


QMessageBox.exec = _exec
QMessageBox.information = staticmethod(
    lambda *a, **k: LOG["info"].append(str(a[2] if len(a) > 2 else "")))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMenu.exec = lambda self, *a, **k: None
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import multi_dicomviewer.ui.autotrack_progress as atp  # noqa: E402

atp.show_result = lambda *a, **k: LOG["info"].append(
    "result: " + str(a[1] if len(a) > 1 else ""))
from multi_dicomviewer.core import coronary_landmark_files as lmf  # noqa: E402
from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.core import cpr_autoextend as ax  # noqa: E402
from multi_dicomviewer.core.coronary_territory import CoronaryTree  # noqa: E402
from multi_dicomviewer.core.lumen_centre import depth_run_centre  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# =============================== core ======================================
A_ = np.array([10.0, 20.0, 30.0])
B_ = np.array([14.0, 20.0, 30.0])
n0 = lmf.normalize_ostia({"LAD": A_, "LCX": B_})
check("old LADos + LCXos → one LMend at their middle",
      set(n0) == {"LM"} and np.allclose(n0["LM"], [12.0, 20.0, 30.0]), n0)
check("an LMend is kept as it is (old keys dropped)",
      np.allclose(lmf.normalize_ostia({"LM": A_, "LAD": B_})["LM"], A_))
check("none → {}", lmf.normalize_ostia({}) == {})
check("ostium_owned: LMend = LAD / LCX / LM lines' own, not RCA's",
      lmf.ostium_owned("LM", "LAD") and lmf.ostium_owned("LM", "LCX")
      and lmf.ostium_owned("LM", "LM") and not lmf.ostium_owned("LM", "RCA")
      and lmf.ostium_owned("LM", "") and lmf.ostium_owned("LAD", "LAD")
      and not lmf.ostium_owned("LAD", "LCX"))

LMD = os.path.join(HOME, "lm_files")
p_lm = lmf.save_point(LMD, "LMend", A_, {"series_uid": "u1"})
check("LMend.json written", os.path.basename(p_lm) == "LMend.json"
      and lmf.read_file(p_lm)["kind"] == "LMend")
p_no = lmf.save_point(LMD, "NoLM", None, {"series_uid": "u1"})
check("NoLM.json written; the LMend file moved to _deleted",
      os.path.isfile(p_no) and not os.path.isfile(p_lm)
      and os.listdir(os.path.join(LMD, "_deleted")))
recs = [lmf.read_file(p) for p in lmf.folder_files(LMD)]
check("folder: only NoLM read", [r["kind"] for r in recs] == ["NoLM"])
ao_, os_, gr_ = lmf.merge(recs, {"LM": A_}, [])
check("merge: NoLM → no LMend, no_lm_of True",
      os_ == {} and lmf.no_lm_of(recs))
p_lm2 = lmf.save_point(LMD, "LMend", B_, {"series_uid": "u1"})
recs = [lmf.read_file(p) for p in lmf.folder_files(LMD)]
ao_, os_, gr_ = lmf.merge(recs, {}, [])
check("LMend again: the NoLM file gone, the LMend read",
      [r["kind"] for r in recs] == ["LMend"] and np.allclose(os_["LM"], B_)
      and not lmf.no_lm_of(recs))
old = [{"kind": "LADos", "point_mm": A_, "saved": "1"},
       {"kind": "LCXos", "point_mm": B_, "saved": "2"}]
ao_, os_, gr_ = lmf.merge(old, {}, [])
check("old LADos / LCXos files → one LMend at their middle",
      set(os_) == {"LM"} and np.allclose(os_["LM"], (A_ + B_) / 2), os_)

# ---- depth_run_centre: the longest stretch -----------------------------------
S = np.arange(0.0, 10.0, 0.25)
prof = np.full(len(S), 40.0)
prof[(S >= 1.0) & (S < 1.75)] = 950.0            # a calcification apart
prof[(S >= 5.0) & (S < 8.0)] = 400.0             # the lumen, longer
dr = depth_run_centre(prof, S)
check("depth: the longest stretch's middle (not the brighter calcium)",
      dr is not None and abs(dr[0] - 6.375) < 0.2, dr)

# ---- a phantom: aorta, LM, LAD / LCX -----------------------------------------
h = 0.5
dims = (h, h, h)
nz, ny, nx = 80, 120, 160
zz, yy, xx = np.meshgrid(np.arange(nz) * h, np.arange(ny) * h,
                         np.arange(nx) * h, indexing="ij")
XYZ = np.stack([xx, yy, zz], -1)


def tube(p0, p1, r):
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    d /= L
    tt = np.clip((XYZ - p0) @ d, 0, L)
    return np.linalg.norm(XYZ - (p0 + tt[..., None] * d), axis=-1) < r


v0 = np.full((nz, ny, nx), 20.0, np.float32)
v0[np.hypot(xx - 20, yy - 30) < 13] = 420.0      # aorta (wall at x = 33)
v0[tube((30, 30, 20), (45, 30, 20), 2.2)] = 420.0          # LM
v0[tube((45, 30, 20), (70, 55, 20), 1.8)] = 420.0          # LAD
v0[tube((45, 30, 20), (70, 8, 20), 1.8)] = 420.0           # LCX
vol0 = (ndimage.gaussian_filter(v0, 0.55 / h)
        + np.random.default_rng(1).normal(0, 15, v0.shape)).astype(np.float32)
LMEND = np.array([45.0, 30.0, 20.0])
AOR = np.array([20.0, 30.0, 20.0])
ax.set_landmarks(vol0, {"LM": LMEND})
r = st.trace_lm(vol0, dims, LMEND, AOR)
check("trace_lm: stopped at the aorta", r.stop == "aorta", r.stop)
check("… aorta end first, the LMend last",
      r.ctrl is not None and np.allclose(r.ctrl[-1], LMEND)
      and r.ctrl[0][0] < r.ctrl[-1][0], None if r.ctrl is None else r.ctrl)
check("… walked on to the ostium (≤ 2 mm off the aortic wall, x 33)",
      r.ctrl is not None and 33.0 <= r.ctrl[0][0] <= 35.0,
      None if r.ctrl is None else r.ctrl[0])
check("… along the LM (y, z kept)", r.ctrl is not None
      and np.abs(r.ctrl[:, 1] - 30).max() < 1.0
      and np.abs(r.ctrl[:, 2] - 20).max() < 1.0)
# 中心点補正 of the auto LM (user 2026-12-16): its points off the centre
# go back onto it; the LMend (and the ostium) are kept
off = np.array([[34.0, 31.4, 20.0], [38.0, 31.3, 21.0], [41.0, 28.8, 19.0],
                LMEND])
rc = st.recentre_line(vol0, dims, off, keep=(len(off) - 1,))
check("recentre_line: points 1.2–1.5 mm off the LM axis → onto it "
      "(≤ 0.4 mm)", np.all(np.hypot(rc[:-1, 1] - 30, rc[:-1, 2] - 20) < 0.4)
      and np.allclose(rc[-1], LMEND), np.round(rc, 2))
_lg = []
r_off = st.trace_lm(vol0, dims, LMEND, AOR,
                    prm=st.SeedTraceParams(centre=False))
check("trace_lm with Center Correction off: no recentre step",
      not any(isinstance(e, dict) and e.get("event") == "recentre"
              for e in r_off.log))
check("trace_lm (on): the recentre step logged, the LMend kept",
      any(isinstance(e, dict) and e.get("event") == "recentre"
          for e in r.log) and np.allclose(r.ctrl[-1], LMEND))
# an LAD trace toward the LMend: ON it; an RCA-grouped one: before it
lad = np.array([[60.0, 45.0, 20.0], [57.0, 42.0, 20.0], [54.0, 39.0, 20.0]])
res = ax.extend_vessel(vol0, dims, lad, prm=ax.manual_params(
    trunk_only=True, group="LAD"))
pa = np.asarray(res.trunk.path, float) if res.trunk is not None else lad
check("LAD line: stops ON the LMend ('ostium')",
      res.stop == "ostium" and np.allclose(pa[-1], LMEND, atol=1e-6),
      (res.stop, pa[-1]))
res = ax.extend_vessel(vol0, dims, lad, prm=ax.manual_params(
    trunk_only=True, group="RCA"))
pr = np.asarray(res.trunk.path, float) if res.trunk is not None else lad
check("RCA-grouped line: stops just before it",
      res.stop == "ostium" and not np.allclose(pr[-1], LMEND, atol=0.3),
      (res.stop, pr[-1]))
cc = st.centre_click(vol0, dims, np.array([40.0, 31.3, 20.9]),
                     np.array([0.0, 0.0, 1.0]), 1.0)
check("centre_click: a click 1.6 mm off the LM centre → onto it",
      np.hypot(cc[1] - 30, cc[2] - 20) < 0.6, cc)

# ---- CoronaryTree JSON -----------------------------------------------------------
tr = CoronaryTree()
tr.ostia = {"LM": LMEND.copy()}
tr.no_lm = True                                  # ignored with an LMend
P3 = np.array([[0.0, 0, 0], [5, 0, 0], [10, 0, 0]])
nv = tr.add_vessel("v1", "x", "branch", P3, ctrl=P3)
nv.manual_pts = [[5.0, 0.0, 0.0]]
d = json.loads(json.dumps(tr.to_json()))
check("tree JSON written", isinstance(d, dict), type(d))
if isinstance(d, dict):
    back = CoronaryTree.from_json(d)
    check("… manual_pts and the LMend back; no_lm not with an LMend",
          back is not None and back.vessels["v1"].manual_pts == [[5.0, 0, 0]]
          and np.allclose(back.ostia["LM"], LMEND) and not back.no_lm)
    d2 = dict(d)
    d2.pop("ostia", None)
    d2["no_lm"] = True
    b2 = CoronaryTree.from_json(d2)
    check("… no_lm kept without an LMend", b2.no_lm and not b2.ostia)
    d3 = dict(d)
    d3["ostia"] = {"LAD": A_.tolist(), "LCX": B_.tolist()}
    b3 = CoronaryTree.from_json(d3)
    check("… an old file's LAD / LCX ostia → one LMend",
          set(b3.ostia) == {"LM"} and np.allclose(b3.ostia["LM"],
                                                  (A_ + B_) / 2))

# ---- CoronaryTreeWindow: roles -----------------------------------------------
from multi_dicomviewer.ui.coronary_tree_window import CoronaryTreeWindow  # noqa: E402

w = CoronaryTreeWindow(None)
w._use_uid("tree-uid")
F = os.path.join(HOME, "cpr")
L1 = SimpleNamespace(ctrl=np.array([[60.0, 45, 20], [52, 37, 20],
                                    LMEND + [0.3, 0, 0]]), seeds=[0])
L2 = SimpleNamespace(ctrl=np.array([LMEND + [0, -0.4, 0], [55, 20, 20],
                                    [62, 14, 20]]), seeds=[1])
L3 = SimpleNamespace(ctrl=np.array([[60.0, 50, 20], [62, 52, 20]]),
                     seeds=[2])
out = w.install_seed_lines([L1, L2, L3], F, groups=["LAD", "LCX", "LAD"],
                           lm_end=LMEND)
roles = {w._tree.vessels[v].role: v for v in out["vids"]}
check("Draw Point lines on the LMend → roles LAD / LCX; the other 枝",
      set(out["roles"].values()) == {"LAD", "LCX"}
      and w._tree.vessels[out["vids"][2]].role == "branch",
      [w._tree.vessels[v].role for v in out["vids"]])
vl = w._tree.vessels[roles.get("LAD", out["vids"][0])]
check("… named LAD, proximal = the LMend end (reversed)",
      vl.name == "LAD" and np.linalg.norm(np.asarray(vl.ctrl)[0] - LMEND)
      < 1.0, (vl.name, np.asarray(vl.ctrl)[0]))
check("… its file renamed to LAD", any(os.path.basename(p).startswith("LAD")
                                       for p in w._bundle()["paths"].values()),
      list(w._bundle()["paths"].values()))
out2 = w.install_seed_lines([L1], F, groups=["LAD"], lm_end=LMEND)
check("a second LAD line on the LMend: not LAD again (one per role)",
      not out2["roles"] and w._tree.vessels[out2["vids"][0]].role
      == "branch")
# (user 2026-12-17) an LAD / LCX line ending a few mm off the LMend (a
# series begun just past it, stopped on the LM line): still LAD / LCX, begun
# ON the LMend; one ending well away: 枝
w2 = CoronaryTreeWindow(None)
w2._use_uid("tree-uid2")
F2 = os.path.join(HOME, "cpr2")
L4 = SimpleNamespace(ctrl=np.array([[62.0, 48, 20], [56, 42, 20],
                                    LMEND + [2.5, 2.5, 0]]), seeds=[0])
L5 = SimpleNamespace(ctrl=np.array([LMEND + [5.0, -5.0, 0], [55, 20, 20],
                                    [62, 14, 20]]), seeds=[1])
L6 = SimpleNamespace(ctrl=np.array([LMEND + [3.0, -3.0, 0], [55, 20, 20],
                                    [62, 14, 20]]), seeds=[2])
o4 = w2.install_seed_lines([L4, L5, L6], F2,
                           groups=["LAD", "LCX", "LCX"], lm_end=LMEND)
v4, v5, v6 = (w2._tree.vessels[x] for x in o4["vids"])
check("an LAD line ending 3.5 mm off the LMend: role LAD, begun ON the "
      "LMend (then its own points)",
      v4.role == "LAD" and np.allclose(np.asarray(v4.ctrl)[0], LMEND)
      and np.allclose(np.asarray(v4.ctrl)[1], LMEND + [2.5, 2.5, 0])
      and len(v4.ctrl) == 4, (v4.role, np.asarray(v4.ctrl)[:2]))
check("… an LCX line 7.1 mm off: 枝; one 4.2 mm off: LCX",
      v5.role == "branch" and v6.role == "LCX"
      and np.allclose(np.asarray(v6.ctrl)[0], LMEND), (v5.role, v6.role))
d_ = np.array([1.0, 0.0, 0.0])
c_ = w2.start_on_lm([LMEND - 2.0 * d_, LMEND + 3.0 * d_, LMEND + 6.0 * d_],
                    LMEND)
check("start_on_lm: a first point behind the LMend (in the LM) dropped — "
      "no hook back",
      np.allclose(c_, [LMEND, LMEND + 3.0 * d_, LMEND + 6.0 * d_]), c_)
c_ = w2.start_on_lm([LMEND + 0.4 * d_, LMEND + 3.0 * d_], LMEND)
check("… a first point within 1 mm: kept as it is",
      np.allclose(c_, [LMEND + 0.4 * d_, LMEND + 3.0 * d_]), c_)
o_lm = w.install_lm_line(r.ctrl, F)
check("install_lm_line: role LM, named LM, its file",
      w._tree.vessels[o_lm["vid"]].role == "LM"
      and w._tree.vessels[o_lm["vid"]].name == "LM"
      and os.path.isfile(o_lm["path"]), o_lm)
o_lm2 = w.install_lm_line(r.ctrl, F)
check("… again: the older LM line back to 枝 (kept)",
      o_lm2["demoted"] == [o_lm["vid"]]
      and w._tree.vessels[o_lm["vid"]].role == "branch"
      and w._tree.vessels[o_lm2["vid"]].role == "LM")
w.set_landmarks("tree-uid", {}, [], no_lm=True)
check("set_landmarks no_lm kept / landmarks_for_series reports it",
      w.landmarks_for_series("tree-uid")["no_lm"] is True)
w.set_landmarks("tree-uid", {"LM": LMEND}, [])
check("… an LMend set: no_lm off",
      w.landmarks_for_series("tree-uid")["no_lm"] is False)

# =============================== viewer ===================================
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
ser = LoadedSeries(modality=Modality.CT,
                   volume=np.round(vol0).astype(np.int16),
                   spacing_mm=(h, h), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=h, patient_basis=None,
                   series_uid="lmend-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "lm")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
TR = []
shell = SimpleNamespace(
    coronary_seed_trace=lambda viewer, pts, groups=None: {"lines": 1},
    coronary_has_role=lambda viewer, role: False,
    coronary_lm_trace=lambda viewer, P: TR.append(np.asarray(P, float)))
v._ct_mode_shell = lambda: shell
v._coronary_mode = True
v._coronary_sync_ui()
app.processEvents()

LB = [b for b in v._coro_lm_btns if b is not None][-2:]
check("「LMend」「Graft」 right of AoRoute",
      [b.text() for b in LB] == ["LMend", "Graft"],
      [b.text() for b in LB])
check("Auto hidden (kept)", v._cpr_auto_btn is not None
      and v._cpr_auto_btn.isHidden())
rb = v._cpr_recentre_btn
check("中心点補正 = a switch, on by default", rb.isCheckable()
      and rb.isChecked() and v._cc_on() and rb.isEnabled())

# ---- entry: AoRoute first, then the LMend window --------------------------------
v._coro_ao_local = None
LOG["boxes"].clear()
PICK["text"] = t("LMend設定")
v._coro_entry_landmarks()
check("entry without an AoRoute点: it waits first (red), LMend after",
      v._coro_ao_pick and callable(getattr(v, "_coro_ao_then", None))
      and not LOG["boxes"])
v._center = AOR.copy()
v._coro_ao_btn_clicked()                          # set at the crossing
for _ in range(5):
    app.processEvents()
check("AoRoute set → the LMend window (text, 2 buttons)",
      LOG["boxes"] and LOG["boxes"][-1] == t(
          "LMがある場合はLMend点を設定してください。LMがない場合にはNo-LMを"
          "選択してください。画像を見てLMがないことに気づいた場合はこのボタンの"
          "右クリックでNo-LMを選択してください"), LOG["boxes"])
check("「LMend設定」 → the LMend button waits (red)",
      v._coro_lm_pick == "LM" and LB[0].isChecked())
v._center = np.array([45.0, 30.6, 20.5])          # 0.8 mm off the centre
TR.clear()
v._coro_lm_btn_clicked("LM")
for _ in range(5):
    app.processEvents()
P_lm = v._coro_lm_get()["ostia"].get("LM")
check("pressed again: the LMend set, Center-Corrected toward the centre",
      P_lm is not None and np.hypot(P_lm[1] - 30, P_lm[2] - 20) < 0.5,
      P_lm)
check("… the LM trace asked of the shell with it",
      len(TR) == 1 and np.allclose(TR[0], P_lm))
check("… registered for Auto-Track as 'LM'",
      set(ax.landmarks_for(v._vol)[0]) == {"LM"})
n_box = len(LOG["boxes"])
v._coro_entry_landmarks()
check("entry again with both set: nothing asked",
      len(LOG["boxes"]) == n_box)
check("Draw Point may start (LMend)", v._seed_lm_ok())

# ---- No-LM ---------------------------------------------------------------------
v._coro_lm_delete(("LM", 0))
LOG["info"].clear()
check("no LMend / No-LM: Draw Point does not start, a note says so",
      not v._seed_lm_ok() and LOG["info"]
      and "LMend" in LOG["info"][-1])
PICK["text"] = t("No-LM")
v._coro_lmend_require()
d_ = v._coro_lm_get()
check("「No-LM」: kept, the button reads No-LM (green)",
      d_["no_lm"] and "LM" not in d_["ostia"] and LB[0].text() == "No-LM"
      and v._AO_BTN_SET == LB[0].styleSheet(),
      (d_, LB[0].text(), LB[0].styleSheet()[:40], LOG["boxes"][-1:]))
check("… Draw Point may start", v._seed_lm_ok())
v._coro_lm_set_no_lm(False)
check("No-LM cleared from the button's menu path",
      not v._coro_lm_get()["no_lm"] and LB[0].text() == "LMend")
PICK["text"] = None

# ---- manual points -------------------------------------------------------------
pts3d = [[60.0, 45.0, 20.0], [52.0, 37.0, 20.0], [46.0, 31.0, 20.0]]
m = {"id": 99, "type": "polyline", "_cpr_src": True,
     "pts": [v._world3d_to_out("B", np.asarray(q)) for q in pts3d],
     "pts3d": [list(q) for q in pts3d]}
v._measures["B"].append(m)
mi = len(v._measures["B"]) - 1
menu = QMenu(v)
acts = v._cpr_se_menu_add(menu, "B", mi, 1)
check("MPR point right-click: 「手動補正」 on a middle point",
      acts.get("manual") is not None
      and acts["manual"].text() == t(
          "手動補正（この点は Center Correction で補正しない）"))
v._cpr_se_menu_run(acts["manual"], acts, "B", mi)
check("… chosen: the point is manual", v._cpr_man_idx(m) == [1])
acts = v._cpr_se_menu_add(QMenu(v), "B", mi, 1)
check("… then the menu offers 「手動補正を解除」",
      acts["manual"].text() == t(
          "手動補正を解除（Center Correction の対象に戻す）"))
v._cpr_source_measure = lambda: m
meta = v._cpr_save_meta(np.asarray(m["pts3d"]))
check(".cpr.json meta: manual_pts", meta.get("manual_pts") == [pts3d[1]],
      meta)
m2 = {"pts3d": [list(q) for q in pts3d]}
v._cpr_source_measure = lambda: m2
v._cpr_adopt_file_meta({"manual_pts": [pts3d[1]]})
check("… read back onto the line", v._cpr_man_idx(m2) == [1])
del v._cpr_source_measure
v._cpr_man_set(m, [50.0, 35.0, 20.0], True, old=pts3d[1])
m["pts3d"][1] = [50.0, 35.0, 20.0]
check("a moved manual point stays manual (old mark dropped)",
      v._cpr_man_idx(m) == [1] and len(m["_cpr_man_pts"]) == 1)
v._cpr = {"src": "B", "src_mi": mi}
v._cpr_src_measure = lambda: m
wp = v._cpr_man_world_pts("B")
check("◇ drawn on the CPR map pane at the manual point",
      len(wp) == 1 and np.allclose(wp[0], m["pts"][1]))
del v._cpr_src_measure
v._cpr = None
v._measures["B"].pop()

# ---- Center Correction off: the click as it is -----------------------------------
rb.click()
app.processEvents()
check("switch off: _cc_on False, not saved (ON at every start, 12-16)",
      not v._cc_on()
      and settings.load_ui_state("center_correction", "unset") == "unset")
P0 = np.array([40.0, 31.3, 20.9])
check("off: _cc_point keeps the point",
      np.allclose(v._cc_point(P0, "B"), P0))
rb.click()
app.processEvents()
check("switch on again", v._cc_on() and rb.isChecked())
check("on: _cc_point moves it onto the lumen centre",
      np.hypot(*(v._cc_point(P0, None)[1:] - [30, 20])) < 0.6)
v._coronary_mpr_pending = True
check("Draw Line armed + on → Draw Line clicks corrected",
      v._cc_draw_line_on())
v._coronary_mpr_pending = False

# ---- a Draw Point: the crossing on it, the pane not moved -------------------------
v._coro_lm_put({"LM": LMEND}, [])
v._seed_state = "placing"
v._seed_group = "LAD"
v._seed_pts, v._seed_grps = [], []
nB = np.asarray(v._axes_for("B")[2], float)
PD = np.array([60.0, 45.0, 20.0])
PD = PD - float(np.dot(PD - np.asarray(v._pc["B"], float), nB)) * nB
sx0, sy0 = v._seed_screen("B", PD)
C_before = np.asarray(v._center, float).copy()
v._seed_add_point(PD, "B")
for _ in range(3):
    app.processEvents()
c_ = v.pane["B"].canvas
sx, sy = v._seed_screen("B", PD)
check("Draw Point: the crossing NOT moved (user 2026-12-23)",
      np.allclose(np.asarray(v._center, float), C_before), v._center)
check("… and the pane not moved (the point where it was on the screen)",
      abs(sx - sx0) < 1.0 and abs(sy - sy0) < 1.0, ((sx0, sy0), (sx, sy)))
# the section display (_SEED_SHOW_SECTION, 2026-12-14): the crossing on it
v._SEED_SHOW_SECTION = True
PF = PD - 6.0 * np.asarray(v._axes_for("B")[0], float)
sx0, sy0 = v._seed_screen("B", PF)
v._seed_add_point(PF, "B")
for _ in range(3):
    app.processEvents()
sx, sy = v._seed_screen("B", PF)
check("_SEED_SHOW_SECTION on: the crossing on the point, the pane not moved",
      np.linalg.norm(np.asarray(v._center) - PF) < 1.0
      and abs(sx - sx0) < 1.0 and abs(sy - sy0) < 1.0,
      (v._center, (sx0, sy0), (sx, sy)))
# the old pan (_SEED_PAN_CLICKED): the point in the pane's middle
v._SEED_PAN_CLICKED = True
PE = PD + 6.0 * np.asarray(v._axes_for("B")[0], float)
v._seed_add_point(PE, "B")
for _ in range(3):
    app.processEvents()
sx, sy = v._seed_screen("B", PE)
check("_SEED_PAN_CLICKED on: the point in the pane's middle",
      abs(sx - c_.width() / 2.0) < 3.0 and abs(sy - c_.height() / 2.0) < 3.0,
      (sx, sy, c_.width() / 2.0, c_.height() / 2.0))
v._SEED_PAN_CLICKED = False
v._SEED_SHOW_SECTION = False

print("VTK" if VTK else "pygfx", "—", "ALL PASS" if not fails
      else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
