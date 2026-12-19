"""中心点補正 (user 2026-11-30): core.cpr_recentre.recentre_line moves a
CPR line onto its lumen's centre; it does not jump to a neighbouring
vessel; a fixed start stays. Synthetic phantoms only."""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_dicomviewer.core.cpr_recentre import recentre_line  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info else ""))
    if not ok:
        fails.append(name)


h = 0.4
z, y, x = np.mgrid[0:40, 0:50, 0:120].astype(np.float32) * h
CY, CZ = 9.0, 8.0


def yc(xx):
    return CY + 3.0 * np.sin(np.pi * xx / 40.0)


tube = (y - yc(x)) ** 2 + (z - CZ) ** 2 <= 1.6 ** 2
# a neighbouring vessel 4.2 mm away (centre to centre) along part of it
nb = ((y - (yc(x) + 4.2)) ** 2 + (z - CZ) ** 2 <= 1.6 ** 2) & (x > 20) \
    & (x < 30)
v = np.where(tube | nb, 420.0, 40.0).astype(np.float32)
v = ndimage.gaussian_filter(v, 0.35 / h)
v += np.random.default_rng(3).normal(0, 10, v.shape).astype(np.float32)
dims = (h, h, h)


def off_centre(P):
    return np.hypot(P[:, 1] - yc(P[:, 0]), P[:, 2] - CZ)


xs = np.linspace(3.0, 44.0, 9)
# drawn 1.0 mm off the centre (towards the neighbour), 0.5 mm high
ctrl = np.column_stack([xs, yc(xs) + 1.0, np.full_like(xs, CZ + 0.5)])
nc, path, mv, corr = recentre_line(v, dims, ctrl)
inner = path[(path[:, 0] > 5) & (path[:, 0] < 42)]
d = off_centre(inner)
check("an off-centre line goes to the lumen centre (< 0.35 mm)",
      float(d.max()) < 0.35, (round(float(d.max()), 2), round(mv, 2)))
check("… not into the neighbouring vessel beside it",
      float(np.abs(inner[:, 1] - yc(inner[:, 0])).max()) < 0.5)
sp = np.linalg.norm(np.diff(nc, axis=0), axis=1)
check("… new edit points along it, start → end, ≤ ~5 mm apart",
      len(nc) >= 2 and np.all(np.diff(nc[:, 0]) > 0) and sp.max() < 5.2
      and corr > 30.0, (len(nc), round(float(sp.max()), 1), round(corr)))
nc2, path2, _m, _c = recentre_line(v, dims, ctrl, keep_start=True)
check("keep_start: the first point stays (on its parent line)",
      np.allclose(nc2[0], ctrl[0]) and np.allclose(path2[0], ctrl[0]))
check("… the rest centred all the same",
      float(off_centre(path2[(path2[:, 0] > 8) & (path2[:, 0] < 42)]).max())
      < 0.35)
# a centred line: only noise to correct → left exactly as it was
c0 = np.column_stack([xs, yc(xs), np.full_like(xs, CZ)])
n0, p0, mv0, _c = recentre_line(v, dims, c0)
check("a line on the centre already: unchanged (same edit points, moved 0)",
      mv0 == 0.0 and np.array_equal(n0, c0), round(mv0, 2))
# no lumen (the line drawn in the background): left exactly as it is
bgc = np.column_stack([xs, np.full_like(xs, 17.0), np.full_like(xs, 3.0)])
nb_, pb, mvb, _c = recentre_line(v, dims, bgc)
check("no lumen round it: unchanged (moved 0, the same points)",
      mvb == 0.0 and np.array_equal(nb_, bgc), round(mvb, 3))

# ---- a stretch not clearly seen keeps the drawn line AND its points (user
# 2026-11-30: 無理して修正しない / 分かりづらい所に点を増やさない): the
# tube's middle 8 mm fades to a faint lumen
faint = (x > 17.0) & (x < 25.0)
vf = np.where(tube, np.where(faint, 140.0, 420.0), 40.0).astype(np.float32)
vf = ndimage.gaussian_filter(vf, 0.35 / h)
vf += np.random.default_rng(5).normal(0, 10, vf.shape).astype(np.float32)
ncf, pf, mvf, corrf = recentre_line(vf, dims, ctrl)
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
drawn = CenterLine.from_points(ctrl, step_mm=0.25).points
# the CPR line is the spline through the new edit points
spf = CenterLine.from_points(ncf, step_mm=0.25).points
mid = spf[(spf[:, 0] > 18.0) & (spf[:, 0] < 24.0)]
dmid = max(float(np.linalg.norm(drawn - q, axis=1).min()) for q in mid)
check("faint stretch: the line there stays as drawn (< 0.2 mm)",
      len(mid) and dmid < 0.2, round(dmid, 3))
# inside it only the drawn points (the join points sit at its edges)
in_f = [q for q in ctrl if 17.0 < q[0] < 25.0]
in_n = [q for q in ncf if 17.0 < q[0] < 25.0]
check("… its drawn edit points kept exactly, no point added inside",
      len(in_n) == len(in_f)
      and all(any(np.allclose(q, r) for r in in_n) for q in in_f),
      (len(in_f), len(in_n)))
clr = spf[((spf[:, 0] > 5) & (spf[:, 0] < 12)) | ((spf[:, 0] > 30)
                                                 & (spf[:, 0] < 42))]
check("… the clear parts centred (< 0.35 mm)",
      float(off_centre(clr).max()) < 0.35, round(float(off_centre(clr).max()),
                                                  2))
check("… one line, edit points start → end",
      bool(np.all(np.diff(ncf[:, 0]) > 0)),
      np.round(ncf[:, 0], 1).tolist())
st = np.linalg.norm(np.diff(spf, axis=0), axis=1)
check("… no step where the corrected part meets the kept part",
      float(st.max()) < 0.6, round(float(st.max()), 2))

# ---- recentre_points (未描出 lines): only the given points move
from multi_dicomviewer.core.cpr_recentre import recentre_points  # noqa: E402
rp, rmv = recentre_points(vf, dims, ctrl)
f_in = [i for i, q in enumerate(ctrl) if 17.0 < q[0] < 25.0]
check("recentre_points: same number of points, clear ones centred",
      len(rp) == len(ctrl) and all(
          off_centre(rp[i:i + 1])[0] < 0.35 for i, q in enumerate(ctrl)
          if q[0] < 13.0 or q[0] > 29.0), np.round(off_centre(rp), 2).tolist())
check("… a point in the faint stretch stays exactly",
      f_in and all(np.array_equal(rp[i], ctrl[i]) for i in f_in))
rk, _m = recentre_points(vf, dims, ctrl, keep_start=True)
check("… keep_start: the first stays", np.array_equal(rk[0], ctrl[0]))
r0, m0 = recentre_points(v, dims, c0)
check("… points on the centre already: unchanged (moved 0)",
      m0 == 0.0 and np.array_equal(r0, c0))

# ---- the tree window: 中心点補正 on every FinTrace × line -------------------
import json  # noqa: E402
import os  # noqa: E402
import tempfile  # noqa: E402

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_home = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = _home
from multi_dicomviewer.core.coronary_territory import CoronaryTree  # noqa: E402
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

CTW = ctw.CoronaryTreeWindow
VOL = v                                          # the phantom above


class _Sig:
    def __init__(self):
        self.n = 0

    def emit(self):
        self.n += 1


class TW:
    recentre_targets = CTW.recentre_targets
    recentre_lines = CTW.recentre_lines
    recentre_text = staticmethod(CTW.recentre_text)
    _run_line = CTW._run_line
    _set_vessel_ctrl = CTW._set_vessel_ctrl
    _cpr_file_with = staticmethod(CTW._cpr_file_with)
    _read_cpr = staticmethod(CTW._read_cpr)
    _write_cpr = staticmethod(CTW._write_cpr)
    _recentre_draw_range = CTW._recentre_draw_range
    _batch_precomputed = CTW._batch_precomputed
    _plan_connect = CTW._plan_connect
    PLAN_CONNECT_MM = CTW.PLAN_CONNECT_MM
    BATCH_LINE_TIMEOUT_S = 60.0
    RECENTRE_LOOK_S = 0.0

    def __init__(self):
        self._tree = CoronaryTree()
        self.paths = {}
        self.pushed = 0
        self._last_batch = "x"
        self.treeChanged = _Sig()

    def _bundle(self):
        return {"paths": self.paths}

    def _populate(self):
        pass

    def _push_overlay(self):
        self.pushed += 1


def _line(c):
    return CenterLine.from_points(c, step_mm=0.5).points


tw = TW()
tr = tw._tree
fold = tempfile.mkdtemp()
for vid, c, fin in (("lad", ctrl, False), ("ok", ctrl.copy(), True)):
    ves = tr.add_root(vid, vid.upper(), "LAD", _line(c))
    ves.ctrl = np.asarray(c, float)
    ves.fin_traced = fin
    ves.draw_mode = "range"                 # 種類 範囲 (drawn)
    p = os.path.join(fold, vid + ".cpr.json")
    d0 = {"format": "MDV-CPR", "ctrl": np.asarray(c).tolist()}
    if fin:
        d0["fin_traced"] = True
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d0, f)
    tw.paths[vid] = p
pend = tr.add_root("pend", "PEND", "RCA", _line(ctrl))
pend.ctrl = ctrl.copy()
pend.draw_mode = "extend"
pend.batch_pending = True
pp_ = os.path.join(fold, "pend.cpr.json")
with open(pp_, "w", encoding="utf-8") as f:
    json.dump({"format": "MDV-CPR", "ctrl": ctrl.tolist(),
               "draw_mode": "extend", "batch_pending": True}, f)
tw.paths["pend"] = pp_
# (user 2026-11-30, later: 種類 removed) a line with no kind is a target
# too — 中心点補正 goes by 状況 alone
blk = tr.add_root("blk", "BLK", "LCX", _line(ctrl))
blk.ctrl = ctrl.copy()
# (user 2026-11-30: a tree of 未描出 lines answered 「ありません」) — a
# Draw line waiting for 側枝抽出 is a target too
check("中心点補正 targets: every 状況 × line (no kind too), 未描出 ones too "
      "(not ◯)",
      sorted(tw.recentre_targets()) == ["blk", "lad", "pend"],
      tw.recentre_targets())
blk.fin_traced = True                    # ◯: left alone from here on
check("… a ◯ line is not", "blk" not in tw.recentre_targets())
import multi_dicomviewer.core.bg_precompute as BG  # noqa: E402
_jobs = []
BG.get_precompute = lambda: type("PC", (), {
    "submit": lambda self, vol, dims, pts: _jobs.append(pts)})()
prog = []
looked = []
out = tw.recentre_lines(VOL, dims, progress=lambda *a: prog.append(a),
                        on_look=lambda vid, c, rec: looked.append((vid, rec)))
lad = tr.vessels["lad"]
dl = off_centre(lad.points[(lad.points[:, 0] > 5) & (lad.points[:, 0] < 42)])
check("… the × line now on its lumen centre (tree line)",
      float(dl.max()) < 0.35
      and [d["vid"] for d in out["done"]] == ["lad", "pend"],
      round(float(dl.max()), 2))
dp = off_centre(pend.ctrl)
check("延長 line not extended yet: ONLY its clicked points to the "
      "centre, none added",
      len(pend.ctrl) == len(ctrl) and float(dp.max()) < 0.35
      and np.allclose(pend.ctrl[:, 0], ctrl[:, 0], atol=0.6),
      (len(pend.ctrl), round(float(dp.max()), 2)))
fp = json.load(open(pp_, encoding="utf-8"))
check("… still not extended (自動延長 pending, 延長 kept) in tree + file",
      pend.batch_pending and pend.draw_mode == "extend"
      and fp.get("batch_pending") and fp.get("draw_mode") == "extend"
      and np.allclose(fp["ctrl"], pend.ctrl, atol=1e-3))
check("… its trace queued in the background with the centred points",
      len(_jobs) == 1 and np.allclose(_jobs[0], pend.ctrl))
check("… the result text says so",
      "PEND" in CTW.recentre_text(out)
      and any(d.get("pending") for d in out["done"]))
check("… FinTrace stays ×; the points before kept for 手動の点に戻す",
      not lad.fin_traced and lad.ctrl_manual is not None
      and np.allclose(lad.ctrl_manual, ctrl))
fd = json.load(open(tw.paths["lad"], encoding="utf-8"))
check("… its .cpr.json rewritten (new ctrl + ctrl_manual)",
      np.allclose(fd["ctrl"], np.asarray(lad.ctrl).round(4), atol=1e-3)
      and np.allclose(fd["ctrl_manual"], ctrl, atol=1e-3)
      and not fd.get("fin_traced"))
check("… the ◯ line untouched",
      np.allclose(tr.vessels["ok"].ctrl, ctrl)
      and json.load(open(tw.paths["ok"], encoding="utf-8"))["ctrl"]
      == ctrl.tolist())
check("… progress per line, the tree refreshed",
      prog and prog[0][0] == "recentre" and prog[0][3:5] == (1, 2)
      and tw.pushed == 1 and tw.treeChanged.n == 1)
txt = CTW.recentre_text(out)
check("… the result text names the line", "LAD" in txt, txt)
# (user 2026-11-30) the live view: each point handed to the viewer
check("… every line's points handed to the live view (GUI thread)",
      {vid for vid, _r in looked} == {"lad", "pend"}
      and all("P" in r and "R" in r for _v, r in looked), len(looked))
check("stop before a line: nothing done, cancelled",
      tw.recentre_lines(VOL, dims, cancel=lambda: True)["cancelled"])

# (user 2026-11-30) a 範囲 line not drawn yet: drawn between its points
# first, then corrected; no longer waiting
for _v in list(tr.vessels.values()):
    _v.fin_traced = True                     # only this line is a target
xr = np.array([6.0, 24.0, 40.0])
rc = np.column_stack([xr, yc(xr) + 0.8, np.full_like(xr, CZ + 0.4)])
rng = tr.add_vessel("rng", "RNG", "branch", _line(rc), ctrl=rc.copy())
rng.draw_mode = "range"
rng.batch_pending = True
pr_ = os.path.join(fold, "rng.cpr.json")
with open(pr_, "w", encoding="utf-8") as f:
    json.dump({"format": "MDV-CPR", "ctrl": rc.tolist(),
               "draw_mode": "range", "batch_pending": True}, f)
tw.paths["rng"] = pr_
check("中心点補正 targets: a 範囲 line not drawn yet",
      tw.recentre_targets() == ["rng"], tw.recentre_targets())
outr = tw.recentre_lines(VOL, dims)
spr = CenterLine.from_points(rng.ctrl, step_mm=0.25).points
inr = spr[(spr[:, 0] > 9) & (spr[:, 0] < 37)]
check("… drawn between its points: more points, on the lumen centre",
      len(rng.ctrl) > len(rc) and float(off_centre(inr).max()) < 0.4,
      (len(rng.ctrl), round(float(off_centre(inr).max()), 2)))
sp_r = np.linalg.norm(np.diff(rng.ctrl, axis=0), axis=1)
check("… its auto points thinned to 自動CPR編集点距離 (5 mm): none closer",
      float(sp_r.min()) > 4.0,
      np.round(sp_r, 1).tolist())
fr = json.load(open(pr_, encoding="utf-8"))
check("… no longer waiting (tree + file), the clicks kept for 手動の点に戻す",
      not rng.batch_pending and rng.auto_traced and not rng.fin_traced
      and "batch_pending" not in fr and fr.get("auto_traced")
      and np.allclose(rng.ctrl_manual, rc)
      and np.allclose(fr["ctrl"], np.asarray(rng.ctrl).round(4), atol=1e-3))
check("… reported as drawn (the viewer's session copy: kind range)",
      [(d["vid"], d.get("drawn"), d.get("kind")) for d in outr["done"]]
      == [("rng", True, "range")] and "RNG" in CTW.recentre_text(outr),
      outr)
rng.fin_traced = True

cen = tr.add_root("cen", "CEN", "RCA", _line(c0))
cen.ctrl = c0.copy()
cen.draw_mode = "range"
pc = os.path.join(fold, "cen.cpr.json")
with open(pc, "w", encoding="utf-8") as f:
    json.dump({"format": "MDV-CPR", "ctrl": c0.tolist()}, f)
tw.paths["cen"] = pc
raw0 = open(pc, encoding="utf-8").read()
out2 = tw.recentre_lines(VOL, dims)
check("a × line with nothing clear to correct: 補正なし, line + file untouched",
      "CEN" in out2["unchanged"]
      and np.array_equal(cen.ctrl, c0)
      and cen.ctrl_manual is None
      and open(pc, encoding="utf-8").read() == raw0
      and "cen" not in out2["changed"], out2["unchanged"])
check("… named in the result text", "CEN" in CTW.recentre_text(out2))

# ---- (user 2026-11-30) the points kept; new ones only between two ≥ 5 mm
# apart, cut into pieces nearest 5 mm; every point to its centre ---------
from multi_dicomviewer.core.cpr_recentre import (recentre_split,  # noqa: E402
                                                 split_points)
sq = np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0], [10, 0, 0], [18, 0, 0],
               [33, 0, 0]], float)
dn, na = split_points(sq, 5.0)
xs = np.round(dn[:, 0], 1).tolist()
check("split: 2 / 2 mm kept, 6 mm one piece, 8 mm two of 4, 15 mm three of 5",
      na == 3 and all(any(abs(x - q) < 0.3 for x in xs)
                      for q in (0, 2, 4, 10, 14, 18, 23, 28, 33))
      and len(xs) == 9, xs)
xr2 = np.array([4.0, 6.0, 20.0, 38.0])
c2 = np.column_stack([xr2, yc(xr2) + 0.9, np.full_like(xr2, CZ + 0.5)])
p2, path2, mv2, add2 = recentre_split(VOL, dims, c2, ctrl_mm=5.0)
check("recentre_split: every point given kept (none dropped), new ones "
      "only in the ≥ 5 mm gaps",
      len(p2) == len(c2) + add2 and add2 >= 4
      and all(np.min(np.linalg.norm(p2 - q, axis=1)) < 1.6 for q in c2),
      (len(p2), add2))
check("… all of them on the lumen centre", float(off_centre(p2).max()) < 0.35
      and mv2 > 0.3, round(float(off_centre(p2).max()), 2))

# ---- the CPR row: the buttons in the order the user asked -----------------
ROOT = Path(__file__).resolve().parents[1]
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8")
    # (ManualTrack, the old Draw button, is made by the mixin, 12-19)
    order = [src.find("self._cpr_draw_btn = self._coro_manual_make_btn(row)" if b == "_cpr_draw_btn"
                      else f"row.addWidget(self.{b})") for b in (
        "_cpr_draw_btn", "_cpr_autotree_btn",
        "_cpr_batch_btn", "_cpr_recentre_btn", "_cpr_auto_btn",
        "_cpr_epi_show_btn", "_rca_space_btn")]
    check(f"{f}: Draw 全自動抽出 自動延長 中心点補正 "
          "Auto Epi RCA想定空間", all(o > 0 for o in order)
          and order == sorted(order), order)
    check(f"{f}: the labels 全自動抽出 / 側枝抽出 / 中心点補正",
          'FitButton(t("全自動抽出"))' in src
          and 'FitButton(t("自動延長"))' in src
          and 'FitButton(t("中心点補正"))' in src
          # (12-15: Center Correction is a switch; its right-click still
          # corrects the open line now)
          and "self._cc_btn_setup(self._cpr_recentre_btn)" in src
          and "一括描出" not in src and "全冠動脈描出" not in src)
mw = (ROOT / "multi_dicomviewer" / "ui" / "main_window.py").read_text(
    encoding="utf-8")
check("shell: coronary_recentre runs it under the stop button",
      "def coronary_recentre" in mw and "w.recentre_lines(" in mw)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
