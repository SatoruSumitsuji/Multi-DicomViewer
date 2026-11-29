# -*- coding: utf-8 -*-
"""側枝抽出 with Draw(範囲内) / Draw(延長) lines (user 2026-11-29):
- order: 範囲内 first (trunks, then branches), then 延長, then the older
  unconnected lines (extended proximally to the tree, as before);
- 範囲内: drawn between its points only; a branch whose start / end lies
  on another line is connected there;
- 延長: drawn between its points, then traced on from its END in the
  drawn direction — here distal → proximal, it meets the LM line and is
  connected there;
- a line the Auto toggle traced already is kept as it is;
- a line that cannot be drawn: ×, its points kept, still 未描出;
- the .cpr.json files: the drawn line, no batch_pending, the user's points
  as ctrl_manual; the result text ◯ / ×.
Synthetic data (tools/autotree_phantom.py), fake HOME, no dialogs.

    python tools/test_cpr_batch_plans.py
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
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
from tools.autotree_phantom import PHANTOM as PH, lad, lcx  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


S = PH["S"]
D3 = (S, S, S)
D = tempfile.mkdtemp(dir=HOME)
UID = "plan-ct"
w = ctw.CoronaryTreeWindow(None)
w._use_uid(UID)
b = w._bundle()
tree = b["tree"]


def add(vid, name, ctrl, role="branch", mode="range", pending=True,
        auto=False):
    ctrl = np.asarray(ctrl, float)
    p = os.path.join(D, f"{name}.cpr.json")
    d = {"format": "MDV-CPR", "version": 1, "type": "cpr",
         "series": {"series_uid": UID}, "src_dir": "",
         "ctrl": ctrl.tolist(), "state": {"idx": 0}, "draw_mode": mode}
    if pending:
        d["batch_pending"] = True
    if auto:
        d["auto_traced"] = True
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f)
    pts = (CenterLine.from_points(ctrl, step_mm=0.5).points
           if len(ctrl) >= 2 else ctrl)
    if role == "branch":
        tree.add_vessel(vid, name, "branch", pts, ctrl=ctrl)
    else:
        tree.add_root(vid, name, role, pts)
        tree.vessels[vid].ctrl = ctrl
    v = tree.vessels[vid]
    w._apply_cpr_meta(v, d)
    b["paths"][vid] = p
    return p


ext_pts = np.array([lad[12], lad[9]])            # drawn distal → proximal
add("ext", "05", ext_pts, mode="extend")
lcx_pts = np.array([lcx[0], lcx[10], lcx[-1]])
p_lcx = add("lcx", "03", lcx_pts)                # branch, starts on the LM
p_lm = add("lm", "01", [PH["LM0"], PH["BIF"]], role="LM")
done_pts = np.array([lad[20], lad[26]])          # Auto traced already
add("auto", "04", done_pts, auto=True)
add("bad", "06", [lad[30]])                      # one point only
w._populate()

jobs = w.batch_jobs()
check("order: 範囲内 trunks, 範囲内 branches, then 延長",
      [k for k, _v in jobs] == ["range"] * 4 + ["extend"]
      and jobs[0][1] == "lm" and jobs[-1][1] == "ext", jobs)
check("tree list: 未描出（延長）/（範囲内） before the batch",
      w._junction_text("ext") in ("未描出（延長）", "Not drawn (extend)")
      and w._junction_text("lcx") in ("未描出（範囲内）", "Not drawn (range)"))

seen = []
out = w.batch_extend(PH["vol"], D3, progress=lambda *a: seen.append(a))
res = {d["vid"]: d for d in out["done"]}
lm, lc, ex, au, bd = (tree.vessels[k] for k in ("lm", "lcx", "ext", "auto",
                                                "bad"))


def on_vessel(P, truth, tol=1.5):
    T = np.asarray(truth, float)
    dd = [float(np.min(np.linalg.norm(T - q, axis=1))) for q in P]
    return float(np.mean(dd)) < tol


check("range LCX: drawn between its points (◯), along the vessel",
      res["lcx"]["reached"] and not lc.batch_pending and lc.fin_traced
      # its ends = the clicks moved to their lumen centre only
      and np.linalg.norm(np.subtract(lc.ctrl[0], lcx_pts[0])) < 2.5
      and np.linalg.norm(np.subtract(lc.ctrl[-1], lcx_pts[-1])) < 2.5
      and on_vessel(lc.points, CenterLine.from_points(lcx, 0.5).points),
      res["lcx"])
check("… its start lies on the LM line → connected to the LM",
      lc.parent == "lm", (lc.parent, res["lcx"]))
check("range LM (a trunk): drawn, stays a root",
      res["lm"]["reached"] and lm.parent is None and not lm.batch_pending)
check("extend (drawn distal → proximal): traced on from its end, met the "
      "LM line (or the LCX at the bifurcation) → connected there",
      res["ext"]["reached"] and res["ext"]["met"]
      and ex.parent in ("lm", "lcx")
      and res["ext"]["added_mm"] > 5.0, res["ext"])
check("… the drawn part is kept (its points still on the line)",
      min(float(np.min(np.linalg.norm(ex.points - q, axis=1)))
          for q in ext_pts) < 1.0)
check("a line the Auto toggle traced: kept as it is",
      res["auto"]["reached"] and len(au.ctrl) == 2
      and np.allclose(au.ctrl, done_pts) and not au.batch_pending)
check("one point only: ×, its points kept, still 未描出",
      not res["bad"]["reached"] and bd.batch_pending
      and np.allclose(bd.ctrl, [lad[30]]))
with open(p_lcx, encoding="utf-8") as f:
    dl = json.load(f)
check(".cpr.json: the drawn line, no batch_pending, the user's points kept",
      "batch_pending" not in dl and dl.get("auto_traced")
      and dl.get("fin_traced") and len(dl["ctrl"]) == len(lc.ctrl)
      and np.allclose(dl["ctrl_manual"], lcx_pts), sorted(dl))
txt = w.batch_extend_text(out)
check("result text: ◯ / × per line",
      sum(ln.startswith("◯ ") for ln in txt.splitlines()) == 4
      and sum(ln.startswith("× ") for ln in txt.splitlines()) == 1, txt)
check("progress: range / extend stages reported",
      any(a[0] == "batch_range" for a in seen)
      and any(a[0] == "batch_ext" for a in seen))
check("after the batch: only the failed line is still a job (a range "
      "branch left unconnected is never extended later)",
      [v for _k, v in w.batch_jobs()] == ["bad"], w.batch_jobs())

print(txt)
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
