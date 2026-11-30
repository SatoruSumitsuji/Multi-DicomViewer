# -*- coding: utf-8 -*-
"""自動延長 (user 2026-11-30; was 側枝抽出 with Draw(範囲内) / (延長),
2026-11-29):
- its lines: 種類 延長 with 状況 × only — a 範囲 line (drawn or not; 中心点補正
  draws it) and a ◯ line are not taken;
- 延長: drawn between its points (not drawn yet), then traced on from its
  END in the drawn direction — here distal → proximal, it meets the LM
  line and is connected there: 状況 ◯;
- a line that cannot be drawn: ×, its points kept, still waiting;
- the tree list's 種類: 延長 / 範囲 only; the result text ◯ / ×.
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
from multi_dicomviewer.i18n import t  # noqa: E402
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
# drawn already (中心点補正 drew them): lines the extension can meet
add("lcx", "03", CenterLine.from_points(lcx, 0.5).points[::6],
    pending=False)
add("lm", "01", [PH["LM0"], PH["BIF"]], role="LM", pending=False)
p_rng = add("rng", "02", lcx_pts + np.array([0.0, 0.0, 0.3]))  # 範囲, pending
add("bad", "06", [lad[30]], mode="extend")       # one point only
done_pts = np.array([lad[20], lad[26]])
add("fin", "04", done_pts, mode="extend", pending=False)
tree.vessels["fin"].fin_traced = True            # 状況 ◯: done
# (user 2026-11-30: 種類 removed) 自動延長 goes by 状況 alone — the lines
# the extension meets and the 範囲 line are ◯ (done) here
for _v in ("lcx", "lm", "rng"):
    tree.vessels[_v].fin_traced = True
w._populate()

jobs = w.batch_jobs()
check("自動延長's lines: 状況 × only (no ◯ line, whatever its kind)",
      sorted(v for _k, v in jobs) == ["bad", "ext"]
      and all(k == "extend" for k, _v in jobs), jobs)
check("tree list: no 種類 column", w._tree_w.isColumnHidden(ctw._C_BR))

seen = []
out = w.batch_extend(PH["vol"], D3, progress=lambda *a: seen.append(a))
res = {d["vid"]: d for d in out["done"]}
ex, bd, rg = (tree.vessels[k] for k in ("ext", "bad", "rng"))
check("extend (drawn distal → proximal): drawn, traced on from its end, "
      "met the LM (or the LCX at the bifurcation) → connected, 状況 left × "
      "(user 2026-11-30: ◯ by hand only)",
      res["ext"]["reached"] and res["ext"]["met"] and not ex.fin_traced
      and ex.parent in ("lm", "lcx") and not ex.batch_pending
      and res["ext"]["added_mm"] > 5.0, res["ext"])
check("… the drawn part is kept (its points still on the line)",
      min(float(np.min(np.linalg.norm(ex.points - q, axis=1)))
          for q in ext_pts) < 1.0)
check("one point only: ×, its points kept, still waiting",
      not res["bad"]["reached"] and bd.batch_pending and not bd.fin_traced
      and np.allclose(bd.ctrl, [lad[30]]))
check("a ◯ line not drawn yet: untouched",
      "rng" not in res and rg.batch_pending
      and np.allclose(rg.ctrl, lcx_pts + np.array([0.0, 0.0, 0.3]))
      and "batch_pending" in json.load(open(p_rng, encoding="utf-8")))
check("a ◯ 延長 line: untouched", "fin" not in res
      and np.allclose(tree.vessels["fin"].ctrl, done_pts))
txt = w.batch_extend_text(out)
check("result text: a summary, no ◯ / × per line",
      not any(ln.startswith(("◯ ", "× ")) for ln in txt.splitlines())
      and txt.strip() != "", txt)
check("progress: the extend stage reported",
      any(a[0] == "batch_ext" for a in seen))
check("after the run: both × lines are still jobs (◯ by hand only)",
      sorted(v for _k, v in w.batch_jobs()) == ["bad", "ext"],
      w.batch_jobs())

print(txt)
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
