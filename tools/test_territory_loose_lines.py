# -*- coding: utf-8 -*-
"""Territory with lines not on a trunk (user 2026-12-11: after Draw Point,
holes in the LV of the Territory).

A line that does not reach LM / LAD / LCX / RCA (未接続, or hung on such a
line) has no system: the myocardium nearest it was assigned to it and so
coloured by no system — a hole — and counted in no root. Now it is left
out like 除外 and the nearest connected line takes those voxels.

    python tools/test_territory_loose_lines.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from multi_dicomviewer.core.coronary_territory import CoronaryTree  # noqa

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def line(a, b, n=40):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a[None] + np.linspace(0, 1, n)[:, None] * (b - a)[None]


tr = CoronaryTree()
tr.add_vessel("lad", "LAD", "LAD", line([0, 0, 0], [60, 0, 0]))
tr.add_vessel("rca", "RCA", "RCA", line([0, 40, 0], [60, 40, 0]))
tr.add_vessel("dp1", "01", "branch", line([20, 20, 5], [50, 20, 5]))  # loose
tr.add_vessel("dp2", "02", "branch", line([35, 20, 5], [35, 30, 15]))
tr.vessels["dp2"].parent = "dp1"                 # hung on the loose one
tr.vessels["dp2"].junction = 20
tr.add_vessel("d1", "D1", "branch", line([30, 0, 0], [30, 10, 10]))
tr.vessels["d1"].parent = "lad"                  # a connected branch
tr.vessels["d1"].junction = 20
g = np.mgrid[0:61:3, -5:46:3, -5:21:3].reshape(3, -1).T.astype(float)
res = tr.assign(g)
c2v = res["code_to_vid"]
check("lines not reaching a trunk are left out of the assignment",
      set(c2v) == {"lad", "rca", "d1"}, c2v)
roots = {"lad": "LAD", "rca": "RCA", "d1": "LAD"}
sysv = np.array([roots[c2v[c]] if c >= 0 else "" for c in res["code"]])
check("every voxel gets a system (no hole)", np.all(sysv != ""),
      int((sysv == "").sum()))
near = np.linalg.norm(g - np.array([35.0, 20.0, 5.0]), axis=1) < 4
check("the voxels by the loose line go to the nearest connected line",
      near.any() and set(sysv[near]) <= {"LAD", "RCA"}, set(sysv[near]))
m_l, _ = None, None
lad_mask = tr.territory_mask(res, "lad", 0)
rca_mask = tr.territory_mask(res, "rca", 0)
check("the roots' territories add up to the whole myocardium",
      int(lad_mask.sum() + rca_mask.sum()) == len(g)
      and not np.any(lad_mask & rca_mask),
      (int(lad_mask.sum()), int(rca_mask.sum()), len(g)))
tr.vessels["dp1"].parent = "rca"                 # now connected → counted
tr.vessels["dp1"].junction = 10
res2 = tr.assign(g)
check("once connected (親を変更) the lines take part again",
      {"dp1", "dp2"} <= set(res2["code_to_vid"]))
only = CoronaryTree()
only.add_vessel("x", "01", "branch", line([0, 0, 0], [60, 0, 0]))
only.add_vessel("y", "02", "branch", line([0, 40, 0], [60, 40, 0]))
r3 = only.assign(g)
check("no line on a trunk at all: all kept (as before)",
      set(r3["code_to_vid"]) == {"x", "y"} and np.all(r3["code"] >= 0))
tr.vessels["dp1"].parent = None
from multi_dicomviewer.core.coronary_territory import (  # noqa: E402
    format_territory_report)


class _LVF:                                   # a stand-in myocardium
    pass


try:
    import multi_dicomviewer.core.coronary_territory as ct

    orig = ct.myocardium_voxels
    ct.myocardium_voxels = lambda _l: (g, np.zeros((len(g), 3), int),
                                       (1, 1, 1), 0.001)
    _LVF.myocardial_volume_ml = lambda self: len(g) * 0.001
    L, _e = format_territory_report(tr, _LVF())
    txt = "\n".join(L)
    check("the report names the lines left out",
          "not on a trunk (left out)" in txt and "01" in txt
          and "02" in txt, txt)
finally:
    ct.myocardium_voxels = orig
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
