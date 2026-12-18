# -*- coding: utf-8 -*-
"""Draw Line/Point group 「LM」 (user 2026-12-18: when the auto LM cannot be
made, the LM's CPR line is drawn by hand). A line of LM points gets the role
LM (named LM, LM.cpr.json): its aorta end first, ended ON the LMend — a run
on into the LAD / LCX past the LMend dropped; a line with the role LM from
before goes back to 枝 (kept); the group is kept in the file and read back.
Temp files, fake HOME, no dialogs.

    python tools/test_draw_point_lm_group.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp(prefix="mdv_dp_lm_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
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
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
from multi_dicomviewer.core.coronary_landmark_files import (  # noqa: E402
    ostium_owned)
from multi_dicomviewer.core.coronary_territory import (  # noqa: E402
    SEED_GROUPS, seed_group_of)
from multi_dicomviewer.ui.coronary_tree_window import (  # noqa: E402
    CoronaryTreeWindow)
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


def line(a, z, n=9):
    return np.c_[np.linspace(a[0], z[0], n), np.linspace(a[1], z[1], n),
                 np.linspace(a[2], z[2], n)]


def read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


check("the groups: LM / LAD / LCX / RCA (buttons in this order)",
      tuple(CPRMixin._SEED_GROUPS) == ("LM", "LAD", "LCX", "RCA")
      and set(SEED_GROUPS) == {"LM", "LAD", "LCX", "RCA"}
      and "LM" in CPRMixin._SEED_GRP_RGB)
check("a saved seed_group LM is read back as LM", seed_group_of("LM") == "LM")
check("the LMend is the LM line's own end (it stops ON it)",
      ostium_owned("LM", "LM"))

# ---- lm_to_lmend --------------------------------------------------------------
f = CoronaryTreeWindow.lm_to_lmend
AO = np.array([0.0, 0.0, 0.0])
LM = np.array([20.0, 0.0, 0.0])
# from the aorta side past the LMend 8 mm into the LAD
c = line((4, 0, 0), (28, 0, 0), 7)
r = f(c, LM, AO, 5.0, 1.0)
check("past the LMend: cut there, ended ON it, the aorta end first",
      np.allclose(r[-1], LM) and np.allclose(r[0], c[0])
      and float(r[:, 0].max()) <= 20.0 + 1e-9, r)
r2 = f(c[::-1], LM, AO, 5.0, 1.0)
check("… the same line drawn the other way round: the same result",
      np.allclose(r2, r), r2)
c3 = line((4, 0, 0), (17, 1.5, 0), 5)               # stops 3 mm short
r3 = f(c3, LM, AO, 5.0, 1.0)
check("ending 3 mm short of the LMend: carried ON it",
      np.allclose(r3[-1], LM) and np.allclose(r3[0], c3[0]), r3)
r4 = f(c, LM, None, 5.0, 1.0)
check("no AoRoute点: the longer side (the aorta side) kept",
      np.allclose(r4, r), r4)
c5 = line((4, 30, 0), (20, 30, 0), 5)               # far from the LMend
r5 = f(c5, LM, AO, 5.0, 1.0)
check("not near the LMend: kept as it is (its end nearer the LMend last)",
      np.allclose(r5, c5), r5)
r6 = f(c[::-1], None, AO, 5.0, 1.0)
check("no LMend: the end nearer the AoRoute点 first",
      np.allclose(r6, c), r6)

# ---- install_seed_lines ------------------------------------------------------
D = tempfile.mkdtemp(dir=HOME)
UID = "dp-lm-ct"
w = CoronaryTreeWindow(None)
w._use_uid(UID)
b = w._bundle()
tree = b["tree"]
tree.set_ao_root(AO)
groups = ["LM", "LM", "LAD"]
lines = [SimpleNamespace(ctrl=c[::-1].copy(), seeds=[0, 1]),
         SimpleNamespace(ctrl=line((20, 0, 0), (60, 20, 0), 6), seeds=[2])]
out = w.install_seed_lines(lines, os.path.join(D, "DrawPoint_x"),
                           series={"series_uid": UID}, groups=groups,
                           lm_end=LM)
v_lm, v_lad = out["vids"]
nv = tree.vessels[v_lm]
check("the LM group's line: the role LM, named LM",
      nv.role == "LM" and nv.name == "LM" and nv.seed_group == "LM",
      (nv.role, nv.name, nv.seed_group))
ctrl = np.asarray(nv.ctrl, float)
check("… the aorta end first, ended ON the LMend (the run past it dropped)",
      np.allclose(ctrl[-1], LM) and np.allclose(ctrl[0], c[0])
      and float(ctrl[:, 0].max()) <= 20.0 + 1e-9, ctrl)
check("… its file named LM.cpr.json, group kept",
      os.path.basename(b["paths"][v_lm]) == "LM.cpr.json"
      and read(b["paths"][v_lm]).get("seed_group") == "LM",
      b["paths"].get(v_lm))
check("the LAD line at the LMend: the role LAD as before",
      tree.vessels[v_lad].role == "LAD", tree.vessels[v_lad].role)
check("roles told: LM and LAD", sorted(out["roles"].values())
      == ["LAD", "LM"], out["roles"])

# a second LM line in another run: the first one → 枝
out2 = w.install_seed_lines(
    [SimpleNamespace(ctrl=line((3, -2, 0), (19, 0, 0), 5), seeds=[0])],
    os.path.join(D, "DrawPoint_y"), series={"series_uid": UID},
    groups=["LM"], lm_end=LM)
check("an LM drawn again: the new one is LM, the earlier → 枝 (kept)",
      tree.vessels[out2["vids"][0]].role == "LM"
      and v_lm in tree.vessels and tree.vessels[v_lm].role == "branch"
      and out2.get("demoted") == [v_lm], out2.get("demoted"))
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
