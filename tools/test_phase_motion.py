# -*- coding: utf-8 -*-
"""最少ブレ位相 (user 2026-12-21): among the 3DCT phases of one examination
shown side by side (the same number of slices, up to the live-3DCT count),
the phase with the least motion — for each of the 200 slices nearest the
middle, the mean absolute HU difference to the slice before and the slice
after over the WHOLE slice (motion near the edges counts too); the
smallest average wins.

* core: the slices scored (200 round the middle, all of fewer); a phase
  with steps between slices (motion) scores higher, more steps higher
  still; steps near the slice edge count; steps outside the 200 slices do
  not; a phase with another number of slices is left out
* the shell (Tools ▸ 最少ブレ位相の自動選択): the ranking shown (★ on the
  first), the best one made the active pane; fewer than 2 → a note

Synthetic volumes; fake HOME; no real dialogs.

    python tools/test_phase_motion.py
"""
import os
import sys
import tempfile
import time
import types
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from multi_dicomviewer.core import phase_motion as pm  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# ---- the slices scored ------------------------------------------------------
check("300 slices → the 200 round the middle", pm.slice_range(300)
      == (50, 250), pm.slice_range(300))
check("201 slices → 200, each with a slice before and after",
      pm.slice_range(201) == (1, 200), pm.slice_range(201))
check("100 slices → all of them (1 … 98)", pm.slice_range(100) == (1, 99),
      pm.slice_range(100))
check("fewer than 3 → none", pm.slice_range(2) == (1, 1)
      and pm.motion_score(np.zeros((2, 8, 8))) is None)


# ---- phases ------------------------------------------------------------------
def phantom(nz=300, n=96):
    """A body (ellipse) with a few round 'vessels' running along z."""
    z, y, x = np.mgrid[0:nz, 0:n, 0:n].astype(np.float32)
    v = np.full((nz, n, n), -1000.0, np.float32)
    body = ((x - n / 2) / (n * 0.45)) ** 2 + ((y - n / 2) / (n * 0.4)) ** 2 < 1
    v[body] = 40.0
    for cx, cy, r in ((30, 40, 5), (60, 50, 4), (48, 30, 6), (12, 48, 3)):
        cx2 = cx + 4 * np.sin(z / 40.0)          # slowly winding
        v[(x - cx2) ** 2 + (y - cy) ** 2 < r * r] = 400.0
    return v


def blur(v, zs, dx=3, region=None):
    """Motion: slices *zs* shifted by *dx* px (in *region* = (y0, y1, x0,
    x1) only, else the whole slice)."""
    out = v.copy()
    for z in zs:
        if region is None:
            out[z] = np.roll(v[z], dx, axis=1)
        else:
            y0, y1, x0, x1 = region
            out[z, y0:y1, x0:x1] = np.roll(v[z, y0:y1, x0:x1], dx, axis=1)
    return out


base = phantom()
clean = base
light = blur(base, range(60, 240, 20))              # a few steps
heavy = blur(base, range(60, 240, 5))               # many steps
edge = blur(base, range(60, 240, 5), region=(0, 96, 0, 20))   # edge only
outside = blur(base, list(range(5, 45, 3)) + list(range(260, 295, 3)))
s = {k: pm.motion_score(v) for k, v in (("clean", clean), ("light", light),
                                        ("heavy", heavy), ("edge", edge),
                                        ("outside", outside))}
check("more steps between slices → a higher score (clean < light < heavy)",
      s["clean"] < s["light"] < s["heavy"], s)
check("steps near the slice edge count (the whole slice)",
      s["edge"] > s["clean"] * 1.02, s)
check("steps outside the 200 middle slices do not count",
      abs(s["outside"] - s["clean"]) < 1e-6, s)

r = pm.rank_phases([("heavy", heavy), ("clean", clean), ("light", light)])
check("ranking: least motion first",
      [k for k, _s in r["ranked"]] == ["clean", "light", "heavy"], r)
r = pm.rank_phases([("a", clean), ("b", light), ("c", base[:250]),
                    ("d", None)])
check("another number of slices / no image: left out, reason given",
      [k for k, _s in r["ranked"]] == ["a", "b"]
      and dict(r["skipped"]) == {"c": "slices", "d": "empty"}
      and r["slices"] == 300, r)
r = pm.rank_phases([("c", base[:250]), ("a", clean), ("b", light)])
check("… the number most phases have is used (not just the first one's)",
      [k for k, _s in r["ranked"]] == ["a", "b"]
      and dict(r["skipped"]) == {"c": "slices"}, r)

big = [np.random.default_rng(i).integers(-1000, 1500, (240, 512, 512),
                                         dtype=np.int16) for i in range(4)]
t0 = time.perf_counter()
pm.rank_phases(list(enumerate(big)))
dt = time.perf_counter() - t0
print(f"(4 phases × 240 slices of 512 × 512: {dt:.2f} s)")
check("4 phases of 512 × 512: a few seconds at most", dt < 10.0, dt)
del big

# ---- the shell ----------------------------------------------------------------
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

INFO = []
QMessageBox.information = staticmethod(
    lambda *a, **k: INFO.append(a[2] if len(a) > 2 else ""))


class Pane:
    def __init__(self, i, vol, uid):
        self.index = i
        self._v = types.SimpleNamespace(handles_modality="CT", _vol=vol)
        self._uid = uid

    def current_viewer(self):
        return self._v

    def shown_series_uid(self):
        return self._uid


def shell(vols):
    sh = types.SimpleNamespace()
    se = {f"u{i}": types.SimpleNamespace(number=str(i + 3),
                                         description=f"{(i + 1) * 10}%")
          for i in range(len(vols))}
    sh._patients = {"p": types.SimpleNamespace(studies={
        "s": types.SimpleNamespace(series=se)})}
    sh.panes = [Pane(i, v, f"u{i}") for i, v in enumerate(vols)]
    sh._shown_panes = lambda: sh.panes
    sh._syncview_max = lambda: 4
    sh.active = []
    sh._set_active_pane = sh.active.append
    for nm in ("_phase_motion_candidates", "_phase_motion_label"):
        setattr(sh, nm, types.MethodType(getattr(MainWindow, nm), sh))
    return sh


sh = shell([heavy, clean, light])
INFO.clear()
MainWindow._phase_motion_run(sh)
msg = str(INFO[-1]) if INFO else ""
check("Tools ▸ 最少ブレ位相: the best one (pane 2, 20%) made the active pane",
      sh.active == [sh.panes[1]], sh.active)
check("… the ranking shown, ★ on the first, pane + series named",
      msg.find("Se4") < msg.find("Se5") < msg.find("Se3")
      and "★" in msg and t("画面 {n}", n=2) in msg, msg)
check("… 200 slices said", "200" in msg, msg)

sh = shell([clean, base[:250], light])
INFO.clear()
MainWindow._phase_motion_run(sh)
msg = str(INFO[-1]) if INFO else ""
check("another number of slices: listed as not compared, the rest ranked",
      t("断面の枚数が違います") in msg and sh.active == [sh.panes[0]], msg)

sh = shell([clean])
INFO.clear()
MainWindow._phase_motion_run(sh)
check("one 3DCT only: a note, nothing chosen",
      INFO and t("同じ検査の異なるフェーズの3DCTを2つ以上、横に並べて表示"
                 "してから実行してください。") == str(INFO[-1])
      and not sh.active, INFO)
sh = shell([clean, base[:250]])
INFO.clear()
MainWindow._phase_motion_run(sh)
check("two but different numbers of slices: a note, nothing chosen",
      INFO and t("断面の枚数が同じ3DCTが2つ以上必要です。") in str(INFO[-1])
      and not sh.active, INFO)
src = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text("utf-8")
check("in the Tools menu (after SyncCT)",
      "self._syncview_act,\n                  self._phase_motion_act" in src)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
