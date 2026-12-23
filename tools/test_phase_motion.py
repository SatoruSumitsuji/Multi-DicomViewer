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
* the scores and each one's lead over #1 in HU and % shown with 3
  decimals, 4 when 3 would still show two the same (user 2026-12-21:
  three phases all shown as 7.9 HU — 「数値として表示」が重要);
  #1 and #2 closer than NEAR_PCT % → said to be about the same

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
from multi_dicomviewer.ui import main_window as mw_mod  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

INFO = []
QMessageBox.information = staticmethod(
    lambda *a, **k: INFO.append(a[2] if len(a) > 2 else ""))
# the result: its own dialog (user 2026-12-23), the headline + ranking and
# the notes kept apart
SHOWN = []


def _show(parent, title, main, notes=""):
    SHOWN.append((main, notes))
    INFO.append(main + ("\n\n" + notes if notes else ""))


mw_mod.show_phase_motion_result = _show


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
s_cl, s_li, s_he = (pm.motion_score(v) for v in (clean, light, heavy))
d_li, d_he = s_li - s_cl, s_he - s_cl
check("decimals: 3 when that tells them apart",
      pm.display_digits([7.9312, 7.9354, 7.9401]) == 3)
check("… 4 when two would read the same at 3",
      pm.display_digits([7.9312, 7.9314, 7.9401]) == 4)
check("… 4 when a lead over #1 would read 0.000",
      pm.display_digits([7.93121, 7.93164]) == 4)
# #2 … : the score on one line, the lead over #1 on the next, indented
# (user 2026-12-21: easier to read)
from multi_dicomviewer.ui.main_window import PHASE_MOTION_LEAD_INDENT  # noqa


def K2_text(r, lab, s, d, p):
    return (t("{r}位  {lab}  ブレの指標 {s} HU", r=r, lab=lab, s=s) + "\n"
            + PHASE_MOTION_LEAD_INDENT
            + t("（1位より +{d} HU、+{p}%）", d=d, p=p))


dg = pm.display_digits([s_cl, s_li, s_he])


def f(x):
    return f"{x:.{dg}f}"


check(f"… scores and the others' lead over #1 in HU and % ({dg} decimals)",
      dg in (3, 4)
      and t("{r}位  ★ {lab}  ブレの指標 {s} HU", r=1,
            lab=t("画面 {n}", n=2) + "  Se4  20%", s=f(s_cl)) in msg
      and K2_text(2, t("画面 {n}", n=3) + "  Se5  30%", f(s_li),
                  f(d_li), f(100 * d_li / s_cl)) in msg
      and K2_text(3, t("画面 {n}", n=1) + "  Se3  10%", f(s_he),
                  f(d_he), f(100 * d_he / s_cl)) in msg
      and PHASE_MOTION_LEAD_INDENT.strip() == "", msg)
check("… a clear lead: no 'about the same' note",
      t("1位と2位の差は {p}% しかありません。ほぼ同等で、この指標では"
        "ブレの差ははっきりしません。", p=f(100 * d_li / s_cl)) not in msg
      and d_li / s_cl * 100 > pm.NEAR_PCT, msg)

# almost the same (noise like a real CT; one small step in 200 slices):
# about the same, said so
noisy = base + np.random.default_rng(7).normal(0, 20, base.shape).astype(
    np.float32)
near = blur(noisy, [150], dx=1)
sh = shell([near, noisy])
INFO.clear()
MainWindow._phase_motion_run(sh)
msg = str(INFO[-1]) if INFO else ""
s_no = pm.motion_score(noisy)
s_ne = pm.motion_score(near)
gap = 100 * (s_ne - s_no) / s_no
dg = pm.display_digits([s_no, s_ne])
check("#1 and #2 within NEAR_PCT %: said to be about the same "
      f"(gap {gap:.4f} %, {dg} decimals)", 0 < gap < pm.NEAR_PCT
      and t("1位と2位の差は {p}% しかありません。ほぼ同等で、この指標では"
            "ブレの差ははっきりしません。", p=f(gap)) in msg
      and f"{s_no:.{dg}f} HU" in msg and f"{s_ne:.{dg}f} HU" in msg
      and sh.active == [sh.panes[1]], msg)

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

# ---- the result dialog (user 2026-12-23: QMessageBox wrapped it at ~500 px;
# #1 on one line, #2 … on two) --------------------------------------------
sh = shell([heavy, clean, light])
SHOWN.clear()
MainWindow._phase_motion_run(sh)
main, notes = SHOWN[-1] if SHOWN else ("", "")
check("the ranking in the unwrapped part, the explanation in the notes",
      "★" in main and "200" in notes and "200" not in main
      and PHASE_MOTION_LEAD_INDENT in main
      and PHASE_MOTION_LEAD_INDENT not in notes, SHOWN)
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QLabel  # noqa: E402


def long_text(desc):
    return (t("最もブレが少ないフェーズ: {lab}", lab="画面 3  Se21" + desc)
            + "\n\n"
            + t("{r}位  ★ {lab}  ブレの指標 {s} HU", r=1,
                lab="画面 3  Se21" + desc, s="10.802") + "\n"
            + t("{r}位  {lab}  ブレの指標 {s} HU", r=2,
                lab="画面 4  Se22" + desc, s="10.811") + "\n"
            + PHASE_MOTION_LEAD_INDENT
            + t("（1位より +{d} HU、+{p}%）", d="0.009", p="0.080"))


# a series description as long as fits the screen (the test's screen may be
# small): wider than QMessageBox's wrap (min(screen / 2, 500) px)
_fm = QLabel().fontMetrics()
_scr_w = app.primaryScreen().availableGeometry().width()
_cap = int(_scr_w * 0.9) - 80
LONG = "  CE Axial 0.5 CTA 820ms  Coronary CTA HALF Coronary CTA"
while LONG and max(_fm.horizontalAdvance(ln) for ln in
                   long_text(LONG).split("\n")) > _cap - 20:
    LONG = LONG[:-1]
long_main = long_text(LONG)
long_notes = t("上下中央付近の {n} 断面それぞれと前後1枚の断面との HU の差"
               "（断面全体の平均）。小さいほどブレが少ない。", n=200)

dlg = mw_mod.phase_motion_result_dialog(None, t("最少ブレ位相"), long_main,
                                        long_notes)
dlg.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)   # laid out, unseen
dlg.show()
app.processEvents()
lab = dlg.findChild(QLabel, "phase_motion_main")
nl = dlg.findChild(QLabel, "phase_motion_notes")
fm = lab.fontMetrics()
widest = max(fm.horizontalAdvance(ln) for ln in long_main.split("\n"))
n_lines = len(long_main.split("\n"))
check("the dialog: the ranking not wrapped (as wide as its longest line, "
      "#1 one line, #2 two)",
      not lab.wordWrap() and lab.width() >= widest
      and lab.height() < fm.lineSpacing() * (n_lines + 1.5)
      and widest > min(_scr_w // 2, 500),
      (lab.wordWrap(), lab.width(), widest, _cap, lab.height(),
       fm.lineSpacing(), n_lines))
check("… the notes wrap to that width, shown whole",
      nl is not None and nl.wordWrap() and nl.width() <= lab.width() + 2
      and nl.height() >= nl.heightForWidth(nl.width()) - 2,
      (nl.width(), nl.height(), nl.heightForWidth(nl.width()))
      if nl else None)
huge = mw_mod.phase_motion_result_dialog(None, "x", "W" * 3000)
hl = huge.findChild(QLabel, "phase_motion_main")
scr = app.primaryScreen().availableGeometry().width()
check("… a line longer than the screen: wrapped (dialog kept on screen)",
      hl.wordWrap() and hl.minimumWidth() < scr, (hl.minimumWidth(), scr))
dlg.close()
dlg.deleteLater()
huge.deleteLater()

src = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text("utf-8")
check("in the Tools menu (after SyncCT)",
      "self._syncview_act,\n                  self._phase_motion_act" in src)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
