# -*- coding: utf-8 -*-
"""LV Epi SAX stage (user 2026-12-26):

(1) entering SAX puts the Epi on the default rings (the white dotted lines)
    only — a dense trace (AutoTrack's every 5 mm) gets no rings of its own;
(2)+(3) 「Spline: 2 ＋ −」: the number (Lt) rounds the short axis — steps
    0 / 1 / 2 / 2.5 / 3 (user 2026-12-26: 2.5 between 2 and 3, nothing
    rounder than 3; no Lt / Rt words, no Rt buttons — the long axis stays
    unsmoothed); the core's Rt still smooths along the wall without pulling
    the apical dome in; always from the ORIGINAL rings, so − goes back
    exactly; a hand edit takes its place in the original; saved with the
    model; one Ctrl+Z step a press.

Core on a synthetic LV (no patient data); both viewers (whichever import
here): the buttons on the Epi row and the press / undo on a fake host.
Fake HOME, no dialogs.

    python tools/test_lv_sax_smooth.py
"""
import math
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_saxsmooth_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
# the VTK viewer needs a real window on Windows (offscreen crashes it)
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from multi_dicomviewer.core import lv_epi_autocontour as ea  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


R, L = 28.0, 80.0
DENT_TH = 210.0


def truth(t):
    return R * math.sqrt(max(0.0, 1.0 - ((L - t) / L) ** 2))


def r_of(t, phi, dent=-5.0, wave=1.5, off=0.0):
    d = dent if abs(((phi - DENT_TH + 180) % 360) - 180) < 1 else 0.0
    return max(0.0, truth(t) + off
               + (d + wave * math.sin(t / 6.0)) * min(1.0, t / 15.0))


def put(m, phi, **kw):
    ts = np.linspace(L - 2, 0.0, 40)                 # dense, as AutoTrack's
    a = [m.axis.to_world(phi, r_of(t, phi, **kw), t) for t in ts]
    b = [m.axis.to_world(phi + 180, r_of(t, phi + 180, **kw), t)
         for t in ts[::-1]]
    m.set_long_axis_contour(phi, np.asarray(a + b), which="epi")


def model(**kw):
    m = LVModel(n_planes=6)
    m.set_axis(np.array([1.0, 0, L]), np.array([-1.0, 0, L]), np.zeros(3))
    for phi in m.plane_angles():
        put(m, phi, **kw)
    return m


def ring(m, li):
    return np.array([ea._prior_radius(m, th, m.epi_sax_levels[li])
                     for th in m.meridian_angles()])


def circ_dev(m, li=4):
    r = ring(m, li)
    return float(np.abs(r - ea._smooth_ring(
        np.array(m.meridian_angles()), r, 1)).max())


def planes(m):
    return {k: np.asarray(v, float).copy() for k, v in m.epi_planes.items()}


def same(a, b, tol=1e-6):
    return a.keys() == b.keys() and all(
        a[k].shape == b[k].shape and np.allclose(a[k], b[k], atol=tol)
        for k in a)


def on_rings(m):
    """Every wall point but the apex / the terminals sits on a ring."""
    ax = m.epi_axis
    lv = np.asarray(m.epi_sax_levels, float)
    for p in m.epi_planes.values():
        al = (np.asarray(p, float) - ax.apex) @ ax.axis
        for a in al[1:-1]:
            if a > 1.0 and np.min(np.abs(lv - a)) > 1e-3:
                return False
    return True


# ---------------------------------------------------------------- core
m = model()
st = ea.refine_epi_short_axis(None, None, m)
check("core: defaults Lt 2.5 (user 2026-12-28; 2 was the fixed smoothing "
      "of before) / Rt 0",
      ea.LT_DEFAULT == 2.5 and st.get("lt") == 2.5 and st.get("rt") == 0
      and m.epi_sax_lt == 2.5 and m.epi_sax_rt == 0, st)
check("core: an older file with no step → 2 (as it was made)",
      LVModel.from_dict({k: v for k, v in m.to_dict().items()
                         if k != "epi_sax_lt"}).epi_sax_lt == 2)
check("core: a dense trace → the rings only (≤ 8 a wall + apex)",
      all(len(p) <= 17 for p in m.epi_planes.values()) and on_rings(m),
      [len(p) for p in m.epi_planes.values()])
P0 = planes(m)
ea.refine_epi_short_axis(None, None, m, keep_edits=True)
check("core: a re-run with nothing changed changes nothing (no compounding)",
      same(P0, planes(m)))

devs, dent = [], []
j = m.meridian_angles().index(DENT_TH)
check("core: the steps 0 / 1 / 2 / 2.5 / 3 (nothing rounder than 3)",
      tuple(ea.LT_STEPS) == (0, 1, 2, 2.5, 3), ea.LT_STEPS)
for lt in ea.LT_STEPS:
    m.epi_sax_lt = lt
    ea.refine_epi_short_axis(None, None, m, keep_edits=True)
    devs.append(circ_dev(m))
    dent.append(ring(m, 4)[j])
check("core: Lt ＋ → rounder step by step (the dent filled in)",
      all(devs[i + 1] < devs[i] for i in range(4))
      and all(dent[i + 1] > dent[i] for i in range(4)), (devs, dent))
check("core: 2.5 lies between 2 and 3 (not near either)",
      devs[2] > devs[3] > devs[4]
      and 0.2 < (devs[2] - devs[3]) / (devs[2] - devs[4]) < 0.8, devs)
m.epi_sax_lt = 5                                  # an older file's step
check("core: an older 4 / 5 → 3 (the roundest kept)",
      ea.lt_step(m) == 3 and ea.lt_text(2.5) == "2.5"
      and ea.lt_text(2) == "2")
raw = np.asarray(m.epi_sax_raw["r"], float)
m.epi_sax_lt = 0
ea.refine_epi_short_axis(None, None, m, keep_edits=True)
check("core: Lt 0 = the original border at the rings",
      np.allclose(ring(m, 4), raw[4], atol=1e-6), (ring(m, 4), raw[4]))
m.epi_sax_lt = 2.5
ea.refine_epi_short_axis(None, None, m, keep_edits=True)
check("core: back to Lt 2.5 → exactly as at first (− goes back)",
      same(P0, planes(m)))

err, first = [], []
for rt in range(6):
    m.epi_sax_rt = rt
    ea.refine_epi_short_axis(None, None, m, keep_edits=True)
    e = [ea._prior_radius(m, 0.0, a) - truth(a)
         for a in m.epi_sax_levels[:-1]]
    err.append(max(abs(x) for x in e))
    first.append(ea._prior_radius(m, 0.0, m.epi_sax_levels[0]))
check("core: Rt ＋ → the wave along the wall goes (smaller error)",
      err[4] < 0.5 * err[0] and err[1] < err[0], err)
check("core: … without pulling the apical dome in",
      min(first) > 0.85 * first[0], first)
m.epi_sax_rt = 0
ea.refine_epi_short_axis(None, None, m, keep_edits=True)
check("core: back to Rt 0 → exactly as at first", same(P0, planes(m)))

# a hand edit: one ring point 3 mm outward → the original takes it
phi = m.plane_angles()[0]
ax = m.epi_axis
p = np.asarray(m.epi_planes[phi], float).copy()
lv4 = m.epi_sax_levels[4]
al = (p - ax.apex) @ ax.axis
vi = int(np.argmin(np.abs(al - lv4)))
e_s = np.asarray(ax.meridian_dir(phi), float)
side = 1.0 if float((p[vi] - ax.apex) @ e_s) >= 0 else -1.0
p[vi] = p[vi] + side * 3.0 * e_s
m.set_long_axis_contour(phi, p, which="epi")
th_e = (phi if side > 0 else phi + 180.0) % 360.0
ci = m.meridian_angles().index(th_e)
r_shown = ea._prior_radius(m, th_e, lv4)         # where it was put
raw_b = np.asarray(m.epi_sax_raw["r"], float).copy()
ea.refine_epi_short_axis(None, None, m, keep_edits=True)
raw_a = np.asarray(m.epi_sax_raw["r"], float)
li = list(m.epi_sax_levels).index(lv4)
mask = np.ones_like(raw_a, bool)
mask[li, ci] = False
check("core: a hand edit → the original at that point = where it was put",
      abs(raw_a[li, ci] - r_shown) < 1e-6, (raw_a[li, ci], r_shown))
check("core: … the rest of the original unchanged",
      np.allclose(raw_a[mask], raw_b[mask], atol=1e-6))
shown = ea._prior_radius(m, th_e, lv4)
m.epi_sax_lt = 3
ea.refine_epi_short_axis(None, None, m, keep_edits=True)
m.epi_sax_lt = 2.5
ea.refine_epi_short_axis(None, None, m, keep_edits=True)
check("core: … and kept through Lt ＋ / −",
      abs(ea._prior_radius(m, th_e, lv4) - shown) < 1e-6)

# SAX re-entered after a retrace (AutoTrack, dense): the rings only again
m = model()
ea.refine_epi_short_axis(None, None, m)
raw0 = np.asarray(m.epi_sax_raw["r"], float).copy()
phi = m.plane_angles()[1]
put(m, phi, off=2.0)
mm = model()
ea.refine_epi_short_axis(None, None, mm)
put(mm, phi, off=2.0)
st_k = ea.refine_epi_short_axis(None, None, mm, keep_edits=True)
check("core: (without the entry rule a dense retrace adds rings)",
      st_k.get("extra_levels", 0) > 0, st_k)
st = ea.refine_epi_short_axis(None, None, m, keep_edits=True, entry=True)
check("core: SAX entry → the default rings only, no extra",
      st.get("extra_levels") == 0 and not m.epi_sax_extra
      and len(m.epi_sax_levels) == 8 and on_rings(m)
      and all(len(p) <= 17 for p in m.epi_planes.values()), st)
raw1 = np.asarray(m.epi_sax_raw["r"], float)
cols = [m.meridian_angles().index(phi % 360.0),
        m.meridian_angles().index((phi + 180.0) % 360.0)]
others = [c for c in range(raw1.shape[1]) if c not in cols]
exp = np.array([[r_of(a, m.meridian_angles()[c], off=2.0) for c in cols]
                for a in m.epi_sax_levels])
check("core: … the retraced plane's original = the new trace",
      np.allclose(raw1[:-1, cols], exp[:-1], atol=0.3),
      np.abs(raw1[:-1, cols] - exp[:-1]).max())
check("core: … the other planes' original kept",
      np.allclose(raw1[:, others], raw0[:, others], atol=1e-6))

# saved with the model; a reset (levels None) drops the stale original
m.epi_sax_lt, m.epi_sax_rt = 2.5, 3
d = m.to_dict()
m2 = LVModel.from_dict(d)
check("core: saved and loaded (original rings, Lt 2.5, Rt)",
      m2.epi_sax_raw is not None and np.allclose(
          np.asarray(m2.epi_sax_raw["r"], float),
          np.asarray(m.epi_sax_raw["r"], float), equal_nan=True)
      and m2.epi_sax_lt == 2.5 and m2.epi_sax_rt == 3)
m.epi_sax_lt = 2
check("core: a whole step is saved as an integer",
      m.to_dict()["epi_sax_lt"] == 2
      and isinstance(m.to_dict()["epi_sax_lt"], int))
m3 = model()
ea.refine_epi_short_axis(None, None, m3)
for phi in m3.plane_angles():
    put(m3, phi, off=3.0)
m3.epi_sax_levels = None                          # e.g. Clear / retrace reset
m3.epi_sax_lt = 0
ea.refine_epi_short_axis(None, None, m3)
check("core: after a reset the original is the border as it is now",
      abs(ring(m3, 4)[0] - r_of(m3.epi_sax_levels[4], 0.0, off=3.0)) < 0.3)

# ------------------------------------------------------------- viewers
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.i18n import t  # noqa: E402

classes = []
for mod in ("ct_viewer", "ct_viewer_pygfx"):
    try:
        m_ = __import__("multi_dicomviewer.viewers." + mod,
                        fromlist=["CTViewer"])
        classes.append((mod, m_.CTViewer))
    except Exception as exc:                         # noqa: BLE001
        print(f"(skip {mod}: {type(exc).__name__})")
check("at least one viewer imports", bool(classes))

for mod, C in classes:
    src = (ROOT / "multi_dicomviewer" / "viewers" / (mod + ".py")).read_text(
        encoding="utf-8")
    i_hu = src.find("self._lv_hu_snap_epi(auto=True)")
    check(f"{mod}: SAX entry → the default rings after HU＋スプライン補正",
          i_hu > 0 and src.find("self._lv_sax_entry_spline()", i_hu) - i_hu
          < 300, i_hu)
    v = C()
    v.resize(1400, 800)
    lay = v._lv_saxspl_btn.parentWidget().layout()
    check(f"{mod}: 「Spline: 2.5 ＋ −」 right after スプライン補正",
          lay.indexOf(v._lv_sm_box) == lay.indexOf(v._lv_saxspl_btn) + 1,
          (lay.indexOf(v._lv_sm_box), lay.indexOf(v._lv_saxspl_btn)))
    from PyQt6.QtWidgets import QLabel  # noqa: E402
    texts = [w.text() for w in v._lv_sm_box.findChildren(QLabel)]
    check(f"{mod}: the number only (no Lt / Rt; the default 2.5), one ＋ / −",
          v._lv_sm_lbl["lt"].text() == "2.5" and list(v._lv_sm_lbl) == ["lt"]
          and set(v._lv_sm_btn) == {("lt", 1), ("lt", -1)}
          and v._lv_sm_btn[("lt", 1)].text() == "+"
          and v._lv_sm_btn[("lt", -1)].text() == "−"
          and not any("Lt" in x or "Rt" in x for x in texts), texts)
    check(f"{mod}: not in SAX → disabled",
          not any(b.isEnabled() for b in v._lv_sm_btn.values()))

    # a fake host: the real methods on a real model + the real spline
    class H:
        pass
    h = H()
    for nm in ("_lv_sm_step", "_lv_sm_steps", "_lv_sm_ready", "_lv_sm_sync",
               "_lv_sm_snap", "_lv_sm_restore", "_lv_sax_entry_spline",
               "_lv_auto_spline_run", "_lv_section_snap",
               "_lv_section_restore", "_lv_saxspl_ready"):
        setattr(h, nm, getattr(C, nm).__get__(h))
    h._LV_SM_KEYS = C._LV_SM_KEYS
    h._lv_sm_lbl, h._lv_sm_btn = v._lv_sm_lbl, v._lv_sm_btn
    mdl = model()
    mdl.epi_hu_done = True
    h._lv = {"pane": "A", "model": mdl, "sax": 15.0, "phase": "contour",
             "plane_idx": 0}
    h._vol = np.zeros((4, 4, 4), np.int16)
    h._dims = (1.0, 1.0, 1.0)
    h._lv_sax_active = lambda: True
    h._lv_capture_current = lambda: None
    h._lv_mv_plane = lambda: None
    h._lv_tent_point = lambda: None
    h._lv_invalidate_volume = lambda: None
    h._lv_after_spline = lambda model: None
    h._lv_section_refresh = lambda: None
    NOTES = []
    h._lvv_prompt = lambda s: NOTES.append(str(s))
    h.undos = []
    h._undo_record = lambda u, r: h.undos.append((u, r))
    check(f"{mod}: SAX entry → applied on the rings",
          h._lv_sax_entry_spline() and on_rings(mdl)
          and all(len(p) <= 17 for p in mdl.epi_planes.values()))
    h._lv_sm_sync()
    check(f"{mod}: in SAX → ＋ − usable, the label the default 2.5",
          v._lv_sm_btn[("lt", 1)].isEnabled()
          and v._lv_sm_btn[("lt", -1)].isEnabled()
          and mdl.epi_sax_lt == 2.5 and v._lv_sm_lbl["lt"].text() == "2.5",
          v._lv_sm_lbl["lt"].text())
    A0 = planes(mdl)
    d0 = circ_dev(mdl)
    mdl.epi_sax_rt = 2                     # e.g. from a file of before
    ok = h._lv_sm_step("lt", 1)
    check(f"{mod}: ＋ → 3, rounder, the label, one undo step",
          ok and mdl.epi_sax_lt == 3 and circ_dev(mdl) < d0
          and v._lv_sm_lbl["lt"].text() == "3"
          and len(h.undos) == 1, (ok, mdl.epi_sax_lt, len(h.undos)))
    check(f"{mod}: … the long axis is not smoothed (Rt back to 0)",
          mdl.epi_sax_rt == 0)
    check(f"{mod}: … the status line tells the step (no Lt / Rt)",
          bool(NOTES) and "3" in NOTES[-1] and "Lt" not in NOTES[-1]
          and "Rt" not in NOTES[-1], NOTES)
    check(f"{mod}: … 3, the roundest: ＋ disabled, another ＋ does nothing",
          not v._lv_sm_btn[("lt", 1)].isEnabled()
          and not h._lv_sm_step("lt", 1) and len(h.undos) == 1)
    h.undos[-1][0]()
    check(f"{mod}: Ctrl+Z → 2.5 and the Epi as before",
          mdl.epi_sax_lt == 2.5 and same(A0, planes(mdl))
          and v._lv_sm_lbl["lt"].text() == "2.5")
    h.undos[-1][1]()
    check(f"{mod}: Ctrl+Y → 3 again", mdl.epi_sax_lt == 3)
    h._lv_sm_step("lt", -1)
    h._lv_sm_step("lt", -1)
    check(f"{mod}: − − → 2, less round than 2.5",
          mdl.epi_sax_lt == 2 and circ_dev(mdl) > d0
          and v._lv_sm_lbl["lt"].text() == "2")
    h._lv_sm_step("lt", 1)
    check(f"{mod}: ＋ → 2.5, back exactly", mdl.epi_sax_lt == 2.5
          and same(A0, planes(mdl)))
    check(f"{mod}: no Rt press any more", not h._lv_sm_step("rt", 1))
    h._lv_sax_active = lambda: False
    check(f"{mod}: outside SAX a press does nothing",
          not h._lv_sm_step("lt", 1) and mdl.epi_sax_lt == 2.5)
    v.close()

print()
print(f"{len(fails)} FAIL" if fails else "ALL PASS", fails if fails else "")
sys.exit(1 if fails else 0)
