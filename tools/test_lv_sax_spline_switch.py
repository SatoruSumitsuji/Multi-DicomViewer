# -*- coding: utf-8 -*-
"""SAX 「スプライン補正」 is an ON / OFF switch (user 2026-12-18):

- ON (default): the spline follows every finished Epi edit (as before);
- OFF: no automatic spline — the edit is recorded as a plain border step;
- turning it ON corrects once at once (one Ctrl+Z step);
- the long-axis pane's right-click in SAX offers 「この断面だけスプライン
  補正」: the spline is computed from every section and ONLY the section
  shown takes it, the others stay as they were — one Ctrl+Z step; not on
  the short-axis pane, not outside SAX.

Both viewers (whichever import here). Fake host, no dialogs, fake HOME.

    python tools/test_lv_sax_spline_switch.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_saxspl_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QMenu, QMessageBox,  # noqa: E402
                             QWidget)

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
from multi_dicomviewer import i18n  # noqa: E402
from multi_dicomviewer.core import settings  # noqa: E402
from multi_dicomviewer.core import lv_epi_autocontour as ea  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


classes = []
for mod in ("ct_viewer", "ct_viewer_pygfx"):
    try:
        m_ = __import__("multi_dicomviewer.viewers." + mod,
                        fromlist=["CTViewer"])
        classes.append((mod, m_.CTViewer))
    except Exception as exc:                         # noqa: BLE001
        print(f"(skip {mod}: {type(exc).__name__})")
check("at least one viewer imports", bool(classes))


class Ax:
    apex = np.zeros(3)
    axis = np.array([0.0, 0.0, 1.0])


ANGS = [0.0, 45.0, 90.0, 135.0]


class Model:
    def __init__(self):
        self.epi_sax_levels = [10.0, 20.0]
        self.epi_sax_extra = []
        self.epi_axis = Ax()
        self.epi_planes = {a: np.array([[float(a), 0, 5], [float(a), 0, 30]])
                           for a in ANGS}
        self.epi_contours = dict(self.epi_planes)
        self.built = 0

    def plane_angles(self):
        return list(ANGS)

    def set_long_axis_contour(self, phi, pts, which="epi"):
        self.epi_planes[float(phi)] = np.asarray(pts, float).copy()

    def build(self):
        self.built += 1


class Btn:
    def __init__(self, on=True):
        self.on = on

    def isChecked(self):
        return self.on

    def setChecked(self, v):
        self.on = bool(v)

    def blockSignals(self, *_a):
        pass


METHODS = ("_lv_auto_spline_ok", "_lv_auto_spline_run",
           "_lv_record_border_or_spline", "_lv_saxspl_ready",
           "_lv_saxspl_toggle", "_lv_sax_spline_menu_ok",
           "_lv_sax_spline_menu", "_lv_spline_this_section")


def host(C, sax=True, plane_idx=1):
    h = type("H", (QWidget,), {})()          # (a parent for the menu)
    h._lv = {"pane": "A", "model": Model(), "sax": 15.0, "phase": "contour",
             "plane_idx": plane_idx}
    h._vol = np.zeros((4, 4, 4), np.int16)
    h._dims = (1.0, 1.0, 1.0)
    h._meas_on = True
    h._measures = {"A": [{"_lv": (1, "epi"),
                          "pts3d": [np.array([1.0, 0, 5]),
                                    np.array([2.0, 0, 30])]}]}
    h.log = []
    h._lv_saxspl_btn = Btn(True)
    h._lv_sax_active = lambda: sax
    h._lv_capture_current = lambda: h.log.append("capture")
    h._lv_mv_plane = lambda: None
    h._lv_tent_point = lambda: None
    h._lv_invalidate_volume = lambda: h.log.append("invalidate")
    h._lv_after_spline = lambda model: h.log.append("after_spline")
    h._lv_sync_buttons = lambda: h.log.append("sync")

    def snap(model, key=None, pts3d=None):
        return {"planes": {k: np.asarray(p, float).copy()
                           for k, p in model.epi_planes.items()},
                "levels": list(model.epi_sax_levels or [])}

    def restore(s):
        h.log.append("restore")
        for k, p in s["planes"].items():
            h._lv["model"].epi_planes[k] = np.asarray(p, float).copy()
        return True

    h._lv_section_snap = snap
    h._lv_section_restore = restore
    h._lv_record_border = lambda b, k, mi: h.log.append("record_border")
    h._export_pane = lambda *a: h.log.append(("export",) + a)
    h.undos = []
    h._undo_record = lambda u, r: h.undos.append((u, r))
    for nm in METHODS:
        setattr(h, nm, getattr(C, nm).__get__(h))
    return h


calls = []
orig_refine = ea.refine_epi_short_axis


def fake_refine(vol, dims, model, keep_edits=False, **k):
    """Every section moved 1 mm outward (x + 1)."""
    calls.append(keep_edits)
    for a in list(model.epi_planes):
        p = np.asarray(model.epi_planes[a], float).copy()
        p[:, 0] += 1.0
        model.set_long_axis_contour(a, p)
    return {"planes": len(model.epi_planes), "levels": 9}


ea.refine_epi_short_axis = fake_refine
MENU = {"pick": None, "items": []}


def fake_exec(menu, *a, **k):
    MENU["items"] = [x.text() for x in menu.actions() if x.text()]
    for x in menu.actions():
        if x.text() == MENU["pick"]:
            return x
    return None


QMenu.exec = fake_exec
ONE = t("この断面だけスプライン補正")
before = {"tag": (1, "epi"), "pts3d": [[1.0, 0, 5], [2.0, 0, 22]]}
try:
    for mod, C in classes:
        # ---- ON (default): as before ------------------------------------
        calls.clear()
        h = host(C)
        check(f"{mod}: ON by default", getattr(h, "_lv_saxspl_auto", True))
        h._lv_record_border_or_spline(before, "A", 0)
        check(f"{mod}: ON: an Epi edit → the spline", calls == [True], calls)
        # ---- OFF ----------------------------------------------------------
        calls.clear()
        h = host(C)
        h._lv_saxspl_btn.setChecked(False)
        h._lv_saxspl_toggle()
        check(f"{mod}: OFF: the switch off, nothing corrected now",
              h._lv_saxspl_auto is False and calls == [] and not h.undos,
              (calls, h.undos))
        h._lv_record_border_or_spline(before, "A", 0)
        check(f"{mod}: OFF: an Epi edit → no spline, the border step only",
              calls == [] and h.log[-1] == "record_border", h.log)
        # ---- back ON: corrects once, one undo step --------------------
        p0 = {k: v.copy() for k, v in h._lv["model"].epi_planes.items()}
        h._lv_saxspl_btn.setChecked(True)
        h._lv_saxspl_toggle()
        check(f"{mod}: back ON: corrected once at once (one undo step)",
              calls == [True] and len(h.undos) == 1
              and h._lv_saxspl_auto is True, (calls, len(h.undos)))
        h.undos[-1][0]()
        check(f"{mod}: … Ctrl+Z: the sections as before",
              all(np.allclose(h._lv["model"].epi_planes[k], p0[k])
                  for k in p0))
        calls.clear()
        h2 = host(C, sax=False)
        h2._lv_saxspl_btn.setChecked(True)
        h2._lv_saxspl_toggle()
        check(f"{mod}: ON outside SAX: just the switch (nothing run)",
              calls == [] and not h2.undos)
        # ---- 「この断面だけスプライン補正」 -------------------------------
        calls.clear()
        h = host(C, plane_idx=1)                 # the 45° section shown
        h._lv_saxspl_auto = False
        p0 = {k: v.copy() for k, v in h._lv["model"].epi_planes.items()}
        check(f"{mod}: the long-axis pane (left) offers the menu",
              h._lv_sax_spline_menu_ok("A"))
        check(f"{mod}: … not the short-axis pane",
              not h._lv_sax_spline_menu_ok("B"))
        MENU["pick"] = ONE
        shown = h._lv_sax_spline_menu("A", 10, 10)
        check(f"{mod}: right-click → 「この断面だけスプライン補正」 chosen",
              shown is True and ONE in MENU["items"], MENU["items"])
        P = h._lv["model"].epi_planes
        check(f"{mod}: … the 45° section corrected",
              np.allclose(P[45.0][:, 0], p0[45.0][:, 0] + 1.0), P[45.0])
        check(f"{mod}: … the other sections as they were",
              all(np.allclose(P[k], p0[k]) for k in p0 if k != 45.0))
        check(f"{mod}: … shown, one undo step",
              "after_spline" in h.log and len(h.undos) == 1, h.log)
        h.undos[-1][0]()
        check(f"{mod}: … Ctrl+Z: back", np.allclose(P[45.0], p0[45.0]))
        h.undos[-1][1]()
        check(f"{mod}: … Ctrl+Y: corrected again",
              np.allclose(P[45.0][:, 0], p0[45.0][:, 0] + 1.0))
        # Measure off: the still-image export stays in the menu
        h = host(C)
        h._meas_on = False
        MENU["pick"] = t("画像を書き出す…")
        h._lv_sax_spline_menu("A", 11, 12)
        check(f"{mod}: Measure off: the menu keeps the image export",
              ("export", "A", 11, 12) in h.log, h.log)
        h = host(C, sax=False)
        check(f"{mod}: outside SAX: no menu",
              not h._lv_sax_spline_menu_ok("A")
              and h._lv_sax_spline_menu("A", 1, 1) is False)
finally:
    ea.refine_epi_short_axis = orig_refine

i18n.set_language("en")
for k in ("この断面だけスプライン補正", "画像を書き出す…"):
    check(f"translated: {k}", t(k) != k, t(k))
i18n.set_language("ja")
print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
