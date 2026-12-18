# -*- coding: utf-8 -*-
"""Epi SAX stage: スプライン補正 runs by itself after every finished Epi edit
(user 2026-12-13) — a point drag (a section move or not), an added point, a
deleted point — on the long-axis pane while the SAX display is up, and the
edit + the spline are ONE undo step. Not before the first spline, not for
Endo, not outside SAX, not for a plain click. Both viewers (whichever can be
imported here: VTK on Windows, pygfx on the Mac venv). No dialogs, fake HOME.

    python tools/test_lv_epi_auto_spline.py
"""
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
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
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
        m_ = __import__("multi_dicomviewer.viewers." + mod, fromlist=["CTViewer"])
        classes.append((mod, m_.CTViewer))
    except Exception as exc:                         # noqa: BLE001
        print(f"(skip {mod}: {type(exc).__name__})")
check("at least one viewer imports", bool(classes))


class Ax:
    apex = np.zeros(3)
    axis = np.array([0.0, 0.0, 1.0])


class Model:
    def __init__(self, levels=(10.0, 20.0)):
        self.epi_sax_levels = list(levels) if levels is not None else None
        self.epi_axis = Ax()
        self.epi_contours = {0.0: 1, 45.0: 1, 90.0: 1}
        self.built = 0

    def plane_angles(self):
        return [0.0, 45.0, 90.0]

    def build(self):
        self.built += 1


def host(C, target="epi", sax=True, levels=(10.0, 20.0)):
    h = type("H", (), {})()
    h._lv = {"pane": "B", "model": Model(levels), "sax": 15.0,
             "phase": "contour"}
    h._vol = np.zeros((4, 4, 4), np.int16)
    h._dims = (1.0, 1.0, 1.0)
    h._measures = {"B": [{"_lv": (1, target),
                          "pts3d": [np.array([1.0, 0, 5]),
                                    np.array([2.0, 0, 30])]}]}
    h.log = []
    h._lv_sax_active = lambda: sax
    h._lv_capture_current = lambda: h.log.append("capture")
    h._lv_mv_plane = lambda: None
    h._lv_tent_point = lambda: None
    h._lv_invalidate_volume = lambda: h.log.append("invalidate")
    h._lv_after_spline = lambda model: h.log.append("after_spline")
    h._lv_section_snap = (lambda model, key=None, pts3d=None:
                          {"key": key, "pts": None if pts3d is None
                           else [list(map(float, p)) for p in pts3d]})
    h._lv_section_restore = lambda s: h.log.append(("restore", s["key"]))
    h._lv_section_refresh = lambda: h.log.append("refresh")
    h._lv_record_border = lambda b, k, mi: h.log.append("record_border")
    h.undos = []
    h._undo_record = lambda u, r: h.undos.append((u, r))
    for nm in ("_lv_auto_spline_ok", "_lv_auto_spline_run",
               "_lv_record_border_or_spline"):
        setattr(h, nm, getattr(C, nm).__get__(h))
    return h


calls = []
orig_refine = ea.refine_epi_short_axis
orig_move = ea.move_epi_section


def fake_refine(vol, dims, model, keep_edits=False, **k):
    calls.append(keep_edits)
    return {"planes": 3, "levels": 9}


ea.refine_epi_short_axis = fake_refine
ea.move_epi_section = lambda *a, **k: {"moved": True, "level": 27.0}
try:
    for mod, C in classes:
        before = {"tag": (1, "epi"),
                  "pts3d": [[1.0, 0, 5], [2.0, 0, 22]]}
        # 1. a drag that is not a section move (e.g. after add) → spline
        calls.clear()
        h = host(C)
        h._lv_record_border_or_spline(before, "B", 0)
        check(f"{mod}: an Epi edit in SAX → spline ran (keep_edits)",
              calls == [True], calls)
        check(f"{mod}: … shown + volume stale",
              "after_spline" in h.log and "invalidate" in h.log, h.log)
        check(f"{mod}: … one undo step, not the border-only one",
              len(h.undos) == 1 and "record_border" not in h.log, h.log)
        check(f"{mod}: … the border is captured first",
              h.log and h.log[0] == "capture", h.log)
        h.undos[0][0]()
        check(f"{mod}: … Ctrl+Z restores the sections before the edit "
              f"(that plane = 45°)", ("restore", 45.0) in h.log, h.log)
        # 2. a click (no move) → no spline
        calls.clear()
        h = host(C)
        same = {"tag": (1, "epi"), "pts3d": [[1.0, 0, 5], [2.0, 0, 30]]}
        h._lv_record_border_or_spline(same, "B", 0)
        check(f"{mod}: a click (nothing moved) → no spline",
              calls == [] and h.log == ["record_border"], h.log)
        # 3. an added / deleted point (count changes) → spline
        calls.clear()
        h = host(C)
        add = {"tag": (1, "epi"), "pts3d": [[1.0, 0, 5]]}
        h._lv_record_border_or_spline(add, "B", 0)
        check(f"{mod}: add / delete point → spline", calls == [True], calls)
        # 4. not for Endo / outside SAX / before the first spline / other pane
        for label, kw, key in (("Endo", {"target": "endo"}, "B"),
                               ("SAX off", {"sax": False}, "B"),
                               ("before the first spline", {"levels": None},
                                "B")):
            calls.clear()
            h = host(C, **kw)
            h._lv_record_border_or_spline(before, key, 0)
            check(f"{mod}: {label} → no spline, the border undo as before",
                  calls == [] and h.log == ["record_border"], h.log)
        calls.clear()
        h = host(C)
        h._lv["pane"] = "A"
        h._lv_record_border_or_spline(before, "B", 0)
        check(f"{mod}: not the long-axis pane → no spline", calls == [],
              calls)
        # 5. the spline fails → the border undo as before
        calls.clear()
        h = host(C)
        ea.refine_epi_short_axis = lambda *a, **k: {"planes": 0}
        h._lv_record_border_or_spline(before, "B", 0)
        ea.refine_epi_short_axis = fake_refine
        check(f"{mod}: spline not applicable → the border undo",
              h.log[-1] == "record_border" and "after_spline" not in h.log,
              h.log)
        # 6. a section move (drop off the dotted line) → refresh, then spline,
        #    in its one undo step
        calls.clear()
        h = host(C)
        sec = {"tag": (1, "epi"), "pts3d": [[1.0, 0, 5], [2.0, 0, 22]]}
        ok = C._lv_epi_section_release(h, "B", 0, 1, sec)
        check(f"{mod}: section move → True", ok is True, ok)
        check(f"{mod}: … refresh, then the spline",
              calls == [True] and "refresh" in h.log
              and h.log.index("refresh") < h.log.index("capture"), h.log)
        check(f"{mod}: … one undo step", len(h.undos) == 1, len(h.undos))
        check(f"{mod}: … short-axis level unchanged", h._lv["sax"] == 15.0)
        calls.clear()
        h = host(C, sax=False)
        C._lv_epi_section_release(h, "B", 0, 1, sec)
        check(f"{mod}: section move with SAX off → no spline", calls == [],
              calls)
finally:
    ea.refine_epi_short_axis = orig_refine
    ea.move_epi_section = orig_move

# the instructions say it is automatic while ON (user 2026-12-18: an ON /
# OFF switch — tools/test_lv_sax_spline_switch.py) and are translated
for k in ("オン（既定）：SAX 表示中は、長軸で Epi の点を動かす・追加・削除するたびに"
          "自動で短軸スプライン補正します（既定の 8 断面に加えて、編集した点がある"
          "高さの断面も対象にするので、手補正がそのまま反映されます。純幾何・HU 不使用）。"
          "オフ：自動では補正しません。オフのときに1断面だけ補正するには、左の長軸画像を"
          "右クリックして「この断面だけスプライン補正」を選びます。オンに戻すと、その場で"
          "1回補正します。",):
    from multi_dicomviewer import i18n
    i18n.set_language("en") if hasattr(i18n, "set_language") else None
    check("the button's help text is translated", t(k) != k, t(k)[:60])
    i18n.set_language("ja") if hasattr(i18n, "set_language") else None

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
