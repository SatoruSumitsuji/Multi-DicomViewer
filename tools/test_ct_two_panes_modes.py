# -*- coding: utf-8 -*-
"""The same 3-D CT in two panes, each its own mode (user 2026-12-15: left the
Territory VR, right CoronaryTreeモード — both went to the VR).

MainWindow's routing on stand-in panes / viewers (no CT decoded, no window):
- a CT opened in a SECOND pane does not resume the Territory VR (the first
  pane showing it does, as before)
- the territory tint, the VR on/off and the LV borders go only to the pane
  in the review; the other pane of the CT gets no tint
- that other pane leaving / switching mode does not turn the 領域色 off for
  the review pane (only its own tint is cleared); alone it does as before
- the CPR line edit goes to the active pane, else to the one NOT in the
  review; _coronary_display_uid keeps the active pane when it shows the CT

    python tools/test_ct_two_panes_modes.py
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


class V:
    """A CT viewer stand-in: records what the shell pushed."""

    def __init__(self, name, terr=False):
        self.name = name
        self._territory_display = terr
        self.mask = "unset"
        self.vr = None
        self.borders = None

    def set_territory_mask(self, m, colors=None):
        self.mask = m

    def set_vr_image_visible(self, on):
        self.vr = on

    def set_lv_border_visible(self, on):
        self.borders = on

    def apply_full_lv(self, data):
        pass

    def __repr__(self):
        return self.name


class P:
    def __init__(self, uid, v):
        self.uid, self.v = uid, v

    def shown_series_uid(self):
        return self.uid

    def current_viewer(self):
        return self.v


class Dock:
    _ct_uid = "ct1"

    def __init__(self):
        self.color_calls = []
        self._territory_on = True

    def set_territory_color(self, on):
        self.color_calls.append(on)
        self._territory_on = on

    def full_lv_for_series(self, uid):
        return {"full": 1}

    def tree_vessels_for_series(self, uid):
        return {"a": 1}


NAMES = ("_ct_viewers_of", "_ct_split_terr_ok", "_ct_other_in_territory",
         "_ct_clear_own_tint", "_viewer_for_series", "_coronary_source_viewers",
         "coronary_territory_refresh", "coronary_vr_visible",
         "coronary_lv_borders", "ct_territory_tint_off", "ct_territory_left",
         "_viewer_series_uid", "_maybe_resume_territory_review",
         "_coronary_display_uid")


class Shell:
    pass


for nm in NAMES:
    setattr(Shell, nm, MainWindow.__dict__[nm])     # (staticmethods kept)


def shell(panes, active):
    s = Shell()
    s._panes = list(panes)
    s._active = active
    s._corotree_win = Dock()
    s._shown_panes = lambda: list(panes)
    s._set_active_pane = lambda p: setattr(s, "_active", p)
    s._pane_of_viewer = lambda v: next((p for p in panes if p.v is v), None)
    s._corotree_dock_hidden = lambda: False
    s._full_lv_edit_pending = set()
    s.polls = []
    s._poll_full_lv_apply = lambda uid, data, a: s.polls.append(uid)
    s._series_by_uid = {}
    return s


# ---- two panes of ct1: left in the review, right CoronaryTree -------------------
vl, vr = V("left", terr=True), V("right")
pl, pr = P("ct1", vl), P("ct1#2", vr)
s = shell([pl, pr], pr)
s.coronary_territory_refresh("MASK", ["c"])
check("tint: only the pane in the review", vl.mask == "MASK" and vr.mask is None,
      (vl.mask, vr.mask))
s.coronary_vr_visible(True)
check("VR on: only the pane in the review", vl.vr is True and vr.vr is None,
      (vl.vr, vr.vr))
s.coronary_lv_borders(True)
check("LV borders: only the pane in the review",
      vl.borders is True and vr.borders is None, (vl.borders, vr.borders))
vr.mask = "MASK"
s.ct_territory_tint_off(vr)
check("the right pane switching mode: the 領域色 kept for the left, its own "
      "tint cleared", s._corotree_win.color_calls == [] and vr.mask is None,
      (s._corotree_win.color_calls, vr.mask))
s.ct_territory_left(vr)
check("… nor when it leaves a review", s._corotree_win.color_calls == [])
check("the line edit goes to the active pane", s._viewer_for_series("ct1") is vr)
s._active = None
check("… no active pane of it: the one NOT in the review",
      s._viewer_for_series("ct1") is vr)
s._active = pr
check("_coronary_display_uid keeps the active pane showing the CT",
      s._coronary_display_uid("ct1") and s._active is pr, s._active)
ser = SimpleNamespace(modality=Modality.CT, series_uid="ct1#2")
vr._territory_display = False
s._maybe_resume_territory_review(ser, pr)
check("a CT opened in a SECOND pane: no Territory VR resume", s.polls == [],
      s.polls)

# ---- one pane only: as before -----------------------------------------------------
vo = V("only", terr=False)
po = P("ct1", vo)
s1 = shell([po], po)
s1.coronary_territory_refresh("MASK", ["c"])
s1.coronary_vr_visible(True)
check("one pane: the tint and the VR go to it (as before)",
      vo.mask == "MASK" and vo.vr is True, (vo.mask, vo.vr))
s1.ct_territory_tint_off(vo)
check("one pane: switching mode turns the 領域色 off (as before)",
      s1._corotree_win.color_calls == [False], s1._corotree_win.color_calls)
s1._maybe_resume_territory_review(SimpleNamespace(modality=Modality.CT,
                                                  series_uid="ct1"), po)
check("one pane: the Territory VR resumes (as before)", s1.polls == ["ct1"],
      s1.polls)
# another CT in the other pane: not the same CT → each as before
vx = V("other-ct")
s2 = shell([po, P("ct9", vx)], po)
s2._maybe_resume_territory_review(SimpleNamespace(modality=Modality.CT,
                                                  series_uid="ct1"), po)
check("another CT in the other pane: the resume as before",
      s2.polls == ["ct1"], s2.polls)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
