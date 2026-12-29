"""LV Epi SAX stage — the spline's roundness (user 2026-12-26):
「Spline: 2 ＋ −」 on the Epi row.

The number is the short-axis (the left image) step: ＋ rounder (towards a
circle), − back towards the border as it was — 0 (no smoothing) / 1 / 2 /
2.5 / 3 (the roundest; rounder was too round). 2 is the one fixed
smoothing of before; a new Epi starts at 2.5 (user 2026-12-28). The long-axis smoothing (Rt) has no button any more
(user 2026-12-26: none was right) and stays 0. The spline always works
from the ORIGINAL rings (core ``lv_epi_autocontour.refine_epi_short_axis``
/ ``model.epi_sax_raw``), so − really goes back. Each press is one Ctrl+Z
step.

Also: entering SAX rebuilds the Epi on the default rings (the white dotted
lines) — the trace's extra points (AutoTrack's every 5 / 10 mm) are not
kept as rings of their own (user 2026-12-26).

Shared by both viewers (CTViewer VTK / pygfx).
"""
from __future__ import annotations

import copy

from multi_dicomviewer.i18n import t


class LVSaxSmoothMixin:
    """The roundness ＋ − buttons and the SAX-entry rebuild."""

    _LV_SM_KEYS = {"lt": "epi_sax_lt"}

    # ------------------------------------------------------------------ UI
    def _lv_sm_make(self, lay, after) -> None:
        """The 「Spline: n ＋ −」 group, put into *lay* right after the
        widget *after* (the スプライン補正 button)."""
        from PyQt6.QtWidgets import QHBoxLayout, QLabel, QWidget
        from multi_dicomviewer.ui.study_browser import FitButton
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(4, 0, 4, 0)
        h.setSpacing(2)
        cap = QLabel(t("Spline:"))
        cap.setToolTip(t("スプライン補正の丸さ（SAX 表示中・左の短軸の Epi 線）。＋でより"
                         "円に近く、−で元の線に近づけます。数字は段階（0＝補正なし・1・2・"
                         "2.5・3＝最も丸い）"))
        h.addWidget(cap)
        self._lv_sm_lbl = {}
        self._lv_sm_btn = {}
        tips = {
            1: t("短軸（左の画像）の Epi 線をより滑らかに、円に近くします"),
            -1: t("短軸（左の画像）の Epi 線を元の線に近づけます"),
        }
        lb = QLabel()
        lb.setToolTip(cap.toolTip())
        h.addWidget(lb)
        self._lv_sm_lbl["lt"] = lb
        for d, txt in ((1, "+"), (-1, "−")):
            b = FitButton(txt)
            b.setHelpToolTip(tips[d])
            b.clicked.connect(lambda _=False, dd=d: self._lv_sm_step("lt", dd))
            b.setStyleSheet(getattr(self, "_BTN_DIS", ""))
            h.addWidget(b)
            self._lv_sm_btn[("lt", d)] = b
        self._lv_sm_box = box
        i = lay.indexOf(after)
        lay.insertWidget(i + 1 if i >= 0 else lay.count(), box)
        self._lv_sm_sync()

    def _lv_sm_steps(self) -> dict:
        from multi_dicomviewer.core import lv_epi_autocontour as ea
        lv = getattr(self, "_lv", None)
        model = lv.get("model") if lv else None
        return {"lt": ea.lt_step(model) if model is not None
                else ea.LT_DEFAULT}

    def _lv_sm_ready(self) -> bool:
        """SAX is up with an Epi the spline has run on."""
        try:
            ok = bool(self._lv_saxspl_ready())
        except Exception:                                # noqa: BLE001
            return False
        model = self._lv.get("model") if ok else None
        return bool(ok and getattr(model, "epi_sax_levels", None) is not None)

    def _lv_sm_sync(self) -> None:
        """The label (the step) and which ＋ / − can be pressed."""
        if not getattr(self, "_lv_sm_lbl", None):
            return
        from multi_dicomviewer.core import lv_epi_autocontour as ea
        v = self._lv_sm_steps()["lt"]
        ready = self._lv_sm_ready()
        self._lv_sm_lbl["lt"].setText(ea.lt_text(v))
        self._lv_sm_btn[("lt", 1)].setEnabled(ready and v < ea.LT_STEPS[-1])
        self._lv_sm_btn[("lt", -1)].setEnabled(ready and v > ea.LT_STEPS[0])

    # -------------------------------------------------------------- actions
    def _lv_sm_step(self, which: str, d: int) -> bool:
        """＋ (d = 1) / − (d = −1): the spline again at the next / previous
        step, from the original rings — one Ctrl+Z step. True = applied."""
        from multi_dicomviewer.core import lv_epi_autocontour as ea
        if which != "lt" or not self._lv_sm_ready():
            return False
        model = self._lv["model"]
        old = self._lv_sm_steps()["lt"]
        steps = list(ea.LT_STEPS)
        i = steps.index(old) + (1 if d > 0 else -1)
        if not 0 <= i < len(steps):
            return False
        new = steps[i]
        self._lv_capture_current()
        undo = self._lv_section_snap(model)
        old_rt = getattr(model, "epi_sax_rt", 0)
        model.epi_sax_lt = new
        model.epi_sax_rt = 0                 # no long-axis smoothing any more
        if not self._lv_auto_spline_run(model):
            model.epi_sax_lt, model.epi_sax_rt = old, old_rt
            self._lv_sm_sync()
            return False
        redo = self._lv_section_snap(model)
        self._undo_record(lambda s=undo: self._lv_section_restore(s),
                          lambda s=redo: self._lv_section_restore(s))
        self._lv_sm_sync()
        try:
            self._lvv_prompt(t("スプライン：{n}（0＝補正なし … 3＝最も丸い）",
                               n=ea.lt_text(new)))
        except Exception:                                # noqa: BLE001
            pass
        return True

    def _lv_sax_entry_spline(self) -> bool:
        """SAX entered: the Epi again on the default rings (the white dotted
        lines) — AutoTrack's / the trace's extra points are not kept as
        rings of their own. Only once the spline has a start (HU＋スプライン
        補正 done). True = applied."""
        lv = getattr(self, "_lv", None)
        model = lv.get("model") if lv else None
        if (lv is None or model is None or self._vol is None
                or not getattr(model, "epi_hu_done", False)
                or getattr(model, "epi_axis", None) is None
                or len(getattr(model, "epi_contours", {})) < 3):
            return False
        from multi_dicomviewer.core import lv_epi_autocontour as ea
        model.epi_sax_rt = 0                 # no long-axis smoothing any more
        try:
            st = ea.refine_epi_short_axis(
                self._vol, self._dims, model, keep_edits=True, entry=True,
                mv_plane=self._lv_mv_plane(), tent_point=self._lv_tent_point())
        except Exception:                                # noqa: BLE001
            return False
        if not st.get("planes"):
            return False
        try:
            model.build()
        except Exception:                                # noqa: BLE001
            pass
        self._lv_invalidate_volume()
        self._lv_after_spline(model)
        return True

    # ------------------------------------------------------------ snapshot
    def _lv_sm_snap(self, model) -> dict:
        """The smoothing part of an Epi-section snapshot."""
        return {"raw": copy.deepcopy(getattr(model, "epi_sax_raw", None)),
                "lt": getattr(model, "epi_sax_lt", 2.5),
                "rt": getattr(model, "epi_sax_rt", 0)}

    def _lv_sm_restore(self, model, snap: dict) -> None:
        if "lt" not in snap:
            return
        model.epi_sax_raw = copy.deepcopy(snap.get("raw"))
        model.epi_sax_lt = snap["lt"]
        model.epi_sax_rt = snap.get("rt", 0)
        self._lv_sm_sync()
