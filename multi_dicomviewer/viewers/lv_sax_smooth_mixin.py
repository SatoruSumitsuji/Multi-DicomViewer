"""LV Epi SAX stage — the spline's smoothing, short axis and long axis apart
(user 2026-12-26): 「Spline: Lt ＋ − ｜ Rt ＋ −」 on the Epi row.

- Lt (the short axis, the left image): ＋ rounder (towards a circle),
  − back towards the border as it was;
- Rt (the long axis, the right image): ＋ smoother along the wall (the
  points stay on the white dotted lines), − back.

Steps 0 (no smoothing) … 5; Lt 2 is the one fixed smoothing of before. The
spline always works from the ORIGINAL rings (core
``lv_epi_autocontour.refine_epi_short_axis`` / ``model.epi_sax_raw``), so
− really goes back. Each press is one Ctrl+Z step.

Also: entering SAX rebuilds the Epi on the default rings (the white dotted
lines) — the trace's extra points (AutoTrack's every 5 / 10 mm) are not
kept as rings of their own (user 2026-12-26).

Shared by both viewers (CTViewer VTK / pygfx).
"""
from __future__ import annotations

import copy

from multi_dicomviewer.i18n import t


class LVSaxSmoothMixin:
    """The Lt / Rt ＋ − buttons and the SAX-entry rebuild."""

    _LV_SM_KEYS = {"lt": "epi_sax_lt", "rt": "epi_sax_rt"}

    # ------------------------------------------------------------------ UI
    def _lv_sm_make(self, lay, after) -> None:
        """The 「Spline: Lt ＋ − ｜ Rt ＋ −」 group, put into *lay* right
        after the widget *after* (the スプライン補正 button)."""
        from PyQt6.QtWidgets import QHBoxLayout, QLabel, QWidget
        from multi_dicomviewer.ui.study_browser import FitButton
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(4, 0, 4, 0)
        h.setSpacing(2)
        cap = QLabel(t("Spline:"))
        cap.setToolTip(t("スプライン補正の滑らかさ（SAX 表示中）。Lt＝短軸（左の画像）、"
                         "Rt＝長軸（右の画像）。＋でより滑らかに、−で元の線に近づけます。"
                         "数字は段階（0＝補正なし … 5＝最も滑らか）"))
        h.addWidget(cap)
        self._lv_sm_lbl = {}
        self._lv_sm_btn = {}
        tips = {
            ("lt", 1): t("短軸（左の画像）の Epi 線をより滑らかに、円に近くします"),
            ("lt", -1): t("短軸（左の画像）の Epi 線を元の線に近づけます"),
            ("rt", 1): t("長軸（右の画像）の Epi 線を上下方向により滑らかにします"
                         "（点は白点線の上のまま）"),
            ("rt", -1): t("長軸（右の画像）の Epi 線を元の線に近づけます"),
        }
        for which in ("lt", "rt"):
            lb = QLabel()
            lb.setToolTip(cap.toolTip())
            h.addWidget(lb)
            self._lv_sm_lbl[which] = lb
            for d, txt in ((1, "+"), (-1, "−")):
                b = FitButton(txt)
                b.setHelpToolTip(tips[(which, d)])
                b.clicked.connect(
                    lambda _=False, w=which, dd=d: self._lv_sm_step(w, dd))
                b.setStyleSheet(getattr(self, "_BTN_DIS", ""))
                h.addWidget(b)
                self._lv_sm_btn[(which, d)] = b
        self._lv_sm_box = box
        i = lay.indexOf(after)
        lay.insertWidget(i + 1 if i >= 0 else lay.count(), box)
        self._lv_sm_sync()

    def _lv_sm_steps(self) -> dict:
        from multi_dicomviewer.core import lv_epi_autocontour as ea
        lv = getattr(self, "_lv", None)
        model = lv.get("model") if lv else None
        out = {}
        for which, attr in self._LV_SM_KEYS.items():
            dflt = ea.LT_DEFAULT if which == "lt" else ea.RT_DEFAULT
            try:
                v = int(getattr(model, attr, dflt)) if model is not None \
                    else dflt
            except (TypeError, ValueError):
                v = dflt
            out[which] = min(ea.SMOOTH_MAX, max(0, v))
        return out

    def _lv_sm_ready(self) -> bool:
        """SAX is up with an Epi the spline has run on."""
        try:
            ok = bool(self._lv_saxspl_ready())
        except Exception:                                # noqa: BLE001
            return False
        model = self._lv.get("model") if ok else None
        return bool(ok and getattr(model, "epi_sax_levels", None) is not None)

    def _lv_sm_sync(self) -> None:
        """Labels (the steps) and which ＋ / − can be pressed."""
        if not getattr(self, "_lv_sm_lbl", None):
            return
        from multi_dicomviewer.core import lv_epi_autocontour as ea
        st = self._lv_sm_steps()
        ready = self._lv_sm_ready()
        for which, lb in self._lv_sm_lbl.items():
            lb.setText(t("Lt {n}", n=st[which]) if which == "lt"
                       else t("Rt {n}", n=st[which]))
            self._lv_sm_btn[(which, 1)].setEnabled(
                ready and st[which] < ea.SMOOTH_MAX)
            self._lv_sm_btn[(which, -1)].setEnabled(ready and st[which] > 0)

    # -------------------------------------------------------------- actions
    def _lv_sm_step(self, which: str, d: int) -> bool:
        """＋ (d = 1) / − (d = −1) on Lt or Rt: the spline again at the new
        step, from the original rings — one Ctrl+Z step. True = applied."""
        from multi_dicomviewer.core import lv_epi_autocontour as ea
        if not self._lv_sm_ready():
            return False
        model = self._lv["model"]
        attr = self._LV_SM_KEYS[which]
        old = self._lv_sm_steps()[which]
        new = min(ea.SMOOTH_MAX, max(0, old + int(d)))
        if new == old:
            return False
        self._lv_capture_current()
        undo = self._lv_section_snap(model)
        setattr(model, attr, new)
        if not self._lv_auto_spline_run(model):
            setattr(model, attr, old)
            self._lv_sm_sync()
            return False
        redo = self._lv_section_snap(model)
        self._undo_record(lambda s=undo: self._lv_section_restore(s),
                          lambda s=redo: self._lv_section_restore(s))
        self._lv_sm_sync()
        st = self._lv_sm_steps()
        try:
            self._lvv_prompt(t("スプライン：Lt {lt}・Rt {rt}（0＝補正なし … 5＝最も滑らか）",
                               lt=st["lt"], rt=st["rt"]))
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
                "lt": getattr(model, "epi_sax_lt", 2),
                "rt": getattr(model, "epi_sax_rt", 0)}

    def _lv_sm_restore(self, model, snap: dict) -> None:
        if "lt" not in snap:
            return
        model.epi_sax_raw = copy.deepcopy(snap.get("raw"))
        model.epi_sax_lt = snap["lt"]
        model.epi_sax_rt = snap["rt"]
        self._lv_sm_sync()
