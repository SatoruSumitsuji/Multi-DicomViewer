# -*- coding: utf-8 -*-
"""MV+Apex / AoV — Auto step (shared by the VTK and pygfx CT viewers).

Auto asks 画像設定 / 点設定 / キャンセル: 画像設定 keeps the normal image
controls; Auto again brings the same choice back (adjust again, or 点設定).
点設定 arms a CLICK pick on the image (a click = press + release without a
drag; drags still run the selected tool). The MV-centre click shows an orange
+, the apex-vicinity click a green + (both kept a few seconds after the
result):

* MV+Apex: (1) click near the MV centre on a long-axis view, (2) click near
  the LV apex → detect_mv_refined (MV → apex → MV … until it settles; the apex
  click only gives the LV side) sets the MV plane AND the common apex at once.
  Between the two clicks Rotate / Paging / the centreline drag are blocked so
  both points sit on the same image.
* AoV: one click near the AoV centre (short-axis view) → detect_aov.

While a procedure runs (waiting for a click, or detecting) the Auto button has
an orange frame; Esc or Auto again cancels. Results go through
_lv_apply_valve_data (same ring / caches as Load) and are marked unsaved.
Manual correction = MV / AoV Draw → Set and Apex Set (crossing), or a
right-click on the MV / AoV line (the detected outline or the ring) →
「Ellipseで描き直す」/「Polygonで描き直す」: pane A turns face-on to that valve,
the drawn shape sets the plane like Auto does (centre = area centroid, normal =
the pane it was drawn on, radius = the equal-area circle) and replaces the
outline. One Ctrl+Z step; Esc cancels.

MV+Apex Save / Load / Clear / Hide act on both: an .MVAoVLv.json (the MV +
MV-AoV point; older files: .MVLv.json, still loaded) and an .ApxLv.json of
the same name in one folder.
"""
from __future__ import annotations

import numpy as np

from multi_dicomviewer.i18n import t


#: The Auto button while its procedure runs (waiting for the next press, or
#: detecting): an orange frame, so "an Auto procedure is in progress" shows.
_AUTO_RUN_STY = ("QPushButton{background:#fff3e0;border:2px solid #f57c00;"
                 "border-radius:3px;padding:1px 6px;}")


class _AutoRunning:
    def __init__(self, host, btn):
        self.host, self.btn = host, btn

    def __enter__(self):
        self.host._lv_auto_mark(self.btn, True)
        return self

    def __exit__(self, *exc):
        self.host._lv_auto_mark(self.btn, self.host._lv_valve_auto_seed_v
                                is not None and self.btn is getattr(
                                    self.host, "_lv_ve_auto_btn", None))
        return False


#: Save / Exit of every LV step: a coloured OUTLINE only (no fill) — they act
#: at once (no "running" state), so they must not look like the filled
#: state colours (Endo red, Epi green, CalcVol blue, MV / AoV, the Auto orange
#: frame). Save = deep purple, Exit = blue-grey; disabled → the plain grey.
_SAVE_OUTLINE = "#7b3fa0"
_EXIT_OUTLINE = "#5f7d8c"


def _outline_sty(col):
    return ("QPushButton{background:palette(button);color:black;"
            "border:2px solid %s;border-radius:3px;padding:1px 6px;}" % col)


class ValveAutoMixin:
    def _save_exit_sty(self, kind) -> str:
        """The Save ("save") / Exit ("exit") outline style + the disabled grey
        (LV steps, and CPR Save&Exit / Exit)."""
        col = _SAVE_OUTLINE if kind == "save" else _EXIT_OUTLINE
        return _outline_sty(col) + getattr(self, "_BTN_DIS", "")

    def _lv_style_save_exit(self) -> None:
        """Outline the Save / Exit buttons of every LV step (see above)."""
        dis = getattr(self, "_BTN_DIS", "")
        for names, col in (
                (("_lv_save_btn", "_lvv_save_btn", "_lv_ve_save_btn",
                  "_lv_ax_save_btn"), _SAVE_OUTLINE),
                (("_lv_exit_btn", "_lvv_exit_btn", "_lv_ve_exit_btn",
                  "_lv_ax_exit_btn"), _EXIT_OUTLINE)):
            for nm in names:
                b = getattr(self, nm, None)
                if b is not None:
                    b.setStyleSheet(_outline_sty(col) + dis)

    _lv_valve_auto_seed_v = None             # (which, "mv"|"apex"|"aov", MV mm)
    #: Right-click redraw armed: {"which", "kind", "meas_on", "type"} or None.
    _lv_valve_redraw = None

    @property
    def _lv_valve_auto_seed(self):
        return self._lv_valve_auto_seed_v

    @_lv_valve_auto_seed.setter
    def _lv_valve_auto_seed(self, v):
        # Every step change (start, next press, done, valve entered / left)
        # passes here, so the Auto button's "running" frame follows it.
        self._lv_valve_auto_seed_v = v
        self._lv_auto_mark(getattr(self, "_lv_ve_auto_btn", None), v is not None)

    def _lv_auto_running(self, btn):
        return _AutoRunning(self, btn)

    def _lv_auto_mark(self, btn, on) -> None:
        if btn is None:
            return
        dis = getattr(self, "_BTN_DIS", "")
        btn.setStyleSheet((_AUTO_RUN_STY + dis) if on else dis)
        try:
            btn.repaint()
        except Exception:
            pass

    # ------------------------------------------------------------ pick
    _LV_PICK_COLOR = "#ff9800"               # MV-centre click
    _LV_PICK_APEX_COLOR = "#33dd33"          # apex-vicinity click (green +)
    _LV_PICK_SHOW_MS = 3000                  # click markers kept after the result

    def _lv_valve_auto(self) -> None:
        """Auto asks 画像設定 / 点設定 / キャンセル — on the first press AND on
        every press during 画像設定, so the image can be adjusted as often as
        needed. 画像設定 keeps the normal image controls; 点設定 arms the click
        pick; キャンセル during 画像設定 ends the procedure. Auto while the pick
        is armed cancels."""
        which = getattr(self, "_lv_valve_edit", None) or "mitral"
        if getattr(self, "_vol", None) is None or which == "mitral":
            return                               # MV-AoV+Apex: no Auto (Set)
        seed = self._lv_valve_auto_seed if self._lv_auto_pending() else None
        if seed is not None and seed[1] != "prep":
            self._lv_pick_cancel()
            return
        choice = self._lv_auto_choice(which)
        if choice is None:
            if seed is not None:                 # キャンセル during 画像設定
                self._lv_pick_cancel()
            return
        if choice == "prep":
            self._lv_valve_auto_seed = (which, "prep", None)
            self._lvv_prompt(t(
                "画像を調整してから、もう一度 Auto を押してください。選択画面で "
                "{p} を選ぶと点の設定に進みます。（Esc で中止）").format(
                    p=t("MV-AoV点設定") if which == "mitral" else t("AoV点設定")))
            return
        self._lv_pick_arm(which)

    def _lv_auto_choice(self, which):
        """'prep' (adjust the image first), 'pick' (set the points now) or
        None (cancel)."""
        from PyQt6.QtWidgets import QMessageBox
        pick_lbl = t("MV-AoV点設定") if which == "mitral" else t("AoV点設定")
        box = QMessageBox(self.window())
        box.setWindowTitle(t("Auto"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(t(
            "AoV の Auto を始めます。\n\n画像設定：先に AoV の短軸像を調整します"
            "（Rotate / Paging などが普段どおり使えます）。調整後にもう一度 Auto "
            "を押すと、この選択画面に戻ります。\n\nAoV点設定：すぐに AoV 中心近傍を"
            "クリックします。"))
        b_prep = box.addButton(t("画像設定"), QMessageBox.ButtonRole.ActionRole)
        b_pick = box.addButton(pick_lbl, QMessageBox.ButtonRole.AcceptRole)
        b_cancel = box.addButton(t("キャンセル"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_prep)
        box.setEscapeButton(b_cancel)
        box.exec()
        c = box.clickedButton()
        return "prep" if c is b_prep else "pick" if c is b_pick else None

    def _lv_pick_arm(self, which) -> None:
        # Measure would take the clicks as drawing → off while picking.
        if getattr(self, "_meas_on", False) and hasattr(self, "_meas_btn"):
            self._meas_btn.setChecked(False)
            self._toggle_measure()
        self._lv_pick_xy = None
        self._lv_pick_redo_pt = None
        self._lv_pick_marker_clear()
        if which == "aortic":
            self._lv_valve_auto_seed = (which, "aov", None)
            self._lvv_prompt(t("AoVの短軸を表示し、その中心近傍をクリックしてください。"))

    def _lv_auto_pending(self) -> bool:
        """An Auto procedure runs for the valve being edited (画像設定 or pick)."""
        seed = self._lv_valve_auto_seed
        return (seed is not None
                and seed[0] == getattr(self, "_lv_valve_edit", None))

    def _lv_pick_active(self) -> bool:
        """Clicks on the image are picks (not during 画像設定)."""
        return self._lv_auto_pending() and self._lv_valve_auto_seed[1] != "prep"

    def _lv_pick_locked(self) -> bool:
        """Between the MV and the apex click: the image must stay the same, so
        Rotate / Paging / the centreline drag are blocked (Zoom / Move / WL
        still work)."""
        return self._lv_pick_active() and self._lv_valve_auto_seed[1] == "apex"

    def _lv_pick_blocks_tool(self, tool) -> bool:
        return self._lv_pick_locked() and tool in ("ROTATE", "PAGING")

    def _lv_pick_cancel(self, prompt=True) -> None:
        self._lv_valve_auto_seed = None
        self._lv_pick_xy = None
        self._lv_pick_marker_clear()
        if prompt:
            self._lvv_prompt(t("Auto を中止しました。"))

    def _lv_pick_escape(self) -> bool:
        """Esc while an Auto procedure runs → cancel. True when consumed."""
        if self._lv_valve_redraw is not None:
            self._lv_valve_redraw_cancel()
            return True
        if self._lv_auto_pending():
            self._lv_pick_cancel()
            return True
        return False

    def _lv_pick_press(self, pane, x, y) -> None:
        self._lv_pick_xy = ((pane, float(x), float(y))
                            if self._lv_pick_active() else None)

    def _lv_pick_release(self, pane, x, y) -> bool:
        """A left release that did not drag (≤ 4 px) since its press = a pick."""
        p = getattr(self, "_lv_pick_xy", None)
        self._lv_pick_xy = None
        if (p is None or p[0] != pane or not self._lv_pick_active()
                or abs(float(x) - p[1]) + abs(float(y) - p[2]) > 4.0):
            return False
        wx, wy = self._disp_to_world(pane, x, y)
        P = np.asarray(self._out_to_world3d(pane, wx, wy), float)
        self._lv_pick_point(P)
        return True

    def _lv_pick_point(self, P) -> None:
        seed = self._lv_valve_auto_seed
        if seed is None:
            return
        which, stage = seed[0], seed[1]
        P = np.asarray(P, float)
        if stage == "aov":
            # Show the AoV-centre click, then ask before the AutoTrace runs.
            self._lv_pick_marker(P)
            self._lv_pick_repaint()
            ans = self._lv_auto_confirm(which)
            if ans == "yes":
                self._lv_run_aov_auto(P)
                self._lv_pick_marker_clear_later()
            elif ans == "no":
                self._lv_pick_cancel()
            else:                                # 戻る → click the centre again
                self._lv_pick_marker_clear()
                self._lvv_prompt(t(
                    "AoVの短軸を表示し、その中心近傍をクリックしてください。"))
        elif stage == "mv":
            self._lv_pick_redo_pt = None         # a new MV click ends the redo
            self._lv_valve_auto_seed = (which, "apex", P.copy())
            self._lv_pick_marker(P)
            self._lvv_prompt(t("心尖近傍をクリックしてください。"))
        else:
            mv_p = np.asarray(seed[2], float)
            if float(np.linalg.norm(mv_p - P)) < 20.0:
                self._lvv_prompt(t(
                    "心尖部がMV中心に近すぎます。心尖近傍をクリックしてください。"))
                return
            # Show the apex-vicinity click (green +) BEFORE the detection runs,
            # so it is clear the click was taken.
            self._lv_pick_marker(P, self._LV_PICK_APEX_COLOR, keep=True)
            self._lv_pick_repaint()
            ans = self._lv_auto_confirm(which)
            if ans == "yes":
                self._lv_run_mv_apex_auto(mv_p, P)
            elif ans == "no":
                self._lv_pick_cancel()
            else:                     # 戻る → keep the MV click, redo the apex
                self._lv_pick_marker(mv_p)
                self._lvv_prompt(t("心尖近傍をクリックしてください。"))

    def _lv_pick_undo(self) -> bool:
        """Ctrl+Z after the MV click (waiting for the apex click): drop the MV
        click and ask for it again — instead of undoing a view change, which
        would move the image under the MV click. True when consumed."""
        if not self._lv_pick_active():
            return False
        seed = self._lv_valve_auto_seed
        if seed[1] != "apex" or seed[2] is None:
            return False
        self._lv_pick_redo_pt = np.asarray(seed[2], float).copy()
        self._lv_valve_auto_seed = (seed[0], "mv", None)
        self._lv_pick_xy = None
        self._lv_pick_marker_clear()
        self._lvv_prompt(t(
            "MV点を取り消しました。MV中心近傍をクリックし直してください"
            "（Ctrl+Y で元に戻します）。"))
        return True

    def _lv_pick_redo(self) -> bool:
        """Ctrl+Y right after that: put the MV click back. True when consumed."""
        P = getattr(self, "_lv_pick_redo_pt", None)
        if P is None or not self._lv_pick_active():
            return False
        seed = self._lv_valve_auto_seed
        self._lv_pick_redo_pt = None
        if seed[1] != "mv":
            return False
        self._lv_valve_auto_seed = (seed[0], "apex", P.copy())
        self._lv_pick_marker(P)
        self._lvv_prompt(t("心尖近傍をクリックしてください。"))
        return True

    def _lv_auto_confirm(self, which):
        """After the last click: 'yes' (run the AutoTrace), 'no' (stop the
        Auto) or 'back' (Cancel / Esc: click the last point again)."""
        from PyQt6.QtWidgets import QMessageBox
        box = QMessageBox(self.window())
        box.setWindowTitle(t("Auto"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(t("AutoTraceを開始しますか？"))
        box.setInformativeText(t(
            "Yes：開始します。\nNo：Auto を中止します。\nCancel：戻って大動脈基部の中"
            "をクリックし直します。") if which == "mitral" else t(
            "Yes：開始します。\nNo：Auto を中止します。\nCancel：戻ってAoV中心近傍"
            "をクリックし直します。"))
        b_yes = box.addButton("Yes", QMessageBox.ButtonRole.YesRole)
        b_no = box.addButton("No", QMessageBox.ButtonRole.NoRole)
        b_back = box.addButton(t("Cancel（戻る）"),
                               QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_yes)
        box.setEscapeButton(b_back)
        box.exec()
        c = box.clickedButton()
        return "yes" if c is b_yes else "no" if c is b_no else "back"

    def _lv_pick_marker(self, P, color=None, keep=False) -> None:
        """'+' marker at a picked point on both panes (keep=True adds it next
        to the markers already there)."""
        if not keep:
            self._lv_pick_marker_clear()
        q = tuple(map(float, P))
        for k in ("A", "B"):
            self._meas_seq += 1
            self._measures[k].append({
                "id": self._meas_seq, "type": "point",
                "pts": [self._world3d_to_out(k, q)], "pts3d": [q],
                "color": color or self._LV_PICK_COLOR, "_lv_pick": True})
            self._redraw_meas(k)

    def _lv_pick_repaint(self) -> None:
        """Paint the panes now (the detection that follows blocks the loop)."""
        for k in ("A", "B"):
            try:
                pn = self.pane[k]
                if hasattr(pn, "render"):
                    pn.render()
                if hasattr(self, "_overlay"):
                    self._overlay[k].repaint()
            except Exception:                            # noqa: BLE001
                pass
        try:
            from PyQt6.QtWidgets import QApplication
            QApplication.processEvents()
        except Exception:                                # noqa: BLE001
            pass

    def _lv_pick_marker_clear_later(self) -> None:
        """Keep the click markers a moment after the result, then remove them
        (unless a new Auto has started meanwhile)."""
        from PyQt6.QtCore import QTimer
        tok = object()
        self._lv_pick_clear_tok = tok

        def fire():
            if (getattr(self, "_lv_pick_clear_tok", None) is tok
                    and not self._lv_auto_pending()):
                self._lv_pick_marker_clear()
        QTimer.singleShot(self._LV_PICK_SHOW_MS, fire)

    def _lv_pick_marker_clear(self) -> None:
        meas = getattr(self, "_measures", None)
        if not meas:
            return
        for k in ("A", "B"):
            ms = meas.get(k, [])
            if any(m.get("_lv_pick") for m in ms):
                meas[k] = [m for m in ms if not m.get("_lv_pick")]
                self._redraw_meas(k)

    # ------------------------------------------------------------ detect
    def _lv_run_aov_auto(self, P) -> None:
        from multi_dicomviewer.core import valve_auto as va
        vol = self._vol
        dims = tuple(float(d) for d in self._dims)
        mv = self._lv_valves.get("mitral") if hasattr(self, "_lv_valves") else None
        hint = np.asarray(mv[0], float) if mv is not None else None
        with self._lv_auto_running(self._lv_ve_auto_btn):
            res = self._run_busy(
                t("Auto"), t("{v}面を検出中…").format(v="AoV"),
                lambda: va.detect_aov(vol, dims, P, lv_hint_mm=hint))
        self._lv_valve_auto_seed = None
        if res is None or not res.ok:
            self._lvv_prompt(t(
                "AoV面を自動で検出できませんでした。Auto をもう一度押してAoV中心を"
                "クリックし直すか、AoV Draw → AoV Set で手動設定してください。"))
            return
        before = self._lv_vset_snap()
        self._lv_set_valve_result("aortic", res)
        self._lv_vset_record(before)                 # one Ctrl+Z step
        self._lvv_prompt(t(
            "AoV面を自動設定しました（半径 {r:.1f} mm）。確認して、ずれていれば "
            "AoV Draw → AoV Set で修正してください。").format(r=float(res.radius)))

    # ------------------------------------------------- MV-AoV point (Epi base)
    # The LV mode's base is ONE point: the MV-AoV transition point (aortic end
    # of the aorto-mitral curtain), set at the centreline crossing (MV-AoV
    # Set). The Epi long axis = apex → that point, and every Epi border runs
    # into it at both basal ends (the "tent", the Epi base; Blood/Endo use the
    # tent as the LV base too — no AoV plane). Internally the point is the
    # "mitral" valve slot as a DEGENERATE plane (centre = the point, normal =
    # apex → point; drawn as a point), so the long axis / views keep working.
    # self._lv_mvaov marks the mode.
    _LV_MVAOV_RING_MM = 4.0                  # nominal radius of the slot

    def _lv_mvaov_on(self) -> bool:
        """The LV base is the MV-AoV point (not an MV plane)."""
        return bool(getattr(self, "_lv_mvaov", None)) and \
            (getattr(self, "_lv_valves", {}) or {}).get("mitral") is not None

    def _lv_mvaov_point(self):
        mv = (getattr(self, "_lv_valves", {}) or {}).get("mitral")
        return None if mv is None else np.asarray(mv[0], float)

    # ------------------------------------------ old EpiLv → MV-AoV tent
    def _lv_epi_maybe_convert(self, data):
        """An EpiLv dict about to be applied: an OLD one (made before the MV-AoV
        tent method — no "epi_tent" marker) asks 変換 / そのまま読み込む /
        キャンセル. 変換 re-cuts the old Epi on the current long axis (Apex →
        MV-AoV point) and closes both basal ends at the MV-AoV point
        (core.lv_epi_convert) — in memory only, the file is not touched.
        Returns (data, converted) or None (cancelled / not possible)."""
        from multi_dicomviewer.core import lv_epi_convert as cv
        if not cv.is_old_epi(data):
            return data, False
        from PyQt6.QtWidgets import QMessageBox
        box = QMessageBox(self.window())
        box.setWindowTitle(t("Epi"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(t("このEpiLv.jsonファイルは古いアルゴリズムで作られたEpiLv.json"
                      "ファイルです。今のバージョンのEpiLv.jsonファイルに変換しますか？"))
        box.setInformativeText(t(
            "変換：新しい長軸（Apex点 → MV-AoV点）の断面で Epi の線を作り直し、"
            "両端を MV-AoV点に集めます。ファイルはまだ保存されません。"))
        b_conv = box.addButton(t("変換"), QMessageBox.ButtonRole.AcceptRole)
        b_keep = box.addButton(t("そのまま読み込む"),
                               QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        # Latch the press from each button's own clicked signal (macOS: the
        # clickedButton() identity is unreliable in the native alert).
        hit = {"v": None}
        b_conv.clicked.connect(lambda *_: hit.__setitem__("v", "conv"))
        b_keep.clicked.connect(lambda *_: hit.__setitem__("v", "keep"))
        box.exec()
        if hit["v"] == "keep":
            return data, False
        if hit["v"] != "conv":
            return None
        apex = getattr(self, "_lv_apex", None)
        axinfo = (self._lv_long_axis_from_apex(np.asarray(apex, float))
                  if (apex is not None and self._lv_mvaov_on()) else None)
        if axinfo is None:
            QMessageBox.information(
                self.window(), t("Epi"),
                t("変換には MV-AoV点と Apex点が必要です。先に MV-AoV Set と "
                  "Apex Set をしてから、もう一度読み込んでください。"))
            return None
        from multi_dicomviewer.core.settings import lv_epi_n_planes
        out, err = cv.convert(data, np.asarray(apex, float), axinfo[0],
                              axinfo[1], self._lv_mvaov_point(),
                              lv_epi_n_planes())
        if out is None:
            QMessageBox.warning(self.window(), t("Epi"),
                                t("変換できませんでした: {e}", e=err))
            return None
        return out, True

    def _lv_epi_converted_notice(self, blood: bool = False) -> None:
        """Tell the user a converted old Epi is on screen, NOT saved yet."""
        from PyQt6.QtWidgets import QMessageBox
        msg = t("古い EpiLv.json を変換しました（まだ保存していません）。Epi モードで"
                "各断面の線を確認・修正し、Calc Vol のあと保存してください。")
        if blood:
            msg += "\n\n" + t("一緒に読み込んだ BldLv.json は変換前の Epi で作られて"
                              "います。Blood/Endo は変換後の Epi で作り直してください。")
        QMessageBox.information(self.window(), t("Epi"), msg)

    # ----------------- Copy Ref Epi Data (another phase's Epi as the start)
    def _lv_copy_ref_epi(self, *args, path=None) -> bool:
        """Copy Ref Epi Data (user 2026-12-08): the Epi saved for ANOTHER phase
        (its EpiLv.json, or the Epi inside its FullLv.json — user 2026-12-11)
        becomes this phase's starting Epi — the reference surface is carried
        onto this phase's long axis (Apex → MV-AoV point) by 按分, cut on this
        phase's planes (core.lv_epi_transfer). It stops BEFORE HU＋スプライン
        補正 (user 2026-12-11): the long-axis Epi trace is shown with the HU補正
        band, so the line can first be brought into the band (or the band
        changed in Settings); the user then runs the correction (the button,
        or SAX entry). Left unsaved. Returns True when the Epi was replaced."""
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        import json
        from multi_dicomviewer.core import full_lv
        from multi_dicomviewer.core import lv_epi_transfer as tr
        from multi_dicomviewer.core.lv_measure import LVModel
        from multi_dicomviewer.core.settings import lv_epi_n_planes
        title = t("Copy Ref Epi Data")
        if getattr(self, "_vol", None) is None:      # (the Mac viewer has no _image)
            return False
        apex = getattr(self, "_lv_apex", None)
        point = self._lv_mvaov_point() if self._lv_mvaov_on() else None
        axinfo = (self._lv_long_axis_from_apex(np.asarray(apex, float))
                  if (apex is not None and point is not None) else None)
        if axinfo is None:
            QMessageBox.information(self.window(), title, t(
                "先にこのフェーズで MV-AoV Set と Apex Set をしてください。"))
            return False
        if getattr(self, "_lv", None) is not None and self._lv_pass_has_border("epi"):
            if QMessageBox.question(
                    self.window(), title,
                    t("今の Epi 線を参照フェーズの Epi で置き換えますか？"
                      "（今の Epi 線は消えます）")) != QMessageBox.StandardButton.Yes:
                return False
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self.window(), title, self._lv_save_dir(),
                "LV (*.EpiLv.json *.FullLv.json);;Epi LV (*.EpiLv.json);;"
                "Full LV (*.FullLv.json);;JSON (*.json)")
            if not path:
                return False
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:                        # noqa: BLE001
            QMessageBox.warning(self.window(), title,
                                t("Load failed: {err}", err=str(exc)))
            return False
        if full_lv.is_full_lv(data):        # its "epi" IS the EpiLv dict
            data = data.get("epi")
        if not tr.has_epi(data):
            QMessageBox.warning(self.window(), title,
                                t("このファイルには Epi 線がありません。"))
            return False
        diff = tr.geometry_mismatch(data, self._vol.shape, self._dims)
        if diff and QMessageBox.question(
                self.window(), title,
                t("参照ファイルの CT ボリュームの格子が今の CT と違います（{d}）。"
                  "Epi 線がずれる可能性があります。続けますか？", d=diff)) \
                != QMessageBox.StandardButton.Yes:
            return False
        out, err = tr.transfer(data, np.asarray(apex, float), axinfo[0],
                               axinfo[1], point, lv_epi_n_planes())
        if out is None:
            QMessageBox.warning(self.window(), title,
                                t("コピーできませんでした: {e}", e=err))
            return False
        self._lv_stamp_axis_def(out)
        model = LVModel.from_dict(out)
        self._lv_remember_dir(path)
        # Not into SAX (its entry would run HU＋スプライン補正): the long-axis
        # Epi trace with the HU補正 band. Prompts muted — one notice below.
        self._lvv_prompt = lambda *_a, **_k: None
        try:
            self._lv_apply_model(model, sax=False)
        finally:
            del self._lvv_prompt             # back to the class method
        self._lv_dirty = True                # a new Epi: not saved yet
        if isinstance(getattr(self, "_lv_saved_sig", None), dict):
            self._lv_saved_sig.pop("epi", None)
        QMessageBox.information(self.window(), title, t(
            "参照フェーズの Epi を按分でこのフェーズの長軸にコピーしました（長さ比"
            " {r:.2f}、HU＋スプライン補正はまだです、保存もしていません）。各長軸面で"
            "Epi 線が HU補正範囲の帯に入っているか確認し、必要なら線を動かすか設定の"
            "「LV Epi HU補正範囲」を変えてから、HU＋スプライン補正ボタン（または SAX）"
            "で補正してください。",
            r=float(out.get("copied_from", {}).get("length_ratio", 1.0))))
        return True

    def _lv_mvaov_normal(self, point, apex=None):
        """apex → point (the long-axis direction) as the degenerate plane's
        normal; the AoV normal when there is no apex."""
        apex = getattr(self, "_lv_apex", None) if apex is None else apex
        if apex is not None:
            d = np.asarray(point, float) - np.asarray(apex, float)
            nd = float(np.linalg.norm(d))
            if nd > 1e-6:
                return d / nd
        av = (getattr(self, "_lv_valves", {}) or {}).get("aortic")
        if av is not None:
            return np.asarray(av[1], float)
        return np.array([0.0, 0.0, 1.0])

    def _lv_mvaov_data(self, point, apex=None, extra=None) -> dict:
        n = self._lv_mvaov_normal(point, apex)
        info = dict(getattr(self, "_lv_mvaov", None) or {})
        info.update(extra or {})
        info["kind"] = "mv-aov-point"
        return {"c": [float(x) for x in point], "n": [float(x) for x in n],
                "r": float(self._LV_MVAOV_RING_MM), "mvaov": info}

    def _lv_set_mvaov(self, point, apex=None, aov=None, extra=None) -> None:
        """Set the MV-AoV point (+ apex, + the AoV plane when detected)."""
        if aov is not None:
            self._lv_set_valve_result("aortic", aov)
        if apex is not None:
            self._lv_apex = np.asarray(apex, float).copy()
            self._lv_apex_shown = True
        prev = dict(getattr(self, "_lv_mvaov", None) or {})
        if (extra or {}).get("manual"):
            prev.pop("auto", None)
        self._lv_mvaov = {**prev, **(extra or {}), "kind": "mv-aov-point"}
        self._lv_apply_valve_data("mitral", self._lv_mvaov_data(point, apex))
        self._lv_valve_saved_sig["mitral"] = None        # unsaved
        if hasattr(self, "_lv_apex_marker_draw"):
            self._lv_apex_marker_draw()
        self._lv_update_submode_ui()

    def _lv_tent_point(self):
        """The MV-AoV point when the Epi is a tent (spline terminals), else None."""
        if not self._lv_mvaov_on():
            return None
        return self._lv_mvaov_point()

    def _lv_mvaov_sync(self) -> None:
        """The apex moved: re-aim the degenerate plane (normal = apex → point)."""
        if not self._lv_mvaov_on():
            return
        P = self._lv_mvaov_point()
        sig = self._lv_valve_saved_sig.get("mitral")
        self._lv_apply_valve_data("mitral", self._lv_mvaov_data(P))
        self._lv_valve_saved_sig["mitral"] = sig

    def _lv_mvaov_set_at_cross(self) -> None:
        """Manual correction: the MV-AoV point at the centreline crossing."""
        c = getattr(self, "_center", None)
        if c is None:
            return
        before = self._lv_vset_snap()
        self._lv_set_mvaov(np.asarray(c, float).copy(),
                           extra={"manual": True})
        self._lv_vset_record(before)
        self._lvv_prompt(t("MV-AoV点を交点に設定しました。"))

    def _lv_tent_refit(self) -> None:
        """Fit MV in the MV-AoV mode: drop the automatic basal ends of every
        Epi border and run them into the (possibly moved) MV-AoV point again.
        One Ctrl+Z step."""
        lv = getattr(self, "_lv", None)
        if lv is None or lv.get("pass") != "epi":
            self._lvv_prompt(t("Fit は Epi トレース中に使います。"))
            return
        m = lv["model"]
        ext = lv.setdefault("base_ext", set())
        snapped = lv.setdefault("base_snapped", set())
        before = self._lv_geom_snap()
        with self._lv_undo_muted():
            for phi, arr in list(m.epi_planes.items()):
                k4 = round(float(phi), 4)
                P = np.asarray(arr, float).reshape(-1, 3)
                lo = 1 if ("epi", k4, "pre") in ext else 0
                hi = len(P) - 1 if ("epi", k4, "app") in ext else len(P)
                if (lo or hi != len(P)) and hi - lo >= 2:
                    m.set_long_axis_contour(phi, P[lo:hi], which="epi")
                ext.discard(("epi", k4, "pre"))
                ext.discard(("epi", k4, "app"))
                snapped.discard(("epi", k4))
            self._lv_snap_base_to_mv("epi")
        self._lv_rebuild_measures()
        self._lv_show_plane()
        self._lv_record_geom(before)
        self._lvv_prompt(t("Epi の両端を MV-AoV点に合わせ直しました。"))

    # ----------------------- MV-AoV Set / Apex Set (the centreline crossing)
    # Both take the CURRENT centreline crossing (no click on the image):
    # Set / Adjust / Cancel. Apex Set then offers the true-apex search from that
    # provisional apex (the MV+Apex apex algorithm, valve_auto.apex_from_point).
    _LV_APEX_MAX_SHIFT_MM = 20.0             # true apex this far off → provisional

    def _lv_ask_set_adjust(self, title, text):
        """'set' / 'adjust' / None (Cancel) — Set, Adjust, Cancel buttons."""
        from PyQt6.QtWidgets import QMessageBox
        box = QMessageBox(self.window())
        box.setWindowTitle(title)
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(text)
        b_set = box.addButton(t("Set"), QMessageBox.ButtonRole.AcceptRole)
        b_adj = box.addButton(t("Adjust"), QMessageBox.ButtonRole.ActionRole)
        b_can = box.addButton(t("Cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_set)
        box.setEscapeButton(b_can)
        box.exec()
        c = box.clickedButton()
        return "set" if c is b_set else "adjust" if c is b_adj else None

    def _lv_info(self, title, text) -> None:
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.information(self.window(), title, text)

    def _lv_mvaov_set_ask(self) -> None:
        """MV-AoV Set: the MV-AoV point at the current centreline crossing?"""
        if getattr(self, "_center", None) is None:
            return
        ans = self._lv_ask_set_adjust(
            t("MV-AoV Set"),
            t("このセンターライン交点位置にMV-AoV点を設定しますか？"))
        if ans == "set":
            self._lv_mvaov_set_at_cross()
        elif ans == "adjust":
            self._lv_info(t("MV-AoV Set"), t(
                "センターライン交点をMV-AoV点の位置に移動して再度 MV-AoV Set"
                "ボタンをクリックしてください。"))
        self._lv_update_submode_ui()

    def _lv_apex_put(self, P) -> None:
        """Set the common apex at *P* (one Ctrl+Z step)."""
        before = self._lv_vset_snap()
        self._lv_apex = np.asarray(P, float).copy()
        self._lv_apex_shown = True
        self._lv_apex_marker_draw()
        self._lv_mvaov_sync()                    # normal = apex → point
        self._lv_vset_record(before)
        self._lv_update_submode_ui()

    def _lv_ask_apex_mode(self):
        """'auto' / 'manual' / 'adjust' / None (Cancel) — Apex Set's choice."""
        from PyQt6.QtWidgets import QMessageBox
        box = QMessageBox(self.window())
        box.setWindowTitle(t("Apex Set"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(t(
            "このセンターライン交点位置で Apex 点を設定します。\n\n"
            "Set Auto：交点を仮Apex点として、真Apexを自動で求めます。\n"
            "Set Manual：交点の位置をそのまま Apex 点にします。\n"
            "Adjust：交点を動かしてからやり直します。"))
        b_auto = box.addButton(t("Set Auto"), QMessageBox.ButtonRole.AcceptRole)
        b_man = box.addButton(t("Set Manual"), QMessageBox.ButtonRole.ActionRole)
        b_adj = box.addButton(t("Adjust"), QMessageBox.ButtonRole.ActionRole)
        b_can = box.addButton(t("Cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_auto)
        box.setEscapeButton(b_can)
        box.exec()
        c = box.clickedButton()
        return {b_auto: "auto", b_man: "manual", b_adj: "adjust"}.get(c)

    def _lv_apex_set_ask(self) -> None:
        """Apex Set at the crossing: Set Auto (provisional → the true apex),
        Set Manual (the crossing itself, after a Yes/No check), Adjust, Cancel.
        Needs the MV-AoV point (the auto search runs from it)."""
        if getattr(self, "_center", None) is None:
            return
        if not self._lv_mvaov_on():
            self._lv_info(t("Apex Set"),
                          t("先に MV-AoV Set で MV-AoV点を設定してください。"))
            return
        from PyQt6.QtWidgets import QMessageBox
        while True:
            ans = self._lv_ask_apex_mode()
            if ans == "manual":
                go = QMessageBox.question(
                    self.window(), t("Apex Set"),
                    t("センターライン交点位置をApex点に設定していいですか？"),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes)
                if go != QMessageBox.StandardButton.Yes:
                    continue                     # No → back to the 4 choices
                self._lv_apex_put(np.asarray(self._center, float).copy())
                self._lvv_prompt(t("Apex点を交点に設定しました（手動）。"))
                return
            if ans == "adjust":
                self._lv_info(t("Apex Set"), t(
                    "センターライン交点をApex点の位置に移動して再度 Apex Set"
                    "ボタンをクリックしてください。"))
                return
            if ans == "auto":
                prov = np.asarray(self._center, float).copy()
                self._lv_apex_put(prov)          # provisional, then the true apex
                self._lv_true_apex_from(prov)
            return

    def _lv_true_apex_from(self, prov) -> None:
        """The true apex from the provisional one (busy window); kept
        provisional when the search fails or lands far from it."""
        from multi_dicomviewer.core import valve_auto as va
        P = self._lv_mvaov_point()
        if P is None or getattr(self, "_vol", None) is None:
            return
        vol = self._vol
        dims = tuple(float(d) for d in self._dims)
        res = self._run_busy(
            t("Apex Set"), t("真Apexを計算中…"),
            lambda: va.apex_from_point(vol, dims, P, prov,
                                       self._LV_APEX_MAX_SHIFT_MM))
        if res is None or not res.ok:
            self._lvv_prompt(t(
                "真Apexを自動で決められなかったため、仮Apex点をそのまま心尖部にしました。"
                "必要なら交点を心尖部に合わせて Apex Set → Set Manual で設定して"
                "ください。"))
            return
        self._lv_apex_put(np.asarray(res.apex, float))
        msg = t("真Apexを設定しました（仮Apex点から {d:.1f} mm、MV-AoV点から "
                "{L:.0f} mm）。確認して、ずれていれば交点を合わせて Apex Set → "
                "Set Manual で修正し、Save → Exit で Epi に進んでください。").format(
                    d=float(np.linalg.norm(np.asarray(res.apex) - prov)),
                    L=float(np.linalg.norm(np.asarray(res.apex) - P)))
        if str(getattr(res, "message", "")).startswith("estimated"):
            msg += "\n" + t(
                "心尖部の外側に脂肪が見えないため（横隔膜・肝臓に接しているなど）、"
                "心外膜側の心尖点は心内膜側の心尖点＋推定壁厚で設定しました。")
        self._lvv_prompt(msg)

    # ----------------- Blood/Endo against the MV-AoV tent (no AoV plane)
    def _lv_aov_eff(self, lvv=None):
        """The AoV plane Blood / Endo / FullLV read: the set one (or the Blood
        wizard's); in the MV-AoV mode there is none — the MV-AoV point's slot
        stands in, and the Epi tent is the basal bound (_lv_blood_planes)."""
        lvv = (getattr(self, "_lvv", None) or {}) if lvv is None else lvv
        av = self._lv_valves.get("aortic") or lvv.get("aortic")
        if av is None and self._lv_mvaov_on():
            av = self._lv_valves.get("mitral")
        return av

    def _lv_blood_planes(self, av, mv, epi=None) -> list:
        """Valve planes that clip the blood pool: none with the MV-AoV tent
        (the Epi tent itself is the LV base), else the AoV + MV planes."""
        if self._lv_mvaov_on():
            if epi is not None and getattr(epi, "tent", False):
                return []
            return [(np.asarray(mv[0], float), np.asarray(mv[1], float))]
        return [(np.asarray(av[0], float), np.asarray(av[1], float)),
                (np.asarray(mv[0], float), np.asarray(mv[1], float))]

    def _lv_run_mv_apex_auto(self, mv_p, apex_p) -> None:
        from multi_dicomviewer.core import valve_auto as va
        vol = self._vol
        dims = tuple(float(d) for d in self._dims)

        def work():
            res, apex = va.detect_mv_refined(vol, dims, mv_p, apex_p)
            if res.ok and apex is None:          # refinement stopped early
                # Same click-guided search as the refinement: a result far
                # from the apex click is rejected (no wrong apex shown).
                a = va.detect_apex(vol, dims, res.center, res.normal,
                                   click=apex_p)
                apex = (a if a.ok and float(np.linalg.norm(
                    a.apex - res.center)) >= 20.0 else None)
            return res, apex

        with self._lv_auto_running(self._lv_ve_auto_btn):
            out = self._run_busy(t("Auto"), t("MV面と心尖部を検出中…"), work)
        self._lv_valve_auto_seed = None
        self._lv_pick_marker_clear_later()
        res, apex = out if out is not None else (None, None)
        if res is None or not res.ok:
            self._lvv_prompt(t(
                "MV面を自動で検出できませんでした。Auto をもう一度押してクリックし"
                "直すか、MV Draw → MV Set で手動設定してください。"))
            return
        before = self._lv_vset_snap()
        self._lv_set_valve_result("mitral", res)
        if apex is not None:
            self._lv_apex = np.asarray(apex.apex, float).copy()
            self._lv_apex_shown = True
            self._lv_apex_marker_draw()
        self._lv_vset_record(before)       # MV + apex = one Ctrl+Z step
        # Check view: MV face-on (left) and edge-on along the long axis (right).
        if hasattr(self, "_lv_view_mv_perpendicular"):
            self._lv_view_mv_perpendicular(reset_cam=False)
            for k in ("A", "B"):
                self._redraw_meas(k)
        self._lv_apex_marker_draw()
        self._lv_update_submode_ui()
        if apex is None:
            self._lvv_prompt(t(
                "MV面を自動設定しました（半径 {r:.1f} mm）が、心尖部は検出できません"
                "でした。交点を心尖部に合わせて Apex Set で設定してください。").format(
                    r=float(res.radius)))
            return
        msg = t(
            "MV面（半径 {r:.1f} mm）と心尖部（MV 中心から {d:.0f} mm、壁厚 "
            "{w:.1f} mm）を自動設定しました。確認して、ずれていれば MV は MV Draw → "
            "MV Set、心尖部は交点を合わせて Apex Set で修正してください。").format(
                r=float(res.radius), d=float(np.linalg.norm(apex.apex - res.center)),
                w=float(apex.wall_mm))
        if str(getattr(apex, "message", "")).startswith("estimated"):
            msg += "\n" + t(
                "心尖部の外側に脂肪が見えないため（横隔膜・肝臓に接しているなど）、"
                "心外膜側の心尖点は心内膜側の心尖点＋推定壁厚で設定しました。")
        self._lvv_prompt(msg)

    # ------------------------------------------- Ctrl+Z / Ctrl+Y of the Sets
    # MV+Apex Auto, AoV Auto, MV Set, AoV Set and Apex Set each record ONE undo
    # step: the MV / AoV planes (+ their rings and Auto traces on both panes)
    # and the common apex before → after. The view is not part of it.
    def _lv_vset_snap(self) -> dict:
        import copy
        vs = getattr(self, "_lv_valves", {}) or {}
        ap = getattr(self, "_lv_apex", None)
        return {
            "valves": {w: (None if vs.get(w) is None else
                           ([float(x) for x in vs[w][0]],
                            [float(x) for x in vs[w][1]], float(vs[w][2])))
                       for w in ("mitral", "aortic")},
            "shown": dict(getattr(self, "_lv_valve_shown", {}) or {}),
            "sig": dict(getattr(self, "_lv_valve_saved_sig", {}) or {}),
            "apex": None if ap is None else [float(x) for x in ap],
            "apex_shown": bool(getattr(self, "_lv_apex_shown", True)),
            "mvaov": copy.deepcopy(getattr(self, "_lv_mvaov", None)),
            "rings": {k: copy.deepcopy([m for m in self._measures.get(k, [])
                                        if m.get("_lv_valve")])
                      for k in ("A", "B")},
        }

    def _lv_vset_restore(self, snap) -> bool:
        import copy
        cur = self._lv_vset_snap()
        for w in ("mitral", "aortic"):
            v = snap["valves"][w]
            self._lv_valves[w] = (None if v is None else
                                  (np.asarray(v[0], float),
                                   np.asarray(v[1], float), float(v[2])))
        self._lv_valve_shown.clear()
        self._lv_valve_shown.update(snap["shown"])
        self._lv_valve_saved_sig.clear()
        self._lv_valve_saved_sig.update(snap["sig"])
        self._lv_apex = (None if snap["apex"] is None
                         else np.asarray(snap["apex"], float))
        self._lv_mvaov = copy.deepcopy(snap.get("mvaov"))
        self._lv_apex_shown = snap["apex_shown"]
        for k in ("A", "B"):
            self._measures[k] = ([m for m in self._measures.get(k, [])
                                  if not m.get("_lv_valve")]
                                 + copy.deepcopy(snap["rings"][k]))
            self._redraw_meas(k)
        self._lv_apex_marker_draw()
        for w in ("mitral", "aortic"):
            if cur["valves"][w] != snap["valves"][w]:
                self._lv_on_valve_changed(w)     # dependent caches follow
        self._lv_update_valve_buttons()
        self._lv_update_submode_ui()
        return True

    def _lv_vset_record(self, before) -> None:
        """One Ctrl+Z step from *before* to now (nothing if nothing changed)."""
        if before is None or not hasattr(self, "_undo_record"):
            return
        after = self._lv_vset_snap()
        if (after["valves"] == before["valves"]
                and after["apex"] == before["apex"]
                and after.get("mvaov") == before.get("mvaov")):
            return
        self._undo_record(lambda b=before: self._lv_vset_restore(b),
                          lambda a=after: self._lv_vset_restore(a))

    # ------------------------------------- MV level from the Epi basal end
    # The MV annulus level is set by the LV MYOCARDIUM: the common MV plane
    # (every analysis — Epi, Endo, Blood, …) sits at the most basal end of the
    # drawn Epi border. Angle kept, the centre slides on the apex ↔ MV-centre
    # line (the first MV centre's height is not trusted). Toward the atrium at
    # every Epi commit / plane step; toward the apex too once all planes are
    # traced (Calc Vol, short-axis build). The automatic extensions onto the
    # MV plane are not the user's drawing: left out of the judgement, removed
    # before the plane moves and re-made on the new plane (none on the plane
    # whose myocardium end now touches it).
    _LV_MV_ASK_MM = 8.0          # larger moves ask first (a stray point?)
    _LV_EXT_TOL_MM = 0.3         # an extension lies ON the MV plane

    def _lv_base_ext_ends(self, pas, mv) -> dict:
        """{round(phi, 4): (first, last)} — which border ends of *pas* are the
        automatic MV extensions: recorded by _lv_snap_base_to_mv (and still
        on the current MV plane), or recognised by shape (on the plane, at the
        terminal the extension would put there — e.g. after a Load)."""
        from multi_dicomviewer.core.lv_measure import mv_terminal_point
        lv = self._lv
        m = lv["model"]
        ax = m._axis_for(pas)
        store = m.endo_planes if pas == "endo" else m.epi_planes
        if ax is None or not store or mv is None:
            return {}
        c = np.asarray(mv[0], float)
        n = np.asarray(mv[1], float)
        n = n / (float(np.linalg.norm(n)) or 1.0)
        flags = lv.get("base_ext") or set()
        apex = np.asarray(ax.apex, float)
        out = {}
        for phi, arr in store.items():
            P = np.asarray(arr, float).reshape(-1, 3)
            k = round(float(phi), 4)
            if len(P) < 3:
                continue
            e_s = np.asarray(ax.meridian_dir(phi), float)
            e_s = e_s / (float(np.linalg.norm(e_s)) or 1.0)

            def _is_ext(i, j, tag):
                E = P[i]
                if abs(float((E - c) @ n)) > self._LV_EXT_TOL_MM:
                    return False
                if (pas, k, tag) in flags:
                    return True
                if pas == "epi":
                    b = mv_terminal_point(ax, phi, c, n, P[j])
                else:
                    sgn = float(np.sign(float((P[j] - apex) @ e_s))) or 1.0
                    b = c + 5.0 * sgn * e_s
                return float(np.linalg.norm(b - E)) < 0.5

            f, last = _is_ext(0, 1, "pre"), _is_ext(-1, -2, "app")
            if f or last:
                out[k] = (f, last)
        return out

    def _lv_base_ext_strip(self, mv) -> None:
        """Remove the automatic MV extensions (both passes) before the MV plane
        moves; _lv_on_valve_changed re-makes them on the new plane."""
        lv = self._lv
        m = lv["model"]
        for pas in ("endo", "epi"):
            ends = self._lv_base_ext_ends(pas, mv)
            store = m.endo_planes if pas == "endo" else m.epi_planes
            for phi, arr in list(store.items()):
                f, last = ends.get(round(float(phi), 4), (False, False))
                if not (f or last):
                    continue
                P = np.asarray(arr, float).reshape(-1, 3)
                m.set_long_axis_contour(
                    phi, P[(1 if f else 0):(len(P) - 1 if last else len(P))],
                    which=pas)
        lv["base_ext"] = set()

    def _lv_undo_muted(self):
        """Context: _undo_record is a no-op inside (one composite step)."""
        import contextlib

        @contextlib.contextmanager
        def _cm():
            had = "_undo_record" in self.__dict__
            old = self.__dict__.get("_undo_record")
            self._undo_record = lambda *a, **k: None
            try:
                yield
            finally:
                if had:
                    self._undo_record = old
                else:
                    del self._undo_record
        return _cm()

    def _lv_mvadj_snap(self) -> dict:
        return {"v": self._lv_vset_snap(), "g": self._lv_geom_snap(),
                "x": set(self._lv.get("base_ext") or set()),
                "s": self._lv.get("mv_epi_shift")}

    def _lv_mvadj_restore(self, snap) -> bool:
        with self._lv_undo_muted():
            self._lv_vset_restore(snap["v"])   # re-snaps on its plane …
            self._lv_geom_restore(snap["g"])   # … then the exact borders
        if self._lv is not None:
            self._lv["base_ext"] = set(snap["x"])
            self._lv["mv_epi_shift"] = snap["s"]
        return True

    def _lv_epi_mv_adjust(self, pas, apical=False) -> float:
        """Move the COMMON MV plane to the most basal end of the drawn Epi
        border (see above). *apical*: also toward the apex (all planes
        traced). Moves over _LV_MV_ASK_MM ask first (a declined target is not
        asked again). Ctrl+Z restores the plane; the plane is marked unsaved.
        Returns the centre shift (mm; > 0 atrial, < 0 apical), 0 if none."""
        if pas != "epi" or getattr(self, "_lv", None) is None:
            return 0.0
        if self._lv_mvaov_on():                  # the tent: no MV plane to move
            return 0.0
        mv = self._lv_valves.get("mitral")
        if mv is None:
            return 0.0
        apex = getattr(self, "_lv_apex", None)
        skip = self._lv_base_ext_ends("epi", mv)
        mv2, sh = self._lv["model"].epi_mv_plane(mv, toward=apex, skip=skip,
                                                 apical=apical)
        if abs(sh) <= 0.05:
            return 0.0
        if abs(sh) > self._LV_MV_ASK_MM:
            sig = tuple(round(float(x), 1) for x in mv2[0])
            if self._lv.get("mv_adjust_declined") == sig:
                return 0.0
            from PyQt6.QtWidgets import QMessageBox
            msg = (t("Epi の心基部端に合わせて MV 面を心房側へ {d:.1f} mm "
                     "移動します。よろしいですか？", d=sh) if sh > 0 else
                   t("Epi の心基部端に合わせて MV 面を心尖側へ {d:.1f} mm "
                     "移動します。よろしいですか？", d=-sh))
            if QMessageBox.question(self.window(), t("LV"), msg)                     != QMessageBox.StandardButton.Yes:
                self._lv["mv_adjust_declined"] = sig
                return 0.0
        self._lv.pop("mv_adjust_declined", None)
        # ONE Ctrl+Z step for the plane + the re-made extensions (the nested
        # geometry / valve records are muted meanwhile).
        with self._lv_undo_muted():
            before = self._lv_mvadj_snap()
            self._lv_base_ext_strip(mv)    # re-made on the new plane below
            self._lv_rebuild_measures()
            self._lv_mv_adjusting = True   # keeps the cumulative shift below
            try:
                self._lv_apply_valve_data("mitral", {
                    "c": [float(x) for x in mv2[0]],
                    "n": [float(x) for x in mv2[1]],
                    "r": float(mv2[2]) if len(mv2) > 2 else 20.0})
            finally:
                self._lv_mv_adjusting = False
            self._lv_valve_saved_sig["mitral"] = None    # moved: unsaved
            after = self._lv_mvadj_snap()
        self._undo_record(lambda b=before: self._lv_mvadj_restore(b),
                          lambda a=after: self._lv_mvadj_restore(a))
        # total moved since the MV was last set (shown after Calc Vol)
        self._lv["mv_epi_shift"] = float(self._lv.get("mv_epi_shift") or 0.0) + sh
        return float(sh)

    def _lv_set_valve_result(self, which, res) -> None:
        self._lv_apply_valve_data(which, {
            "c": [float(x) for x in res.center],
            "n": [float(x) for x in res.normal],
            "r": float(res.radius)})
        self._lv_valve_saved_sig[which] = None          # auto result: unsaved
        self._lv_valve_auto_contour(which, res)
        self._lv_update_submode_ui()

    # --------------------------------------------- MV+Apex Save/Load/Clear/Hide
    def _lv_apex_payload(self) -> dict:
        return {"type": "apex",
                "series": (self._lv_series_meta()
                           if hasattr(self, "_lv_series_meta") else {}),
                "src_dir": (self._lv_series_dir()
                            if hasattr(self, "_lv_series_dir") else ""),
                "apex": list(map(float, np.asarray(self._lv_apex, float)))}

    def _lv_mv_payload(self) -> dict:
        c, n, r = self._lv_valves["mitral"]
        return {"type": "valve", "valve": "mitral",
                "series": (self._lv_series_meta()
                           if hasattr(self, "_lv_series_meta") else {}),
                "src_dir": (self._lv_series_dir()
                            if hasattr(self, "_lv_series_dir") else ""),
                "c": list(map(float, c)), "n": list(map(float, n)),
                "r": float(r),
                **({"mvaov": dict(self._lv_mvaov)} if self._lv_mvaov_on()
                   else {})}

    @staticmethod
    def _lv_mvapex_stem(path) -> str:
        """'…/case.MVAoVLv.json' (or old '.MVLv.json') → '…/case' (any case)."""
        low = path.lower()
        for suf in (".mvaovlv.json", ".mvlv.json", ".apxlv.json", ".json"):
            if low.endswith(suf):
                return path[: len(path) - len(suf)]
        return path

    def _lv_mvapex_ask_target(self, folder, stem, has_apex):
        """MV+Apex Save dialog: says the two files that will be written, lets
        the user edit the NAME ONCE (no extension — both files share it) and
        pick the folder. Returns (folder, name) or None (キャンセル)."""
        import os
        import re
        from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog,
                                     QGridLayout, QLabel, QLineEdit,
                                     QPushButton, QVBoxLayout)
        dlg = QDialog(self.window())
        dlg.setWindowTitle(t("Save MV + Apex"))
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(
            t("MV-AoV点（.MVAoVLv.json）と心尖部（.ApxLv.json）の 2 つのファイルを、"
              "同じ名前で同じフォルダに保存します。") if has_apex else
            t("心尖部が未設定のため、MV-AoV点（.MVAoVLv.json）だけを保存します。")))
        g = QGridLayout()
        g.addWidget(QLabel(t("ファイル名（拡張子なし）")), 0, 0)
        name = QLineEdit(str(stem))
        name.setMinimumWidth(380)
        g.addWidget(name, 0, 1, 1, 2)
        g.addWidget(QLabel(t("保存先フォルダ")), 1, 0)
        fold = QLineEdit(str(folder or os.path.expanduser("~")))
        g.addWidget(fold, 1, 1)
        browse = QPushButton(t("参照…"))
        g.addWidget(browse, 1, 2)
        lay.addLayout(g)
        preview = QLabel()
        preview.setStyleSheet("color:#555;")
        lay.addWidget(preview)
        bb = QDialogButtonBox()
        ok = bb.addButton(t("保存"), QDialogButtonBox.ButtonRole.AcceptRole)
        bb.addButton(t("キャンセル"), QDialogButtonBox.ButtonRole.RejectRole)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        bad = re.compile(r'[\\/:*?"<>|]')

        def clean():
            return self._lv_mvapex_stem(os.path.basename(name.text().strip()))

        def upd(*_a):
            n = clean()
            sufs = [".MVAoVLv.json"] + ([".ApxLv.json"] if has_apex else [])
            preview.setText(t("保存されるファイル：") + "\n" + "\n".join(
                "  " + n + s for s in sufs))
            ok.setEnabled(bool(n) and not bad.search(n)
                          and os.path.isdir(fold.text().strip()))

        def pick():
            p = QFileDialog.getExistingDirectory(dlg, t("保存先フォルダ"),
                                                 fold.text().strip())
            if p:
                fold.setText(p)
        name.textChanged.connect(upd)
        fold.textChanged.connect(upd)
        browse.clicked.connect(pick)
        upd()
        name.setFocus()
        name.selectAll()
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return fold.text().strip(), clean()

    def _lv_mvapex_save(self) -> bool:
        """Save MV + apex: one dialog, two files of the same name side by side
        (.MVAoVLv.json and .ApxLv.json). Only the MV is written when no apex."""
        from PyQt6.QtWidgets import QMessageBox
        import json
        import os
        if self._lv_valves.get("mitral") is None:
            QMessageBox.information(self.window(), t("LV"),
                                    t("Set the {w} plane first.").format(w="MV"))
            return
        d = self._lv_save_dir() if hasattr(self, "_lv_save_dir") else ""
        stem = (self._lv_default_stem() if hasattr(self, "_lv_default_stem")
                else "valve")
        has_apex = getattr(self, "_lv_apex", None) is not None
        target = self._lv_mvapex_ask_target(d, stem, has_apex)
        if not target:
            return
        base = os.path.join(target[0], target[1])
        files = [(base + ".MVAoVLv.json", self._lv_mv_payload())]
        if has_apex:
            files.append((base + ".ApxLv.json", self._lv_apex_payload()))
        exist = [os.path.basename(fp) for fp, _d in files if os.path.exists(fp)]
        if exist and QMessageBox.question(
                self.window(), t("LV"),
                t("次のファイルは既にあります。上書きしますか？\n{f}").format(
                    f="\n".join(exist))) != QMessageBox.StandardButton.Yes:
            return
        try:
            for fp, data in files:
                if hasattr(self, "_unlink_case_variant"):
                    self._unlink_case_variant(fp)
                with open(fp, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
        except Exception as exc:                        # noqa: BLE001
            QMessageBox.warning(self.window(), t("LV"),
                                t("Save failed: {err}", err=str(exc)))
            return
        self._lv_remember_dir(files[0][0])
        self._lv_valve_saved_sig["mitral"] = self._lv_valve_sig("mitral")
        names = "\n".join(os.path.basename(fp) for fp, _d in files)
        msg = t("Saved: {p}", p=names)
        if len(files) == 1:
            msg += "\n\n" + t("心尖部が未設定のため、MV だけ保存しました。")
        QMessageBox.information(self.window(), t("LV"), msg)
        return True                          # written (Save → Exit)

    def _lv_mvapex_load(self) -> None:
        """Load an .MVAoVLv.json / old .MVLv.json (or .ApxLv.json) and its
        same-name partner."""
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        import json
        import os
        if getattr(self, "_vol", None) is None:
            return
        d = self._lv_save_dir() if hasattr(self, "_lv_save_dir") else ""
        path, _ = QFileDialog.getOpenFileName(
            self.window(), t("Load MV + Apex"), d,
            "MV-AoV / Apex (*.MVAoVLv.json *.MVLv.json *.ApxLv.json);;JSON (*.json)")
        if not path:
            return
        base = self._lv_mvapex_stem(path)
        folder = os.path.dirname(base) or "."
        name = os.path.basename(base).lower()

        def find(suffix):
            try:
                for f in os.listdir(folder):
                    if f.lower() == name + suffix:
                        return os.path.join(folder, f)
            except OSError:
                pass
            return None

        mv_fp = find(".mvaovlv.json") or find(".mvlv.json")   # new name, else old
        ax_fp = find(".apxlv.json")
        if path.lower().endswith(".json") and not (mv_fp or ax_fp):
            mv_fp = path                                 # a plain .json: as MV
        try:
            loaded = {}
            for kind, fp in (("mv", mv_fp), ("apex", ax_fp)):
                if fp:
                    with open(fp, encoding="utf-8") as f:
                        loaded[kind] = json.load(f)
            cur = (self._lv_series_meta().get("series_uid", "")
                   if hasattr(self, "_lv_series_meta") else "")
            if any((dd.get("series") or {}).get("series_uid", "") not in ("", cur)
                   for dd in loaded.values()) and cur:
                if QMessageBox.question(
                        self.window(), t("LV"),
                        t("This valve file was saved for a DIFFERENT series — it "
                          "may not line up. Load anyway?")) \
                        != QMessageBox.StandardButton.Yes:
                    return
            if "mv" in loaded:
                self._lv_apply_valve_data("mitral", loaded["mv"])
            if "apex" in loaded:
                self._lv_apply_apex_data(loaded["apex"])
            self._lv_remember_dir(path)
        except Exception as exc:                        # noqa: BLE001
            QMessageBox.warning(self.window(), t("LV"),
                                t("Load failed: {err}", err=str(exc)))
            return
        got = [os.path.basename(fp) for fp in (mv_fp, ax_fp) if fp]
        msg = t("Loaded: {p}", p="\n".join(got))
        if "apex" not in loaded:
            msg += "\n\n" + t("同じ名前の .ApxLv.json がないため、心尖部は読み込んでいません。")
        if "mv" not in loaded:
            msg += "\n\n" + t("同じ名前の .MVAoVLv.json がないため、MV-AoV点は読み込んでいません。")
        QMessageBox.information(self.window(), t("LV"), msg)

    def _lv_mvapex_clear(self) -> None:
        from PyQt6.QtWidgets import QMessageBox
        has_mv = self._lv_valves.get("mitral") is not None
        has_ax = getattr(self, "_lv_apex", None) is not None
        if not (has_mv or has_ax):
            self._lvv_prompt(t("No {v} plane on the image to clear.").format(
                v="MV"))
            return
        if QMessageBox.question(
                self.window(), t("LV"),
                t("MV 面と心尖部を画像から消しますか？保存したファイルは残ります。")) \
                != QMessageBox.StandardButton.Yes:
            return
        if has_mv:
            self._lv_mvaov = None
            self._lv_valves["mitral"] = None
            self._lv_valve_shown["mitral"] = True
            self._lv_valve_saved_sig["mitral"] = None
            for k in ("A", "B"):
                self._measures[k] = [m for m in self._measures.get(k, [])
                                     if m.get("_lv_valve") != "mitral"]
                self._redraw_meas(k)
            self._lv_on_valve_changed("mitral")
        if has_ax:
            self._lv_apex = None
            self._lv_apex_marker_draw()
        self._lv_update_valve_buttons()
        self._lv_update_submode_ui()

    def _lv_mvapex_toggle(self) -> None:
        """Hide / Show MV + apex together (the apex follows the MV ring)."""
        if self._lv_valves.get("mitral") is not None:
            self._lv_toggle_valve_visibility("mitral")
            shown = self._lv_valve_shown.get("mitral", True)
        else:
            shown = not getattr(self, "_lv_apex_shown", True)
        if getattr(self, "_lv_apex", None) is not None:
            self._lv_apex_shown = shown
            self._lv_apex_marker_draw()
        self._lv_update_valve_buttons()
        self._lv_update_submode_ui()

    def _lv_mvapex_rclick(self) -> None:
        if getattr(self, "_vol", None) is None or (
                self._lv_valves.get("mitral") is None
                and getattr(self, "_lv_apex", None) is None):
            self._lvv_prompt(t("Set the {v} plane first.").format(v="MV"))
            return
        self._lv_mvapex_toggle()

    def _lv_apex_auto(self) -> None:
        """Apex row → Auto: the epicardial LV apex from the set MV plane (the
        farthest epicardial point from the MV centre, near the MV normal), set
        as the COMMON apex just like Set at the crossing."""
        vol = getattr(self, "_vol", None)
        if vol is None:
            return
        mv = self._lv_valves.get("mitral") if hasattr(self, "_lv_valves") else None
        if mv is None:
            self._lvv_prompt(t("心尖部の自動設定には MV 面が必要です。先に MV を設定して"
                               "ください。"))
            return
        from multi_dicomviewer.core import valve_auto as va
        dims = tuple(float(d) for d in self._dims)
        c, n = np.asarray(mv[0], float), np.asarray(mv[1], float)
        # The current apex (if any) tells the LV side of the MV plane.
        hint = getattr(self, "_lv_apex", None)
        with self._lv_auto_running(getattr(self, "_lv_ax_auto_btn", None)):
            res = self._run_busy(t("Auto"), t("心尖部を検出中…"),
                                 lambda: va.detect_apex(vol, dims, c, n,
                                                        toward=hint))
        if res is None or not res.ok:
            self._lvv_prompt(t(
                "心尖部を自動で検出できませんでした。センターラインの交点を心尖部に"
                "合わせて Set で設定してください。"))
            return
        before = self._lv_vset_snap()
        self._lv_apex = np.asarray(res.apex, float).copy()
        self._lv_apex_shown = True
        self._lv_mvaov_sync()
        # Move the crossing onto the apex so both panes pass through it and the
        # marker shows right away (the result is checked without hunting).
        self._lv_goto_point(self._lv_apex)
        self._lv_apex_marker_draw()
        self._lv_update_submode_ui()
        self._lv_vset_record(before)                 # one Ctrl+Z step
        self._lvv_prompt(t(
            "心尖部（心外膜側）を自動設定しました（MV 中心から {d:.0f} mm、心尖部の"
            "壁厚 {w:.1f} mm）。確認して、ずれていれば交点を合わせて Set で修正して"
            "ください。").format(
                d=float(np.linalg.norm(res.apex - c)), w=float(res.wall_mm)))

    def _lv_goto_point(self, P) -> None:
        """Move the centreline crossing to the 3-D point P (pane orientations
        kept), like a click-recentre: both panes reslice through P and centre on
        it. One Ctrl+Z step."""
        if getattr(self, "_center", None) is None:
            return
        before = self._view_snapshot() if hasattr(self, "_view_snapshot") else None
        self._center = np.asarray(P, float).copy()
        self._clamp_center()
        self._pc = {"A": self._center.copy(), "B": self._center.copy()}
        self._view_initial = False
        if hasattr(self, "_center_camera"):                  # VTK viewer
            for k in ("A", "B"):
                self._center_camera(k)
        elif isinstance(getattr(self, "_pan", None), dict):  # pygfx viewer
            self._pan = {"A": np.zeros(2), "B": np.zeros(2)}
        self._refresh()
        for k in ("A", "B"):
            self._redraw_meas(k)
        if before is not None and hasattr(self, "_undo_view"):
            self._undo_view(before, self._view_snapshot())

    #: Detected annulus points (the saddle contour the plane was fitted to),
    #: drawn as a thin outline next to the fitted circle so a wrong hinge shows.
    _LV_VALVE_AUTO_COLOR = "#ff66ff"

    def _lv_valve_auto_contour(self, which, res) -> None:
        P = np.asarray(getattr(res, "points", []), float).reshape(-1, 3)
        if len(P) < 3:
            return
        c = np.asarray(res.center, float)
        n = np.asarray(res.normal, float)
        n = n / (np.linalg.norm(n) or 1.0)
        ref = (np.array([1.0, 0.0, 0.0]) if abs(float(n[0])) < 0.9
               else np.array([0.0, 1.0, 0.0]))
        u = np.cross(n, ref)
        u = u / (np.linalg.norm(u) or 1.0)
        w = np.cross(n, u)
        Q = P - c
        P = P[np.argsort(np.arctan2(Q @ w, Q @ u))]
        pts3d = [tuple(map(float, q)) for q in P]
        hidden = not self._lv_valve_shown.get(which, True)
        # Tagged with the valve, so Clear / Hide / a new Set or Load (which
        # rebuild that valve's measures) remove or hide it with the ring.
        for k in ("A", "B"):
            self._meas_seq += 1
            self._measures[k].append({
                "id": self._meas_seq, "type": "polygon",
                "pts": [self._world3d_to_out(k, q) for q in pts3d],
                "pts3d": list(pts3d), "color": self._LV_VALVE_AUTO_COLOR,
                "_lv_valve": which, "_lv_valve_auto": True,
                "transp": 30, "hidden": hidden})
            self._redraw_meas(k)

    # ------------------------------------ right-click redraw of the MV / AoV
    # Right-click on the MV / AoV line → 「Ellipseで描き直す」/「Polygonで描き直す」.
    # That valve's outline and ring are taken off the image while the new
    # outline is drawn (in magenta); the ring comes back once the plane is set
    # (on cancel, the old ones come back). A finished Polygon sets the plane at once. An Ellipse (2 clicks = the
    # major axis, minor axis by its handles) stays as a magenta shape to adjust,
    # then its right-click 「このEllipseで…面を設定」 sets the plane; a new
    # Ellipse replaces it. The plane comes out like Auto's: centre = the area
    # centroid, normal = the pane it was drawn on, radius = the equal-area
    # circle; the drawn outline replaces the detected one. Esc cancels.
    _LV_VALVE_HIT_PX = 6.0

    def _lv_screen_dist(self, pane, m, sx, sy, closed=True) -> float:
        """On-screen distance (px) from (sx, sy) to measure m's outline."""
        proj = getattr(self, "_world_to_qt", None) or getattr(
            self, "_world_to_screen", None)
        try:
            q = [proj(pane, p[0], p[1]) for p in self._outline(m)]
        except Exception:                                # noqa: BLE001
            return float("inf")
        if len(q) < 2:
            return float("inf")
        q = np.asarray(q + ([q[0]] if closed else []), float)
        a, d = q[:-1], q[1:] - q[:-1]
        L2 = np.maximum((d * d).sum(1), 1e-12)
        p = np.array([float(sx), float(sy)])
        tt = np.clip(((p - a) * d).sum(1) / L2, 0.0, 1.0)
        return float(np.min(np.linalg.norm(a + d * tt[:, None] - p, axis=1)))

    def _lv_valve_shape(self):
        """(pane, index) of the redraw Ellipse waiting to be set, else None."""
        rd = self._lv_valve_redraw
        if rd is None or rd.get("shape_id") is None:
            return None
        pane = rd["pane"]
        for mi, m in enumerate(self._measures.get(pane, [])):
            if m.get("id") == rd["shape_id"]:
                return pane, mi
        return None

    def _lv_valve_hit(self, pane, sx, sy):
        """Right-click target: ("shape", None) on the redraw Ellipse waiting to
        be set (outline or a handle), ("line", 'mitral' / 'aortic') on a shown
        MV / AoV line (the detected outline or the ring), else None. Not while a
        shape is being drawn (the right-click then finishes the draft)."""
        if getattr(self, "_draft", None) is not None:
            return None
        tol = self._LV_VALVE_HIT_PX
        sh = self._lv_valve_shape()
        if sh is not None and sh[0] == pane:
            m = self._measures[pane][sh[1]]
            if self._lv_screen_dist(pane, m, sx, sy) < tol:
                return ("shape", None)
            try:
                h = self._pick_handle(pane, sx, sy)
            except Exception:                            # noqa: BLE001
                h = None
            if h is not None and h[0] == sh[1]:
                return ("shape", None)
        vs = getattr(self, "_lv_valves", None) or {}
        best, hit = tol, None
        for m in reversed(self._measures.get(pane, [])):
            w = m.get("_lv_valve")
            if (w not in ("mitral", "aortic") or vs.get(w) is None
                    or m.get("hidden") or m.get("_bulk_hidden")):
                continue
            dist = self._lv_screen_dist(pane, m, sx, sy)
            if dist < best:
                best, hit = dist, w
        return None if hit is None else ("line", hit)

    def _lv_valve_menu(self, pane, hit) -> None:
        """Right-click menu of _lv_valve_hit's target."""
        from PyQt6.QtGui import QCursor
        from PyQt6.QtWidgets import QMenu
        menu = QMenu(self)
        if hit[0] == "shape":
            rd = self._lv_valve_redraw
            v = "MV" if rd["which"] == "mitral" else "AoV"
            a_set = menu.addAction(t("このEllipseで{v}面を設定").format(v=v))
            a_cancel = menu.addAction(t("描き直しを中止"))
            ch = menu.exec(QCursor.pos())
            if ch is a_set:
                sh = self._lv_valve_shape()
                if sh is not None:
                    self._lv_valve_redraw_apply(
                        sh[0], self._measures[sh[0]][sh[1]])
            elif ch is a_cancel:
                self._lv_valve_redraw_cancel()
            return
        which = hit[1]
        v = "MV" if which == "mitral" else "AoV"
        a_el = menu.addAction(t("{v}をEllipseで描き直す").format(v=v))
        a_pg = menu.addAction(t("{v}をPolygonで描き直す").format(v=v))
        ch = menu.exec(QCursor.pos())
        if ch is a_el:
            self._lv_valve_redraw_start(which, "ellipse")
        elif ch is a_pg:
            self._lv_valve_redraw_start(which, "polygon")

    def _lv_valve_redraw_start(self, which, kind) -> None:
        """Arm the redraw: pane A face-on to the valve (pane B edge-on), the
        Ellipse (free, not forced round) or Polygon type armed, Measure on."""
        if self._lv_valves.get(which) is None:
            return
        if self._lv_valve_redraw is not None:
            self._lv_valve_shape_drop()
            self._lv_valve_lines_hide(self._lv_valve_redraw["which"], False)
        elif self._lv_auto_pending():
            self._lv_pick_cancel(prompt=False)
        prev = self._lv_valve_redraw
        self._lv_valve_redraw = {
            "which": which, "kind": kind,
            "meas_on": (prev["meas_on"] if prev else bool(self._meas_on)),
            "type": (prev["type"] if prev
                     else getattr(self, "_meas_type", None)),
            "shape_id": None, "pane": None}
        self._lv_valve_lines_hide(which, True)
        try:
            self._lv_view_mv_perpendicular(which=which)
        except Exception:                                # noqa: BLE001
            pass
        self._set_measure_type(kind)
        if not self._meas_on:
            self._meas_btn.setChecked(True)
            self._toggle_measure()
        v = "MV" if which == "mitral" else "AoV"
        if kind == "ellipse":
            msg = t("{v}の弁輪を Ellipse で描き、ハンドルで形を合わせてから、"
                    "Ellipse を右クリック →「このEllipseで{v}面を設定」。"
                    "描いた画面の向きが{v}面になります。Esc で中止。")
        else:
            msg = t("{v}の弁輪を Polygon で描いてください（ダブルクリックか右クリックで"
                    "完了）。描いた画面の向きが{v}面になります。Esc で中止。")
        self._lvv_prompt(msg.format(v=v))

    def _lv_valve_lines_hide(self, which, on) -> None:
        """Take this valve's outline + ring off the image for the redraw (on)
        or bring back only what the redraw hid (off)."""
        for k in ("A", "B"):
            for m in self._measures.get(k, []):
                if m.get("_lv_valve") != which:
                    continue
                if on and not m.get("hidden"):
                    m["hidden"] = True
                    m["_lv_redraw_hid"] = True
                elif not on and m.pop("_lv_redraw_hid", False):
                    m["hidden"] = False
            self._redraw_meas(k)

    def _lv_valve_shape_drop(self) -> None:
        """Remove the redraw Ellipse waiting to be set (if any)."""
        sh = self._lv_valve_shape()
        if sh is not None:
            del self._measures[sh[0]][sh[1]]
            self._redraw_meas(sh[0])
        if self._lv_valve_redraw is not None:
            self._lv_valve_redraw["shape_id"] = None

    def _lv_valve_redraw_end(self, rd) -> None:
        """Back to the Measure state from before the redraw."""
        if rd["meas_on"]:
            self._set_measure_type(rd["type"])
        elif self._meas_on:
            self._meas_btn.setChecked(False)
            self._toggle_measure()

    def _lv_valve_redraw_cancel(self) -> None:
        if self._lv_valve_redraw is None:
            return
        self._lv_valve_shape_drop()
        rd, self._lv_valve_redraw = self._lv_valve_redraw, None
        self._lv_valve_lines_hide(rd["which"], False)
        self._lv_valve_redraw_end(rd)
        self._lvv_prompt(t("描き直しを中止しました。"))

    def _lv_valve_redraw_wants(self, dtype) -> bool:
        rd = self._lv_valve_redraw
        return rd is not None and rd["kind"] == dtype

    @staticmethod
    def _lv_valve_plane_2d(P):
        """(centroid (2,), area mm²) of the closed 2-D outline P (N, 2)."""
        P = np.asarray(P, float).reshape(-1, 2)
        x, y = P[:, 0], P[:, 1]
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y
        a = 0.5 * float(cr.sum())
        if abs(a) < 1e-9:
            return P.mean(0), 0.0
        cx = float(((x + x1) * cr).sum()) / (6.0 * a)
        cy = float(((y + y1) * cr).sum()) / (6.0 * a)
        return np.array([cx, cy]), abs(a)

    def _lv_valve_redraw_commit(self, pane, rec) -> bool:
        """A finished draft while the redraw is armed (called by _commit_draft
        before the shape becomes a measure). Polygon → the plane at once.
        Ellipse → kept as the magenta shape to adjust (not a Measure-History
        figure), replacing an earlier one. True = consumed."""
        if not self._lv_valve_redraw_wants(rec.get("type")):
            return False
        rd = self._lv_valve_redraw
        if rec["type"] == "ellipse":
            self._lv_valve_shape_drop()
            rec["color"] = self._LV_VALVE_AUTO_COLOR
            rec["_lv_vredraw"] = rd["which"]
            self._measures[pane].append(rec)
            rd["shape_id"], rd["pane"] = rec["id"], pane
            self._redraw_meas(pane)
            v = "MV" if rd["which"] == "mitral" else "AoV"
            self._lvv_prompt(t(
                "ハンドルで形を合わせ、Ellipse を右クリック →"
                "「このEllipseで{v}面を設定」。Esc で中止。").format(v=v))
            return True
        self._lv_valve_redraw_apply(pane, rec)
        return True

    def _lv_valve_redraw_apply(self, pane, rec) -> None:
        """Set the valve plane from the drawn shape rec on pane (see above)."""
        rd = self._lv_valve_redraw
        if rd is None:
            return
        which = rd["which"]
        Q = [tuple(map(float, q)) for q in self._outline(rec)]
        if len(Q) >= 2 and np.allclose(Q[0], Q[-1]):
            Q = Q[:-1]
        cen2, area = self._lv_valve_plane_2d(Q)
        self._lv_valve_shape_drop()
        self._lv_valve_redraw = None
        self._lv_valve_lines_hide(which, False)   # (undo keeps the old look)
        if len(Q) < 3 or area < 1.0:
            self._redraw_meas(pane)
            self._lv_valve_redraw_end(rd)
            self._lvv_prompt(t("図形が小さすぎます。描き直しを中止しました。"))
            return
        before = self._lv_vset_snap()
        c = np.asarray(self._out_to_world3d(pane, cen2[0], cen2[1]), float)
        n = np.asarray(self._axes_for(pane)[2], float)
        n = n / (np.linalg.norm(n) or 1.0)
        r = float(np.sqrt(area / np.pi))
        self._lv_valves[which] = (c, n, r)
        self._lv_valve_shown[which] = True
        self._lv_valve_show_from_geom(which)      # the ring; old outline removed
        self._lv_valve_saved_sig[which] = None    # redrawn: unsaved
        step = max(1, len(Q) // 64)
        P3 = np.array([self._out_to_world3d(pane, q[0], q[1])
                       for q in Q[::step]], float)
        from types import SimpleNamespace
        self._lv_valve_auto_contour(
            which, SimpleNamespace(points=P3, center=c, normal=n))
        self._lv_valve_redraw_end(rd)
        self._lv_update_valve_buttons()
        self._lv_update_submode_ui()
        self._lv_on_valve_changed(which)
        self._lv_vset_record(before)              # Ctrl+Z / Ctrl+Y
        v = "MV" if which == "mitral" else "AoV"
        self._lvv_prompt(t(
            "{v}面を描き直した図形から設定しました（半径 {r:.1f} mm）。"
            "Ctrl+Z で戻せます。").format(v=v, r=r))
