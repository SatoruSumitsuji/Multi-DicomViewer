"""LV flow shortcuts shared by both CT viewers (Windows VTK / Mac pygfx).

* Save → Exit (user 2027-01-02): 「Save」 of MV-AoV+Apex, 心外膜 (Epi) and
  Blood/Endo goes on to that step's 「Exit」 once the file is written (a
  cancelled / failed save stays in the step).
* Endo-Border(Auto) (user 2027-01-02): a click turns LV-Blood and Epi-Border
  on, whatever their state (No-Blood / All-Blood / off).
* Epi trace Ctrl+Z (user 2027-01-02): once the plane's trace points are all
  taken back, Ctrl+Z stops there — it no longer goes back into ANOTHER plane's
  Epi line (that asked 「境界全てを消去します」 and removed it); deleting a
  plane's line asks with the plane's number; afterwards the plane's 心基部心筋点
  markers are shown again.
"""
from __future__ import annotations

from multi_dicomviewer.i18n import t


class LVFlowMixin:

    # ------------------------------------------------------- Save → Exit
    def _lv_save_exit(self, kind, *_a) -> None:
        """A row's Save: *kind* = "valve" (MV-AoV+Apex), "contour" (Epi) or
        "blood" (Blood/Endo). Exit follows a save that wrote its file."""
        if kind == "valve":
            which = getattr(self, "_lv_valve_edit", None) or "mitral"
            if which != "mitral":               # another valve: save only
                self._lv_save_valve(which)
                return
            if self._lv_mvapex_save():
                self._lv_exit_valve()
        elif kind == "contour":
            if self._lv_save():
                self._lv_submode_exit()
        elif kind == "blood":
            self._lvv_save(exit_after=True)

    # ------------------------------------------ Endo-Border(Auto) → all on
    def _lvv_auto_endo_click(self, *_a) -> None:
        """Endo-Border(Auto) clicked ON: LV-Blood first (as its own click:
        the blood pool computed if stale, shown), then Epi-Border, then the
        auto Endo (user 2027-01-02: LV-Blood applied after the Endo left the
        right pane's blood drawn off its place until a click). Turning it
        off changes nothing else."""
        b = self._lvv_auto_endo_btn
        on = b.isChecked() or bool(getattr(self, "_lv_endo_ghost", False))
        if not on or self._lvv is None or self._lvv_epi_surf is None:
            self._lvv_toggle_auto_endo()        # off / not ready: as before
            return

        def _go():
            self._lvv_force_blood_on()
            self._lvv_force_epi_on()
            b.setChecked(True)
            self._lvv_toggle_auto_endo()
        if self._lvv_blood_fresh():
            _go()
            return
        # the blood pool first (shown as LV-Blood's own compute does); the
        # Endo button waits off, so a failed compute leaves it off
        b.setChecked(False)
        self._lvv_mask_btn.setChecked(False)
        self._lvv_calc(then=_go, display=True)

    def _lvv_blood_fresh(self) -> bool:
        """The computed blood pool matches the current inputs (HU range, …)."""
        lvv = self._lvv
        return bool(lvv is not None and lvv.get("last_ml") is not None
                    and lvv.get("calc_sig") is not None
                    and self._lvv_signature() == lvv.get("calc_sig")
                    and (getattr(self, "_lvv_mask_vol", None) is not None
                         or getattr(self, "_lvv_blood_comp", None) is not None))

    def _lvv_force_epi_on(self) -> None:
        b = self._lvv_epi_btn
        if not b.isChecked() or not getattr(self, "_lvv_epi_show", False):
            b.setChecked(True)
            self._lvv_toggle_epi()

    def _lvv_force_blood_on(self) -> None:
        if self._lvv is None:
            return
        b = self._lvv_mask_btn
        if b.isChecked() and getattr(self, "_lvv_mask_on", False):
            return
        b.setChecked(False)                     # so the setter turns it on
        self._lv_set_blood("lv")
        try:
            self._lvv_sync_noblood_btn()
        except Exception:                       # noqa: BLE001
            pass
        try:
            # re-slice now: a blood shown from the kept pool was drawn where
            # the panes last sliced it until the next redraw (user 01-02)
            self._refresh()
        except Exception:                       # noqa: BLE001
            pass

    # --------------------------------- the crosshair's ○ (both panes alike)
    def _dir_ring_sgn(self, key) -> float:
        """±1 along pane *key*'s section (horizontal) line for its ○ marker.
        The two panes' section lines are the same 3-D line (where the planes
        cross); the ○ marks the SAME end of it in both (user 2027-01-02: the
        left showed it at the RV end, the right at the other). Pane B keeps
        its +uh end; pane A takes the end lying that way in 3-D."""
        import math

        import numpy as np
        if key != "A":
            return 1.0
        try:
            def h3(k):
                cx, cy = self._cc(k)
                a = math.radians(self._cross_ang[k])
                P0 = np.asarray(self._out_to_world3d(k, cx, cy), float)
                P1 = np.asarray(self._out_to_world3d(
                    k, cx + math.cos(a), cy + math.sin(a)), float)
                return P1 - P0
            return -1.0 if float(h3("A") @ h3("B")) < 0.0 else 1.0
        except Exception:                       # noqa: BLE001
            return 1.0

    # ------------------------------------------------ Epi trace Ctrl+Z
    def _lv_plane_label(self, idx) -> str:
        try:
            n = len(self._lv["model"].plane_angles())
        except Exception:                       # noqa: BLE001
            return str(int(idx) + 1)
        return "{}/{}".format(int(idx) % n + 1, n)

    def _lv_undo_stops_here(self) -> bool:
        """Ctrl+Z with no trace point left on the Epi long-axis trace: True
        (stop, with a note) when the next command would delete the Epi /
        Endo line of ANOTHER plane."""
        try:
            if not self._lv_at_ready():
                return False
            cmds = getattr(self, "_undo_cmds", None)
            i = int(getattr(self, "_undo_idx", 0))
            if not cmds or i <= 0:
                return False
            lc = cmds[i - 1].get("lv_create")
            if lc is None:
                return False
            lv = self._lv
            if lc[0] == lv.get("pane") and lc[1][0] == lv.get("plane_idx"):
                return False                    # this plane's line: asks
        except Exception:                       # noqa: BLE001
            return False
        self._lv_at_note(t(
            "この断面の Epi 候補点はすべて取り消しました（他の断面の Epi 線は"
            "消えません）。"))
        return True

    def _lv_undo_create_ask(self, snap) -> bool:
        """The confirm before a plane's line goes (True = Yes)."""
        from PyQt6.QtWidgets import QMessageBox
        if snap.get("_asked"):                  # the folded step asked it
            return True
        tag = tuple(snap["tag"])
        kind = "Endo" if tag[1] == "endo" else "Epi"
        msg = t("この断面（{p}）の {k} 線を全て消去しますか？\n"
                "（他の断面の線と設定点は消えません）",
                p=self._lv_plane_label(tag[0]), k=kind)
        return QMessageBox.question(self.window(), t("LV EF"), msg) \
            == QMessageBox.StandardButton.Yes

    # A finished line = ONE Ctrl+Z step (user 2027-01-02): the commit also
    # converges the line onto the MV-AoV point (a geometry step, and the MV
    # move of the ring method); recorded apart, the first Ctrl+Z took only
    # that convergence back — nothing seemed to happen, the line still on the
    # pane — and the next asked to delete the line.
    def _lv_fold_begin(self):
        """Before a commit: the ids of the commands up to now."""
        cmds = getattr(self, "_undo_cmds", None) or []
        return {id(c) for c in cmds[:int(getattr(self, "_undo_idx", 0))]}

    def _lv_fold_end(self, before) -> None:
        """After it: the commit's create + the steps after it → one step.
        An Epi line finished from a trace (user 2027-01-02): undo takes back
        the steps and the line and gives the trace back as it was before the
        finish (no question; the points then go one Ctrl+Z each); redo
        finishes it again. Other lines: undo asks, then takes back the steps
        and the line; redo puts them back."""
        draft = self.__dict__.pop("_lv_pre_draft", None)
        cmds = getattr(self, "_undo_cmds", None)
        if not cmds or before is None:
            return
        new = [c for c in cmds if id(c) not in before]
        if not new or "lv_create" not in new[0] \
                or any("lv_create" in c for c in new[1:]):
            return
        if len(new) < 2 and draft is None:
            return                              # one step already
        first, rest = new[0], new[1:]
        snap = first.get("lv_snap")

        def undo(first=first, rest=rest, snap=snap, draft=draft):
            if draft is None and snap is not None \
                    and not self._lv_undo_create_ask(snap):
                return False
            for c in reversed(rest):
                c["undo"]()
            if snap is not None:
                snap["_asked"] = True
            try:
                res = first["undo"]()
            finally:
                if snap is not None:
                    snap.pop("_asked", None)
            if draft is not None and res is not False:
                self._lv_restore_draft(draft)
            return res

        def redo(first=first, rest=rest, draft=draft):
            if draft is not None:
                d = getattr(self, "_draft", None)
                if d is not None and (
                        d.get("pane") != draft.get("pane")
                        or len(d.get("pts") or []) != len(draft["pts"])):
                    return False                # the trace was edited since
                self._draft = None
                self._draft_redo = []
            res = first["redo"]()
            for c in rest:
                c["redo"]()
            return res
        at = cmds.index(first)
        cmds[at:] = [{"undo": undo, "redo": redo,
                      "lv_create": first["lv_create"], "lv_snap": snap}]
        self._undo_idx = len(cmds)

    # ---------------- Epi: no double-click finish; the trace back on Ctrl+Z
    def _lv_epi_dbl_blocked(self, which) -> bool:
        """A plain double-click on the Epi long-axis trace pane does not finish
        the line (user 2027-01-02: a slip converged it) — right-click (or the
        point's 「Epi線確定」) does."""
        try:
            return bool(self._lv_at_ready()) and self._lv.get("pane") == which
        except Exception:                       # noqa: BLE001
            return False

    def _lv_draft_snap(self):
        """A copy of the Epi trace about to be finished (Ctrl+Z gives it
        back), or None (not the Epi long-axis trace)."""
        import copy
        try:
            if not self._lv_at_ready():
                return None
            d = getattr(self, "_draft", None)
            if not d or d.get("type") != "polyline" \
                    or d.get("pane") != self._lv.get("pane"):
                return None
            return copy.deepcopy(d)
        except Exception:                       # noqa: BLE001
            return None

    def _lv_restore_draft(self, draft) -> None:
        import copy
        d = copy.deepcopy(draft)
        self._draft = d
        self._draft_redo = []
        try:
            self._lv_at_fail_hide()
        except Exception:                       # noqa: BLE001
            pass
        self._redraw_meas(d["pane"])
        self._lv_after_create_undo()
        try:
            self._lv_at_note(t("Epi 線の確定を取り消しました（描きかけに戻しました）。"))
        except Exception:                       # noqa: BLE001
            pass

    def _lv_after_create_undo(self) -> None:
        """After a line went / came back: the plane's 心基部心筋点 markers and
        the step's guide follow (they were left hidden)."""
        try:
            self._lv_at_sync_btn()
        except Exception:                       # noqa: BLE001
            pass
