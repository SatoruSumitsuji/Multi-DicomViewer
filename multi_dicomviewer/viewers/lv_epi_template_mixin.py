"""Epi テンプレート (user 2026-12-23) — the first Epi line from the widest
points, for both CT viewers (Windows VTK / Mac pygfx).

「テンプレート」 (Epi row, MV-AoV method only): on every long-axis plane the
user clicks the point of the left and of the right wall FARTHEST from the long
axis. While template mode is on only the POINTS are shown (user 2026-12-24 —
no predicted Epi line yet): when both points of a plane are set the next plane
comes up; a point can be dragged, a click on a side that has its point moves
it there. SAX then builds the whole Epi border from the points and the template
(core.lv_epi_template; a wall not clicked is predicted) and goes on with the
usual SAX steps (HU＋スプライン補正 on entry, …). 「テンプレート」 again builds it
too and ends the mode (for hand edits before SAX); so does leaving the Epi
pass. The line is then an ordinary Epi trace.

The clicks ride on the viewers' Draw Point hooks (_seed_press / _seed_move /
_seed_release / _seed_dragging): this mixin comes FIRST in the class bases and
hands everything else on to CPRMixin.
"""
from __future__ import annotations

import time

import numpy as np

from multi_dicomviewer.i18n import t


class LVEpiTemplateMixin:
    _LV_TPL_COLOR = "#ffa500"
    _LV_TPL_HIT_PX = 12.0
    _LV_TPL_MOVE_MS = 40.0

    # ------------------------------------------------------------ state
    def _lv_tpl_state(self) -> dict:
        st = getattr(self, "_lv_tpl", None)
        if st is None:
            st = {"on": False, "clicks": {}, "series": None}
            self._lv_tpl = st
        return st

    def _lv_tpl_ok(self) -> bool:
        """The LV state template mode needs: the Epi long-axis trace (not SAX)
        of the MV-AoV method, before HU＋スプライン補正."""
        lv = getattr(self, "_lv", None)
        if lv is None or lv.get("phase") != "contour":
            return False
        if lv.get("pass") != "epi" or lv.get("sax") is not None:
            return False
        m = lv.get("model")
        if m is None or getattr(m, "epi_axis", None) is None:
            return False
        if getattr(m, "epi_hu_done", False):
            return False
        try:
            return bool(self._lv_mvaov_on())
        except Exception:                                # noqa: BLE001
            return False

    def _lv_tpl_on(self) -> bool:
        """Template mode on (and still valid — it ends by itself when the LV
        state moved on: SAX, HU＋スプライン補正, another pass, Exit)."""
        st = self._lv_tpl_state()
        if not st["on"]:
            return False
        if not self._lv_tpl_ok():
            self._lv_tpl_commit(quiet=True)
            return False
        return True

    def _lv_tpl_commit(self, quiet: bool = False) -> bool:
        """Template mode ends; the Epi border is built from the points (they
        were shown alone). Called by SAX (both viewers' _lv_toggle_sax),
        「テンプレート」 again, and when the LV state moved on (another pass).
        True when a border was built."""
        st = self._lv_tpl_state()
        if not st["on"]:
            return False
        lv = getattr(self, "_lv", None)
        build = bool(lv is not None and st["clicks"]
                     and st.get("model") is lv.get("model")
                     and (st.get("dirty") or not lv["model"].epi_planes))
        self._lv_tpl_end(quiet=True)
        built = False
        if build:
            try:
                built = bool(self._lv_tpl_apply())
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
            if built:
                st["dirty"] = False
        if not quiet:
            self._lv_tpl_note(t(
                "テンプレートを終了しました。必要な所を手直ししてから "
                "HU＋スプライン補正に進んでください。") if built else
                t("テンプレートを終了しました。"))
        return built

    # ------------------------------------------------------------ button
    def _lv_tpl_make_btn(self):
        from multi_dicomviewer.ui.study_browser import FitButton
        b = FitButton(t("テンプレート"))
        b.setCheckable(True)
        b.setHelpToolTip(t(
            "Epi の最初の線をテンプレートから作ります（MV-AoV 方式）。各長軸断面で、"
            "左右それぞれ「中心線から最も離れた Epi の点」をクリックします（6 断面なら"
            "12 点）。この間は点だけを表示し、1 断面の左右がそろうと次の断面に進みます。"
            "点はドラッグで動かせます。そろったら SAX を押すと、点とテンプレートから"
            "Epi 線を作ってこれまでの SAX 手順に進みます（もう一度押すと線を作って終了）。"))
        b.clicked.connect(self._lv_tpl_toggle)
        return b

    def _lv_tpl_sync_btn(self) -> None:
        b = getattr(self, "_lv_tpl_btn", None)
        if b is None:
            return
        on = self._lv_tpl_state()["on"]
        if on and not self._lv_tpl_ok():
            # the LV state moved on (another pass, Exit, Load …): the points
            # become the Epi border (when they still belong to this model)
            self._lv_tpl_commit(quiet=True)      # (syncs the button again)
            return
        try:
            ok = (getattr(self, "_lv", None) is not None
                  and self._lv_mvaov_on()
                  and getattr(self, "_lv_apex", None) is not None)
        except Exception:                                # noqa: BLE001
            ok = False
        b.setEnabled(bool(ok or on))
        if b.isChecked() != on:
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)
        b.setStyleSheet(
            "QPushButton{background:#ffa500;color:black;}" if on
            else getattr(self, "_BTN_DIS", ""))

    def _lv_tpl_toggle(self, *_a) -> None:
        from PyQt6.QtWidgets import QMessageBox
        st = self._lv_tpl_state()
        if st["on"]:
            self._lv_tpl_commit()
            return
        title = t("テンプレート")
        lv = getattr(self, "_lv", None)
        try:
            mv_ok = bool(self._lv_mvaov_on())
        except Exception:                                # noqa: BLE001
            mv_ok = False
        if (lv is None or not mv_ok
                or getattr(self, "_lv_apex", None) is None):
            QMessageBox.information(self.window(), title, t(
                "テンプレートは MV-AoV 方式で使います。先に MV-AoV 点と Apex を"
                "設定し、Epi を選んでください。"))
            self._lv_tpl_sync_btn()
            return
        if lv.get("sax") is not None:
            QMessageBox.information(self.window(), title, t(
                "SAX 表示を終了してから使ってください。"))
            self._lv_tpl_sync_btn()
            return
        if lv.get("pass") != "epi":
            try:
                self._lv_select_pass("epi")
            except Exception:                            # noqa: BLE001
                pass
            lv = self._lv
        has = False
        try:
            has = bool(self._lv_pass_has_border("epi"))
        except Exception:                                # noqa: BLE001
            pass
        # the points belong to one Epi: another model (Load, Clear, a new
        # LV session) or no Epi left → start from none
        if st.get("model") is not lv.get("model") or not has:
            st["clicks"] = {}
            st["sig"] = None
        # In template mode only the points are shown: an Epi border there is
        # taken away (SAX / 「テンプレート」 again build it from the points).
        if has:
            q = None
            if not st["clicks"]:
                q = t("今の Epi 線をテンプレートで作る線に置き換えますか？"
                      "（今の Epi 線は消えます）")
            elif getattr(lv.get("model"), "epi_hu_done", False):
                q = t("HU＋スプライン補正済みの Epi 線を、テンプレートの点から"
                      "作り直しますか？（補正と手直しは消えます）")
            elif st.get("sig") != self._lv_tpl_sig():
                q = t("Epi 線はテンプレートの後に手直しされています。テンプレートに"
                      "戻ると手直しは消えます（点から作り直します）。続けますか？")
            if q is not None and QMessageBox.question(
                    self.window(), title, q) != QMessageBox.StandardButton.Yes:
                self._lv_tpl_sync_btn()
                return
            self._lv_tpl_clear_epi()
            st["dirty"] = bool(st["clicks"])
        # the Epi pass drawn (axis from the common apex, contour on)
        try:
            if not (lv.get("phase") == "contour"
                    and lv["model"].epi_axis is not None):
                self._lv_epi_draw(ask=False)
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
        lv = getattr(self, "_lv", None)
        if lv is None or lv.get("phase") != "contour" \
                or lv["model"].epi_axis is None:
            self._lv_tpl_sync_btn()
            return
        st["on"] = True
        st["model"] = lv["model"]
        if not self._lv_tpl_ok():
            st["on"] = False
            self._lv_tpl_sync_btn()
            return
        # a leftover draft would be captured over the template line
        self._draft = None
        if not st["clicks"]:
            lv["plane_idx"] = 0
            self._lv_show_plane()
        self._lv_tpl_markers()
        self._lv_tpl_sync_btn()
        self._lv_tpl_prompt()

    def _lv_tpl_clear_epi(self) -> None:
        """The Epi long-axis borders removed (replaced by the template's)."""
        lv = self._lv
        m = lv["model"]
        m.epi_planes.clear()
        m.epi_contours.clear()
        m.epi = None
        m.epi_sax_levels = None
        m.epi_sax_extra = []
        m.epi_hu_done = False
        self._lv_dirty = True
        for fn in ("_lv_invalidate_volume", "_lv_reset_undo"):
            try:
                getattr(self, fn)()
            except Exception:                            # noqa: BLE001
                pass
        self._lv_rebuild_measures()
        self._redraw_meas(lv["pane"])

    def _lv_tpl_sig(self):
        """A fingerprint of the Epi long-axis borders (did a hand edit
        follow the template?)."""
        lv = getattr(self, "_lv", None)
        if lv is None:
            return None
        pl = lv["model"].epi_planes
        return tuple((round(float(k), 3),
                      tuple(np.round(np.asarray(v, float).ravel(), 2)))
                     for k, v in sorted(pl.items()))

    def _lv_tpl_end(self, quiet: bool = False) -> None:
        st = self._lv_tpl_state()
        st["on"] = False
        self._lv_tpl_drag = None
        self._lv_tpl_markers()                   # (removes them)
        self._lv_tpl_sync_btn()
        if not quiet:
            try:
                self._lv_tpl_note(t(
                    "テンプレートを終了しました。必要な所を手直ししてから "
                    "HU＋スプライン補正に進んでください。"))
            except Exception:                            # noqa: BLE001
                pass

    def _lv_tpl_note(self, text) -> None:
        """Guidance on the status line (no dialog: it follows every click)."""
        try:
            self.window().statusBar().showMessage(text, 20000)
        except Exception:                                # noqa: BLE001
            pass

    def _lv_tpl_prompt(self) -> None:
        lv = getattr(self, "_lv", None)
        if lv is None:
            return
        n = len(lv["model"].plane_angles())
        done = sum(1 for i in range(n)
                   if (i, 1) in self._lv_tpl_state()["clicks"]
                   and (i, -1) in self._lv_tpl_state()["clicks"])
        try:
            if done >= n:
                self._lv_tpl_note(t(
                    "テンプレート：全 {n} 断面の点がそろいました。点はドラッグで直せます。"
                    "SAX を押すと Epi 線を作って SAX に進みます。", n=n))
            else:
                self._lv_tpl_note(t(
                    "テンプレート：断面 {i}/{n} — 左右それぞれ、中心線から最も離れた "
                    "Epi の点をクリック（ドラッグで調整）。", i=lv["plane_idx"] + 1,
                    n=n))
        except Exception:                                # noqa: BLE001
            pass

    # ------------------------------------------------------------ geometry
    def _lv_tpl_frame(self):
        """(apex, axis LVAxis, MV-AoV point, L) of the Epi pass, or None."""
        lv = self._lv
        m = lv["model"]
        ax = m.epi_axis
        try:
            point = np.asarray(self._lv_mvaov_point(), float).reshape(3)
        except Exception:                                # noqa: BLE001
            return None
        apex = np.asarray(m.epi_apex if m.epi_apex is not None else ax.apex,
                          float).reshape(3)
        L = float((point - ax.apex) @ ax.axis)
        if L <= 10.0:
            return None
        return apex, ax, point, L

    def _lv_tpl_world(self, which, sx, sy):
        wx, wy = self._disp_to_world(which, sx, sy)
        return np.asarray(self._out_to_world3d(which, wx, wy), float)

    def _lv_tpl_point3d(self, idx, side, along, rad):
        fr = self._lv_tpl_frame()
        if fr is None:
            return None
        _apex, ax, _p, _L = fr
        phi = self._lv["model"].plane_angles()[idx]
        return (np.asarray(ax.apex, float) + along * np.asarray(ax.axis, float)
                + side * rad * np.asarray(ax.meridian_dir(phi), float))

    def _lv_tpl_measure(self, which, P, idx):
        """(along, signed radial) of world *P* on plane *idx*."""
        fr = self._lv_tpl_frame()
        if fr is None:
            return None
        _apex, ax, _p, _L = fr
        phi = self._lv["model"].plane_angles()[idx]
        d = P - np.asarray(ax.apex, float)
        return (float(d @ np.asarray(ax.axis, float)),
                float(d @ np.asarray(ax.meridian_dir(phi), float)))

    # ------------------------------------------------------------ build
    def _lv_tpl_apply(self) -> bool:
        """Rebuild the whole Epi border from the clicks; show it."""
        from multi_dicomviewer.core import lv_epi_template as et
        lv = self._lv
        st = self._lv_tpl_state()
        fr = self._lv_tpl_frame()
        if fr is None or not st["clicks"]:
            return False
        apex, ax, point, L = fr
        m = lv["model"]
        try:
            ref = self._lv_head_radial(ax.axis)
        except Exception:                                # noqa: BLE001
            ref = None
        planes = et.build_planes(apex, ax.axis, ax.radial0, point,
                                 m.plane_angles(), st["clicks"], ref_dir=ref)
        if not planes:
            if et.load_template() is None:
                self._lv_tpl_note(t("テンプレートのファイルが見つかりません。"))
            return False
        m.epi_planes.clear()
        m.epi_contours.clear()
        for phi, poly in planes.items():
            m.set_long_axis_contour(phi, poly, which="epi")
        m.epi_tent = True
        m.epi = None
        m.epi_sax_levels = None
        m.epi_sax_extra = []
        m.epi_hu_done = False
        st["model"] = m
        # their terminals are final: no MV-plane extension on a plane step
        lv.setdefault("base_snapped", set()).update(
            ("epi", round(float(phi), 4)) for phi in planes)
        self._lv_dirty = True
        try:
            self._lv_invalidate_volume()
        except Exception:                                # noqa: BLE001
            pass
        # the old Ctrl+Z steps refer to borders that are gone
        try:
            self._lv_reset_undo()
        except Exception:                                # noqa: BLE001
            pass
        self._lv_rebuild_measures()
        self._lv_tpl_markers(redraw=False)
        self._redraw_meas(lv["pane"])
        if hasattr(self, "_redraw_all_lv"):
            try:
                self._redraw_all_lv()
            except Exception:                            # noqa: BLE001
                pass
        try:
            self._lv_sync_buttons()
        except Exception:                                # noqa: BLE001
            pass
        st["sig"] = self._lv_tpl_sig()
        return True

    def _lv_tpl_plane_changed(self) -> None:
        """Called at the end of the viewers' _lv_show_plane (◀ ▶, the
        auto-advance): this plane's markers, on the new plane frame."""
        st = getattr(self, "_lv_tpl", None)
        if st is None:
            return
        try:
            pane = (getattr(self, "_lv", None) or {}).get("pane")
            if st["on"] or any(mm.get("_lv_tpl") is not None
                               for mm in self._measures.get(pane, [])):
                if self._lv_tpl_on():            # (ends itself if stale)
                    self._lv_tpl_markers()
        except Exception:                                # noqa: BLE001
            pass

    def _lv_tpl_markers(self, redraw: bool = True) -> None:
        """The clicked points as markers on the long-axis pane (this plane's
        only); none when template mode is off."""
        lv = getattr(self, "_lv", None)
        if lv is None:
            return
        pane = lv.get("pane")
        if pane not in getattr(self, "_measures", {}):
            return
        self._measures[pane] = [mm for mm in self._measures[pane]
                                if mm.get("_lv_tpl") is None]
        st = self._lv_tpl_state()
        if st["on"]:
            cur = lv.get("plane_idx", 0)
            for (idx, side), (along, rad) in st["clicks"].items():
                P = self._lv_tpl_point3d(idx, side, along, rad)
                if P is None:
                    continue
                self._meas_seq = getattr(self, "_meas_seq", 0) + 1
                self._measures[pane].append({
                    "id": self._meas_seq, "type": "point",
                    "pts": [self._world3d_to_out(pane, P)],
                    "pts3d": [tuple(map(float, P))],
                    "color": self._LV_TPL_COLOR, "_lv_tpl": (idx, side),
                    "hidden": idx != cur})
        if redraw:
            self._redraw_meas(pane)

    def _lv_tpl_next_plane(self) -> None:
        """Both points of this plane set → the next plane still missing one
        (none left → stay; the completion note)."""
        lv = self._lv
        st = self._lv_tpl_state()
        n = len(lv["model"].plane_angles())
        cur = lv["plane_idx"] % n
        for k in range(1, n + 1):
            i = (cur + k) % n
            if (i, 1) not in st["clicks"] or (i, -1) not in st["clicks"]:
                if i != cur:
                    lv["plane_idx"] = i
                    self._lv_show_plane()
                    self._lv_rebuild_measures()
                    self._lv_tpl_markers()
                break
        self._lv_tpl_prompt()

    # ------------------------------------------------- the click hooks
    def _seed_press(self, which, sx, sy) -> bool:
        if not self._lv_tpl_on() or which != self._lv.get("pane"):
            return super()._seed_press(which, sx, sy)
        st = self._lv_tpl_state()
        lv = self._lv
        idx = lv["plane_idx"] % len(lv["model"].plane_angles())
        self._lv_tpl_drag = {"key": None, "new": False, "t": 0.0}
        fr = self._lv_tpl_frame()
        if fr is None:
            return True
        _apex, _ax, _p, L = fr
        try:
            P = self._lv_tpl_world(which, sx, sy)
            P2 = self._lv_tpl_world(which, sx + self._LV_TPL_HIT_PX, sy)
        except Exception:                                # noqa: BLE001
            return True
        tol = float(np.linalg.norm(P2 - P))
        hit = None
        for side in (1, -1):
            c = st["clicks"].get((idx, side))
            if c is None:
                continue
            Q = self._lv_tpl_point3d(idx, side, *c)
            if Q is not None and float(np.linalg.norm(Q - P)) <= tol:
                hit = (idx, side)
        if hit is None:
            meas = self._lv_tpl_measure(which, P, idx)
            if meas is None:
                return True
            along, s = meas
            if not (0.05 * L < along < L):
                self._lv_tpl_note(t(
                    "テンプレート：Apex と MV-AoV 点の間の Epi の点をクリックしてください。"))
                return True
            side = 1 if s >= 0 else -1
            hit = (idx, side)
            new = hit not in st["clicks"]
            self._lv_tpl_set(hit, along, abs(s), L)
            self._lv_tpl_drag = {"key": hit, "new": new, "t": 0.0}
            self._lv_tpl_markers()
            return True
        self._lv_tpl_drag = {"key": hit, "new": False, "t": 0.0}
        return True

    def _lv_tpl_set(self, key, along, rad, L) -> None:
        from multi_dicomviewer.core import lv_epi_template as et
        along = min(max(float(along), et.U_MIN * L), et.U_MAX * L)
        st = self._lv_tpl_state()
        st["clicks"][key] = (along, max(float(rad), et.R_MIN_MM))
        st["dirty"] = True

    def _seed_dragging(self) -> bool:
        if getattr(self, "_lv_tpl_drag", None) is not None:
            return True
        return super()._seed_dragging()

    def _seed_picking(self) -> bool:
        if getattr(self, "_lv_tpl_drag", None) is not None:
            return False
        return super()._seed_picking()

    def _seed_move(self, which, sx, sy) -> None:
        dr = getattr(self, "_lv_tpl_drag", None)
        if dr is None:
            return super()._seed_move(which, sx, sy)
        key = dr.get("key")
        if key is None or not self._lv_tpl_on() \
                or which != self._lv.get("pane"):
            return None
        fr = self._lv_tpl_frame()
        if fr is None:
            return None
        try:
            P = self._lv_tpl_world(which, sx, sy)
        except Exception:                                # noqa: BLE001
            return None
        meas = self._lv_tpl_measure(which, P, key[0])
        if meas is None:
            return None
        along, s = meas
        self._lv_tpl_set(key, along, s * key[1], fr[3])
        now = time.monotonic() * 1000.0
        if now - dr.get("t", 0.0) >= self._LV_TPL_MOVE_MS:
            dr["t"] = now
            self._lv_tpl_markers()
        return None

    def _seed_release(self, *a) -> None:
        dr = getattr(self, "_lv_tpl_drag", None)
        if dr is None:
            return super()._seed_release(*a)
        self._lv_tpl_drag = None
        if dr.get("key") is None or not self._lv_tpl_on():
            return None
        self._lv_tpl_markers()
        idx = dr["key"][0]
        st = self._lv_tpl_state()
        if dr.get("new") and (idx, 1) in st["clicks"] \
                and (idx, -1) in st["clicks"]:
            self._lv_tpl_next_plane()
        else:
            self._lv_tpl_prompt()
        return None
