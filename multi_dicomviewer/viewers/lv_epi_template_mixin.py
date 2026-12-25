"""Epi テンプレート (user 2026-12-23 / 2026-12-24) — the first Epi line of
each long-axis plane from its two widest points, for both CT viewers (Windows
VTK / Mac pygfx).

「テンプレート」 (Epi row, MV-AoV method only), plane by plane:
1. on a plane with no Epi line the user clicks the point of the left and of
   the right wall FARTHEST from the long axis (only the points are shown; a
   point can be dragged, a click on a side that has its point moves it);
2. 「テンプレート」 → THIS plane's Epi candidate line from its two points and
   the template (core.lv_epi_template.plane_border), shown with its HU補正
   band. The line keeps the template's shape, and its EDIT points are only
   the two clicked points (user 2026-12-24: the points on every guide level
   made it hard to correct) — the line's other vertices have no handles;
3. corrections: a click on the plane adds an edit point there (it can be
   dragged on at once) and the line passes through it: the stretches of that
   wall next to an added point are the plain spline through the points (as
   without the template), the others keep the template shape; an edit point
   drags (a widest point re-places its whole template wall). Ctrl+Z / redo step through the
   edits (each line state remembers its edit points, so the handles follow);
4. ▶ / F (◀ / A) → the next plane; again 1–3;
5. SAX (both viewers' _lv_toggle_sax) ends the mode and goes on with the usual
   SAX steps (HU＋スプライン補正 on entry, …). 「テンプレート」 on a plane
   that has its line ends the mode too; so does leaving the Epi pass. A plane
   left with its two points but no line gets its line then.

When the mode ends the lines are ordinary Epi traces (every vertex a
handle: the guide levels and the edit points).

Every plane's line uses only that plane's two points (a clicked wall keeps its
own widest point), so building plane by plane gives the same lines as building
them all at once.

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
            # fp: {line fingerprint: (plane index, edit points)} — which
            # template line state has which edit points (undo / redo safe)
            st = {"on": False, "clicks": {}, "model": None, "fp": {}}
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

    def _lv_tpl_nplanes(self) -> int:
        return len(self._lv["model"].plane_angles())

    def _lv_tpl_cur(self) -> int:
        return self._lv["plane_idx"] % self._lv_tpl_nplanes()

    def _lv_tpl_border(self, idx):
        """Plane *idx*'s Epi border (N,3) from the model, or None."""
        m = self._lv["model"]
        phi = float(m.plane_angles()[idx]) % 360.0
        for k, v in m.epi_planes.items():
            d = abs(((float(k) - phi) + 180.0) % 360.0 - 180.0)
            arr = np.asarray(v, float).reshape(-1, 3)
            if d < 1e-3 and len(arr) >= 2:
                return arr
        return None

    def _lv_tpl_has_line(self, idx) -> bool:
        """Plane *idx* has an Epi border."""
        return self._lv_tpl_border(idx) is not None

    @staticmethod
    def _lv_tpl_fp(arr) -> bytes:
        return np.round(np.asarray(arr, float).reshape(-1, 3), 3).tobytes()

    def _lv_tpl_both(self, idx) -> bool:
        ck = self._lv_tpl_state()["clicks"]
        return (idx, 1) in ck and (idx, -1) in ck

    # ------------------------------------------------------------ button
    def _lv_tpl_make_btn(self):
        from multi_dicomviewer.ui.study_browser import FitButton
        b = FitButton(t("テンプレート"))
        b.setCheckable(True)
        b.setHelpToolTip(t(
            "Epi の候補線を断面ごとにテンプレートから作ります（MV-AoV 方式）。"
            "押してから、Epi 線のない断面で左右それぞれ「中心線から最も離れた Epi の点」"
            "をクリックし、もう一度押すとその断面の候補線（HU補正範囲つき）ができます。"
            "候補線はテンプレートの形のままで、動かせる点は最初の 2 点だけです。"
            "必要な所をクリックすると点が加わり、線はその点を通るように変わります。"
            "点はドラッグで動かせます。▶ か F で次の断面へ。全断面できたら SAX に進みます。"))
        b.clicked.connect(self._lv_tpl_toggle)
        return b

    def _lv_tpl_sync_btn(self) -> None:
        at = getattr(self, "_lv_at_sync_btn", None)     # Epi AutoTrack too
        if at is not None:
            try:
                at()
            except Exception:                            # noqa: BLE001
                pass
        b = getattr(self, "_lv_tpl_btn", None)
        if b is None:
            return
        on = self._lv_tpl_state()["on"]
        if on and not self._lv_tpl_ok():
            # the LV state moved on (another pass, Exit, Load …)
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
            if not self._lv_tpl_on():
                return
            idx = self._lv_tpl_cur()
            if self._lv_tpl_has_line(idx):
                self._lv_tpl_commit()            # this plane done → end
            elif self._lv_tpl_both(idx):
                self._lv_tpl_build_plane(idx)    # → the candidate line
                self._lv_tpl_sync_btn()
                self._lv_tpl_prompt()
            else:
                self._lv_tpl_sync_btn()
                self._lv_tpl_note(t(
                    "テンプレート：先にこの断面の左右 2 点をクリックしてください。"))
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
        if getattr(lv.get("model"), "epi_hu_done", False):
            QMessageBox.information(self.window(), title, t(
                "HU＋スプライン補正の後はテンプレートは使えません。"))
            self._lv_tpl_sync_btn()
            return
        if lv.get("pass") != "epi":
            try:
                self._lv_select_pass("epi")
            except Exception:                            # noqa: BLE001
                pass
            lv = self._lv
        # the points belong to one model (Load, Clear, a new LV session →
        # start from none)
        if st.get("model") is not lv.get("model"):
            st["clicks"] = {}
        # lines of an earlier template session are ordinary traces now
        st["fp"] = {}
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
        # a leftover draft would be captured as this plane's line
        self._draft = None
        # start on a plane that still needs its line
        n = self._lv_tpl_nplanes()
        cur = self._lv_tpl_cur()
        if self._lv_tpl_has_line(cur):
            for k in range(n):
                i = (cur + k) % n
                if not self._lv_tpl_has_line(i):
                    lv["plane_idx"] = i
                    self._lv_show_plane()
                    break
        self._lv_tpl_markers()
        self._lv_tpl_sync_btn()
        self._lv_tpl_prompt()

    def _lv_tpl_commit(self, quiet: bool = False) -> int:
        """Template mode ends. A plane left with both points but no line gets
        its line now (as 「テンプレート」 there would). Called by SAX (both
        viewers' _lv_toggle_sax), 「テンプレート」 on a plane with its line,
        and when the LV state moved on. Returns the planes built."""
        st = self._lv_tpl_state()
        if not st["on"]:
            return 0
        lv = getattr(self, "_lv", None)
        todo = []
        if lv is not None and st.get("model") is lv.get("model") \
                and lv["model"].epi_axis is not None:
            todo = [i for i in range(self._lv_tpl_nplanes())
                    if self._lv_tpl_both(i) and not self._lv_tpl_has_line(i)]
        self._lv_tpl_end()
        built = 0
        for i in todo:
            try:
                built += bool(self._lv_tpl_build_plane(i))
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
        if not quiet:
            self._lv_tpl_note(t("テンプレートを終了しました。"))
        return built

    def _lv_tpl_end(self) -> None:
        """Mode off: the template lines become ordinary Epi traces (all their
        vertices handles again)."""
        st = self._lv_tpl_state()
        st["on"] = False
        st["fp"] = {}
        self._lv_tpl_drag = None
        self._lv_tpl_markers()                   # (removes them; redraws)
        self._lv_tpl_sync_btn()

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
        n = self._lv_tpl_nplanes()
        idx = self._lv_tpl_cur()
        try:
            if self._lv_tpl_has_line(idx):
                if all(self._lv_tpl_has_line(i) for i in range(n)):
                    self._lv_tpl_note(t(
                        "テンプレート：全 {n} 断面に Epi 候補線があります。修正が"
                        "済んだら SAX に進んでください。", n=n))
                else:
                    self._lv_tpl_note(t(
                        "テンプレート：断面 {i}/{n} — 候補線を修正します（必要な所を"
                        "クリックで点を追加、点はドラッグ）。▶ か F で次の断面へ。",
                        i=idx + 1, n=n))
            elif self._lv_tpl_both(idx):
                self._lv_tpl_note(t(
                    "テンプレート：断面 {i}/{n} — 左右の点がそろいました。"
                    "「テンプレート」を押すと候補線を作ります（点はドラッグで調整）。",
                    i=idx + 1, n=n))
            else:
                self._lv_tpl_note(t(
                    "テンプレート：断面 {i}/{n} — 左右それぞれ、中心線から最も離れた "
                    "Epi の点をクリックし、「テンプレート」で候補線を作ります。",
                    i=idx + 1, n=n))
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
        L = float((point - apex) @ ax.axis)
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
        apex, ax, _p, _L = fr
        phi = self._lv["model"].plane_angles()[idx]
        return (apex + along * np.asarray(ax.axis, float)
                + side * rad * np.asarray(ax.meridian_dir(phi), float))

    def _lv_tpl_measure(self, which, P, idx):
        """(along, signed radial) of world *P* on plane *idx*."""
        fr = self._lv_tpl_frame()
        if fr is None:
            return None
        apex, ax, _p, _L = fr
        phi = self._lv["model"].plane_angles()[idx]
        d = np.asarray(P, float) - apex
        return (float(d @ np.asarray(ax.axis, float)),
                float(d @ np.asarray(ax.meridian_dir(phi), float)))

    # ------------------------------------------------------------ build
    def _lv_tpl_poly(self, idx, ed):
        """Plane *idx*'s template line (N,3) for edit points *ed*
        ({"ck": {side: (along, rad)}, "ex": [(side, along, rad)]}), or None."""
        from multi_dicomviewer.core import lv_epi_template as et
        fr = self._lv_tpl_frame()
        if fr is None:
            return None
        apex, ax, point, _L = fr
        try:
            ref = self._lv_head_radial(ax.axis)
        except Exception:                                # noqa: BLE001
            ref = None
        phi = float(self._lv["model"].plane_angles()[idx])
        return et.plane_border(apex, ax.axis, ax.radial0, point, phi,
                               dict(ed["ck"]), list(ed["ex"]), ref_dir=ref)

    def _lv_tpl_remember(self, idx, ed) -> None:
        """Plane *idx*'s line as it is in the model now has edit points *ed*."""
        arr = self._lv_tpl_border(idx)
        if arr is not None:
            self._lv_tpl_state()["fp"][self._lv_tpl_fp(arr)] = (
                idx, {"ck": dict(ed["ck"]), "ex": list(ed["ex"])})

    def _lv_tpl_edits(self, idx):
        """Edit points of plane *idx*'s line while it is a template line
        (template mode on and the line is one this mode made — after Ctrl+Z
        too), else None."""
        st = getattr(self, "_lv_tpl", None)
        if st is None or not st["on"] or not st["fp"]:
            return None
        lv = getattr(self, "_lv", None)
        if lv is None or st.get("model") is not lv.get("model"):
            return None
        arr = self._lv_tpl_border(idx)
        if arr is None:
            return None
        hit = st["fp"].get(self._lv_tpl_fp(arr))
        if hit is None or hit[0] != idx:
            return None
        return {"ck": dict(hit[1]["ck"]), "ex": list(hit[1]["ex"])}

    def _lv_tpl_line_of(self, m):
        """The plane index when measure *m* is a template line, else None."""
        st = getattr(self, "_lv_tpl", None)
        if st is None or not st["on"] or not st["fp"]:
            return None
        tag = m.get("_lv")
        if tag is None or tag[1] != "epi":
            return None
        try:
            idx = int(tag[0]) % self._lv_tpl_nplanes()
            return idx if self._lv_tpl_edits(idx) is not None else None
        except Exception:                                # noqa: BLE001
            return None

    def _lv_tpl_locked(self, m) -> bool:
        """The viewers' _pick_handle: a template line's vertices are not
        grabbed (its edit points are this mixin's)."""
        return self._lv_tpl_line_of(m) is not None

    def _lv_tpl_anchor_pts(self, idx, ed):
        """[(ref, world point)] of the edit points; ref ("ck", side) /
        ("ex", i)."""
        out = []
        for side in (1, -1):
            c = ed["ck"].get(side)
            if c is not None:
                P = self._lv_tpl_point3d(idx, side, *c)
                if P is not None:
                    out.append((("ck", side), P))
        for i, (side, a, r) in enumerate(ed["ex"]):
            P = self._lv_tpl_point3d(idx, side, a, r)
            if P is not None:
                out.append((("ex", i), P))
        return out

    def _lv_tpl_handles(self, m):
        """The viewers' _handles: a template line shows only its edit points
        (the drag's points while one is dragged); None = the usual handles."""
        idx = self._lv_tpl_line_of(m)
        if idx is None:
            return None
        dr = getattr(self, "_lv_tpl_drag", None)
        ed = (dr["ed"] if dr is not None and dr.get("idx") == idx
              and dr.get("ed") is not None else self._lv_tpl_edits(idx))
        pane = self._lv.get("pane")
        try:
            return [self._world3d_to_out(pane, P)
                    for _r, P in self._lv_tpl_anchor_pts(idx, ed)]
        except Exception:                                # noqa: BLE001
            return None

    def _lv_tpl_build_plane(self, idx) -> bool:
        """Plane *idx*'s Epi candidate line from its two points (they become
        its first edit points)."""
        from multi_dicomviewer.core import lv_epi_template as et
        lv = self._lv
        st = self._lv_tpl_state()
        fr = self._lv_tpl_frame()
        if fr is None or not self._lv_tpl_both(idx):
            return False
        m = lv["model"]
        angs = m.plane_angles()
        ck = {k: st["clicks"][k] for k in ((idx, 1), (idx, -1))}
        ed = {"ck": {1: ck[(idx, 1)], -1: ck[(idx, -1)]}, "ex": []}
        phi = float(angs[idx])
        poly = self._lv_tpl_poly(idx, ed)
        if poly is None:
            if et.load_template() is None:
                self._lv_tpl_note(t("テンプレートのファイルが見つかりません。"))
            return False
        m.set_long_axis_contour(phi, poly, which="epi")
        self._lv_tpl_remember(idx, ed)
        m.epi_tent = True
        m.epi = None
        m.epi_sax_levels = None
        m.epi_sax_extra = []
        m.epi_hu_done = False
        for k in ck:
            st["clicks"].pop(k, None)
        # its terminals are final: no MV-plane extension on a plane step
        lv.setdefault("base_snapped", set()).add(("epi", round(phi, 4)))
        self._lv_dirty = True
        try:
            self._lv_invalidate_volume()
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
        return True

    def _lv_tpl_plane_changed(self) -> None:
        """Called at the end of the viewers' _lv_show_plane (◀ ▶ / A F): this
        plane's markers, on the new plane frame, and its guidance."""
        at = getattr(self, "_lv_at_ref_markers", None)  # Epi 基部端 / 極限
        if at is not None:
            try:
                at()
            except Exception:                            # noqa: BLE001
                pass
        st = getattr(self, "_lv_tpl", None)
        if st is None:
            return
        try:
            pane = (getattr(self, "_lv", None) or {}).get("pane")
            if st["on"] or any(mm.get("_lv_tpl") is not None
                               for mm in self._measures.get(pane, [])):
                if self._lv_tpl_on():            # (ends itself if stale)
                    self._lv_tpl_markers()
                    self._lv_tpl_prompt()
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
            cur = self._lv_tpl_cur()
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

    # ------------------------------------------------ a point on the line
    def _lv_tpl_line_measure(self, pane, idx):
        """(mi, measure) of plane *idx*'s Epi border on *pane*, or (None, None)."""
        for mi, mm in enumerate(self._measures.get(pane, [])):
            if mm.get("_lv") == (idx, "epi") and len(mm.get("pts3d", [])) >= 2:
                return mi, mm
        return None, None

    def _lv_tpl_insert_at(self, pts3d, P, idx) -> int:
        """Where a new point *P* goes in plane *idx*'s border: between the two
        neighbours of its own wall that bracket its level (the tent runs
        point → wall → apex → wall → point), else the nearest segment."""
        arr = np.asarray(pts3d, float).reshape(-1, 3)
        ms = [self._lv_tpl_measure(None, q, idx) for q in arr]
        a_p, s_p = self._lv_tpl_measure(None, P, idx)
        best, best_d = None, float("inf")
        for i in range(len(arr) - 1):
            (a0, s0), (a1, s1) = ms[i], ms[i + 1]
            if not (min(a0, a1) - 1e-6 <= a_p <= max(a0, a1) + 1e-6):
                continue
            if (s0 + s1) * s_p < 0:              # the other wall
                continue
            d = self._lv_tpl_seg_dist(P, arr[i], arr[i + 1])
            if d < best_d:
                best, best_d = i, d
        if best is None:
            for i in range(len(arr) - 1):
                d = self._lv_tpl_seg_dist(P, arr[i], arr[i + 1])
                if d < best_d:
                    best, best_d = i, d
        return int(best) + 1

    @staticmethod
    def _lv_tpl_seg_dist(P, A, B) -> float:
        ab = B - A
        den = float(ab @ ab)
        u = 0.0 if den <= 0 else min(max(float((P - A) @ ab) / den, 0.0), 1.0)
        return float(np.linalg.norm(P - (A + u * ab)))

    def _lv_tpl_line_press(self, which, sx, sy, idx) -> bool:
        """A press on a plane that has its line: on a point of the line (or
        the apex) → not ours (the usual drag); elsewhere between the apex and
        the MV-AoV point → a new point of the line there. Returns False so the
        usual press goes on (it grabs the new point: click-and-drag)."""
        mi, mm = self._lv_tpl_line_measure(which, idx)
        fr = self._lv_tpl_frame()
        if mm is None or fr is None:
            return False
        _apex, _ax, _p, L = fr
        try:
            P = self._lv_tpl_world(which, sx, sy)
            P2 = self._lv_tpl_world(which, sx + self._LV_TPL_HIT_PX, sy)
        except Exception:                                # noqa: BLE001
            return False
        tol = float(np.linalg.norm(P2 - P))
        pts3d = [np.asarray(q, float) for q in mm["pts3d"]]
        if min(float(np.linalg.norm(q - P)) for q in pts3d) <= tol:
            return False                         # a point of the line: drag
        try:
            ap = np.asarray(self._lv["model"].epi_apex, float).reshape(3)
            if float(np.linalg.norm(ap - P)) <= max(
                    tol, float(self._lv_apex_range_mm(which))):
                return False                     # the apex marker
        except Exception:                                # noqa: BLE001
            pass
        along, _s = self._lv_tpl_measure(which, P, idx)
        if not (0.0 < along < L):
            self._lv_tpl_note(t(
                "テンプレート：Apex と MV-AoV 点の間の Epi の点をクリックしてください。"))
            return True
        before = None
        try:
            before = self._lv_border_snap(which, mi)
        except Exception:                                # noqa: BLE001
            pass
        k = self._lv_tpl_insert_at(pts3d, P, idx)
        mm["pts3d"] = list(mm["pts3d"])
        mm["pts3d"].insert(k, P.copy())
        mm["pts"] = [self._world3d_to_out(which, q) for q in mm["pts3d"]]
        try:
            self._lv_live_recapture(which, mm)
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
        try:
            self._lv_record_border_or_spline(before, which, mi)
        except Exception:                                # noqa: BLE001
            pass
        self._lv_dirty = True
        self._redraw_meas(which)
        return False

    # ------------------------------------------ the template line's points
    def _lv_tpl_show_line(self, which, idx, ed, commit: bool) -> bool:
        """Plane *idx*'s line on *which* from edit points *ed*; *commit* →
        into the model too (and remembered with *ed*)."""
        poly = self._lv_tpl_poly(idx, ed)
        mi, mm = self._lv_tpl_line_measure(which, idx)
        if poly is None or mm is None:
            return False
        mm["pts3d"] = [np.asarray(q, float) for q in poly]
        mm["pts"] = [self._world3d_to_out(which, q) for q in mm["pts3d"]]
        if len(mm["pts"]) >= 3:
            mm["type"] = "polyline"
        if commit:
            try:
                self._lv_live_recapture(which, mm)
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
            self._lv_tpl_remember(idx, ed)
        self._redraw_meas(which)
        return True

    def _lv_tpl_anchor_press(self, which, sx, sy, idx, ed) -> bool:
        """A press on a plane with its template line: on an edit point →
        drag it; elsewhere between the apex and the MV-AoV point → a new edit
        point there (dragged on at once); on the apex → the usual press."""
        from multi_dicomviewer.core import lv_epi_template as et
        mi, mm = self._lv_tpl_line_measure(which, idx)
        fr = self._lv_tpl_frame()
        if mm is None or fr is None:
            return False
        _apex, _ax, _p, L = fr
        try:
            P = self._lv_tpl_world(which, sx, sy)
            P2 = self._lv_tpl_world(which, sx + self._LV_TPL_HIT_PX, sy)
        except Exception:                                # noqa: BLE001
            return False
        tol = float(np.linalg.norm(P2 - P))
        ref, best = None, tol
        for r, Q in self._lv_tpl_anchor_pts(idx, ed):
            d = float(np.linalg.norm(Q - P))
            if d <= best:
                ref, best = r, d
        changed = False
        if ref is None:
            try:
                ap = np.asarray(self._lv["model"].epi_apex, float).reshape(3)
                if float(np.linalg.norm(ap - P)) <= max(
                        tol, float(self._lv_apex_range_mm(which))):
                    return False                 # the apex marker
            except Exception:                            # noqa: BLE001
                pass
            along, sr = self._lv_tpl_measure(which, P, idx)
            if not (0.5 < along < L - et.TENT_GAP_MM):
                self._lv_tpl_note(t(
                    "テンプレート：Apex と MV-AoV 点の間の Epi の点をクリックしてください。"))
                return True
            side = 1 if sr >= 0 else -1
            ed["ex"].append((side, float(along), max(abs(float(sr)), 0.5)))
            ref = ("ex", len(ed["ex"]) - 1)
            changed = True
        before = None
        try:
            before = self._lv_border_snap(which, mi)
        except Exception:                                # noqa: BLE001
            pass
        self._lv_tpl_drag = {"key": None, "ref": ref, "idx": idx, "ed": ed,
                             "before": before, "pane": which, "t": 0.0,
                             "changed": changed}
        if changed:
            self._lv_tpl_show_line(which, idx, ed, commit=False)
        return True

    def _lv_tpl_anchor_move(self, which, sx, sy, dr) -> None:
        from multi_dicomviewer.core import lv_epi_template as et
        if which != dr["pane"] or not self._lv_tpl_on():
            return
        fr = self._lv_tpl_frame()
        if fr is None:
            return
        L = fr[3]
        try:
            P = self._lv_tpl_world(which, sx, sy)
        except Exception:                                # noqa: BLE001
            return
        idx, ed = dr["idx"], dr["ed"]
        along, sr = self._lv_tpl_measure(which, P, idx)
        kind, k = dr["ref"]
        if kind == "ck":                         # the widest point
            ed["ck"][k] = (min(max(along, et.U_MIN * L), et.U_MAX * L),
                           max(sr * k, et.R_MIN_MM))
        else:                                    # an added point (own wall)
            side = ed["ex"][k][0]
            ed["ex"][k] = (side,
                           min(max(along, 0.5), L - et.TENT_GAP_MM),
                           max(sr * side, 0.5))
        dr["changed"] = True
        now = time.monotonic() * 1000.0
        if now - dr.get("t", 0.0) >= self._LV_TPL_MOVE_MS:
            dr["t"] = now
            self._lv_tpl_show_line(which, idx, ed, commit=False)

    def _lv_tpl_anchor_release(self, dr) -> None:
        if not dr.get("changed") or not self._lv_tpl_on():
            try:
                self._redraw_meas(dr["pane"])
            except Exception:                            # noqa: BLE001
                pass
            return
        which, idx = dr["pane"], dr["idx"]
        if not self._lv_tpl_show_line(which, idx, dr["ed"], commit=True):
            return
        mi, _mm = self._lv_tpl_line_measure(which, idx)
        try:
            self._lv_record_border_or_spline(dr["before"], which, mi)
        except Exception:                                # noqa: BLE001
            pass
        self._lv_dirty = True

    # ------------------------------------------------- the click hooks
    def _seed_press(self, which, sx, sy) -> bool:
        if not self._lv_tpl_on() or which != self._lv.get("pane"):
            return super()._seed_press(which, sx, sy)
        st = self._lv_tpl_state()
        idx = self._lv_tpl_cur()
        ed = self._lv_tpl_edits(idx)
        if ed is not None:                       # this mode's line
            return self._lv_tpl_anchor_press(which, sx, sy, idx, ed)
        if self._lv_tpl_has_line(idx):           # another line: add a vertex
            return self._lv_tpl_line_press(which, sx, sy, idx)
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
        self._lv_tpl_state()["clicks"][key] = (along,
                                               max(float(rad), et.R_MIN_MM))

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
        if dr.get("ref") is not None:
            self._lv_tpl_anchor_move(which, sx, sy, dr)
            return None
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
        if dr.get("ref") is not None:
            self._lv_tpl_anchor_release(dr)
            self._lv_tpl_prompt()
            return None
        if dr.get("key") is None or not self._lv_tpl_on():
            return None
        self._lv_tpl_markers()
        self._lv_tpl_prompt()
        return None
