"""Epi AutoTrack (user 2026-12-25) — both CT viewers (Windows VTK / Mac
pygfx): 「AutoTrack」 on the LV Epi row extends the Epi trace being drawn on
the long-axis pane along the epicardial edge (core.lv_epi_track).

Use: on a plane with no Epi line, click the first Epi points by hand (the
myocardium start, the next one), press AutoTrack: points are added every
10 mm (right-click the button: 5 mm) along the edge in the direction of the
last two points, until the CT difference fades (the septum, the inferior
wall), a stop point lies ahead within the circle (the first point, the apex,
the MV-AoV point, a point already set), or the plane ends. Then go on by
hand (or press AutoTrack again from two new points) and finish the line as
usual (right click; a double-click does not finish it — user 2027-01-02) —
it is splined as any Epi trace. Ctrl+Z takes
back a whole AutoTrack run in one step (Ctrl+Y puts it back).

The trace's points before it is finished (user 2026-12-25): a right-drag on
a point moves it (Mac: Ctrl+drag); a right-click on a point → AutoTrack
(only on an end: the last point extends forward, the first backward) /
この点を含め先の点を削除 / この点を削除 / Epi線確定. Off the points a
right-click still finishes the line. Each edit is one Ctrl+Z step.

Not with the Epi テンプレート or in SAX.

The start of a plane's trace (MV-AoV method, user 2026-12-25), on a plane
with no Epi line, guided in a window floating over the top of the trace pane
(as the CPR Auto-Track's; ui.epi_guide) and on the pane's result lines:
1. 「心基部心筋点を設定してください」 — a click per wall (the side of the
   long axis it is on; a click on a side that has its point moves it);
2. 「Epi線を設定してください。1点設定したらAutoTrackが使用可能となります」
   — the click starts the trace from the base end on its side: the base end
   + the clicked point, so AutoTrack can run at once (a click on a base end
   starts it there). The window goes once the trace has begun.
The two points show as green markers and drag while the trace has not
begun. AutoTrack stops at the other base end and puts it as the trace's end.
(The Epi範囲極限 — the point of each wall farthest from the long axis — was
step 2 until 2026-12-31; the user wanted it gone.)

大外れ防止 (user 2026-12-31): instead of the limits, each AutoTrack run of
the MV-AoV method gets the plane's predicted Epi line (core.lv_epi_guide:
the Epi template sized by the population on the first plane, by the Epi
lines finished on the others, refitted to the trace as it goes) and does
not take a candidate grossly off it (> 12 mm, or turning > 35°): 「予想形状
から大きく外れるため停止」. Hand points are placed where they are clicked
(the line is resized through them), never refused or moved.

Epi 推定点 (user 2026-12-27 spec, 2026-12-31) — NOT IN USE (user
2026-12-31: the thickness estimate is not useful enough yet): it is kept,
off by _LV_EST_ENABLED; Shift+click is a plain click again. When on:
Shift+left-click on the Epi
long-axis trace places an ESTIMATED Epi point at the click's level and side
(core.lv_epi_estimate): the LV cavity's boundary there + the wall thickness
median of ① the trace's points on the same side (±10 / ±20 mm), else ② the
Epi lines finished on the neighbouring planes (the same wall), else ③ the
trace's points on the opposite wall — for the septum and the other places
AutoTrack cannot follow. Shift+double-click: two of them (no recentring;
Alt+double-click still recentres). No thickness to take → no point,
「Endo からの推測ができません。いくつかの Epi 線の点を指定してください。」.
Estimated points are not used as thicknesses themselves; Ctrl+Z takes one
back as a click.

The end of a plane's trace (user 2026-12-27): finishing it (double / right
click, Epi線確定) converges it onto the OTHER base end — appended (prepended
when the trace was run the other way) unless it is on the trace already —
and then, as every MV-AoV Epi line, onto the MV-AoV point
(_lv_snap_base_to_mv), as the start begins at a base end. No Epi point lies
basal of its side's base end: a click there places nothing (a note), a
dragged point stops at its level, AutoTrack stops there (and ends on the
base end), and a finished trace drops any such point.
"""
from __future__ import annotations

import numpy as np

from multi_dicomviewer.i18n import t

#: ui_state key — the edit-point spacing (mm)
_SPACING_KEY = "lv_epi_track_spacing_mm"
#: ui_state key — the inward correction (mm)
_INWARD_KEY = "lv_epi_track_inward_mm"
#: Ctrl+Y entry of an edit (a run, a point moved, points deleted)
_OP = "__lv_epi_track_op__"

_TIP = ("Epi の点を自動で延ばします（CPR の AutoTrack と同じ考え方）。"
        "Epi 線のない断面で、心筋の心基部端 2 点を置き、心基部端から Epi 線"
        "候補位置をクリックしてから押すと、"
        "最後の 2 点の向きに心外膜のエッジを追って点を加えます（既定 10 mm 間隔。"
        "右クリックで 5 mm に変更）。点はエッジから内側（CT 値の高い側）へ "
        "0.5 mm 寄せて置きます（右クリックで 0〜1.0 mm に変更）。"
        "予想される Epi 線（テンプレートの形を、確定済みの断面と追った線に"
        "合わせたもの）から大きく外れる候補（12 mm 超・35° 超の曲がり）は"
        "採らず、そこで止まります（手で置いた点はそのまま）。"
        "CT 値の差が小さくなった所（中隔・下壁など）、前方の円内に開始点・"
        "心尖部点・MV-AoV 点・置いた点がある所、断面の端で止まり、もう一方の"
        "心基部端に着くとそこが終点になります。続きは手で点を置くか、新しい 2 点から"
        "もう一度押し、いつもどおり線を確定するとスプライン補正されます。Ctrl+Z で "
        "1 回分をまとめて戻せます。確定前の点は、右ドラッグ（Mac は Ctrl+ドラッグ）"
        "で移動、右クリックでメニュー（AutoTrack〔端点のみ〕・この点を含め先の点を"
        "削除・この点を削除・Epi線確定）。点の上以外の右クリックは確定です。")

_WHY = {
    "weak": "CT 値の差が小さくなったため停止",
    "landmark": "前方に開始点・心尖部点・MV-AoV 点・置いた点があるため停止",
    "edge": "断面の端で停止",
    "axis": "中心線の手前で停止",
    "loop": "線が戻るため停止",
    "length": "長さの上限で停止",
    "limit": "Epi範囲極限の外側に出るため停止",
    "base": "心基部心筋端の高さに達したため停止",
    "guide": "予想形状から大きく外れるため停止",
}

#: the start of a plane's trace — the guidance of each step
_STEP_TEXT = {
    "base": "心基部心筋点を設定してください",
    "trace": "Epi線を設定してください。1点設定したらAutoTrackが使用可能となります",
}


class LVEpiTrackMixin:

    # ------------------------------------------------------------ button
    def _lv_at_make_btn(self):
        from PyQt6.QtCore import Qt
        from multi_dicomviewer.ui.study_browser import FitButton
        b = FitButton(t("AutoTrack"))
        b.setHelpToolTip(t(_TIP))
        b.clicked.connect(self._lv_epi_autotrack)
        b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        b.customContextMenuRequested.connect(self._lv_at_menu)
        return b

    def _lv_at_spacing(self) -> float:
        from multi_dicomviewer.core import lv_epi_track as et
        from multi_dicomviewer.core import settings
        try:
            v = float(settings.load_ui_state(_SPACING_KEY,
                                             et.SPACING_DEFAULT))
        except (TypeError, ValueError):
            v = et.SPACING_DEFAULT
        return v if v in et.SPACING_CHOICES else et.SPACING_DEFAULT

    def _lv_at_inward(self) -> float:
        from multi_dicomviewer.core import lv_epi_track as et
        from multi_dicomviewer.core import settings
        try:
            v = float(settings.load_ui_state(_INWARD_KEY, et.INWARD_DEFAULT))
        except (TypeError, ValueError):
            v = et.INWARD_DEFAULT
        return v if any(abs(v - c) < 1e-6 for c in et.INWARD_CHOICES) \
            else et.INWARD_DEFAULT

    @staticmethod
    def _lv_at_mm_text(mm) -> str:
        return "0" if abs(mm) < 1e-9 else f"{mm:.1f}"

    def _lv_at_menu(self, pos) -> None:
        """Right-click on AutoTrack: the edit-point spacing (5 / 10 mm) and
        the inward correction (0 – 1.0 mm, user 2026-12-25)."""
        from PyQt6.QtWidgets import QMenu
        from multi_dicomviewer.core import lv_epi_track as et
        from multi_dicomviewer.core import settings
        b = getattr(self, "_lv_at_btn", None)
        if b is None:
            return
        cur = self._lv_at_spacing()
        m = QMenu(b)
        for mm in et.SPACING_CHOICES:
            a = m.addAction(t("編集点の間隔：{mm} mm", mm=f"{mm:.0f}"))
            a.setCheckable(True)
            a.setChecked(abs(mm - cur) < 1e-6)
            a.triggered.connect(
                lambda _c=False, v=mm: settings.save_ui_state(_SPACING_KEY,
                                                              float(v)))
        m.addSeparator()
        cur = self._lv_at_inward()
        for mm in et.INWARD_CHOICES:
            a = m.addAction(t("内側への補正：{mm} mm",
                              mm=self._lv_at_mm_text(mm)))
            a.setCheckable(True)
            a.setChecked(abs(mm - cur) < 1e-6)
            a.setToolTip(t("AutoTrack の点を、エッジから内側（CT 値の高い側）へ"
                           "この距離だけ寄せて置きます"))
            a.triggered.connect(
                lambda _c=False, v=mm: settings.save_ui_state(_INWARD_KEY,
                                                              float(v)))
        m.exec(b.mapToGlobal(pos))

    def _lv_at_ready(self) -> bool:
        """The Epi long-axis trace (not SAX, not the テンプレート)."""
        lv = getattr(self, "_lv", None)
        if lv is None or lv.get("phase") != "contour":
            return False
        if lv.get("pass") != "epi" or lv.get("sax") is not None:
            return False
        try:
            if self._lv_tpl_state()["on"]:
                return False
        except Exception:                                # noqa: BLE001
            pass
        m = lv.get("model")
        return m is not None and getattr(m, "epi_axis", None) is not None

    def _lv_at_sync_btn(self) -> None:
        b = getattr(self, "_lv_at_btn", None)
        if b is not None:
            b.setEnabled(self._lv_at_ready())
        try:
            self._lv_at_ref_markers()
        except Exception:                                # noqa: BLE001
            pass
        self._lv_at_guide_sync()

    # ------------------------------------------------------------ run
    def _lv_at_frame(self):
        """(apex, LVAxis, MV-AoV point or base centre, L) of the Epi pass."""
        try:
            fr = self._lv_tpl_frame()
        except Exception:                                # noqa: BLE001
            fr = None
        if fr is not None:
            return fr
        m = self._lv["model"]
        ax = m.epi_axis
        apex = np.asarray(m.epi_apex if m.epi_apex is not None else ax.apex,
                          float).reshape(3)
        base = np.asarray(ax.base_center, float).reshape(3)
        L = float((base - apex) @ np.asarray(ax.axis, float))
        return (apex, ax, base, L) if L > 10.0 else None

    def _lv_epi_autotrack(self, *_a, backward=False) -> None:
        """Extend the Epi trace being drawn: from its last two points
        (forward), or from its first two the other way (*backward*: the
        right-click 「AutoTrack」 on the first point; the points go in front).
        Nothing added → 「AutoTrack失敗：…」 (status line + a bubble at the
        button, user 2026-12-25)."""
        from multi_dicomviewer.core import lv_epi_track as et
        if not self._lv_at_ready():
            self._lv_at_fail(t(
                "AutoTrack失敗：Epi の長軸トレース中に使います（SAX 表示中は"
                "使えません）。"),
                t("Epi の長軸トレース中のみ使えます"))
            return
        lv = self._lv
        pane = lv["pane"]
        d = getattr(self, "_draft", None)
        if (d is None or d.get("pane") != pane
                or d.get("type") != "polyline"
                or len(d.get("pts3d") or []) < 2
                or len(d["pts3d"]) != len(d.get("pts") or [])):
            self._lv_at_fail(t(
                "AutoTrack失敗：先にこの断面の Epi の点を 2 つ以上クリックして"
                "ください（最後の 2 点の向きに延ばします）。"),
                t("先に点を 2 つ置いてください"))
            return
        fr = self._lv_at_frame()
        if fr is None or getattr(self, "_vol", None) is None:
            self._lv_at_fail(t("AutoTrack失敗：長軸を決められません。"),
                             t("長軸を決められません"))
            return
        apex, ax, point, L = fr
        phi = float(lv["model"].plane_angles()[lv["plane_idx"]])
        e_s = np.asarray(ax.meridian_dir(phi), float)
        seeds = [np.asarray(q, float) for q in d["pts3d"]]
        stops = list(seeds) + [apex, np.asarray(point, float)]
        # Apex通過 (user 2026-12-27): the apex is not a stop — the track goes
        # to it and on round onto the other wall
        through = [len(seeds)]
        if backward:
            seeds = seeds[::-1]
        try:
            ca = self._lv_active_apex()
            if ca is not None:
                through.append(len(stops))
                stops.append(np.asarray(ca, float))
        except Exception:                                # noqa: BLE001
            pass
        # the plane's base ends (stops; the other one becomes the end) and
        # its predicted Epi line (大外れ防止, user 2026-12-31)
        ends, s_top, side_end = {}, {}, {}
        guide = None
        if self._lv_at_ref_frame() is not None:
            guide = self._lv_at_make_guide(apex, ax, L, phi)
            idx = self._lv_at_ref_idx()
            r = self._lv_at_refs().get(idx, {})
            for side in (1, -1):
                B = self._lv_at_ref_p3(idx, "base", side)
                if B is not None:
                    ends[len(stops)] = np.asarray(B, float)
                    side_end[side] = np.asarray(B, float)
                    stops.append(np.asarray(B, float))
                    # no point basal of the base end (user 2026-12-27)
                    s_top[side] = float(r[("base", side)][0])
        prm = et.EpiTrackParams(spacing_mm=self._lv_at_spacing(),
                                inward_mm=self._lv_at_inward())
        try:
            res = et.track_epi(self._vol, self._dims, apex, ax.axis, e_s, L,
                               seeds, stops=stops, prm=prm,
                               through=through, s_top=s_top or None,
                               guide=guide)
        except Exception as ex:                          # noqa: BLE001
            import traceback
            traceback.print_exc()
            self._lv_at_fail(t("AutoTrack失敗：エラーが発生しました（{e}）。",
                               e=str(ex)), t("エラーが発生しました"))
            return
        if res.reason == "seed_weak":
            self._lv_at_fail(t(
                "AutoTrack失敗：端の 2 点の間は CT 値の差が小さいため、自動では"
                "延ばせません。手で点を置いてください。"),
                t("端の 2 点の間の CT 値の差が小さい"))
            return
        why = t(_WHY.get(res.reason, "長さの上限で停止"))
        pts_new = [np.asarray(P, float) for P in res.points]
        B = (ends.get(res.stop_idx) if res.reason == "landmark"
             else side_end.get(res.stop_side) if res.reason == "base"
             else None)
        if B is not None and all(float(np.linalg.norm(B - np.asarray(
                Q, float))) > 1.0 for Q in d["pts3d"]):
            # at the other base end: it is the trace's end
            if pts_new and float(np.linalg.norm(pts_new[-1] - B)) \
                    < 0.4 * prm.spacing_mm:
                pts_new.pop()
            pts_new.append(B.copy())
            why = t("心基部端に到達")
        if res.passed >= 0:
            why = t("Apex を通過・") + why
        info = self._lv_at_diag_text(res, prm)
        if not pts_new:
            self._lv_at_fail(t(
                "AutoTrack失敗：延ばせる点が見つかりませんでした（{why}）。",
                why=why) + info, t("延ばせる点が見つかりません"))
            return
        try:
            Pa = self._lv_active_apex()
            rng = float(self._lv_apex_range_mm(pane))
        except Exception:                                # noqa: BLE001
            Pa, rng = None, 0.0
        items = []
        for P in pts_new:
            P = self._lv_at_apex_snap(np.asarray(P, float), Pa, rng)
            if items and float(np.linalg.norm(P - items[-1][1])) < 1e-6:
                continue                 # two snapped onto the apex: one
            items.append((self._world3d_to_out(pane, P), P))
        if backward:
            items = items[::-1]
            i0 = 0
        else:
            i0 = len(d["pts"])
        op = {"k": "ins", "i": i0, "items": items}
        self._lv_at_apply(d, op, undo=False)
        self._lv_at_log(d, op)
        self._redraw_geom(pane)
        self._lv_at_note(t(
            "AutoTrack：{n} 点を追加しました（{why}）。続きは手で点を置くか、"
            "新しい 2 点からもう一度 AutoTrack を押してください。",
            n=len(pts_new), why=why) + info)

    def _lv_at_make_guide(self, apex, ax, L, phi):
        """The plane's predicted Epi line for the AutoTrack guard (大外れ防止,
        user 2026-12-31; core.lv_epi_guide): the template wall of each side
        sized from the Epi lines finished on the other planes (none: the
        population size). None without the template."""
        from multi_dicomviewer.core import lv_epi_guide as eg
        from multi_dicomviewer.core import lv_epi_template as tp
        try:
            tpl = tp.load_template()
            if tpl is None:
                return None
            try:
                ref = self._lv_head_radial(ax.axis)
            except Exception:                            # noqa: BLE001
                ref = None
            off = tp.theta_offset(ax.axis, ax.radial0, ref)
            cur = float(phi) % 360.0
            planes = {}
            for k, v in self._lv["model"].epi_planes.items():
                arr = np.asarray(v, float).reshape(-1, 3)
                if len(arr) >= 3 and abs(((float(k) - cur) + 180.0) % 360.0
                                         - 180.0) > 1e-3:
                    planes[k] = arr
            done = eg.widest_of(planes, apex, ax.axis, ax.meridian_dir, L,
                                off)
            return eg.make_guide(tpl, L, phi, off, done)
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return None

    def _lv_at_diag_text(self, res, prm) -> str:
        """The numbers behind a run (user 2026-12-26: why it stopped was a
        black box): what was learned, why the last step found nothing, the
        settings — appended to the status-line note."""
        def hu(x):
            return "—" if x is None or not np.isfinite(x) else f"{x:.0f}"
        s = " " + t("〔学習：内側 {a} HU・外側 {b} HU（差 {c}）", a=hu(res.hu_in),
                    b=hu(res.hu_out), c=hu(res.contrast))
        dg = res.diag
        if dg:
            s += t("／止まった所の候補 {n}：差が小さい {k1}・内側の値が違う {k2}"
                   "・外側が明るい {k3}・範囲外 {k4}・心臓の外 {k5}"
                   "・予想形状から大きく外れる {k6}（候補の"
                   "内側 {a} HU・外側 {b} HU）", n=dg["n"], k1=dg["contrast"],
                   k2=dg["inside"], k3=dg["outside"], k4=dg["nan"],
                   k5=dg.get("heart", 0), k6=dg.get("guide", 0),
                   a=hu(dg.get("hu_in")), b=hu(dg.get("hu_out")))
        s += t("／間隔 {sp} mm・内側補正 {iw} mm〕",
               sp=f"{prm.spacing_mm:.0f}",
               iw=self._lv_at_mm_text(prm.inward_mm))
        return s

    @staticmethod
    def _lv_at_apex_snap(P, Pa, rng):
        """A point within the apex range lands on the apex, as a click."""
        if Pa is not None and float(np.linalg.norm(
                P - np.asarray(Pa, float))) <= rng:
            return np.asarray(Pa, float).copy()
        return P

    # ------------------------------- the trace's points: menu, right-drag
    _LV_AT_HIT_PX = 8.0
    _LV_AT_DRAG_PX = 4.0

    def _lv_at_draft_ok(self, which):
        """The Epi trace being drawn on *which* (its points editable)."""
        lv = getattr(self, "_lv", None)
        d = getattr(self, "_draft", None)
        if (lv is None or d is None or lv.get("phase") != "contour"
                or lv.get("pass") != "epi" or lv.get("sax") is not None
                or lv.get("pane") != which or d.get("pane") != which
                or d.get("type") != "polyline"):
            return None
        pts, p3 = d.get("pts") or [], d.get("pts3d") or []
        return d if pts and len(pts) == len(p3) else None

    def _lv_at_hit(self, which, sx, sy):
        """Index of the trace point under the screen point, else None."""
        d = self._lv_at_draft_ok(which)
        if d is None:
            return None
        proj = getattr(self, "_world_to_qt", None) or getattr(
            self, "_world_to_screen", None)
        best, bi = self._LV_AT_HIT_PX, None
        for i, p in enumerate(d["pts"]):
            try:
                qx, qy = proj(which, float(p[0]), float(p[1]))
            except Exception:                            # noqa: BLE001
                continue
            dist = float(np.hypot(qx - sx, qy - sy))
            if dist <= best:
                best, bi = dist, i
        return bi

    def _lv_at_dragging(self) -> bool:
        return getattr(self, "_lv_at_grab", None) is not None

    def _lv_at_rpress(self, which, sx, sy) -> bool:
        """A right-press on a point of the Epi trace being drawn: held for a
        drag (the point moves) or a click (its menu on release). True = it
        is taken (the right-click no longer finishes the line there)."""
        i = self._lv_at_hit(which, sx, sy)
        if i is None:
            return False
        d = self._draft
        self._lv_at_grab = {"pane": which, "i": i, "sx": float(sx),
                            "sy": float(sy), "moved": False,
                            "old": (d["pts"][i], d["pts3d"][i])}
        return True

    def _lv_at_rmove(self, which, sx, sy) -> None:
        g = getattr(self, "_lv_at_grab", None)
        d = getattr(self, "_draft", None)
        if g is None or which != g["pane"] or d is None \
                or g["i"] >= len(d.get("pts") or []):
            return
        if not g["moved"] and (abs(sx - g["sx"]) + abs(sy - g["sy"])
                               <= self._LV_AT_DRAG_PX):
            return
        g["moved"] = True
        wx, wy = self._disp_to_world(which, sx, sy)
        P = np.asarray(self._out_to_world3d(which, wx, wy), float)
        try:
            P = self._lv_at_apex_snap(P, self._lv_active_apex(),
                                      float(self._lv_apex_range_mm(which)))
        except Exception:                                # noqa: BLE001
            pass
        P = self._lv_at_base_clamp(P)        # not basal of a base end
        d["pts"][g["i"]] = self._world3d_to_out(which, P)
        d["pts3d"][g["i"]] = P
        self._redraw_geom(which)

    def _lv_at_rrelease(self, which, sx, sy) -> None:
        """End of the right-press: a drag → one Ctrl+Z step; a click → the
        point's menu (deferred: no modal loop inside the pointer handler)."""
        g = getattr(self, "_lv_at_grab", None)
        self._lv_at_grab = None
        d = getattr(self, "_draft", None)
        if g is None or d is None:
            return
        if g["moved"]:
            i = g["i"]
            op = {"k": "move", "i": i, "old": g["old"],
                  "new": (d["pts"][i], d["pts3d"][i])}
            self._lv_at_log(d, op)
            return
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, lambda p=g["pane"], i=g["i"]:
                          self._lv_at_point_menu(p, i))

    def _lv_at_point_menu(self, which, i) -> None:
        """The right-click menu of a point of the Epi trace being drawn."""
        from PyQt6.QtGui import QCursor
        from PyQt6.QtWidgets import QMenu
        d = self._lv_at_draft_ok(which)
        if d is None or not 0 <= i < len(d["pts"]):
            return
        n = len(d["pts"])
        menu = QMenu(self)
        a_at = menu.addAction(t("AutoTrack"))
        a_at.setEnabled(n >= 2 and i in (0, n - 1) and self._lv_at_ready())
        a_tail = menu.addAction(t("この点を含め先の点を削除"))
        a_del = menu.addAction(t("この点を削除"))
        menu.addSeparator()
        a_fin = menu.addAction(t("Epi線確定"))
        ch = menu.exec(QCursor.pos())
        if ch is None:
            return
        if ch is a_at:
            self._lv_epi_autotrack(backward=(i == 0))
        elif ch is a_tail or ch is a_del:
            j = n if ch is a_tail else i + 1
            op = {"k": "del", "i": i,
                  "items": list(zip(d["pts"][i:j], d["pts3d"][i:j]))}
            self._lv_at_apply(d, op, undo=False)
            self._lv_at_log(d, op)
            self._redraw_geom(which)
        elif ch is a_fin:
            self._measure_finish_draft()

    # ------------------------- Ctrl+Z / Ctrl+Y: a run, a move, a deletion
    @staticmethod
    def _lv_at_apply(d, op, undo) -> None:
        k, i = op["k"], op["i"]
        if k == "move":
            pt, p3 = op["old"] if undo else op["new"]
            d["pts"][i] = pt
            d["pts3d"][i] = p3
            return
        items = op["items"]
        if (k == "ins") == bool(undo):           # take the points out
            del d["pts"][i:i + len(items)]
            del d["pts3d"][i:i + len(items)]
        else:                                    # put them in
            d["pts"][i:i] = [pt for pt, _p in items]
            d["pts3d"][i:i] = [p3 for _pt, p3 in items]

    def _lv_at_log(self, d, op) -> None:
        """Record an edit of the trace (one Ctrl+Z step); its "n" = the
        point count after it — Ctrl+Z takes it back while the count is that
        (a point clicked after it is taken back first, one by one)."""
        op["n"] = len(d["pts"])
        d.setdefault("_at_ops", []).append(op)
        self._draft_redo = []

    def _lv_at_pop_run(self, d) -> bool:
        """Ctrl+Z during a trace whose last edit was an AutoTrack run, a
        point moved or points deleted: that edit goes (one redo entry).
        False = the last thing was a clicked point (one point as usual)."""
        ops = d.get("_at_ops") if d else None
        if (not ops or ops[-1]["n"] != len(d.get("pts") or [])
                or len(d.get("pts3d") or []) != len(d["pts"])):
            return False
        op = ops.pop()
        self._lv_at_apply(d, op, undo=True)
        self._draft_redo.append((_OP, op))
        self._redraw_meas(d["pane"])
        return True

    def _lv_at_push_run(self, d) -> bool:
        """Ctrl+Y: that edit again."""
        redo = getattr(self, "_draft_redo", None)
        if not d or not redo:
            return False
        top = redo[-1]
        if not (isinstance(top, tuple) and len(top) == 2
                and isinstance(top[0], str) and top[0] == _OP):
            return False
        redo.pop()
        op = top[1]
        self._lv_at_apply(d, op, undo=False)
        op["n"] = len(d["pts"])
        d.setdefault("_at_ops", []).append(op)
        self._redraw_meas(d["pane"])
        return True

    # ------------- the start of a plane's trace: base ends
    _LV_AT_REF_HIT_PX = 12.0
    # base ends green (user 2026-12-26: cyan looked like the MV-AoV point)
    _LV_AT_REF_COLOR = {"base": "#40ff40"}

    def _lv_at_refs(self) -> dict:
        """{plane index: {("base", side): (along, radial)}} of the
        Epi pass (side = +1 / -1: the side of the long axis on the plane);
        a new Epi axis starts empty."""
        lv = getattr(self, "_lv", None) or {}
        m = lv.get("model")
        key = (id(m), id(getattr(m, "epi_axis", None)))
        st = getattr(self, "_lv_at_ref_st", None)
        if st is None or st["key"] != key:
            st = {"key": key, "refs": {}, "shown": None}
            self._lv_at_ref_st = st
        return st["refs"]

    def _lv_at_ref_frame(self):
        """The MV-AoV frame (apex, axis, point, L) the steps need, or None
        (not the Epi long-axis trace of the MV-AoV method)."""
        if not self._lv_at_ready():
            return None
        try:
            return self._lv_tpl_frame()
        except Exception:                                # noqa: BLE001
            return None

    def _lv_at_ref_idx(self) -> int:
        return self._lv_tpl_cur()

    def _lv_at_ref_p3(self, idx, kind, side):
        r = self._lv_at_refs().get(idx, {}).get((kind, side))
        if r is None:
            return None
        return self._lv_tpl_point3d(idx, side, r[0], r[1])

    def _lv_at_ref_step(self, which=None):
        """The current plane's step: "base" / "trace", "draw" (its
        trace has begun) or None (no line to start here: not the MV-AoV Epi
        long-axis trace, or the plane has its Epi line)."""
        lv = getattr(self, "_lv", None)
        if lv is None or self._lv_at_ref_frame() is None:
            return None
        pane = lv.get("pane")
        if which is not None and which != pane:
            return None
        try:
            if self._lv_has_border(pane, "epi"):
                return None
        except Exception:                                # noqa: BLE001
            return None
        d = getattr(self, "_draft", None)
        if d is not None and d.get("pane") == pane and d.get("pts"):
            return "draw"
        r = self._lv_at_refs().get(self._lv_at_ref_idx(), {})
        if ("base", 1) not in r or ("base", -1) not in r:
            return "base"
        return "trace"

    def _lv_at_ref_step_text(self):
        """The guidance of the current step (the pane's LV line), or None."""
        try:
            st = self._lv_at_ref_step()
        except Exception:                                # noqa: BLE001
            return None
        return t(_STEP_TEXT[st]) if st in _STEP_TEXT else None

    def _lv_at_ref_markers(self, redraw: bool = True) -> None:
        """This plane's base ends / limits as markers on the trace pane while
        its line is to be started or drawn (none otherwise)."""
        lv = getattr(self, "_lv", None)
        if lv is None:
            return
        pane = lv.get("pane")
        ms = getattr(self, "_measures", {}).get(pane)
        if ms is None:
            return
        want = []
        if self._lv_at_ref_step() is not None:
            idx = self._lv_at_ref_idx()
            for kind, side in sorted(self._lv_at_refs().get(idx, {})):
                P = self._lv_at_ref_p3(idx, kind, side)
                if P is not None:
                    want.append(((idx, kind, side), np.asarray(P, float)))
        have = [(mm["_lv_at_ref"], np.asarray(mm["pts3d"][0], float))
                for mm in ms if mm.get("_lv_at_ref") is not None]
        if len(have) == len(want) and all(
                a[0] == b[0] and float(np.linalg.norm(a[1] - b[1])) < 1e-6
                for a, b in zip(have, want)):
            self._lv_at_ref_prompt()
            return
        self._measures[pane] = [mm for mm in ms
                                if mm.get("_lv_at_ref") is None]
        for tag, P in want:
            self._meas_seq = getattr(self, "_meas_seq", 0) + 1
            self._measures[pane].append({
                "id": self._meas_seq, "type": "point",
                "pts": [self._world3d_to_out(pane, P)],
                "pts3d": [tuple(map(float, P))],
                "color": self._LV_AT_REF_COLOR[tag[1]], "_lv_at_ref": tag})
        if redraw:
            self._redraw_meas(pane)
        self._lv_at_ref_prompt()
        self._lv_at_guide_sync()

    def _lv_at_ref_prompt(self) -> None:
        """The step's guidance on the status line when it changes."""
        st = getattr(self, "_lv_at_ref_st", None)
        if st is None:
            return
        try:
            step = self._lv_at_ref_step()
            cur = (self._lv_at_ref_idx(), step) if step else None
        except Exception:                                # noqa: BLE001
            return
        if cur == st.get("shown"):
            return
        st["shown"] = cur
        if step in _STEP_TEXT:
            n = len(self._lv["model"].plane_angles())
            self._lv_at_note(t("Epi：断面 {i}/{n} — {msg}", i=cur[0] + 1,
                               n=n, msg=t(_STEP_TEXT[step])))

    # the steps' window over the top of the trace pane
    _LV_AT_GUIDE_MS = 250

    def _lv_at_guide_sync(self) -> None:
        """Show / follow / hide the step's guide window (polled while the
        Epi long-axis trace is on, so every way of leaving a step — a click,
        Ctrl+Z, a plane step, SAX, Exit, the template — is followed)."""
        try:
            ready = self._lv_at_ready()
            step = self._lv_at_ref_step() if ready else None
        except Exception:                                # noqa: BLE001
            ready, step = False, None
        g = getattr(self, "_lv_at_guide", None)
        lv = getattr(self, "_lv", None) or {}
        w = (getattr(self, "_frames", None) or {}).get(lv.get("pane"))
        show = False
        try:
            show = (step in _STEP_TEXT and w is not None and w.isVisible()
                    and self.isVisible())
        except RuntimeError:
            show = False
        if show:
            if g is None:
                from multi_dicomviewer.ui.epi_guide import GuideBox
                g = self._lv_at_guide = GuideBox(self)
            try:
                g.show(w, t(_STEP_TEXT[step]), self._lv_at_guide_sub(step))
            except Exception:                            # noqa: BLE001
                pass
        elif g is not None:
            try:
                g.hide()
            except Exception:                            # noqa: BLE001
                pass
        tm = getattr(self, "_lv_at_guide_timer", None)
        if ready and tm is None:
            from PyQt6.QtCore import QTimer
            tm = self._lv_at_guide_timer = QTimer(self)
            tm.setInterval(self._LV_AT_GUIDE_MS)
            tm.timeout.connect(self._lv_at_guide_sync)
        if tm is not None:
            if ready and not tm.isActive():
                tm.start()
            elif not ready and tm.isActive():
                tm.stop()

    def _lv_at_guide_sub(self, step) -> str:
        """The guide's small line: the plane, and how many of the step's two
        points are set."""
        idx = self._lv_at_ref_idx()
        n = len(self._lv["model"].plane_angles())
        if step == "base":
            r = self._lv_at_refs().get(idx, {})
            k = sum(1 for s in (1, -1) if (step, s) in r)
            return t("断面 {i}/{n}　設定済み {k}/2", i=idx + 1, n=n, k=k)
        return t("断面 {i}/{n}", i=idx + 1, n=n)

    def _lv_at_ref_hit(self, which, sx, sy):
        """(kind, side) of this plane's marker under the screen point."""
        idx = self._lv_at_ref_idx()
        proj = getattr(self, "_world_to_qt", None) or getattr(
            self, "_world_to_screen", None)
        best, hit = self._LV_AT_REF_HIT_PX, None
        for key in self._lv_at_refs().get(idx, {}):
            P = self._lv_at_ref_p3(idx, *key)
            if P is None:
                continue
            try:
                ox, oy = self._world3d_to_out(which, P)
                qx, qy = proj(which, float(ox), float(oy))
            except Exception:                            # noqa: BLE001
                continue
            dist = float(np.hypot(qx - sx, qy - sy))
            if dist <= best:
                best, hit = dist, key
        return hit

    def _lv_at_ref_set(self, idx, key, along, s) -> bool:
        """Place / move marker *key* at (along, signed radial *s*): kept on
        its side, between the apex and the MV-AoV level (a base end apical
        of it). False = out of that range (nothing set)."""
        fr = self._lv_at_ref_frame()
        if fr is None:
            return False
        L = fr[3]
        kind, side = key
        top = L - 1.0 if kind == "base" else L
        if not 0.05 * L < along < top:
            return False
        self._lv_at_refs().setdefault(idx, {})[key] = (
            float(along), max(float(s) * side, 0.5))
        return True

    def _lv_at_ref_press(self, which, sx, sy) -> bool:
        """A left press on the trace pane while its line is to be started:
        on a marker → held (a drag moves it, a click acts as anywhere
        else); elsewhere → the step's click. True = taken."""
        step = self._lv_at_ref_step(which)
        if step == "draw":
            # a trace point basal of a base end → none (user 2026-12-27)
            if not getattr(self, "_meas_on", False) \
                    or getattr(self, "_meas_type", None) != "polyline":
                return False
            try:
                P = self._lv_tpl_world(which, sx, sy)
            except Exception:                            # noqa: BLE001
                return False
            if self._lv_at_base_over(P) is not None:
                self._lv_at_base_refuse()
                return True
            return False
        if step not in ("base", "trace"):
            return False
        if not getattr(self, "_meas_on", False) \
                or getattr(self, "_meas_type", None) != "polyline":
            return False
        hit = self._lv_at_ref_hit(which, sx, sy)
        if hit is not None:
            self._lv_at_ref_drag = {"which": which, "key": hit,
                                    "sx": float(sx), "sy": float(sy),
                                    "moved": False, "click": True}
            return True
        self._lv_at_ref_click(which, sx, sy, step)
        return True

    def _lv_at_ref_click(self, which, sx, sy, step, on=None) -> None:
        """The step's click at (sx, sy): a base end placed on the
        click's side (one there moves), or the trace begun from the base end
        on that side (*on* = a base end clicked: the trace starts there)."""
        idx = self._lv_at_ref_idx()
        if step == "trace" and on is not None and on[0] == "base":
            self._lv_at_start_trace(which, [self._lv_at_ref_p3(idx, *on)])
            return
        try:
            P = self._lv_tpl_world(which, sx, sy)
            along, s = self._lv_tpl_measure(which, P, idx)
        except Exception:                                # noqa: BLE001
            return
        side = 1 if s >= 0 else -1
        if step == "trace":
            if self._lv_at_base_over(P) is not None:
                self._lv_at_base_refuse()
                return
            B = self._lv_at_ref_p3(idx, "base", side)
            try:
                P = self._lv_at_apex_snap(
                    P, self._lv_active_apex(),
                    float(self._lv_apex_range_mm(which)))
            except Exception:                            # noqa: BLE001
                pass
            self._lv_at_start_trace(which, [B, P])
            return
        key = (step, side)
        if not self._lv_at_ref_set(idx, key, along, s):
            self._lv_at_note(t(
                "Apex と MV-AoV 点の間をクリックしてください（心基部端は "
                "MV-AoV 点より心尖部側）。"))
            return
        if on is None:
            # placed: it can be dragged on at once
            self._lv_at_ref_drag = {"which": which, "key": key,
                                    "sx": float(sx), "sy": float(sy),
                                    "moved": True}
        self._lv_at_ref_markers()

    def _lv_at_base_over(self, P):
        """(side, along, the base end's along) when *P* lies basal of its
        side's base end on the current plane (user 2026-12-27: no Epi point
        there), else None."""
        try:
            if self._lv_at_ref_frame() is None:
                return None
            idx = self._lv_at_ref_idx()
            along, s = self._lv_tpl_measure(self._lv["pane"],
                                            np.asarray(P, float), idx)
            side = 1 if s >= 0 else -1
            r = self._lv_at_refs().get(idx, {}).get(("base", side))
            if r is None or float(along) <= float(r[0]) + 0.5:
                return None
            return side, float(along), float(r[0])
        except Exception:                                # noqa: BLE001
            return None

    def _lv_at_base_clamp(self, P):
        """*P* moved apical along the long axis onto its side's base-end
        level when it lies basal of it (a dragged point stops there)."""
        o = self._lv_at_base_over(P)
        if o is None:
            return P
        ax = np.asarray(self._lv_at_ref_frame()[1].axis, float)
        ax = ax / (float(np.linalg.norm(ax)) or 1.0)
        return np.asarray(P, float) - (o[1] - o[2]) * ax

    def _lv_at_base_refuse(self) -> None:
        self._lv_at_note(t(
            "Epi 線の点は心基部心筋端より心基部側には置けません（もう一方の"
            "心基部心筋端は確定時に自動で加わります）。"))

    def _lv_at_start_trace(self, which, pts3d) -> None:
        """Begin the plane's Epi trace with *pts3d* (a base end, the
        clicked point); then the clicks go on as usual."""
        pts3d = [np.asarray(P, float) for P in pts3d if P is not None]
        if not pts3d:
            return
        self._draft = {"type": "polyline", "pane": which,
                       "pts": [self._world3d_to_out(which, P) for P in pts3d],
                       "pts3d": pts3d}
        self._draft_redo = []
        self._lv_at_fail_hide()
        self._lv_at_ref_markers(redraw=False)
        self._redraw_meas(which)
        self._lv_at_guide_sync()
        try:
            self._lv_apex_clear_glow()
        except Exception:                                # noqa: BLE001
            pass

    def _lv_at_commit_ends(self, d) -> bool:
        """Epi線確定 of a plane begun at a base end (MV-AoV method, user
        2026-12-27): points basal of their side's base end are dropped; the
        trace *d* gets the OTHER base end at its far end, so it converges
        there and then (on commit) onto the MV-AoV point. Nothing added when
        that base end is on the trace already or the trace's ends are not at
        the first base end. True = a point added."""
        try:
            lv = getattr(self, "_lv", None)
            if (lv is None or lv.get("phase") != "contour"
                    or lv.get("pass") != "epi" or lv.get("sax") is not None
                    or d.get("type") != "polyline"
                    or d.get("pane") != lv.get("pane")):
                return False
            p3, pts = d.get("pts3d") or [], d.get("pts") or []
            if len(p3) < 2 or len(p3) != len(pts):
                return False
            if self._lv_at_ref_frame() is None:
                return False
            idx = self._lv_at_ref_idx()
            B = {s: self._lv_at_ref_p3(idx, "base", s) for s in (1, -1)}
            if any(b is None for b in B.values()):
                return False
            B = {s: np.asarray(b, float) for s, b in B.items()}
            keep = [i for i, q in enumerate(p3)
                    if self._lv_at_base_over(q) is None]
            if len(keep) < len(p3) and len(keep) >= 2:
                d["pts"][:] = [pts[i] for i in keep]
                d["pts3d"][:] = [p3[i] for i in keep]
                p3 = d["pts3d"]
            P3 = [np.asarray(q, float) for q in p3]

            def near(P, Q, tol=1.0):
                return float(np.linalg.norm(P - Q)) <= tol
            for s in (1, -1):
                X, Y = B[s], B[-s]
                if near(P3[0], X):
                    at = len(P3)
                elif near(P3[-1], X):
                    at = 0
                else:
                    continue
                if any(near(q, Y) for q in P3):
                    return False             # it reached the other one
                d["pts"].insert(at, self._world3d_to_out(d["pane"], Y))
                d["pts3d"].insert(at, Y.copy())
                return True
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
        return False

    # the Draw Point hooks (LVEpiTemplateMixin hands them on to here)
    def _seed_press_mods(self, which, sx, sy, shift=False) -> bool:
        """_seed_press with the press's Shift (the viewers' left press):
        Shift on the Epi long-axis trace → an estimated Epi point."""
        self._lv_est_shift = bool(shift)
        try:
            return self._seed_press(which, sx, sy)
        finally:
            self._lv_est_shift = False

    def _seed_press(self, which, sx, sy) -> bool:
        try:
            if getattr(self, "_lv_est_shift", False) \
                    and self._lv_est_click(which, sx, sy):
                return True
            if self._lv_at_ref_press(which, sx, sy):
                return True
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
        return super()._seed_press(which, sx, sy)

    def _seed_dragging(self) -> bool:
        if getattr(self, "_lv_at_ref_drag", None) is not None:
            return True
        return super()._seed_dragging()

    def _seed_picking(self) -> bool:
        if getattr(self, "_lv_at_ref_drag", None) is not None:
            return False
        return super()._seed_picking()

    def _seed_move(self, which, sx, sy) -> None:
        dr = getattr(self, "_lv_at_ref_drag", None)
        if dr is None:
            return super()._seed_move(which, sx, sy)
        if which != dr["which"]:
            return None
        if not dr["moved"] and (abs(sx - dr["sx"]) + abs(sy - dr["sy"])
                                <= self._LV_AT_DRAG_PX):
            return None
        dr["moved"] = True
        idx = self._lv_at_ref_idx()
        try:
            P = self._lv_tpl_world(which, sx, sy)
            along, s = self._lv_tpl_measure(which, P, idx)
        except Exception:                                # noqa: BLE001
            return None
        fr = self._lv_at_ref_frame()
        if fr is None:
            return None
        L = fr[3]
        kind, side = dr["key"]
        top = L - 1.0 if kind == "base" else L
        along = min(max(along, 0.05 * L + 0.1), top - 0.1)
        self._lv_at_ref_set(idx, dr["key"], along, s)
        self._lv_at_ref_markers()
        return None

    def _seed_release(self, *a) -> None:
        dr = getattr(self, "_lv_at_ref_drag", None)
        if dr is None:
            return super()._seed_release(*a)
        self._lv_at_ref_drag = None
        step = self._lv_at_ref_step(dr["which"])
        if not dr["moved"] and dr.get("click") \
                and step in ("base", "trace"):
            # a click (no drag) on a marker: the step's click there
            self._lv_at_ref_click(dr["which"], dr["sx"], dr["sy"], step,
                                  on=dr["key"])
            return None
        self._lv_at_ref_markers()
        return None

    # ------------- Epi 推定点 (Shift+left-click, user 2026-12-27 / 12-31)
    _LV_EST_SRC = {"same": "同じ断面", "neigh": "隣の断面", "opp": "対側の壁"}

    #: Epi 推定点 in use? Off (user 2026-12-31: 心筋厚予測は現状あまり有効で
    #: ない — Shift+左クリックは非使用): Shift+click / Shift+double-click are
    #: plain clicks again. The code is kept for a later, better estimate.
    _LV_EST_ENABLED = False

    def _lv_est_ready(self, which) -> bool:
        """The Epi long-axis trace on *which* takes a Shift+click estimate
        (never while _LV_EST_ENABLED is off)."""
        if not self._LV_EST_ENABLED:
            return False
        try:
            return (self._lv_at_ready() and which == self._lv.get("pane")
                    and getattr(self, "_meas_on", False)
                    and getattr(self, "_meas_type", None) == "polyline"
                    and getattr(self, "_vol", None) is not None)
        except Exception:                                # noqa: BLE001
            return False

    @staticmethod
    def _lv_est_key(P):
        return tuple(np.round(np.asarray(P, float).reshape(3), 3))

    def _lv_est_click(self, which, sx, sy) -> bool:
        """Shift+left-click on the Epi long-axis trace: an Epi point
        estimated at the click's level and side (core.lv_epi_estimate) —
        appended to the trace (or starting it: from the base end on its side
        in the MV-AoV method). True = taken (a note when nothing could be
        estimated); False = not the Epi trace here (the click as usual)."""
        from multi_dicomviewer.core import lv_epi_estimate as ee
        if not self._lv_est_ready(which):
            return False
        lv = self._lv
        step = self._lv_at_ref_step(which)
        if step == "base":
            return False                 # the base ends first: as a click
        fr = self._lv_at_frame()
        if fr is None:
            return False
        apex, ax, _point, L = fr
        try:
            P = self._lv_tpl_world(which, sx, sy)
        except Exception:                                # noqa: BLE001
            return False
        if self._lv_at_base_over(P) is not None:
            self._lv_at_base_refuse()
            return True
        m = lv["model"]
        phi = float(m.plane_angles()[lv["plane_idx"]])
        e_s = np.asarray(ax.meridian_dir(phi), float)
        rel = np.asarray(P, float) - np.asarray(apex, float)
        along = float(rel @ np.asarray(ax.axis, float))
        side = 1 if float(rel @ e_s) >= 0 else -1
        d = getattr(self, "_draft", None)
        if d is not None and (d.get("pane") != which
                              or d.get("type") != "polyline"):
            d = None
        trace = list(d.get("pts3d") or []) if d is not None else []
        keys = d.get("_est_keys", set()) if d is not None else set()
        mask = [self._lv_est_key(q) in keys for q in trace]
        cur = phi % 360.0
        fin = {k: v for k, v in m.epi_planes.items()
               if abs(((float(k) - cur) + 180.0) % 360.0 - 180.0) > 1e-3}
        try:
            res = ee.estimate(self._vol, self._dims, apex, ax.axis, L, phi,
                              ax.meridian_dir, along, side, trace, mask, fin,
                              n_planes=len(m.plane_angles()))
        except Exception as ex:                          # noqa: BLE001
            import traceback
            traceback.print_exc()
            self._lv_est_fail(t("Epi 推定：エラーが発生しました（{e}）。",
                                e=str(ex)), t("エラーが発生しました"))
            return True
        if res.point is None:
            if res.reason == "noblood":
                self._lv_est_fail(t(
                    "Epi 推定：この高さには左室内腔（造影された血液）がありません。"
                    "手で点を置いてください。"), t("この高さに左室内腔がありません"))
            elif res.reason == "nocontrast":
                self._lv_est_fail(t(
                    "Epi 推定：左室内腔の造影が弱く、血液の境界を決められません。"
                    "手で点を置いてください。"), t("左室内腔の造影が弱い"))
            else:
                self._lv_est_fail(t(
                    "Endo からの推測ができません。いくつかの Epi 線の点を指定して"
                    "ください。"), t("Epi 線の点が足りません"))
            return True
        Q = np.asarray(res.point, float)
        try:
            Q = self._lv_at_apex_snap(Q, self._lv_active_apex(),
                                      float(self._lv_apex_range_mm(which)))
        except Exception:                                # noqa: BLE001
            pass
        if d is None:
            B = None
            if step == "trace":
                B = self._lv_at_ref_p3(self._lv_at_ref_idx(), "base", side)
            self._lv_at_start_trace(which, [B, Q])
            d = self._draft
        else:
            d["pts"].append(self._world3d_to_out(which, Q))
            d["pts3d"].append(Q.copy())
            self._draft_redo = []
            self._lv_at_fail_hide()
            self._redraw_meas(which)
        d.setdefault("_est_keys", set()).add(self._lv_est_key(Q))
        self._lv_at_note(t(
            "Epi 推定点：内腔境界 {rb} mm ＋ 壁厚 {th} mm（{src}の {n} 点の"
            "中央値）。", rb=f"{res.boundary:.1f}", th=f"{res.thick:.1f}",
            src=t(self._LV_EST_SRC.get(res.source, res.source)), n=res.n))
        return True

    def _lv_est_fail(self, text, short) -> None:
        self._lv_at_fail(text, short, caption=t("Epi 推定できません"))

    # ------------------------------------------------------------ notes
    def _lv_at_note(self, text) -> None:
        try:
            self.window().statusBar().showMessage(text, 20000)
        except Exception:                                # noqa: BLE001
            pass

    #: how long 「AutoTrack失敗」 stays over the pane (ms) — 75 % of the
    #: former 3 s; the next point placed takes it away sooner (user
    #: 2026-12-27)
    _LV_AT_FAIL_MS = 2250
    _LV_AT_FAIL_TAG = "lv_autotrack_failed"

    #: the 「AutoTrack失敗」 box's gap below the panes' top edge (px)
    _LV_AT_FAIL_TOP_PX = 8

    def _lv_at_fail_pos(self, frames, w):
        """Global top-centre of 「AutoTrack失敗」: the middle of the two panes
        (left + right) at their top edge, off the trace (user 2026-12-27:
        over the pane's centre it hid the Epi line being set); one pane
        shown → its top centre. None → the pane's centre (as before)."""
        try:
            from PyQt6.QtCore import QPoint
            rs = []
            for k in ("A", "B"):
                f = frames.get(k)
                if f is not None and f.isVisible():
                    tl = f.mapToGlobal(QPoint(0, 0))
                    rs.append((tl.x(), tl.y(), tl.x() + f.width()))
            if not rs and w is not None:
                tl = w.mapToGlobal(QPoint(0, 0))
                rs.append((tl.x(), tl.y(), tl.x() + w.width()))
            if not rs:
                return None
            x0 = min(r[0] for r in rs)
            x1 = max(r[2] for r in rs)
            y0 = min(r[1] for r in rs)
            return QPoint((x0 + x1) // 2, y0 + self._LV_AT_FAIL_TOP_PX)
        except Exception:                                # noqa: BLE001
            return None

    def _lv_at_fail_hide(self) -> None:
        """A point placed: 「AutoTrack失敗」 goes at once (when showing)."""
        try:
            from multi_dicomviewer.ui import pane_toast
            pane_toast.hide_pane_toast(self._LV_AT_FAIL_TAG)
        except Exception:                                # noqa: BLE001
            pass

    def _lv_at_fail(self, text, short="", caption=None) -> None:
        """AutoTrack failed: 「AutoTrack失敗」 + the short reason as a caption
        (the pane toast, as 「Zoom適応」) at the top centre of the two panes
        (_lv_at_fail_pos — not over the trace), the full text on the status
        line. (User 2026-12-25: the message did not show — a
        bubble at the button was replaced at once by the button's own help
        tooltip while the cursor stayed on it.)"""
        self._lv_at_note(text)
        try:
            from html import escape
            from multi_dicomviewer.ui import pane_toast
            lv = getattr(self, "_lv", None) or {}
            frames = getattr(self, "_frames", None) or {}
            w = frames.get(lv.get("pane")) or frames.get("B") \
                or frames.get("A")
            cap = escape(caption or t("AutoTrack失敗"))
            if short:
                cap += ("<br><span style='font-size:16px;font-weight:normal;"
                        "color:#ffffff'>" + escape(short) + "</span>")
            pane_toast.show_pane_toast(w, cap, self._LV_AT_FAIL_MS,
                                       tag=self._LV_AT_FAIL_TAG,
                                       at=self._lv_at_fail_pos(frames, w))
        except Exception:                                # noqa: BLE001
            pass
