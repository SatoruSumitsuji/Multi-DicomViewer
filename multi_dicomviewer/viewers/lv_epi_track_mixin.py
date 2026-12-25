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
usual (double / right click) — it is splined as any Epi trace. Ctrl+Z takes
back a whole AutoTrack run in one step (Ctrl+Y puts it back).

The trace's points before it is finished (user 2026-12-25): a right-drag on
a point moves it (Mac: Ctrl+drag); a right-click on a point → AutoTrack
(only on an end: the last point extends forward, the first backward) /
この点を含め先の点を削除 / この点を削除 / Epi線確定. Off the points a
right-click still finishes the line. Each edit is one Ctrl+Z step.

Not with the Epi テンプレート or in SAX.
"""
from __future__ import annotations

import numpy as np

from multi_dicomviewer.i18n import t

#: ui_state key — the edit-point spacing (mm)
_SPACING_KEY = "lv_epi_track_spacing_mm"
#: Ctrl+Y entry of an edit (a run, a point moved, points deleted)
_OP = "__lv_epi_track_op__"

_TIP = ("Epi の点を自動で延ばします（CPR の AutoTrack と同じ考え方）。"
        "Epi 線のない断面で、心筋の開始点と次の点を手でクリックしてから押すと、"
        "最後の 2 点の向きに心外膜のエッジを追って点を加えます（既定 10 mm 間隔。"
        "右クリックで 5 mm に変更）。CT 値の差が小さくなった所（中隔・下壁など）、"
        "前方の円内に開始点・心尖部点・MV-AoV 点・置いた点がある所、断面の端で"
        "止まります。続きは手で点を置くか、新しい 2 点からもう一度押し、いつもどおり"
        "線を確定するとスプライン補正されます。Ctrl+Z で 1 回分をまとめて戻せます。"
        "確定前の点は、右ドラッグ（Mac は Ctrl+ドラッグ）で移動、右クリックで"
        "メニュー（AutoTrack〔端点のみ〕・この点を含め先の点を削除・この点を削除・"
        "Epi線確定）。点の上以外の右クリックは確定です。")

_WHY = {
    "weak": "CT 値の差が小さくなったため停止",
    "landmark": "前方に開始点・心尖部点・MV-AoV 点・置いた点があるため停止",
    "edge": "断面の端で停止",
    "axis": "中心線の手前で停止",
    "loop": "線が戻るため停止",
    "length": "長さの上限で停止",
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

    def _lv_at_menu(self, pos) -> None:
        """Right-click on AutoTrack: the edit-point spacing (5 / 10 mm)."""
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
                "AutoTrack失敗：Epi の長軸トレース中に使います（SAX 表示・"
                "テンプレート中は使えません）。"),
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
        if backward:
            seeds = seeds[::-1]
        try:
            ca = self._lv_active_apex()
            if ca is not None:
                stops.append(np.asarray(ca, float))
        except Exception:                                # noqa: BLE001
            pass
        prm = et.EpiTrackParams(spacing_mm=self._lv_at_spacing())
        try:
            res = et.track_epi(self._vol, self._dims, apex, ax.axis, e_s, L,
                               seeds, stops=stops, prm=prm)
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
        if not res.points:
            self._lv_at_fail(t(
                "AutoTrack失敗：延ばせる点が見つかりませんでした（{why}）。",
                why=why), t("延ばせる点が見つかりません"))
            return
        try:
            Pa = self._lv_active_apex()
            rng = float(self._lv_apex_range_mm(pane))
        except Exception:                                # noqa: BLE001
            Pa, rng = None, 0.0
        items = []
        for P in res.points:
            P = self._lv_at_apex_snap(np.asarray(P, float), Pa, rng)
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
            n=len(res.points), why=why))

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

    # ------------------------------------------------------------ notes
    def _lv_at_note(self, text) -> None:
        try:
            self.window().statusBar().showMessage(text, 20000)
        except Exception:                                # noqa: BLE001
            pass

    #: how long 「AutoTrack失敗」 stays over the pane (ms)
    _LV_AT_FAIL_MS = 3000

    def _lv_at_fail(self, text, short="") -> None:
        """AutoTrack failed: 「AutoTrack失敗」 + the short reason as a caption
        over the trace pane (the pane toast, as 「Zoom適応」), the full text
        on the status line. (User 2026-12-25: the message did not show — a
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
            cap = escape(t("AutoTrack失敗"))
            if short:
                cap += ("<br><span style='font-size:16px;font-weight:normal;"
                        "color:#ffffff'>" + escape(short) + "</span>")
            pane_toast.show_pane_toast(w, cap, self._LV_AT_FAIL_MS)
        except Exception:                                # noqa: BLE001
            pass
