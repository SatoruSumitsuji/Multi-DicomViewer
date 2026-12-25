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

Not with the Epi テンプレート or in SAX.
"""
from __future__ import annotations

import numpy as np

from multi_dicomviewer.i18n import t

#: ui_state key — the edit-point spacing (mm)
_SPACING_KEY = "lv_epi_track_spacing_mm"
#: Ctrl+Y entry of a whole run
_RUN = "__lv_epi_track_run__"

_TIP = ("Epi の点を自動で延ばします（CPR の AutoTrack と同じ考え方）。"
        "Epi 線のない断面で、心筋の開始点と次の点を手でクリックしてから押すと、"
        "最後の 2 点の向きに心外膜のエッジを追って点を加えます（既定 10 mm 間隔。"
        "右クリックで 5 mm に変更）。CT 値の差が小さくなった所（中隔・下壁など）、"
        "前方の円内に開始点・心尖部点・MV-AoV 点・置いた点がある所、断面の端で"
        "止まります。続きは手で点を置くか、新しい 2 点からもう一度押し、いつもどおり"
        "線を確定するとスプライン補正されます。Ctrl+Z で 1 回分をまとめて戻せます。")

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

    def _lv_epi_autotrack(self, *_a) -> None:
        from multi_dicomviewer.core import lv_epi_track as et
        if not self._lv_at_ready():
            self._lv_at_note(t(
                "AutoTrack：Epi の長軸トレース中に使います（SAX 表示・テンプレート"
                "中は使えません）。"))
            return
        lv = self._lv
        pane = lv["pane"]
        d = getattr(self, "_draft", None)
        if (d is None or d.get("pane") != pane
                or d.get("type") != "polyline"
                or len(d.get("pts3d") or []) < 2
                or len(d["pts3d"]) != len(d.get("pts") or [])):
            self._lv_at_note(t(
                "AutoTrack：先にこの断面の Epi の点を 2 つ以上クリックしてください"
                "（最後の 2 点の向きに延ばします）。"))
            return
        fr = self._lv_at_frame()
        if fr is None or getattr(self, "_vol", None) is None:
            return
        apex, ax, point, L = fr
        phi = float(lv["model"].plane_angles()[lv["plane_idx"]])
        e_s = np.asarray(ax.meridian_dir(phi), float)
        seeds = [np.asarray(q, float) for q in d["pts3d"]]
        stops = list(seeds) + [apex, np.asarray(point, float)]
        try:
            ca = self._lv_active_apex()
            if ca is not None:
                stops.append(np.asarray(ca, float))
        except Exception:                                # noqa: BLE001
            pass
        prm = et.EpiTrackParams(spacing_mm=self._lv_at_spacing())
        res = et.track_epi(self._vol, self._dims, apex, ax.axis, e_s, L,
                           seeds, stops=stops, prm=prm)
        if res.reason == "seed_weak":
            self._lv_at_note(t(
                "AutoTrack：最後の 2 点の間は CT 値の差が小さいため、自動では延ばせ"
                "ません。手で点を置いてください。"))
            return
        why = t(_WHY.get(res.reason, "長さの上限で停止"))
        if not res.points:
            self._lv_at_note(t(
                "AutoTrack：延ばせる点が見つかりませんでした（{why}）。",
                why=why))
            return
        n0 = len(d["pts"])
        try:
            Pa = self._lv_active_apex()
            rng = float(self._lv_apex_range_mm(pane))
        except Exception:                                # noqa: BLE001
            Pa, rng = None, 0.0
        for P in res.points:
            P = np.asarray(P, float)
            if Pa is not None and float(np.linalg.norm(
                    P - np.asarray(Pa, float))) <= rng:
                P = np.asarray(Pa, float).copy()   # onto the apex, as a click
            d["pts"].append(self._world3d_to_out(pane, P))
            d["pts3d"].append(P)
        d.setdefault("_at_runs", []).append((n0, len(d["pts"])))
        self._draft_redo = []
        self._redraw_geom(pane)
        self._lv_at_note(t(
            "AutoTrack：{n} 点を追加しました（{why}）。続きは手で点を置くか、"
            "新しい 2 点からもう一度 AutoTrack を押してください。",
            n=len(res.points), why=why))

    # ------------------------------------------- Ctrl+Z / Ctrl+Y: one run
    def _lv_at_pop_run(self, d) -> bool:
        """Ctrl+Z during a trace whose last points are an AutoTrack run: all
        of them go (one redo entry). False = not a run (one point as usual)."""
        runs = d.get("_at_runs") if d else None
        if not runs or runs[-1][1] != len(d.get("pts") or []):
            return False
        n0, n1 = runs.pop()
        if len(d.get("pts3d") or []) != n1:
            return False
        grp = list(zip(d["pts"][n0:n1], d["pts3d"][n0:n1]))
        del d["pts"][n0:n1]
        del d["pts3d"][n0:n1]
        self._draft_redo.append((_RUN, grp))
        self._redraw_meas(d["pane"])
        return True

    def _lv_at_push_run(self, d) -> bool:
        """Ctrl+Y: a whole AutoTrack run back."""
        redo = getattr(self, "_draft_redo", None)
        if not d or not redo or not isinstance(redo[-1], tuple) \
                or redo[-1][0] != _RUN:
            return False
        _tag, grp = redo.pop()
        n0 = len(d["pts"])
        for pt, p3 in grp:
            d["pts"].append(pt)
            d.setdefault("pts3d", []).append(p3)
        d.setdefault("_at_runs", []).append((n0, len(d["pts"])))
        self._redraw_meas(d["pane"])
        return True

    def _lv_at_note(self, text) -> None:
        try:
            self.window().statusBar().showMessage(text, 20000)
        except Exception:                                # noqa: BLE001
            pass
