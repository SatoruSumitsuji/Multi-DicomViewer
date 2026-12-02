# -*- coding: utf-8 -*-
"""The 「LV/Coronary/Territory」 tab of the left dock (6.1.0, user 2026-12-02).

It acts on the CT viewer of the ACTIVE pane and calls the same functions as
the bar under the images (which stays as it is):

- 読込ファイル: FullLv ＋ corotree ▶ territory, each with ⊗ Unload / ↻ reload
  and 保存済み / 未保存 (loading = drag & drop);
- LV: Epi境界 / Endo境界, 血液 None / All / LV, 壁厚 短軸 / 3D, FullLV保存;
- Coronary: ツリー表示, 背景心臓 (never both off), 保存 (.corotree.json);
- Territory: Territory Calc, 領域色 + 透過度, ターゲット 表示/非表示,
  Territory Manage, 保存 (.territory.json), the target table and results
  (the CoronaryTree tab's widgets, placed here).
"""
from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QDockWidget, QGroupBox, QHBoxLayout, QLabel,
                             QPushButton, QScrollArea, QToolButton,
                             QVBoxLayout, QWidget)

from multi_dicomviewer.i18n import t

_TOGGLE_CSS = ("QPushButton{padding:2px 8px;}"
               "QPushButton:checked{background:#1f8a8a;color:white;"
               "font-weight:bold;border:1px solid #146b6b;border-radius:3px;}"
               "QPushButton:disabled{color:#a8a8a8;}")
_BTN_CSS = "QPushButton{padding:2px 8px;} QPushButton:disabled{color:#a8a8a8;}"
_SAVE_CSS = ("QPushButton{border:2px solid #7b3fa0;border-radius:3px;"
             "padding:1px 8px;} QPushButton:disabled{color:#a8a8a8;"
             "border-color:#d0c0dc;}")
_CAP_CSS = "font-weight:bold;"
_HINT_CSS = "color:#888;"


class AnalysisPanel(QDockWidget):
    """The LV/Coronary/Territory dock (one per main window)."""

    def __init__(self, shell):
        super().__init__(t("LV/Coronary/Territory"), shell)
        self.setObjectName("AnalysisPanel")
        self._shell = shell
        self._v = None
        self._busy = False
        self._adopted = None
        self.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable
                         | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        body = QWidget()
        body.setMinimumWidth(220)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        self._ct_lbl = QLabel("")
        self._ct_lbl.setWordWrap(True)
        self._ct_lbl.setStyleSheet(_HINT_CSS)
        lay.addWidget(self._ct_lbl)

        # ---- 読込ファイル --------------------------------------------------
        g = self._g_files = QGroupBox(t("読込ファイル"))
        fl = QVBoxLayout(g)
        fl.setSpacing(2)
        self._file_rows = {}
        for kind in ("full", "tree", "terr"):
            row = QHBoxLayout()
            row.setSpacing(2)
            lb = QLabel("")
            lb.setTextFormat(Qt.TextFormat.RichText)
            lb.setWordWrap(True)
            ub = QToolButton()
            ub.setAutoRaise(True)
            ub.setFixedSize(18, 18)
            ub.setVisible(False)
            ub.clicked.connect(lambda _=False, k=kind: self._unload(k))
            sv = QToolButton()
            sv.setVisible(False)
            sv.clicked.connect(lambda _=False, k=kind: self._save_file(k))
            row.addWidget(lb, 1)
            row.addWidget(ub)
            row.addWidget(sv)
            fl.addLayout(row)
            self._file_rows[kind] = (lb, ub, sv)
        h = QLabel(t("読込はファイルをドラッグ＆ドロップしてください"))
        h.setStyleSheet(_HINT_CSS)
        h.setWordWrap(True)
        fl.addWidget(h)
        lay.addWidget(g)

        # ---- LV ---------------------------------------------------------
        g = self._g_lv = QGroupBox(t("LV"))
        ll = QVBoxLayout(g)
        ll.setSpacing(3)
        self._lv_show = {}
        row = self._row(ll, t("境界:"))
        for key, label in (("epi", "Epi境界"), ("endo", "Endo境界")):
            b = self._toggle(row, t(label))
            b.setToolTip(t("{n} の表示 / 非表示（データは保持）", n=t(label)))
            b.clicked.connect(lambda _=False, k=key: self._lv_show_clicked(k))
            self._lv_show[key] = b
        row.addStretch(1)
        row = self._row(ll, t("血液:"))
        self._blood = {}
        for mode, label in ((None, "None"), ("all", "All"), ("lv", "LV")):
            b = self._toggle(row, label)
            b.setToolTip({None: t("血液の表示なし"),
                          "all": t("全域の血液（HU範囲）を表示"),
                          "lv": t("LV の血液（LV-Blood）を表示")}[mode])
            b.clicked.connect(lambda _=False, m=mode: self._blood_clicked(m))
            self._blood[mode] = b
        row.addStretch(1)
        row = self._row(ll, t("壁厚:"))
        self._thick = {}
        for mode, label in (("sax", "短軸"), ("3d", "3D")):
            b = self._toggle(row, t(label))
            b.setToolTip(t("壁厚ヒートマップ（{n}）の表示 / 非表示"
                           "（短軸と3Dはどちらか一方）", n=t(label)))
            b.clicked.connect(lambda _=False, m=mode: self._thick_clicked(m))
            self._thick[mode] = b
        row.addStretch(1)
        row = QHBoxLayout()
        self._full_save = QPushButton(t("FullLV保存"))
        self._full_save.setStyleSheet(_SAVE_CSS)
        self._full_save.setToolTip(t("LV 解析を .FullLv.json に保存"))
        self._full_save.clicked.connect(self._full_save_clicked)
        row.addWidget(self._full_save)
        row.addStretch(1)
        ll.addLayout(row)
        self._lv_hint = self._hint(ll)
        lay.addWidget(g)

        # ---- Coronary ---------------------------------------------------
        g = self._g_coro = QGroupBox(t("Coronary"))
        cl = QVBoxLayout(g)
        cl.setSpacing(3)
        row = QHBoxLayout()
        self._tree_btn = self._toggle(row, t("ツリー表示"))
        self._tree_btn.setToolTip(t("冠動脈ツリーの表示 / 非表示"
                                    "（背景心臓が非表示の間は切り替えできません）"))
        self._tree_btn.clicked.connect(self._tree_clicked)
        self._heart_btn = self._toggle(row, t("背景心臓"))
        self._heart_btn.setToolTip(t(
            "CoronaryTreeモードの背景の心臓（CT画像）の表示 / 非表示。"
            "非表示はツリーの線だけを観察するため（編集の終了後のみ、"
            "その間は Zoom / Spin / Rotate / Move だけ使えます）"))
        self._heart_btn.clicked.connect(self._heart_clicked)
        row.addStretch(1)
        cl.addLayout(row)
        row = QHBoxLayout()
        self._tree_save = QPushButton(t("保存"))
        self._tree_save.setStyleSheet(_SAVE_CSS)
        self._tree_save.setToolTip(t("冠動脈ツリーを .corotree.json に保存"))
        self._tree_save.clicked.connect(self._tree_save_clicked)
        row.addWidget(self._tree_save)
        row.addStretch(1)
        cl.addLayout(row)
        self._coro_hint = self._hint(cl)
        lay.addWidget(g)

        # ---- Territory --------------------------------------------------
        g = self._g_terr = QGroupBox(t("Territory"))
        tl = self._terr_lay = QVBoxLayout(g)
        tl.setSpacing(3)
        row = QHBoxLayout()
        self._calc_btn = QPushButton(t("Territory Calc"))
        self._calc_btn.setStyleSheet(_BTN_CSS)
        self._calc_btn.clicked.connect(self._calc_clicked)
        row.addWidget(self._calc_btn)
        row.addStretch(1)
        tl.addLayout(row)
        self._terr_ctrl_slot = QVBoxLayout()     # 領域色 + 透過度 (adopted)
        tl.addLayout(self._terr_ctrl_slot)
        self._tgt_row = self._row(tl, t("ターゲット:"))
        self._mgr_btn = QPushButton(t("Territory Manage"))
        self._mgr_btn.setStyleSheet(_BTN_CSS)
        self._mgr_btn.setToolTip(t(
            "ターゲットの一覧・表示/非表示・名称・削除・元に戻すを"
            "別ウインドウで行います"))
        self._mgr_btn.clicked.connect(self._manage_clicked)
        self._tgt_row.addWidget(self._mgr_btn)
        self._tgt_row.addStretch(1)
        row = QHBoxLayout()
        self._terr_save = QPushButton(t("保存"))
        self._terr_save.setStyleSheet(_SAVE_CSS)
        self._terr_save.setToolTip(t("Territory を .territory.json に保存"))
        self._terr_save.clicked.connect(self._terr_save_clicked)
        row.addWidget(self._terr_save)
        row.addStretch(1)
        tl.addLayout(row)
        self._terr_res_slot = QVBoxLayout()      # table + results (adopted)
        tl.addLayout(self._terr_res_slot, 1)
        self._terr_hint = self._hint(tl)
        self._terr_hint.setText(t("ターゲットは VR 上の右クリック"
                                  "「ここにターゲット設定」で設定します"))
        lay.addWidget(g, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(body)
        self.setWidget(scroll)

        # light poll while shown: some LV / edit state changes reach no
        # refresh hook (cheap: reads flags and copies the bar's readout)
        self._timer = QTimer(self)
        self._timer.setInterval(700)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self.visibilityChanged.connect(lambda vis: vis and self.refresh())

    # ------------------------------------------------------------ helpers
    def _row(self, parent_lay, caption):
        row = QHBoxLayout()
        row.setSpacing(3)
        lb = QLabel(caption)
        lb.setStyleSheet(_CAP_CSS)
        row.addWidget(lb)
        parent_lay.addLayout(row)
        return row

    @staticmethod
    def _toggle(row, label):
        b = QPushButton(label)
        b.setCheckable(True)
        b.setStyleSheet(_TOGGLE_CSS)
        row.addWidget(b)
        return b

    @staticmethod
    def _hint(parent_lay):
        lb = QLabel("")
        lb.setStyleSheet(_HINT_CSS)
        lb.setWordWrap(True)
        parent_lay.addWidget(lb)
        return lb

    @staticmethod
    def _set(b, checked=None, enabled=None):
        if checked is not None and b.isChecked() != bool(checked):
            b.blockSignals(True)
            b.setChecked(bool(checked))
            b.blockSignals(False)
        if enabled is not None and b.isEnabled() != bool(enabled):
            b.setEnabled(bool(enabled))

    def _viewer(self):
        """The active pane's CT viewer (None: not a CT with the mode bar)."""
        pane = getattr(self._shell, "_active", None)
        try:
            v = pane.current_viewer() if pane is not None else None
        except Exception:                                # noqa: BLE001
            v = None
        if v is None or not hasattr(v, "refresh_ct_mode_bar") \
                or not getattr(v, "_ct_mode_btns", None):
            return None
        return v

    def _tree_dock(self):
        return getattr(self._shell, "_corotree_win", None)

    def _adopt(self) -> None:
        """Place the CoronaryTree tab's Territory widgets here (once)."""
        w = self._tree_dock()
        if w is None or w is self._adopted:
            return
        ctrl = getattr(w, "_terr_ctrl_w", None)
        res = getattr(w, "_terr_res_w", None)
        vis = getattr(w, "_targets_vis_btn", None)
        if ctrl is not None:
            self._terr_ctrl_slot.addWidget(ctrl)
            ctrl.show()
        if vis is not None:
            self._tgt_row.insertWidget(1, vis)
            vis.show()
        if res is not None:
            self._terr_res_slot.addWidget(res)
            res.show()
        self._adopted = w

    def _after(self) -> None:
        """Re-sync the bars (and this tab) after an action."""
        f = getattr(self._shell, "refresh_ct_mode_bars", None)
        if callable(f):
            try:
                f()
                return
            except Exception:                            # noqa: BLE001
                pass
        self.refresh()

    def _call(self, fn, *a):
        try:
            return fn(*a)
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return None

    def _poll(self) -> None:
        if self.isVisible() and not self.visibleRegion().isEmpty():
            self.refresh()

    # ------------------------------------------------------------ refresh
    def refresh(self) -> None:
        if self._busy:
            return
        self._busy = True
        try:
            self._refresh()
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
        finally:
            self._busy = False

    def _refresh(self) -> None:
        self._adopt()
        v = self._v = self._viewer()
        ok = v is not None
        for g in (self._g_files, self._g_lv, self._g_coro):
            if g.isEnabled() != ok:
                g.setEnabled(ok)
        for b in (self._calc_btn, self._mgr_btn, self._terr_save):
            if not ok:
                self._set(b, enabled=False)
        if not ok:
            self._ct_lbl.setText(t("3DCT のペインを選ぶと、そのCTの解析を"
                                   "ここで操作できます"))
            for lb, ub, sv in self._file_rows.values():
                lb.setText("")
                ub.setVisible(False)
                sv.setVisible(False)
            return
        self._ct_lbl.setText("")
        self._refresh_files(v)
        self._refresh_lv(v)
        self._refresh_coro(v)
        self._refresh_terr(v)

    def _refresh_files(self, v) -> None:
        lbls = getattr(v, "_ct_file_lbls", None) or {}
        ubs = getattr(v, "_ct_unload_btns", None) or {}
        svs = getattr(v, "_ct_file_save_btns", None) or {}
        for kind, (lb, ub, sv) in self._file_rows.items():
            vl = lbls.get(kind)
            txt = vl.text() if vl is not None else ""
            if lb.text() != txt:
                lb.setText(txt)
            tip = vl.toolTip() if vl is not None else ""
            if lb.toolTip() != tip:
                lb.setToolTip(tip)
            vb = ubs.get(kind)
            show = vb is not None and not vb.isHidden()
            if ub.isHidden() == show:
                ub.setVisible(show)
            if show:
                ub.setIcon(vb.icon())
                ub.setToolTip(vb.toolTip())
            vs = svs.get(kind)
            show = vs is not None and not vs.isHidden()
            if sv.isHidden() == show:
                sv.setVisible(show)
            if show:
                if sv.text() != vs.text():
                    sv.setText(vs.text())
                if sv.styleSheet() != vs.styleSheet():
                    sv.setStyleSheet(vs.styleSheet())
                sv.setToolTip(vs.toolTip())

    def _refresh_lv(self, v) -> None:
        g = lambda a: getattr(v, a, None)                # noqa: E731
        try:
            mode = v._ct_current_mode()
        except Exception:                                # noqa: BLE001
            mode = "standard"
        editing = False
        f = g("_lv_mode_active")
        if callable(f):
            try:
                editing = bool(f())
            except Exception:                            # noqa: BLE001
                editing = False
        is3d = (g("_mode") or "3D") == "3D"
        try:
            lvdata = bool(v._ct_lv_data())
        except Exception:                                # noqa: BLE001
            lvdata = False
        live = lvdata and is3d and not editing and mode in ("lv", "territory")
        for key, b in self._lv_show.items():
            try:
                avail, on = v._ctlv_show_state(key)
            except Exception:                            # noqa: BLE001
                avail, on = False, False
            self._set(b, checked=bool(on and avail),
                      enabled=live and mode == "lv" and avail)
        try:
            bavail = bool(v._ctlv_show_state("blood")[0])
        except Exception:                                # noqa: BLE001
            bavail = False
        cur = ("all" if g("_lvv_hl_on") else "lv" if g("_lvv_mask_on")
               else None)
        for m, b in self._blood.items():
            self._set(b, checked=(cur == m) and bavail,
                      enabled=live and bavail)
        tm = g("_lvv_thick_mode")
        for m, b in self._thick.items():
            self._set(b, checked=(tm == m),
                      enabled=live and g("_lvv") is not None
                      and (tm is None or tm == m))
        ready = False
        f = g("_ct_lv_ready")
        if callable(f):
            try:
                ready = bool(f())
            except Exception:                            # noqa: BLE001
                ready = False
        self._set(self._full_save, enabled=ready and not editing)
        if not lvdata:
            h = t("LV データなし（FullLv をドロップ、または LV 計測）")
        elif editing:
            h = t("LV の編集中です（表示の切替は編集の終了後）")
        elif not is3d:
            h = t("3D表示で使えます")
        elif mode not in ("lv", "territory"):
            h = t("表示の切替は LVモード（壁厚・血液は Territoryモードでも）"
                  "で使えます")
        else:
            h = ""
        if self._lv_hint.text() != h:
            self._lv_hint.setText(h)

    def _refresh_coro(self, v) -> None:
        sh = self._shell
        state = {}
        try:
            state = sh.ct_mode_state(v) or {}
        except Exception:                                # noqa: BLE001
            state = {}
        has_tree = bool(state.get("tree") or state.get("tree_mem"))
        tree_on = None
        try:
            tree_on = sh.ct_tree_overlay_on(v)
        except Exception:                                # noqa: BLE001
            tree_on = None
        hidden = False
        try:
            hidden = bool(v._coro_bg_view_only())
        except Exception:                                # noqa: BLE001
            hidden = False
        busy = ""
        if not hidden:
            try:
                busy = v.coro_bg_busy()
            except Exception:                            # noqa: BLE001
                busy = "-"
        # never both off: the tree stays while the heart is hidden; the heart
        # cannot be hidden while the tree is off (coro_bg_busy says so)
        self._set(self._tree_btn, checked=bool(tree_on),
                  enabled=has_tree and not hidden)
        self._set(self._heart_btn, checked=not hidden,
                  enabled=hidden or not busy)
        self._set(self._tree_save, enabled=has_tree)
        if hidden:
            h = t("背景心臓 非表示中：観察のみ（Zoom / Spin / Rotate / Move）。"
                  "編集を始めると自動で表示に戻ります")
        elif not has_tree:
            h = t("ツリーなし（.corotree.json / .cpr.json をドロップ、"
                  "または CPR 線を設定）")
        elif busy and busy != "-":
            h = t("背景心臓: {r}", r=busy)
        else:
            h = ""
        if self._coro_hint.text() != h:
            self._coro_hint.setText(h)

    def _refresh_terr(self, v) -> None:
        for mine, attr in ((self._calc_btn, "_ct_terr_btn"),
                           (self._mgr_btn, "_ct_terr_mgr_btn"),
                           (self._terr_save, "_ct_terr_save_btn")):
            src = getattr(v, attr, None)
            self._set(mine, enabled=src is not None and src.isEnabled())
            if src is not None and mine.toolTip() != src.toolTip():
                mine.setToolTip(src.toolTip())

    # ------------------------------------------------------------ actions
    def _unload(self, kind) -> None:
        if self._v is not None:
            self._call(self._v._ct_unload_clicked, kind)
        self._after()

    def _save_file(self, kind) -> None:
        if self._v is not None:
            self._call(self._v._ct_file_save_clicked, kind)
        self._after()

    def _lv_show_clicked(self, key) -> None:
        v = self._v
        if v is not None:
            self._call(v._ctlv_show_toggle, key,
                       self._lv_show[key].isChecked())
        self._after()

    def _blood_clicked(self, mode) -> None:
        v = self._v
        if v is not None:
            self._call(v._lv_set_blood, mode)
            for fn in ("_lvv_sync_noblood_btn", "_terr_btn_states",
                       "_ct_render"):
                f = getattr(v, fn, None)
                if callable(f):
                    self._call(f)
        self._after()

    def _thick_clicked(self, mode) -> None:
        v = self._v
        if v is not None:
            self._call(v._terr_toggle_thick, mode)
        self._after()

    def _full_save_clicked(self) -> None:
        v = self._v
        if v is not None:
            self._call(v._full_lv_save)
        self._after()

    def _tree_clicked(self) -> None:
        v = self._v
        if v is not None and hasattr(self._shell, "ct_tree_show"):
            self._call(self._shell.ct_tree_show, v,
                       self._tree_btn.isChecked())
        self._after()

    def _heart_clicked(self) -> None:
        v = self._v
        if v is not None:
            want_hide = not self._heart_btn.isChecked()
            ok = self._call(v.coro_bg_set, want_hide)
            if not ok and want_hide:
                try:
                    r = v.coro_bg_busy()
                except Exception:                        # noqa: BLE001
                    r = ""
                if r:
                    self._coro_hint.setText(t("背景心臓: {r}", r=r))
        self._after()

    def _tree_save_clicked(self) -> None:
        v = self._v
        if v is not None and hasattr(self._shell, "ct_file_save"):
            self._call(self._shell.ct_file_save, v, "tree")
        self._after()

    def _calc_clicked(self) -> None:
        if self._v is not None:
            self._call(self._v._ct_territory_compute_clicked)
        self._after()

    def _manage_clicked(self) -> None:
        if self._v is not None:
            self._call(self._v._ct_territory_manage)
        self._after()

    def _terr_save_clicked(self) -> None:
        if self._v is not None:
            self._call(self._v._ct_territory_save_clicked)
        self._after()
