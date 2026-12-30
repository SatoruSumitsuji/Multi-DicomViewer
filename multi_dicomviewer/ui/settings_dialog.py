"""Unified Settings popup (top-bar "Settings" button).

Gathers the app-wide display preferences in one place:

  * Display count and memory — one memory budget (GB, auto = a share of the
    PC's RAM) for every fully loaded pane, plus how many 3DCT panes stay live
    (GL render windows); older panes become memory-saving stills
    (core.mem_budget, settings.load_mem_budget / load_live_caps).
  * Angio image quality — S-Cine / S-Zoom / Denoise (settings.display_quality).
  * CT colour — a button that opens the HU colour-map editor for the active
    CT pane (that editor applies live and is per-viewer).
"""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from multi_dicomviewer.core import image_quality, settings
from multi_dicomviewer.i18n import t


class _ColorButton(QPushButton):
    """A small swatch button that opens a colour picker and remembers the pick
    as a '#rrggbb' string (`.hex`)."""

    def __init__(self, hex_color: str, title: str, parent=None):
        super().__init__(parent)
        self._title = title
        self.hex = hex_color
        self.setFixedSize(46, 22)
        self.clicked.connect(self._pick)
        self._apply()

    def _apply(self):
        c = QColor(self.hex)
        txt = "#000000" if c.lightnessF() > 0.6 else "#ffffff"
        self.setStyleSheet(
            f"background:{self.hex}; color:{txt}; border:1px solid #888;")
        self.setText(self.hex)

    def _pick(self):
        c = QColorDialog.getColor(QColor(self.hex), self, self._title)
        if c.isValid():
            self.hex = c.name()
            self._apply()


class SettingsDialog(QDialog):
    """App-wide display settings. *caps* is {"CT": n} (an "XA" entry is
    ignored); *quality* is the display-quality dict; *on_ct_color* opens the
    CT colour-map editor; *mem_budget* is (auto, GB); *mem_used* the bytes the
    live panes use now (shown for reference)."""

    def __init__(self, caps: dict, quality: dict, on_ct_color,
                 on_advanced=None, parent=None, lv_endo=None, lv_wall=None,
                 coronary=None, mouse_grid=None, on_export=None,
                 on_import=None, mem_budget=None, mem_used=0,
                 startup_display=None):
        super().__init__(parent)
        self.setWindowTitle(t("Settings"))
        # Native min / max / close buttons top-right (this also gives, for free,
        # double-click-titlebar-to-maximize and drag-to-screen-edge snap/vertical-
        # maximize from the OS). The many sections scroll, so maximizing helps.
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint)
        self._on_ct_color = on_ct_color
        self._on_advanced = on_advanced
        self._on_export = on_export
        self._on_import = on_import
        # Wider + scrollable: the sections stack vertically and there are now many,
        # so the content scrolls inside a fixed-size, comfortably wide dialog.
        self.setMinimumWidth(560)
        outer = QVBoxLayout(self)
        _scroll = QScrollArea()
        _scroll.setWidgetResizable(True)
        self._scroll = _scroll
        _content = QWidget()
        _scroll.setWidget(_content)
        outer.addWidget(_scroll, 1)
        root = QVBoxLayout(_content)

        # ---- 起動時匿名化DICOMタグ表示設定 (user 2026-12-30: first, so no
        # patient information is shown by mistake) ---------------------------
        sd = dict(settings.STARTUP_DISPLAY_DEFAULTS)
        sd.update(startup_display or {})
        gb_sd = QGroupBox(t("起動時匿名化DICOMタグ表示設定"))
        sdform = QFormLayout(gb_sd)
        sdnote = QLabel(t(
            "アプリ起動時の匿名化と DICOM タグ表示の状態です。次回の起動から"
            "使われます（起動中の切り替えはこれまでどおり上部のボタンで）。"))
        sdnote.setWordWrap(True)
        sdform.addRow(sdnote)
        self._sd_anon_combo = QComboBox()
        for key, label in (("on", "オン"), ("off", "オフ"),
                           ("keep", "前回終了時状況を保持")):
            self._sd_anon_combo.addItem(t(label), key)
        self._sd_anon_combo.setCurrentIndex(
            max(0, self._sd_anon_combo.findData(sd.get("anon"))))
        sdform.addRow(t("匿名化"), self._sd_anon_combo)
        self._sd_tags_combo = QComboBox()
        for key, label in (("show", "表示"), ("hide", "非表示"),
                           ("keep", "前回終了時状況を保持")):
            self._sd_tags_combo.addItem(t(label), key)
        self._sd_tags_combo.setCurrentIndex(
            max(0, self._sd_tags_combo.findData(sd.get("tags"))))
        sdform.addRow(t("DICOMタグ表示"), self._sd_tags_combo)
        root.addWidget(gb_sd)

        # ---- Display count and memory (user 2026-12-09) -------------------
        from multi_dicomviewer.core import mem_budget as mb
        gb_count = QGroupBox(t("Display count and memory"))
        cform = QFormLayout(gb_count)
        # 3DCT: the count only, never the budget (user 2026-12-21)
        cnote = QLabel(t(
            "Angio and IVUS stay fully loaded up to the memory budget (the "
            "amount of image data counts, not the number of studies; the 3DCTs "
            "shown count too). Beyond it the least-recently-used angio / IVUS "
            "panes become a still snapshot; click one to reload it. A 3DCT is "
            "never made a still by the budget: the Live 3DCT panes number "
            "below decides how many stay live."))
        cnote.setWordWrap(True)
        cform.addRow(cnote)
        self._ram = mb.physical_ram_bytes()
        auto, gbv = mem_budget if mem_budget is not None else (
            True, mb.auto_budget_gb(self._ram))
        self._mem_auto = QCheckBox(t("Auto ({p:.0f}% of the PC's memory = {g:.1f} GB)",
                                     p=mb.AUTO_FRACTION * 100,
                                     g=mb.auto_budget_gb(self._ram)))
        self._mem_auto.setChecked(bool(auto))
        self._mem_gb = QDoubleSpinBox()
        self._mem_gb.setDecimals(1)
        self._mem_gb.setSingleStep(mb.STEP_GB)
        self._mem_gb.setRange(mb.MIN_GB, mb.max_budget_gb(self._ram))
        self._mem_gb.setSuffix(" GB")
        self._mem_gb.setValue(mb.auto_budget_gb(self._ram) if auto
                              else mb.clamp_budget_gb(gbv, self._ram))
        self._mem_gb.setEnabled(not auto)
        cform.addRow(QLabel(t("PC memory: {g:.1f} GB", g=self._ram / mb.GB)))
        cform.addRow(self._mem_auto)
        cform.addRow(t("Memory budget"), self._mem_gb)
        self._mem_hint = QLabel()
        self._mem_hint.setWordWrap(True)
        cform.addRow(self._mem_hint)
        self._mem_used = int(mem_used or 0)
        self._mem_auto.toggled.connect(self._on_mem_auto)
        self._mem_gb.valueChanged.connect(lambda *_: self._update_mem_hint())
        self._update_mem_hint()
        self._spins: dict[str, QSpinBox] = {}
        for key, label in (("CT", t("Live 3DCT panes")),):
            sb = QSpinBox()
            sb.setRange(settings.LIVE_CAPS_MIN[key], settings.LIVE_CAPS_MAX[key])
            sb.setValue(int(caps.get(key, settings.LIVE_CAPS_DEFAULT[key])))
            sb.setSuffix(t("  (max {n})", n=settings.LIVE_CAPS_MAX[key]))
            sb.setToolTip(t(
                "How many 3DCT panes stay live at once, whatever the memory: "
                "each holds its own 3-D render windows, and too many can show "
                "black on some graphics drivers."))
            self._spins[key] = sb
            cform.addRow(label, sb)
        root.addWidget(gb_count)
        # Warn the FIRST time the user RAISES CT panes to ≥2 (several live CT
        # volumes can exhaust GPU/RAM → force-quit on modest machines). Connected
        # AFTER the initial setValue above, so opening the dialog on an already-≥2
        # setting doesn't nag. Cancel reverts to 1; OK acknowledges for this
        # dialog session (raising 2→3→4 won't re-prompt).
        self._ct_multi_ack = int(caps.get("CT", 1)) >= 2
        self._spins["CT"].valueChanged.connect(self._on_ct_count_changed)

        # ---- Angio image quality ------------------------------------------
        gb_q = QGroupBox(t("Angio image quality"))
        qlay = QVBoxLayout(gb_q)
        have_cv2 = image_quality.available()
        self._q_boxes: dict[str, QCheckBox] = {}
        for key, label, tip, needs_cv2 in (
            ("xa_hq_cine", t("S-Cine"),
             t("Smooth (bilinear) frames even during cine playback. "
               "Default off (fast). Affects motion only."), False),
            ("xa_smooth", t("S-Zoom"),
             t("High-quality (Lanczos) upscaling — sharper when enlarged. "
               "Default off. For fast machines."), True),
            ("xa_denoise", t("Denoise"),
             t("Edge-preserving noise reduction — calms speckle while keeping "
               "vessel/catheter edges crisp. Default off."), True),
        ):
            cb = QCheckBox(label)
            cb.setChecked(bool(quality.get(key)))
            cb.setToolTip(tip)
            if needs_cv2 and not have_cv2:
                cb.setEnabled(False)
                cb.setToolTip(tip + t("  (OpenCV not available)"))
            self._q_boxes[key] = cb
            qlay.addWidget(cb)
        # Advanced… → fine denoise/sharpen/CLAHE with a live preview.
        adv_btn = QPushButton(t("Advanced…"))
        adv_btn.setToolTip(
            t("Fine-tune denoise strength, sharpening and local contrast "
              "(applies while Denoise is on; live preview)"))
        adv_btn.setEnabled(callable(self._on_advanced) and have_cv2)
        adv_btn.clicked.connect(self._open_advanced)
        qlay.addWidget(adv_btn)
        root.addWidget(gb_q)

        # ---- CT colour -----------------------------------------------------
        gb_c = QGroupBox(t("CT colour"))
        clay = QHBoxLayout(gb_c)
        clay.addWidget(QLabel(t("HU-value colour map:")))
        color_btn = QPushButton(t("Color setting…"))
        color_btn.setToolTip(
            t("Edit the HU-value colour bands for the active CT pane"))
        color_btn.clicked.connect(self._open_color)
        clay.addWidget(color_btn)
        clay.addStretch(1)
        root.addWidget(gb_c)

        # ---- CT 計測モード変更表示 ------------------------------------------
        # A tool key (Z / V / R …) shows "Zoom適応" etc. centred on the active
        # pane for this long; 0 = no caption (the frame still blinks).
        gb_tt = QGroupBox(t("CT 計測モード"))
        ttform = QFormLayout(gb_tt)
        self._tool_toast_combo = QComboBox()
        for _ms in settings.TOOL_TOAST_MS_CHOICES:
            self._tool_toast_combo.addItem(
                t("0 秒（表示なし）") if _ms == 0
                else t("{s:.1f} 秒", s=_ms / 1000.0), _ms)
        _tt = int(quality.get("tool_toast_ms",
                              settings._DQ_DEFAULTS["tool_toast_ms"]))
        _ti = self._tool_toast_combo.findData(_tt)
        self._tool_toast_combo.setCurrentIndex(
            _ti if _ti >= 0 else self._tool_toast_combo.findData(500))
        self._tool_toast_combo.setToolTip(t(
            "キー（Z / V / R など）で計測モードを切り替えたとき、選択中のペイン"
            "中央に「Zoom適応」などを表示する時間。0 秒で表示しません。"))
        ttform.addRow(t("計測モード変更表示時間"), self._tool_toast_combo)
        root.addWidget(gb_tt)

        # ---- CT image quality (Mac 3DCT only) -----------------------------
        gb_ctq = QGroupBox(t("CT Image Quality (Only Mac)"))
        ctqlay = QVBoxLayout(gb_ctq)
        self._ctq_radios: dict[str, QRadioButton] = {}
        mode = quality.get("ct_quality_mode", "adaptive")
        if mode not in ("high", "adaptive", "low"):
            mode = "adaptive"
        for val, label, tip in (
            ("high", t("Always high quality"),
             t("Keep 3DCT MPR sharp even while dragging / zooming / rotating. "
               "Smoother on a fast Mac; heavier on a slow one.")),
            ("adaptive", t("High when still, low while moving"),
             t("Sharp static image; a coarse preview only while you "
               "drag / zoom / rotate. Default.")),
            ("low", t("Always low quality"),
             t("Always the coarse preview — fastest, for slow machines.")),
        ):
            rb = QRadioButton(label)
            rb.setToolTip(tip)
            rb.setChecked(val == mode)
            self._ctq_radios[val] = rb
            ctqlay.addWidget(rb)
        root.addWidget(gb_ctq)

        # ---- LV Auto-Endo -------------------------------------------------
        # The Auto-Endo build METHOD (方式) and the rarely touched per-method
        # shape/resolution values live here. Defaults are good for almost everyone.
        lv = dict(settings._LV_ENDO_DEFAULTS)
        if isinstance(lv_endo, dict):
            lv.update({k: lv_endo[k] for k in lv if k in lv_endo})
        gb_lv = QGroupBox(t("LV Auto-Endo"))
        lvform = QFormLayout(gb_lv)
        lvnote = QLabel(
            t("Auto-Endo の作り方 (方式) と形状/解像度。通常は既定のままで構いません。"
              "解像度を小さくすると精細ですが遅くなります。"))
        lvnote.setWordWrap(True)
        lvform.addRow(lvnote)
        # 方式 (method): the Auto-Endo build algorithm — sits ABOVE 凹み判定 (弦長),
        # which is the 凸包滑 method's concavity test. Default 凸包滑 (hull_smooth).
        self._lv_method_combo = QComboBox()
        _method_labels = (
            ("hull_smooth", t("凸包滑")),
            ("hull", t("凸包(層)")),
            ("hull_round", t("凸包(丸)")),
            ("polar", t("放射")),
            ("convex3d", t("3D凸包")),
        )
        for data, label in _method_labels:
            self._lv_method_combo.addItem(label, data)
        mi = self._lv_method_combo.findData(lv.get("method", "hull_smooth"))
        self._lv_method_combo.setCurrentIndex(mi if mi >= 0 else 0)
        self._lv_method_combo.setToolTip(
            t("Auto-Endo の作り方: 凸包滑=短軸レベル凸包の頂点間を外に膨らむ滑らかな"
              "カーブで結ぶ(推奨)、凸包(層)=凸包の多角形そのまま、凸包(丸)=円に近づける"
              "(肉柱)、放射=各方向の最遠血流(肉柱で谷を橋渡し)、3D凸包=3次元凸包"))
        lvform.addRow(t("方式"), self._lv_method_combo)
        self._lv_spins: dict[str, QDoubleSpinBox | QSpinBox] = {}
        # (key, label, tip, is_int, lo, hi, step, decimals, suffix)
        lv_fields = (
            ("close_mm", t("膨らみ (肉柱)"),
             t("方式ごとの形状係数: 凸包滑=凹み(頂点間)を外へ膨らませる量 / "
               "凸包(丸)=円に近づける度合い / 放射=谷を橋渡しする角度幅。大きいほど"
               "丸く/大きく橋渡し。凸包(層)・3D凸包では無効。「凹み判定(弦長)」とは"
               "別の値です。"),
             True, 1, 20, 1, 0, t(" mm")),
            ("min_chord_mm", t("凸包滑: 凹み判定 (弦長)"),
             t("Hull edges longer than this (mm) are treated as concavities and "
               "bulged; shorter = convex wall, kept straight."),
             False, 1.0, 30.0, 0.5, 1, t(" mm")),
            ("n_meridians", t("放射: 本数"),
             t("Number of radial directions used by the 放射 method. Higher = "
               "finer angular detail, a little slower."),
             True, 60, 720, 20, 0, ""),
            ("grid_mm", t("マスク解像度"),
             t("Auto-Endo mask sampling pitch (mm). Smaller = finer surface, "
               "slower to compute."),
             False, 0.3, 2.0, 0.1, 1, t(" mm")),
            ("step_mm", t("輪郭解像度"),
             t("Displayed Endo outline sampling pitch (mm). Smaller = smoother "
               "line, a little slower to draw."),
             False, 0.3, 1.5, 0.05, 2, t(" mm")),
        )
        for key, label, tip, is_int, lo, hi, step, dec, suf in lv_fields:
            sb = QSpinBox() if is_int else QDoubleSpinBox()
            if not is_int:
                sb.setDecimals(dec)
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
            sb.setValue(int(lv[key]) if is_int else float(lv[key]))
            if suf:
                sb.setSuffix(suf)
            sb.setToolTip(tip)
            self._lv_spins[key] = sb
            lvform.addRow(label, sb)
        root.addWidget(gb_lv)

        # ---- LV Epi HU補正範囲 ---------------------------------------------
        # ± band (mm) around the traced Epi spline within which Epi HU補正 may
        # move the border; the same band is drawn on the long-axis pane while
        # tracing, so the user can see how far the snap reaches.
        gb_epi = QGroupBox(t("LV Epi HU補正範囲"))
        epiform = QFormLayout(gb_epi)
        epinote = QLabel(t(
            "Epi HU補正で境界を動かせる範囲（スプライン線から短軸の半径方向に±）。"
            "Epi トレース中、右ペインの長軸画像にこの幅の帯を表示します。"
            "広げると心膜・肺静脈・肺の境界に引き寄せられやすくなります。既定 ±4.0 mm。"))
        epinote.setWordWrap(True)
        epiform.addRow(epinote)
        self._epi_hu_range_combo = QComboBox()
        for i in range(19):                       # 1.0 … 10.0 mm, 0.5 mm steps
            mm = 1.0 + 0.5 * i
            self._epi_hu_range_combo.addItem(f"± {mm:.1f} mm", mm)
        cur = float(lv.get("epi_hu_range_mm", 5.0))
        ci = int(round((min(10.0, max(1.0, cur)) - 1.0) / 0.5))
        self._epi_hu_range_combo.setCurrentIndex(ci)
        self._epi_hu_range_combo.setToolTip(t(
            "Epi HU補正範囲（±mm）。この範囲の外にある HU の境界は使いません。"))
        epiform.addRow(t("LV Epi HU補正範囲"), self._epi_hu_range_combo)
        # Epi境界設定断面数: long-axis planes traced for the Epi border.
        self._epi_planes_combo = QComboBox()
        for nn in (4, 6, 8, 10, 12, 16):
            self._epi_planes_combo.addItem(str(nn), nn)
        cur_n = int(lv.get("epi_n_planes", 8))
        ix = self._epi_planes_combo.findData(cur_n)
        self._epi_planes_combo.setCurrentIndex(ix if ix >= 0 else 2)
        self._epi_planes_combo.setToolTip(t(
            "LV モードで Epi 境界を設定する長軸断面の数（1 断面で境界線 2 本）。"
            "次に LV モードを開始したときから有効です。"))
        epiform.addRow(t("Epi境界設定断面数"), self._epi_planes_combo)
        root.addWidget(gb_epi)

        # ---- LV wall-thickness colour bands (壁厚) -------------------------
        gb_wall = QGroupBox(t("LV wall thickness colour (壁厚)"))
        wform = QFormLayout(gb_wall)
        wnote = QLabel(t(
            "Colour thresholds in mm for the 壁厚3D / 壁厚短軸 heat maps, thin→"
            "thick = red→green. Enter any number of ASCENDING values separated "
            "by commas (N values = N+1 colour bands). Default 5, 7, 9."))
        wnote.setWordWrap(True)
        wform.addRow(wnote)
        thr = (lv_wall or {}).get("thresholds") or [5.0, 7.0, 9.0]
        self._wall_edit = QLineEdit(", ".join(f"{float(x):g}" for x in thr))
        self._wall_edit.setToolTip(t("e.g. '4, 6, 8, 10' for 5 bands, or '6' "
                                     "for a single thin/thick split at 6 mm"))
        wform.addRow(t("しきい値 (mm)"), self._wall_edit)
        root.addWidget(gb_wall)

        # ---- Coronary Tree / Territory ------------------------------------
        cp = coronary or settings.load_coronary_params()
        gb_coro = QGroupBox(t("Coronary Tree / Territory"))
        coform = QFormLayout(gb_coro)
        cnote2 = QLabel(t(
            "冠動脈の見た目を設定します（アプリ修正不要）。太さ・LM比・境界(ハロー)の"
            "色/透過度・各系統/ターゲットの色。VRの太さ/ハローはWindows・Mac両方で有効。"))
        cnote2.setWordWrap(True)
        coform.addRow(cnote2)
        # 太さ (直径)
        self._coro_dia = QDoubleSpinBox()
        self._coro_dia.setRange(settings.CORONARY_TUBE_MIN,
                                settings.CORONARY_TUBE_MAX)
        self._coro_dia.setSingleStep(settings.CORONARY_TUBE_STEP)
        self._coro_dia.setDecimals(1)
        self._coro_dia.setSuffix(" mm")
        self._coro_dia.setValue(float(cp.get("tube_diameter_mm", 1.0)))
        coform.addRow(t("冠動脈の太さ（直径）"), self._coro_dia)
        # VR: the tubes as thick as the vessel (user 2026-12-04)
        self._coro_real = QCheckBox(t("VRの冠動脈を実際の血管の太さで描く"))
        self._coro_real.setToolTip(t(
            "CT から線に沿って内腔の半径を測り、その太さで VR のチューブを"
            "描きます（近位は太く、遠位は細く）。オフにすると上の太さで"
            "全部同じ太さに描きます。測れない部分は前後の太さを使います。"))
        self._coro_real.setChecked(bool(cp.get("tube_real_size", True)))
        coform.addRow("", self._coro_real)
        # LM 太さ比
        self._coro_lm = QDoubleSpinBox()
        self._coro_lm.setRange(settings.CORONARY_LM_MIN, settings.CORONARY_LM_MAX)
        self._coro_lm.setSingleStep(settings.CORONARY_LM_STEP)
        self._coro_lm.setDecimals(1)
        self._coro_lm.setSuffix(" ×")
        self._coro_lm.setValue(float(cp.get("lm_ratio", 1.5)))
        coform.addRow(t("LMの太さ比（他の枝に対して）"), self._coro_lm)
        # 境界(ハロー)色 + 透過度
        halo_row = QHBoxLayout()
        self._coro_halo_btn = _ColorButton(
            cp.get("halo_color", "#000000"), t("冠動脈境界(ハロー)の色"))
        halo_row.addWidget(self._coro_halo_btn)
        halo_row.addWidget(QLabel(t("透過度")))
        self._coro_halo_op = QComboBox()
        for pct in range(10, 91, 10):
            self._coro_halo_op.addItem(f"{pct}%", pct / 100.0)
        cur_op = int(round(float(cp.get("halo_opacity", 0.5)) * 10)) * 10
        idx = max(0, min(8, (cur_op - 10) // 10))
        self._coro_halo_op.setCurrentIndex(idx)
        halo_row.addWidget(self._coro_halo_op)
        halo_row.addStretch(1)
        _halo_w = QWidget()
        _halo_w.setLayout(halo_row)
        coform.addRow(t("冠動脈境界（ハロー）"), _halo_w)
        # 領域色: LM / LAD / LCX / RCA + Target1..6
        lc = cp.get("line_colors") or {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)            # gap BETWEEN name+swatch pairs

        def _pair(name, btn):
            """Name + its swatch as ONE cell, so widening the dialog never
            pulls a swatch away from its name (toward the next name)."""
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(4)
            h.addWidget(QLabel(name))
            h.addWidget(btn)
            h.addStretch(1)
            return w

        self._coro_line_btns: dict[str, _ColorButton] = {}
        sys_defaults = settings.CORONARY_PARAMS_DEFAULT["line_colors"]
        for i, role in enumerate(("LM", "LAD", "LCX", "RCA")):
            b = _ColorButton(lc.get(role) or sys_defaults[role],
                             t("{r} の色", r=role))
            self._coro_line_btns[role] = b
            grid.addWidget(_pair(role, b), 0, i)
        tcs = cp.get("target_colors") \
            or settings.CORONARY_PARAMS_DEFAULT["target_colors"]
        self._coro_target_btns: list[_ColorButton] = []
        for i in range(6):
            r, c = divmod(i, 3)
            hexv = tcs[i] if i < len(tcs) \
                else settings.CORONARY_PARAMS_DEFAULT["target_colors"][i]
            b = _ColorButton(hexv, t("Target{n} の色", n=i + 1))
            self._coro_target_btns.append(b)
            grid.addWidget(_pair(f"Target{i + 1}", b), 1 + r, c)
        grid.setColumnStretch(4, 1)              # extra width goes to the right
        _grid_w = QWidget()
        _grid_w.setLayout(grid)
        coform.addRow(t("領域色（系統 / ターゲット）"), _grid_w)
        # 自動CPR編集点距離: Auto-Trace edit points thinned to this spacing
        self._cpr_ctrl_combo = QComboBox()
        for mm in settings.CPR_CTRL_MM_CHOICES:
            self._cpr_ctrl_combo.addItem(f"{mm} mm", int(mm))
        cur_mm = int(cp.get("cpr_ctrl_mm",
                            settings.CORONARY_PARAMS_DEFAULT["cpr_ctrl_mm"]))
        self._cpr_ctrl_combo.setCurrentIndex(
            max(0, self._cpr_ctrl_combo.findData(cur_mm)))
        self._cpr_ctrl_combo.setToolTip(t(
            "自動トレース後の編集点をこの間隔に間引きます。"
            "手動で置いた始点・終点・途中の点は必ず残ります。"))
        coform.addRow(t("自動CPR編集点距離"), self._cpr_ctrl_combo)
        root.addWidget(gb_coro)

        # ---- マウス操作グリッド（XA/IVUS） --------------------------------
        from multi_dicomviewer.viewers.mouse_grid import _LABELS as _MG_LABELS
        mg = mouse_grid or settings.load_mouse_grid()
        gb_mg = QGroupBox(t("マウス操作グリッド（XA/IVUS）"))
        mgv = QVBoxLayout(gb_mg)
        mgnote = QLabel(t(
            "3×3の各セルに割り当てる操作（9種を1回ずつ）。アクティブなXA/IVUS画面を"
            "マウスだけで操作します。トグルはビューアの「マウス操作グリッド」ボタン、"
            "Measure中は自動で解除。"))
        mgnote.setWordWrap(True)
        mgv.addWidget(mgnote)
        self._mg_actions = list(settings.MOUSE_GRID_ACTIONS)
        self._mg_labels = {k: t(_MG_LABELS.get(k, k)) for k in self._mg_actions}
        g2 = QGridLayout()
        self._mg_combos = []
        cur = (mg or {}).get("layout") or list(settings.MOUSE_GRID_DEFAULT["layout"])
        for i in range(9):
            cb = QComboBox()
            for k in self._mg_actions:
                cb.addItem(self._mg_labels[k], k)
            key = cur[i] if i < len(cur) else self._mg_actions[i]
            idx = max(0, self._mg_actions.index(key)
                      if key in self._mg_actions else i)
            cb.setCurrentIndex(idx)
            self._mg_combos.append(cb)
            g2.addWidget(cb, i // 3, i % 3)
        _mg_w = QWidget()
        _mg_w.setLayout(g2)
        mgv.addWidget(_mg_w)

        # 割り当て操作：起動時間 / 表示時間 — 起動時間 = how long the pointer must
        # rest before the grid menu appears; 表示時間 = how long it then stays
        # before auto-hiding (0.1–2.0 s), or 継続 (stay shown). Both 0.1 s steps.
        _rev_row = QHBoxLayout()
        _rev_row.addWidget(QLabel(t("割り当て操作：")))
        _rev_row.addWidget(QLabel(t("起動時間")))
        self._mg_reveal_spin = QDoubleSpinBox()
        self._mg_reveal_spin.setRange(
            settings.MOUSE_GRID_REVEAL_MS_MIN / 1000.0,
            settings.MOUSE_GRID_REVEAL_MS_MAX / 1000.0)
        self._mg_reveal_spin.setSingleStep(0.1)
        self._mg_reveal_spin.setDecimals(1)
        self._mg_reveal_spin.setSuffix(t(" 秒"))
        self._mg_reveal_spin.setToolTip(t(
            "画像上でマウスが静止してからグリッドが表示されるまでの時間"
            "（操作自体は常に有効）。"))
        _rev_ms = (mg or {}).get(
            "reveal_ms", settings.MOUSE_GRID_REVEAL_MS_DEFAULT)
        self._mg_reveal_spin.setValue(float(_rev_ms) / 1000.0)
        _rev_row.addWidget(self._mg_reveal_spin)
        _rev_row.addSpacing(12)
        _rev_row.addWidget(QLabel(t("表示時間")))
        # 表示時間: a combo of 0.1–2.0 s plus "継続". Data = ms (0 = 継続).
        self._mg_display_combo = QComboBox()
        self._mg_display_combo.setToolTip(t(
            "グリッドが表示されてから自動で消えるまでの時間。"
            "「継続」でずっと表示したままになります。"
            "表示中に右クリックすると表示を消します"
            "（消えているときの右クリックは書き出しメニュー）。"))
        for _ms in range(settings.MOUSE_GRID_REVEAL_MS_MIN,
                         settings.MOUSE_GRID_REVEAL_MS_MAX + 1, 100):
            self._mg_display_combo.addItem(t("{s:.1f} 秒", s=_ms / 1000.0), _ms)
        self._mg_display_combo.addItem(
            t("継続"), settings.MOUSE_GRID_DISPLAY_CONTINUOUS)
        _disp_ms = (mg or {}).get(
            "display_ms", settings.MOUSE_GRID_DISPLAY_MS_DEFAULT)
        _di = self._mg_display_combo.findData(int(_disp_ms))
        self._mg_display_combo.setCurrentIndex(_di if _di >= 0 else 0)
        _rev_row.addWidget(self._mg_display_combo)
        _rev_row.addStretch(1)
        mgv.addLayout(_rev_row)

        # グリッド線: show / hide the 3×3 divider lines (labels/tints stay). A
        # 表示 / 非表示 toggle, matching the 表示時間 combo's style.
        _lines_row = QHBoxLayout()
        _lines_row.addWidget(QLabel(t("グリッド線：")))
        self._mg_lines_combo = QComboBox()
        self._mg_lines_combo.setToolTip(t(
            "9分割のグリッド線（区切り線）の表示／非表示。非表示にしても各セルの"
            "操作ラベルと当たり判定はそのまま有効です。"))
        self._mg_lines_combo.addItem(t("表示"), True)
        self._mg_lines_combo.addItem(t("非表示"), False)
        _lines_on = bool((mg or {}).get("lines", settings.MOUSE_GRID_LINES_DEFAULT))
        self._mg_lines_combo.setCurrentIndex(0 if _lines_on else 1)
        _lines_row.addWidget(self._mg_lines_combo)
        _lines_row.addStretch(1)
        mgv.addLayout(_lines_row)
        root.addWidget(gb_mg)

        # Bottom row: Export / Import (whole settings, one file) at the left,
        # OK / Cancel at the right.
        bottom = QHBoxLayout()
        exp_btn = QPushButton(t("Export"))
        exp_btn.setToolTip(t(
            "すべての設定（この画面の内容 + 検査種別ごとの DICOM タグ表示項目など）を"
            "1つの設定ファイルに書き出します。別の PC で Import すると同じ設定になります。"))
        exp_btn.setEnabled(callable(on_export))
        exp_btn.clicked.connect(lambda: self._on_export(self))
        imp_btn = QPushButton(t("Import"))
        imp_btn.setToolTip(t(
            "Export した設定ファイルを読み込み、すべての設定をその内容に置き換えます。"))
        imp_btn.setEnabled(callable(on_import))
        imp_btn.clicked.connect(lambda: self._on_import(self))
        bottom.addWidget(exp_btn)
        bottom.addWidget(imp_btn)
        bottom.addStretch(1)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        bottom.addWidget(btns)
        outer.addLayout(bottom)
        self._width_fitted = False

    def showEvent(self, e):
        super().showEvent(e)
        if not self._width_fitted:          # the first show only: the
            self._width_fitted = True       # user's own resize is kept
            self._fit_width()

    def _fit_width(self) -> None:
        """Open wide enough for the whole content — no sideways scroll bar,
        no field cut off at the right (user 2026-12-21: Windows cut the 3DCT
        同時操作画面数 box's right edge; both OSes opened with a horizontal
        scroll bar) — but never wider than the screen."""
        try:
            sc = self._scroll
            c = sc.widget()
            c.adjustSize()
            need = max(c.sizeHint().width(), c.minimumSizeHint().width())
            need += 2 * sc.frameWidth()
            need += sc.verticalScrollBar().sizeHint().width()
            m = self.layout().contentsMargins()
            need += m.left() + m.right()
            a = self._screen_rect()
            if a is not None:
                need = min(need, int(a.width() * 0.95))
            if need > self.width():
                g = self.geometry()
                self.resize(need, self.height())
                if a is not None:           # same centre, on the screen
                    x = g.x() - (need - g.width()) // 2
                    x = min(x, a.right() - need)
                    self.move(max(a.left(), x), self.y())
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()

    def _screen_rect(self):
        """The room on the screen the dialog opens on (QRect) or None."""
        scr = None
        par = self.parentWidget()
        if par is not None and par.screen() is not None:
            scr = par.screen()
        if scr is None:
            from PyQt6.QtGui import QGuiApplication
            scr = QGuiApplication.primaryScreen()
        return scr.availableGeometry() if scr is not None else None

    def _on_ct_count_changed(self, val: int) -> None:
        """Confirm before enabling multiple live CT panes — the memory/GPU load
        can force-quit the app on some machines. OK enables it; Cancel snaps the
        count back to 1."""
        if val < 2 or self._ct_multi_ack:
            return
        ans = QMessageBox.warning(
            self, t("CT panes"),
            t("Allowing multiple CT panes to display at once may force-quit the "
              "app depending on your PC's specs and state. If a problem occurs, "
              "set the CT display count back to 1."),
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if ans == QMessageBox.StandardButton.Ok:
            self._ct_multi_ack = True
        else:
            sb = self._spins["CT"]
            sb.blockSignals(True)
            sb.setValue(1)
            sb.blockSignals(False)

    def _open_color(self) -> None:
        # Pass THIS dialog as the parent so the colour editor opens modal ON TOP
        # of Settings (operable), and Settings resumes once it's closed.
        if callable(self._on_ct_color):
            self._on_ct_color(self)

    def _open_advanced(self) -> None:
        if callable(self._on_advanced):
            self._on_advanced()

    def caps(self) -> dict:
        """Chosen live-pane caps as {"CT": n}."""
        return {k: sb.value() for k, sb in self._spins.items()}

    def _on_mem_auto(self, on: bool) -> None:
        from multi_dicomviewer.core import mem_budget as mb
        if on:
            self._mem_gb.setValue(mb.auto_budget_gb(self._ram))
        self._mem_gb.setEnabled(not on)
        self._update_mem_hint()

    def _update_mem_hint(self) -> None:
        """What the budget holds (512 × 512): 200-frame angio runs; what one
        3DCT of 500 / 300 / 150 slices uses (a 3DCT is not limited by the
        budget, user 2026-12-21); plus what is in use now."""
        from multi_dicomviewer.core import mem_budget as mb
        g = float(self._mem_gb.value())
        txt = t("Guide (512 × 512): angio 200 frames ≈ {x} runs. One 3DCT uses "
                "about {a:.1f} GB (500 slices) / {b:.1f} GB (300) / {c:.1f} GB "
                "(150).",
                a=mb.ct_bytes(500) / mb.GB, b=mb.ct_bytes(300) / mb.GB,
                c=mb.ct_bytes(150) / mb.GB,
                x=mb.how_many(g, mb.xa_bytes(200)))
        if self._mem_used > 0:
            txt += "\n" + t("In use now: about {u:.1f} GB.",
                             u=self._mem_used / mb.GB)
        if g > mb.auto_budget_gb(self._ram) + 1e-6:
            txt += "\n" + t("Above the automatic value: other apps and the "
                             "analyses have less memory; on a PC with little "
                             "memory the app may slow down or quit.")
        self._mem_hint.setText(txt)

    def mem_budget(self) -> tuple:
        """Chosen memory budget as (auto, GB)."""
        return bool(self._mem_auto.isChecked()), float(self._mem_gb.value())

    def quality(self) -> dict:
        """Chosen image-quality prefs: the angio {key: bool} toggles plus the
        Mac CT quality mode ('high' | 'adaptive' | 'low')."""
        out = {k: cb.isChecked() for k, cb in self._q_boxes.items()}
        for val, rb in self._ctq_radios.items():
            if rb.isChecked():
                out["ct_quality_mode"] = val
                break
        out["tool_toast_ms"] = int(self._tool_toast_combo.currentData())
        return out

    def lv_endo(self) -> dict:
        """Chosen Auto-Endo params (method / min_chord_mm / n_meridians /
        grid_mm / step_mm) + the LV Epi HU補正範囲 (epi_hu_range_mm)."""
        out = {"method": self._lv_method_combo.currentData() or "hull_smooth"}
        for k, sb in self._lv_spins.items():
            v = sb.value()
            out[k] = int(v) if isinstance(sb, QSpinBox) else float(v)
        out["epi_hu_range_mm"] = float(
            self._epi_hu_range_combo.currentData() or 4.0)
        out["epi_n_planes"] = int(self._epi_planes_combo.currentData() or 8)
        return out

    def mouse_grid_layout(self) -> list:
        """The 9 chosen cell actions (row-major). May contain duplicates — the
        caller validates (settings.save_mouse_grid falls back to default if the
        layout isn't a valid permutation)."""
        return [cb.currentData() for cb in self._mg_combos]

    def mouse_grid_reveal_ms(self) -> int:
        """起動時間 in milliseconds (the spin is in seconds)."""
        return int(round(self._mg_reveal_spin.value() * 1000.0))

    def mouse_grid_display_ms(self) -> int:
        """表示時間 in milliseconds; 0 = 継続 (stay shown). From the combo's data."""
        v = self._mg_display_combo.currentData()
        return int(v) if v is not None else settings.MOUSE_GRID_DISPLAY_MS_DEFAULT

    def mouse_grid_lines(self) -> bool:
        """グリッド線 表示/非表示 toggle (True = show the divider lines)."""
        v = self._mg_lines_combo.currentData()
        return bool(v) if v is not None else settings.MOUSE_GRID_LINES_DEFAULT

    def coronary(self) -> dict:
        """Chosen Coronary Tree / Territory appearance params (sanitising/clamping
        happens in settings.save_coronary_params)."""
        return {
            "tube_diameter_mm": float(self._coro_dia.value()),
            "tube_real_size": bool(self._coro_real.isChecked()),
            "lm_ratio": float(self._coro_lm.value()),
            "halo_color": self._coro_halo_btn.hex,
            "halo_opacity": float(self._coro_halo_op.currentData()),
            "line_colors": {r: b.hex for r, b in self._coro_line_btns.items()},
            "target_colors": [b.hex for b in self._coro_target_btns],
            "cpr_ctrl_mm": int(self._cpr_ctrl_combo.currentData()),
        }

    def startup_display(self) -> dict:
        """{'anon': on/off/keep, 'tags': show/hide/keep} chosen for the
        start-up (起動時匿名化DICOMタグ表示設定)."""
        return {"anon": self._sd_anon_combo.currentData(),
                "tags": self._sd_tags_combo.currentData()}

    def lv_wall(self) -> dict:
        """Chosen wall-thickness colour thresholds (mm), parsed from the text —
        any count; sanitising (sort / dedupe / clamp) happens in settings."""
        thr = []
        for tok in self._wall_edit.text().replace("、", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                thr.append(float(tok))
            except ValueError:
                continue
        return {"thresholds": thr}
