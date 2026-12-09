# -*- coding: utf-8 -*-
"""Tools ▸ MultiPhase-LV (user 2026-12-09).

Drop several .FullLv.json files (max 20, one per cardiac phase): the left
pane shows the short axis, the right pane the long axis — ONLY the measured
results (myocardium / Endo cavity / contrast blood), no CT — and a phase
slider under the images switches phases seamlessly.

- order: natural filename order; re-ordered by dragging a band of the ▼ strip
  above the slider (one band per file; hovering a band shows its file) or a
  row of the 「読込みFullLv.jsonファイル表示」 table (a separate window). Both
  stay in sync, the current phase is highlighted, a click selects it.
- on a phase change the short axis keeps its 按分 level (the % between that
  phase's Apex and MV-AoV points) and both panes follow the phase's own
  Apex→MV-AoV axis (as SyncCT 按分).
- 「CT画像表示」: the shown phase's source 3DCT with the results on it (read
  only); moving the slider turns it off again.
- 「LV結果修正」: after a confirmation, that phase opens in the normal LV mode
  for editing (MultiPhase-LV stays as it is). Its FullLv save defaults to the
  original file; on 「MultiPhase-LVへ戻る」 unsaved edits are offered for
  overwrite and every FullLv is re-read from disk (the main window drives
  that part).
"""
from __future__ import annotations

import os

import numpy as np
from PyQt6.QtCore import QPoint, QRect, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygon
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QFileDialog,
                             QHBoxLayout, QHeaderView, QLabel, QMessageBox,
                             QProgressDialog, QPushButton, QSlider, QStyle,
                             QStyleOptionSlider, QTableWidget,
                             QTableWidgetItem, QToolTip, QVBoxLayout, QWidget)

from multi_dicomviewer.core import multiphase_lv as mp
from multi_dicomviewer.i18n import t

AIR = -990.0                       # the results-only box (no CT)


# ---- the ▼ strip above the slider -----------------------------------------
class PhaseBandBar(QWidget):
    """A ▼ over the current phase; while the mouse is over the strip it shows
    one band per file (aligned with the slider stops). Drag a band onto
    another position to re-order; hover = its file name; click = select."""

    moved = pyqtSignal(int, int)          # src index, dst index
    picked = pyqtSignal(int)

    def __init__(self, slider: QSlider, parent=None):
        super().__init__(parent)
        self._slider = slider
        self._names: list = []
        self._cur = 0
        self._bands = False
        self._drag = None                 # index being dragged
        self._drag_x = 0
        self.setMouseTracking(True)
        self.setFixedHeight(22)

    def set_names(self, names, cur: int) -> None:
        self._names = list(names)
        self._cur = int(cur)
        self.update()

    def set_current(self, cur: int) -> None:
        self._cur = int(cur)
        self.update()

    def bands_shown(self) -> bool:
        return self._bands

    def show_bands(self, on: bool) -> None:
        self._bands = bool(on) and len(self._names) > 0
        self.update()

    # geometry: the x of each slider stop, in this widget's coordinates
    def stop_x(self, i: int) -> int:
        s = self._slider
        n = len(self._names)
        opt = QStyleOptionSlider()
        s.initStyleOption(opt)
        st = s.style()
        groove = st.subControlRect(QStyle.ComplexControl.CC_Slider, opt,
                                   QStyle.SubControl.SC_SliderGroove, s)
        handle = st.subControlRect(QStyle.ComplexControl.CC_Slider, opt,
                                   QStyle.SubControl.SC_SliderHandle, s)
        span = max(1, groove.width() - handle.width())
        pos = QStyle.sliderPositionFromValue(0, max(1, n - 1), int(i), span)
        x = groove.x() + pos + handle.width() // 2
        return self.mapFromGlobal(s.mapToGlobal(QPoint(x, 0))).x()

    def band_rect(self, i: int) -> QRect:
        n = len(self._names)
        xs = [self.stop_x(k) for k in range(n)]
        left = 0 if i == 0 else (xs[i - 1] + xs[i]) // 2
        right = self.width() if i == n - 1 else (xs[i] + xs[i + 1]) // 2
        return QRect(left, 1, max(4, right - left - 1), self.height() - 2)

    def band_at(self, x: int) -> int:
        for i in range(len(self._names)):
            r = self.band_rect(i)
            if r.left() <= x <= r.right() + 1:
                return i
        return -1

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        n = len(self._names)
        if not n:
            return
        if self._bands:
            f = QFont(self.font()); f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
            p.setFont(f)
            for i in range(n):
                r = self.band_rect(i)
                if i == self._drag:
                    col = QColor(120, 120, 120)
                elif i == self._cur:
                    col = QColor(255, 170, 60)
                else:
                    col = QColor(70, 90, 120) if i % 2 else QColor(90, 110, 140)
                p.fillRect(r, col)
                p.setPen(QColor(20, 20, 20) if i == self._cur
                         else QColor(235, 235, 235))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, str(i + 1))
            if self._drag is not None:            # the dragged band follows
                tgt = self.band_at(self._drag_x)
                if tgt >= 0:
                    r = self.band_rect(tgt)
                    p.setPen(QPen(QColor(255, 255, 255), 2))
                    p.drawRect(r.adjusted(1, 1, -1, -1))
            return
        x = self.stop_x(self._cur)
        p.setBrush(QColor(255, 170, 60))
        p.setPen(QPen(QColor(40, 40, 40), 1))
        h = self.height()
        p.drawPolygon(QPolygon([QPoint(x - 7, 3), QPoint(x + 7, 3),
                                QPoint(x, h - 3)]))

    def enterEvent(self, _e) -> None:
        self.show_bands(True)

    def leaveEvent(self, _e) -> None:
        if self._drag is None:
            self.show_bands(False)
            QToolTip.hideText()

    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        if not self._bands:
            self.show_bands(True)
        i = self.band_at(int(e.position().x()))
        if i >= 0:
            self._drag = i
            self._drag_x = int(e.position().x())
            self.update()

    def mouseMoveEvent(self, e) -> None:
        x = int(e.position().x())
        if self._drag is not None:
            self._drag_x = x
            self.update()
        if self._bands:
            i = self.band_at(x)
            if 0 <= i < len(self._names):
                QToolTip.showText(e.globalPosition().toPoint(),
                                  f"{i + 1}: {self._names[i]}", self)

    def mouseReleaseEvent(self, e) -> None:
        if self._drag is None:
            return
        src = self._drag
        dst = self.band_at(int(e.position().x()))
        self._drag = None
        self.update()
        if dst < 0 or dst == src:
            self.picked.emit(src)
        else:
            self.moved.emit(src, dst)
        if not self.rect().contains(e.position().toPoint()):
            self.show_bands(False)


# ---- the file table (a separate window) ------------------------------------
class _RowDragTable(QTableWidget):
    """Rows re-ordered by drag & drop (whole rows; the owner rebuilds)."""

    row_moved = pyqtSignal(int, int)

    def __init__(self, *a):
        super().__init__(*a)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDragDropOverwriteMode(False)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

    def dropEvent(self, e) -> None:
        src = self.currentRow()
        dst = self.rowAt(int(e.position().y()))
        if dst < 0:
            dst = self.rowCount() - 1
        e.setDropAction(Qt.DropAction.IgnoreAction)
        e.accept()
        if src >= 0 and dst != src:
            self.row_moved.emit(src, dst)


class PhaseTableWindow(QWidget):
    """One row per loaded FullLv: No., file, case / date / Se, Epi and Endo
    volumes. Drag a row to re-order, click a row to show that phase."""

    COLS = ("No.", "File", "Case", "Date", "Se", "Epi (mL)", "Endo (mL)")

    def __init__(self, owner):
        super().__init__(owner, Qt.WindowType.Window)
        self._owner = owner
        self.setWindowTitle(t("MultiPhase-LV: 読込みFullLv.jsonファイル"))
        lay = QVBoxLayout(self)
        hint = QLabel(t("行をドラッグで並び替え、クリックでそのフェーズを表示"))
        lay.addWidget(hint)
        self.table = _RowDragTable(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels([t(c) for c in self.COLS])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.row_moved.connect(owner.move_phase)
        self.table.cellClicked.connect(lambda r, _c: owner.set_phase(r))
        lay.addWidget(self.table)
        self.resize(820, 360)

    def refresh(self) -> None:
        tb = self.table
        phases = self._owner.phases()
        cur = self._owner.current_index()
        tb.blockSignals(True)
        tb.setRowCount(len(phases))
        for r, ph in enumerate(phases):
            m = ph.meta or {}
            vals = (str(r + 1), ph.name, m.get("patient", ""),
                    m.get("date", ""), m.get("series_number", ""),
                    f"{ph.epi_ml:.1f}", f"{ph.endo_ml:.1f}")
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if c in (0, 4, 5, 6):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                        | Qt.AlignmentFlag.AlignVCenter)
                if r == cur:
                    it.setBackground(QColor(255, 200, 120))
                    it.setForeground(QColor(0, 0, 0))
                tb.setItem(r, c, it)
        if 0 <= cur < len(phases):
            tb.selectRow(cur)
        tb.blockSignals(False)


# ---- the main window --------------------------------------------------------
class MultiPhaseLVWindow(QWidget):
    """See the module doc. *main* = the MainWindow (LV edit hand-off),
    *viewer_cls* = the platform CT viewer class (VTK / pygfx)."""

    def __init__(self, main=None, viewer_cls=None, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self._main = main
        self._viewer_cls = viewer_cls
        self._phases: list = []
        self._cur = 0
        self._box = None
        self._off = np.zeros(3)
        self._viewer = None
        self._view_kind = None            # "lv" (results only) / "ct"
        self._ct_cache = None             # (phase path, LoadedSeries)
        self._table = None
        self.setWindowTitle(t("MultiPhase-LV"))
        self.setAcceptDrops(True)
        self.resize(1300, 820)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        self._info = QLabel(t("FullLv.json ファイル（最大20）をここへドラッグ＆ドロップ"
                              "してください。左＝短軸、右＝長軸。"))
        self._info.setStyleSheet("font-size:13px;")
        lay.addWidget(self._info)
        self._view_host = QVBoxLayout()
        self._drop_lbl = QLabel(t("ここへ FullLv.json をドロップ"))
        self._drop_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop_lbl.setStyleSheet(
            "QLabel{border:2px dashed #888;color:#aaa;font-size:20px;}")
        self._view_host.addWidget(self._drop_lbl, 1)
        lay.addLayout(self._view_host, 1)

        row = QHBoxLayout()
        sl_col = QVBoxLayout()
        sl_col.setSpacing(0)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider.setTickInterval(1)
        self.slider.setPageStep(1)
        self.slider.valueChanged.connect(self._on_slider)
        self.bands = PhaseBandBar(self.slider)
        self.bands.moved.connect(self.move_phase)
        self.bands.picked.connect(self.set_phase)
        sl_col.addWidget(self.bands)
        sl_col.addWidget(self.slider)
        row.addLayout(sl_col, 1)
        self._phase_lbl = QLabel("")
        self._phase_lbl.setMinimumWidth(90)
        row.addWidget(self._phase_lbl)
        self.ct_btn = QPushButton(t("CT画像表示"))
        self.ct_btn.setCheckable(True)
        self.ct_btn.setToolTip(t("表示中フェーズの元3DCTを読み込み、結果と重ねて表示"
                                 "（閲覧のみ）。スライダーを動かすと自動で解除"))
        self.ct_btn.clicked.connect(self._toggle_ct)
        row.addWidget(self.ct_btn)
        self.edit_btn = QPushButton(t("LV結果修正"))
        self.edit_btn.setToolTip(t("表示中フェーズを通常のLVモードで開いて修正"))
        self.edit_btn.clicked.connect(self._edit_phase)
        row.addWidget(self.edit_btn)
        self.table_btn = QPushButton(t("読込みFullLv.jsonファイル表示"))
        self.table_btn.clicked.connect(self.show_table)
        row.addWidget(self.table_btn)
        lay.addLayout(row)
        self._sync_buttons()

    # ---- state accessors ------------------------------------------------
    def phases(self) -> list:
        return list(self._phases)

    def current_index(self) -> int:
        return self._cur

    def current_phase(self):
        return self._phases[self._cur] if self._phases else None

    def viewer(self):
        return self._viewer

    def ct_shown(self) -> bool:
        return self._view_kind == "ct"

    # ---- drop / load -----------------------------------------------------
    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        paths = []
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if os.path.isdir(p):
                for nm in sorted(os.listdir(p)):
                    if nm.lower().endswith(".fulllv.json"):
                        paths.append(os.path.join(p, nm))
            elif p.lower().endswith(".json"):
                paths.append(p)
        if paths:
            e.acceptProposedAction()
            self.add_files(paths)

    def add_files(self, paths) -> int:
        """Load *paths* (added after the phases already shown, in natural
        order among themselves). Returns how many were added."""
        have = {os.path.normcase(os.path.abspath(ph.path))
                for ph in self._phases}
        new = [p for p in paths
               if os.path.normcase(os.path.abspath(p)) not in have]
        room = mp.MAX_PHASES - len(self._phases)
        dlg = QProgressDialog(t("FullLv.json を読み込み中…"), "", 0,
                              max(1, len(new)), self)
        dlg.setCancelButton(None)
        dlg.setMinimumDuration(300)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)

        def prog(i, n):
            dlg.setValue(i)
            QApplication.processEvents()
        loaded, bad = mp.load_phases(new, prog)
        dlg.close()
        if len(loaded) > room:
            bad += [(ph.path, t("最大{n}フェーズ", n=mp.MAX_PHASES))
                    for ph in loaded[room:]]
            loaded = loaded[:room]
        ref = self._phases[0] if self._phases else None
        loaded, bad_grid = mp.grid_check(loaded, ref)
        bad += [(ph.path, r) for ph, r in bad_grid]
        if bad:
            QMessageBox.warning(
                self, t("MultiPhase-LV"),
                t("読み込めなかったファイル:") + "\n" + "\n".join(
                    f"{os.path.basename(p)}: {r}" for p, r in bad[:20]))
        if not loaded:
            return 0
        first = not self._phases
        self._phases += loaded
        self._rebuild(keep_cur=not first)
        return len(loaded)

    def reload_all(self) -> list:
        """Re-read every FullLv from disk (after an LV edit), keeping the
        order and the shown phase. Returns [(path, reason)] that failed."""
        cur_path = self.current_phase().path if self._phases else None
        kept, bad = [], []
        for ph in self._phases:
            try:
                kept.append(mp.load_phase(ph.path))
            except ValueError as exc:
                bad.append((ph.path, str(exc)))
        kept, bad_grid = mp.grid_check(kept)
        bad += [(ph.path, r) for ph, r in bad_grid]
        self._phases = kept
        self._ct_cache = None
        self._cur = 0
        for i, ph in enumerate(kept):
            if ph.path == cur_path:
                self._cur = i
        self._rebuild(keep_cur=True, force=True)
        if bad:
            QMessageBox.warning(
                self, t("MultiPhase-LV"),
                t("再読込みできなかったファイル:") + "\n" + "\n".join(
                    f"{os.path.basename(p)}: {r}" for p, r in bad))
        return bad

    def select_path(self, path: str) -> None:
        nc = os.path.normcase(os.path.abspath(path or ""))
        for i, ph in enumerate(self._phases):
            if os.path.normcase(os.path.abspath(ph.path)) == nc:
                self.set_phase(i)
                return

    # ---- order ------------------------------------------------------------
    def move_phase(self, src: int, dst: int) -> None:
        if not (0 <= src < len(self._phases)) or src == dst:
            return
        cur_ph = self.current_phase()
        self._phases = mp.move(self._phases, src, dst)
        self._cur = self._phases.index(cur_ph)
        self._sync_order_ui()

    def set_phase(self, i: int) -> None:
        if 0 <= i < len(self._phases):
            if self.slider.value() != i:
                self.slider.setValue(i)          # → _on_slider
            else:
                self._sync_order_ui()

    def _on_slider(self, i: int) -> None:
        if not self._phases:
            return
        i = max(0, min(int(i), len(self._phases) - 1))
        if i == self._cur and self._view_kind == "lv":
            return
        self._cur = i
        if self._view_kind == "ct":              # moving turns the CT off
            self._build_view()
        else:
            self._show_phase()
        self._sync_order_ui(slider=False)

    def _sync_order_ui(self, slider: bool = True) -> None:
        names = [ph.name for ph in self._phases]
        n = len(names)
        if slider:
            self.slider.blockSignals(True)
            self.slider.setRange(0, max(0, n - 1))
            self.slider.setValue(self._cur)
            self.slider.blockSignals(False)
        self.bands.set_names(names, self._cur)
        if n:
            self._phase_lbl.setText(f"{self._cur + 1} / {n}")
            self._phase_lbl.setToolTip(names[self._cur])
        else:
            self._phase_lbl.setText("")
        if self._table is not None:
            self._table.refresh()
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        on = bool(self._phases)
        for b in (self.ct_btn, self.edit_btn, self.table_btn):
            b.setEnabled(on)
        self.ct_btn.blockSignals(True)
        self.ct_btn.setChecked(self._view_kind == "ct")
        self.ct_btn.blockSignals(False)

    def show_table(self) -> None:
        if self._table is None:
            self._table = PhaseTableWindow(self)
        self._table.refresh()
        self._table.show()
        self._table.raise_()
        self._table.activateWindow()

    # ---- the view -----------------------------------------------------------
    def _rebuild(self, keep_cur: bool = True, force: bool = False) -> None:
        if not self._phases:
            self._box = None
            self._sync_order_ui()
            return
        if not keep_cur:
            self._cur = 0
        self._cur = max(0, min(self._cur, len(self._phases) - 1))
        box = mp.common_box(self._phases)
        if force or box != self._box or self._viewer is None \
                or self._view_kind != "lv":
            self._box = box
            self._off = mp.box_offset_mm(box, self._phases[0].spacing)
            self._build_view()
        else:
            self._show_phase()
        self._sync_order_ui()

    def _ensure_viewer(self):
        if self._viewer is None:
            cls = self._viewer_cls
            if cls is None:
                from multi_dicomviewer.viewers.ct_viewer import CTViewer as cls
            self._viewer = cls()
            self._drop_lbl.hide()
            self._view_host.addWidget(self._viewer, 1)
        return self._viewer

    def _hide_viewer_bars(self, v) -> None:
        """Only the toolbar (view tools) stays: the plane / LV / Territory /
        seek / CPR rows below the image are not for this window."""
        lay = v.layout()
        if lay is None:
            return
        seen_img = False
        for i in range(lay.count()):
            it = lay.itemAt(i)
            if it.layout() is not None:
                seen_img = True
                continue
            w = it.widget()
            if seen_img and w is not None:
                w.setVisible(False)

    def _load_into_viewer(self, loaded, label: str) -> None:
        v = self._ensure_viewer()
        v.load_series(loaded, label)
        QApplication.processEvents()
        if getattr(v, "_mode", "3D") != "3D" and hasattr(v, "_set_mode"):
            v._set_mode("3D")
        self._hide_viewer_bars(v)

    def _build_view(self) -> None:
        """The results-only volume: an empty (air) box on the common grid; the
        labels come as the colour overlay."""
        from multi_dicomviewer.core.dicom_io import LoadedSeries
        from multi_dicomviewer.core.study_model import Modality
        self._remember_frac()
        b = self._box
        sx, sy, sz = self._phases[0].spacing
        # The window puts the air AT its bottom: on the Mac viewer a thin MPR
        # drew values far below the window white (seen in the pygfx test env)
        vol = np.full((b[1] - b[0], b[3] - b[2], b[5] - b[4]), AIR,
                      np.float32)
        s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(sy, sx),
                         cine_fps=None, window=400.0, level=AIR + 200.0,
                         slice_mm=sz,
                         patient_basis=None, series_uid="MultiPhase-LV")
        self._view_kind = "lv"
        self._load_into_viewer(s, "MultiPhase-LV")
        self._show_phase(first=True)
        self._sync_buttons()

    def _remember_frac(self) -> None:
        """Keep the shown short axis's 按分 level across a view rebuild."""
        from multi_dicomviewer.core import lv_level
        if self._viewer is not None and self._phases:
            try:
                f = lv_level.landmark_fraction(self._viewer)
            except Exception:                            # noqa: BLE001
                f = None
            if f is not None:
                self._frac = float(f)

    def _show_phase(self, first: bool = False) -> None:
        """Put phase self._cur on screen: its labels + its Apex / MV-AoV axis,
        the short axis at the same 按分 level as before."""
        from multi_dicomviewer.core import lv_level
        v = self._viewer
        ph = self.current_phase()
        if v is None or ph is None:
            return
        frac = None if first else lv_level.landmark_fraction(v)
        if frac is None:
            frac = getattr(self, "_frac", 0.5)
        if self._view_kind == "ct":
            off = np.zeros(3)
            lab = mp.full_label_volume(ph, tuple(v._vol.shape))
            colors = [c[:3] + (0.45,) for c in mp.LABEL_COLORS]
        else:
            off = self._off
            lab = mp.label_volume(ph, self._box)
            colors = list(mp.LABEL_COLORS)
        self._set_landmarks(v, ph.apex - off, ph.mv - off)
        v.set_territory_mask(lab, colors)
        if hasattr(v, "sync_align_lv_axis"):
            v.sync_align_lv_axis("mid")      # the long axis shows the LV whole
        lv_level.set_landmark_fraction(v, frac)
        self._frac = frac

    @staticmethod
    def _set_landmarks(v, apex, mv) -> None:
        v._lv_apex = np.asarray(apex, float)
        vs = dict(getattr(v, "_lv_valves", None) or {})
        old = vs.get("mitral")
        n = np.asarray(old[1], float) if old is not None else np.zeros(3)
        r = float(old[2]) if old is not None else 0.0
        vs["mitral"] = (np.asarray(mv, float), n, r)
        v._lv_valves = vs

    # ---- CT画像表示 ---------------------------------------------------------
    def _toggle_ct(self, on: bool) -> None:
        if not self._phases:
            return
        if not on:
            self._build_view()
            return
        loaded = self._load_ct(self.current_phase())
        if loaded is None:
            self._sync_buttons()
            return
        ph = self.current_phase()
        if tuple(loaded.volume.shape) != tuple(ph.vol_shape):
            QMessageBox.warning(self, t("MultiPhase-LV"), t(
                "3DCT の大きさが FullLv の記録と一致しません（別のシリーズ？）"))
            self._sync_buttons()
            return
        self._remember_frac()
        self._view_kind = "ct"
        self._load_into_viewer(loaded, ph.name)
        self._show_phase(first=True)
        self._sync_buttons()

    def _load_ct(self, ph):
        """The phase's source CT (by series UID, in its saved folder or one
        the user picks) as a LoadedSeries, or None."""
        if self._ct_cache is not None and self._ct_cache[0] == ph.path:
            return self._ct_cache[1]
        from multi_dicomviewer.core import dicom_io
        folder = ph.src_dir if ph.src_dir and os.path.isdir(ph.src_dir) else ""
        if not folder:
            near = os.path.dirname(ph.path)
            folder = QFileDialog.getExistingDirectory(
                self, t("この LV データの元となった3DCTフォルダを選択してください"),
                near)
            if not folder:
                return None
        dlg = QProgressDialog(t("3DCT を読み込み中…"), "", 0, 0, self)
        dlg.setCancelButton(None)
        dlg.setMinimumDuration(0)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.show()
        QApplication.processEvents()
        try:
            files = [os.path.join(dp, fn) for dp, _d, fs in os.walk(folder)
                     for fn in fs]
            files = dicom_io._filter_series_files(files, ph.uid)
            tree = dicom_io.index_files(files)
            base = (ph.uid or "").split("#", 1)[0]
            series = None
            for pat in tree.values():
                for st in pat.studies.values():
                    for se in st.series.values():
                        if (se.series_uid or "").split("#", 1)[0] == base:
                            series = se
            if series is None:
                dlg.close()
                QMessageBox.warning(self, t("MultiPhase-LV"), t(
                    "このフォルダに元の3DCTが見つかりません"))
                return None

            def prog(_ph, done, total):
                if total:
                    dlg.setMaximum(total)
                    dlg.setValue(done)
                QApplication.processEvents()
            loaded = dicom_io.load_series(series, prog)
        except Exception as exc:                         # noqa: BLE001
            dlg.close()
            QMessageBox.warning(self, t("MultiPhase-LV"),
                                t("3DCT を読み込めません: {e}", e=str(exc)))
            return None
        dlg.close()
        self._ct_cache = (ph.path, loaded)
        return loaded

    # ---- LV結果修正 ---------------------------------------------------------
    EDIT_MSG = ("MultiPhase-LVモードから出てLVモードとなります。いいですか？")
    EDIT_NOTE = ("LV結果修正後に必ずFullLv.jsonを上書きしてください。上書きしないと"
                 "修正内容がMultiPhase-LVの表示に反映されません")

    def _edit_phase(self) -> None:
        ph = self.current_phase()
        if ph is None:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(t("LV結果修正"))
        box.setText(t(self.EDIT_MSG))
        box.setInformativeText(t(self.EDIT_NOTE))
        box.setStandardButtons(QMessageBox.StandardButton.Yes
                               | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        if self._main is not None and hasattr(self._main, "mp_lv_begin_edit"):
            self._main.mp_lv_begin_edit(self, ph.path)
