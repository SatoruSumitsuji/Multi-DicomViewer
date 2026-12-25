"""IVUS–XA co-registration window.

Shows one representative angiographic view (or up to a few) alongside one
or more IVUS pull-backs of the SAME vessel. The user traces a smooth
*guide* curve along the vessel on each angio, then pins *MultiReg points*
(anatomical landmarks): for a landmark, scrub an IVUS to the frame that
shows it and slide the on-guide circle on each angio to where that
cross-section sits. Once ≥2 landmarks are pinned, scrubbing the active
IVUS drives a marker that rides each angio's guide, showing which
cross-section the current IVUS frame corresponds to.

Data model (kept here; the pure math is in :mod:`core.coreg`):

* **guide** — per angio pane: the user's control vertices + the smoothed
  curve, both in image-pixel coords. One vessel ⇒ one guide per view.
* **landmark** — a shared anatomical point: ``frames`` maps an IVUS
  pane-index → the frame that shows it (skippable per IVUS), ``fracs``
  maps an angio pane-index → the arc-length fraction on that view's guide
  (skippable per view). Both sides can be skipped where the landmark is
  not identifiable.

Driving is by a single *active* IVUS (master); switch it to review
pre/post/FU at the same anatomy. The panes are deliberately lightweight
(bare ImageCanvas + a scrub slider) so the window stays uncluttered.
"""
from __future__ import annotations

import base64
import json
import math
import os
import zlib

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QKeySequence, QPainter, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)

from multi_dicomviewer.core import coreg, dicom_io
from multi_dicomviewer.core.study_model import Modality, Series
from multi_dicomviewer.i18n import t
from multi_dicomviewer.viewers.image_canvas import ImageCanvas
from multi_dicomviewer.viewers.xa_viewer import apply_window


_EXCL_TIP = ("Leave this image out of the MultiReg point being added / edited (e.g. the section can't be identified here, or it isn't recorded). It keeps following the other MultiReg points.")


def _pack_arr(a) -> dict:
    """An image / stack for the .multireg.json: float HU → int16, zlib +
    base64 (a CT short-axis stack is ~1 MB)."""
    a = np.asarray(a)
    if np.issubdtype(a.dtype, np.floating):
        a = np.clip(np.round(a), -32768, 32767).astype(np.int16)
    a = np.ascontiguousarray(a)
    return {"dtype": str(a.dtype), "shape": list(a.shape),
            "data": base64.b64encode(zlib.compress(a.tobytes(), 6))
            .decode("ascii")}


def _unpack_arr(d) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(d["data"]))
    a = np.frombuffer(raw, dtype=np.dtype(d["dtype"])).reshape(d["shape"])
    a = np.array(a)
    return a.astype(np.float32) if a.dtype == np.int16 else a


def _uid_base(uid: str) -> str:
    return str(uid or "").split("#", 1)[0]


_ROT3D_TIP = ("Drag to tilt the CT long-axis plane in 3-D (as the CT "
              "viewer's Rotate), about the point the CT short axis shows. "
              "Works while the 3-D CT is open in the main window.")
_MARKS_TIP = ("Drag the two ▼ to set the part the MP4 export writes "
              "(both ends = every frame).")


class _MarkSlider(QSlider):
    """The Long-Axis Sync bar with two ▼ marks over it (user 2026-12-25):
    the part of the timeline Export MP4 writes. The marks drag on the top
    edge; elsewhere the bar works as before. Values are slider values."""

    marks_changed = pyqtSignal()
    _TRI = 6          # half width of a ▼ (px)

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._marks = [0, 0]
        self._mdrag = -1
        self.setMinimumHeight(30)

    def marks(self):
        return tuple(self._marks)

    def set_marks(self, lo, hi) -> None:
        lo = max(self.minimum(), min(int(lo), self.maximum()))
        hi = max(self.minimum(), min(int(hi), self.maximum()))
        self._marks = [min(lo, hi), max(lo, hi)]
        self.update()

    def _geom(self):
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        st = self.style()
        gr = st.subControlRect(QStyle.ComplexControl.CC_Slider, opt,
                               QStyle.SubControl.SC_SliderGroove, self)
        hd = st.subControlRect(QStyle.ComplexControl.CC_Slider, opt,
                               QStyle.SubControl.SC_SliderHandle, self)
        x0 = gr.x() + hd.width() / 2.0
        span = max(1, gr.width() - hd.width())
        return x0, span

    def mark_x(self, v) -> float:
        x0, span = self._geom()
        return x0 + QStyle.sliderPositionFromValue(
            self.minimum(), self.maximum(), int(v), span)

    def _value_at(self, x) -> int:
        x0, span = self._geom()
        return QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), int(round(x - x0)), span)

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if not self.isEnabled():
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QColor(90, 40, 0))
        p.setBrush(QColor(230, 120, 0))
        a = self._TRI
        for v in self._marks:
            x = self.mark_x(v)
            p.drawPolygon(QPointF(x - a, 1.0), QPointF(x + a, 1.0),
                          QPointF(x, 1.0 + a * 1.6))
        p.end()

    def _hit_mark(self, x, y) -> int:
        if y > self._TRI * 2.2:
            return -1
        best, bd = -1, self._TRI + 3.0
        for i, v in enumerate(self._marks):
            d = abs(self.mark_x(v) - x)
            if d <= bd:
                best, bd = i, d
        return best

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            pos = e.position()
            i = self._hit_mark(pos.x(), pos.y())
            if i >= 0:
                self._mdrag = i
                e.accept()
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if self._mdrag >= 0:
            v = self._value_at(e.position().x())
            v = max(self.minimum(), min(v, self.maximum()))
            if self._mdrag == 0:
                self._marks[0] = min(v, self._marks[1])
            else:
                self._marks[1] = max(v, self._marks[0])
            self.update()
            self.marks_changed.emit()
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if self._mdrag >= 0:
            self._mdrag = -1
            e.accept()
            return
        super().mouseReleaseEvent(e)


class _InfoLabel(QLabel):
    """A MultiReg point's frame / angle line (user 2026-12-25): under its
    buttons, from the panel's left edge; when the one-line text does not fit
    its width it shows *rows* (one line per row of images) instead."""

    def __init__(self, one: str, rows: str, extra: str = "", parent=None):
        super().__init__(parent)
        self._one, self._rows, self._extra = one, rows, extra
        self.setStyleSheet("QLabel { color:black; }")
        self.setSizePolicy(QSizePolicy.Policy.Ignored,
                           QSizePolicy.Policy.Preferred)
        self._pick(10 ** 6)

    def texts(self):
        return self._one, self._rows

    def _pick(self, width: int) -> None:
        fits = self.fontMetrics().horizontalAdvance(self._one) <= width - 4
        s = self._one if fits else self._rows
        if self._extra:
            s = s + "\n" + self._extra
        if s != self.text():
            self.setText(s)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._pick(self.width())


def _grid_dims(n: int) -> int:
    """Number of columns for *n* panes: 1 for a single pane, 2 up to four,
    3 for five or six."""
    if n <= 1:
        return 1
    if n <= 4:
        return 2
    return 3


class _CoregPane:
    """One pane: an ImageCanvas + a scrub slider bound to a series.

    Role follows the series modality: an IVUS series is a scrubbable
    master candidate; any other (XA/angio) is a still view that carries
    the guide + marker overlay and its editing."""

    def __init__(self, index: int, owner: "CoregWindow"):
        self.index = index
        self.owner = owner
        self.series: Series | None = None
        self.plane = None
        self.total = 0
        self.cur = 0
        self.window = 1.0
        self.level = 0.5
        self.is_color = False
        self.is_ivus = False
        self.fps = 0.0
        #: For a CT short-axis pane: the pre-rendered (n, H, W) HU cross-section
        #: stack (a synthetic pull-back). None for a normal series pane.
        self._stack = None
        #: CT long-axis GUIDE pane (cpr_cosync_guide_spec): index of the CT
        #: short-axis pane it belongs to — its marker sits at that pane's
        #: section directly (no tracing / MultiReg points). None otherwise.
        self.link_ct = None
        self._link_id = None
        self._base_rev = False       # the CT stack came in reversed
        #: which plane of the series (biplane 0 = Lt / 1 = Rt) and whether it
        #: was opened reversed — saved in the .multireg.json
        self._plane_index = 0
        self._load_rev = False
        #: the CT long-axis guide spec as loaded (saved in the .multireg.json)
        self._guide_spec = None
        #: CT short axis: the 3-D CT + CPR line it was built from (UID,
        #: folder, the .cpr.json payload + path) — saved in the .multireg.json
        self._ct_source = None

        self.frame = QFrame()
        self.frame.setFrameShape(QFrame.Shape.Box)
        col = QVBoxLayout(self.frame)
        col.setContentsMargins(3, 3, 3, 3)
        col.setSpacing(2)

        self.title = QLabel("—")
        self.title.setStyleSheet("QLabel { color:black; }")
        col.addWidget(self.title)

        self.canvas = ImageCanvas()
        col.addWidget(self.canvas, 1)

        srow = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._on_slider)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.lbl = QLabel("—")
        self.lbl.setMinimumWidth(90)
        # the display angle right of "F n / N" (user 2026-12-25)
        self.ang_lbl = QLabel("")
        self.ang_lbl.setMinimumWidth(40)
        srow.addWidget(self.slider, 1)
        srow.addWidget(self.lbl)
        srow.addWidget(self.ang_lbl)
        col.addLayout(srow)
        #: CT long axis: the CprGuideRotator that cuts it again tilted in 3-D
        #: (Rotate, user 2026-12-25), or None
        self._rotator = None

        # IVUS-only row: Master radio + a placement "include" checkbox.
        self.nav = QHBoxLayout()
        self.master_radio = QRadioButton(t("Master"))
        self.master_radio.setToolTip(
            t("Make this the active IVUS — its frame drives the markers"))
        self.master_radio.toggled.connect(self._on_master_toggled)
        # Reverse the play/scroll order (distal↔proximal) AFTER entering MultiReg,
        # so a pull-back can be flipped here too (IVUS-like panes only). Between
        # Master and the Zoom/WL drag toggles. Tracks a per-pane reversed flag.
        self._reversed = False
        self.reverse_btn = QPushButton(t("Reverse"))
        self.reverse_btn.setCheckable(True)
        self.reverse_btn.setToolTip(
            t("Reverse the play/scroll order (distal↔proximal)"))
        self.reverse_btn.setVisible(False)
        self.reverse_btn.clicked.connect(self._toggle_reverse)
        # Drag-mode toggles (IVUS-like panes): Zoom / WL, right of Master. The
        # default drag Spins (rotates) the cross-section; these switch what a
        # drag does. Applied to the WHOLE image (all frames), not a sync point.
        self.zoom_btn = QPushButton(t("Zoom"))
        self.zoom_btn.setCheckable(True)
        self.zoom_btn.setToolTip(t("Drag to zoom the image (Z)"))
        self.zoom_btn.setVisible(False)
        # this pane only (user 2026-12-23: was all panes at once); panes with
        # Zoom on zoom together, by the same factor (CoregWindow._zoom_panes)
        self.zoom_btn.clicked.connect(
            lambda: self.owner._set_pane_zoom(self.index,
                                              self.zoom_btn.isChecked()))
        # right-click → 元の大きさに戻す (user 2026-12-23): this pane, or
        # every Zoom-on pane when this one's Zoom is on
        self.zoom_btn.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self.zoom_btn.customContextMenuRequested.connect(
            lambda pos: self.owner._zoom_menu(self.index, pos))
        self.zoom_btn.setToolTip(self._zoom_tip())
        # Move (user 2026-12-18): a drag moves the image (Zoom・Move・WL).
        self.move_btn = QPushButton(t("Move"))
        self.move_btn.setCheckable(True)
        self.move_btn.setToolTip(t("ドラッグで画像を移動します"))
        self.move_btn.setVisible(False)
        self.move_btn.clicked.connect(
            lambda: self.owner._set_drag_mode(
                "move" if self.move_btn.isChecked() else "rotate"))
        self.wl_btn = QPushButton(t("WL"))
        self.wl_btn.setCheckable(True)
        self.wl_btn.setToolTip(t("Drag to change window/level (W)"))
        self.wl_btn.setVisible(False)
        self.wl_btn.clicked.connect(
            lambda: self.owner._set_drag_mode(
                "wl" if self.wl_btn.isChecked() else "rotate"))
        # 除外 (Exclude): while adding / editing a MultiReg point, leave THIS
        # image out of it (section not identifiable here, or not recorded). Any
        # pane — IVUS, CT short-axis or angio. Shown only while placing; the
        # image keeps following the MultiReg points it IS part of.
        self.excl_btn = QPushButton(t("Exclude"))
        self.excl_btn.setCheckable(True)
        self.excl_btn.setToolTip(t(_EXCL_TIP))
        self.excl_btn.setVisible(False)
        self.excl_btn.toggled.connect(self._on_excl_toggled)
        self.nav.addWidget(self.master_radio)
        self.nav.addWidget(self.reverse_btn)
        self.nav.addWidget(self.zoom_btn)
        self.nav.addWidget(self.move_btn)
        # Rotate (CT long axis, user 2026-12-25): a drag tilts the plane in
        # 3-D about the CT short-axis point — not the Spin of a plain drag
        self.rot3d_btn = QPushButton(t("Rotate"))
        self.rot3d_btn.setCheckable(True)
        self.rot3d_btn.setToolTip(t(_ROT3D_TIP))
        self.rot3d_btn.setVisible(False)
        self.rot3d_btn.clicked.connect(
            lambda: self.owner._set_pane_rot3d(self.index,
                                               self.rot3d_btn.isChecked()))
        self.nav.addWidget(self.wl_btn)
        self.nav.addWidget(self.excl_btn)
        self.nav.addWidget(self.rot3d_btn)
        self.nav.addStretch(1)
        col.addLayout(self.nav)
        self.canvas.wl_dragged.connect(self._on_wl_drag)
        self.canvas.free_rotation_changed.connect(self.refresh_angle)

    def refresh_angle(self, *_a) -> None:
        """The angle right of the frame label: the display rotation."""
        if self.total <= 0:
            self.ang_lbl.setText("")
            return
        self.ang_lbl.setText(
            f"{int(round(self.canvas.free_rotation())) % 360}°")

    def retranslate_ui(self) -> None:
        """Re-apply this pane's persistent strings on a live language change."""
        self.master_radio.setText(t("Master"))
        self.master_radio.setToolTip(
            t("Make this the active IVUS — its frame drives the markers"))
        self.reverse_btn.setText(t("Reverse"))
        self.reverse_btn.setToolTip(
            t("Reverse the play/scroll order (distal↔proximal)"))
        self.excl_btn.setText(t("Exclude"))
        self.excl_btn.setToolTip(t(_EXCL_TIP))
        self.zoom_btn.setText(t("Zoom"))
        self.zoom_btn.setToolTip(self._zoom_tip())
        self.move_btn.setText(t("Move"))
        self.move_btn.setToolTip(t("ドラッグで画像を移動します"))
        self.wl_btn.setText(t("WL"))
        self.rot3d_btn.setText(t("Rotate"))
        self.rot3d_btn.setToolTip(t(_ROT3D_TIP))
        self.wl_btn.setToolTip(t("Drag to change window/level (W)"))

    @staticmethod
    def _zoom_tip() -> str:
        return (t("Drag to zoom the image (Z)") + "\n"
                + t("右クリック：元の大きさ（×1）に戻す（Zoom オンの画像は"
                    "まとめて）"))

    #: Red outline while 除外 is on (outline, not a filled face — readable).
    _EXCL_ON_CSS = ("QPushButton { border:2px solid #d03030; border-radius:4px;"
                    " background:#fff4f4; color:#a01010; font-weight:bold;"
                    " padding:2px 8px; }")

    def excluded(self) -> bool:
        # isHidden = explicitly hidden (not 'window not on screen').
        return (not self.excl_btn.isHidden()) and self.excl_btn.isChecked()

    def set_excluded(self, on: bool) -> None:
        """Set 除外 without telling the window (used when placing starts)."""
        self.excl_btn.blockSignals(True)
        self.excl_btn.setChecked(bool(on))
        self.excl_btn.blockSignals(False)
        self.excl_btn.setStyleSheet(self._EXCL_ON_CSS if on else "")

    def _on_excl_toggled(self, on: bool) -> None:
        self.excl_btn.setStyleSheet(self._EXCL_ON_CSS if on else "")
        self.owner._on_pane_excluded(self.index, bool(on))

    # ---- loading ----
    def load(self, series: Series | None, plane_index: int = 0,
             start_frame: int = 0, rotation: float = 0.0,
             reverse: bool = False) -> None:
        """Load *series* into this pane. *plane_index* selects which biplane
        projection to show (0 = Lt / left, 1 = Rt / right) so the pane
        mirrors what the source pane displayed; ignored for single-plane.
        *start_frame* opens on the frame the source pane was showing (so an
        angio still keeps the frame the user picked, not frame 0). *rotation*
        and *reverse* carry the source IVUS's display rotation and play-order
        (distal↔proximal) so this pane opens matching it (a CT short-axis
        carries the same via load_stack); both are no-ops for angio panes."""
        self.series = series
        if series is None:
            self.plane = None
            self.total = 0
            self.title.setText("—")
            self.slider.setEnabled(False)
            self.lbl.setText("—")
            self.ang_lbl.setText("")
            self.canvas.set_frame(np.zeros((8, 8), np.uint8))
            return
        loaded = dicom_io.load_xa(series)
        planes = loaded.xa_planes or [None]
        pidx = plane_index if 0 <= plane_index < len(planes) else 0
        self.plane = planes[pidx]
        self._plane_index = pidx
        self._load_rev = bool(reverse)
        # Match the source's play-order: Reverse physically flips the plane's
        # frames (distal↔proximal), so scrub / landmark mapping run the same way
        # here. Safe on this fresh load — no prefetch is running on it.
        if reverse and self.plane is not None:
            self.plane.reverse()
        self.total = self.plane.total_frames if self.plane else 0
        #: the source cine rate (the MP4's default frame rate when this is
        #: the master — user 2026-12-23)
        self.fps = float(getattr(loaded, "cine_fps", 0.0) or 0.0)
        self.is_color = bool(loaded.is_color
                             or getattr(self.plane, "is_color", False))
        # every non-angio series scrubs like an IVUS pull-back — no Modality
        # judgement (user 2026-11-19: IVUS can be stored as Modality "US")
        self.is_ivus = (series.modality != Modality.XA)
        self._init_wl(loaded)
        self.canvas.spacing_mm = dicom_io.series_spacing_mm(series)
        self.master_radio.setVisible(self.is_ivus)
        # Reverse applies only to IVUS-like scrubbing panes (an angio is a
        # still). A fresh load starts in the order it was given (the source's
        # play-order is already baked in via the load reverse flag).
        self._reversed = False
        self.reverse_btn.setVisible(self.is_ivus)
        self.reverse_btn.setChecked(False)
        # Zoom / WL drag modes are available on EVERY loaded pane — IVUS and
        # angio alike (an angio pane can't spin, but a drag can still zoom or
        # window it). The buttons sit in the nav row, i.e. below the seekbar.
        self.zoom_btn.setVisible(True)
        self.move_btn.setVisible(True)
        self.wl_btn.setVisible(True)
        # Angio panes carry the MultiReg overlay; IVUS panes do not. Every
        # pane turns with a drag (user 2026-12-18: the angio too) — on an
        # angio its overlay (guide, markers) turns with the image.
        self.canvas.set_coreg_visible(not self.is_ivus)
        self.canvas.set_free_rotation_enabled(True)
        self.canvas.set_rotate_overlays(not self.is_ivus)
        # Carry the source IVUS's display rotation (angio panes don't rotate).
        # Landmark 按分 later overrides it, but the initial view matches.
        if self.is_ivus and rotation:
            self.canvas.set_free_rotation(float(rotation))
        mod = series.modality.value if hasattr(series.modality, "value") \
            else str(series.modality)
        side = f" {'Lt' if pidx == 0 else 'Rt'}" if len(planes) > 1 else ""
        self.title.setText(f"{mod}{side} — {getattr(series, 'label', '')}")
        start = (max(0, min(int(start_frame), self.total - 1))
                 if self.total > 0 else 0)
        self.cur = start
        self.slider.blockSignals(True)
        # IVUS panes scrub freely (they drive MultiReg); an ANGIO pane is a still
        # — its seekbar is greyed out and only re-enabled while its Trace is on
        # (see _toggle_trace), so the shown angio frame stays fixed after trace.
        self.slider.setEnabled(self.total > 1 and self.is_ivus)
        self.slider.setRange(0, max(0, self.total - 1))
        self.slider.setValue(start)
        self.slider.blockSignals(False)
        self.show_frame(start)

    def load_guide(self, spec: dict) -> None:
        """Load the CT long-axis view (CTViewer.cpr_cosync_guide_spec) as an
        angio-like still whose guide is the short-axis centreline itself."""
        self.series = None
        self.plane = None
        self._guide_spec = spec
        self.is_color = bool(spec.get("color"))   # the CT colour map, as shown
        self._stack = (np.asarray(spec["image"], np.uint8)[None]
                       if self.is_color
                       else np.asarray(spec["image"], np.float32)[None])
        self.total = 1
        self.window = float(spec.get("window") or 1.0)
        self.level = float(spec.get("level") or 0.0)
        self.is_ivus = False
        self.canvas.spacing_mm = spec.get("spacing_mm")
        self.master_radio.setVisible(False)
        self._reversed = False
        self.reverse_btn.setVisible(False)
        self.zoom_btn.setVisible(True)
        self.move_btn.setVisible(True)
        self.wl_btn.setVisible(True)
        self.canvas.set_coreg_visible(True)
        # turns with a drag too (user 2026-12-18), its guide with it
        self.canvas.set_free_rotation_enabled(True)
        self.canvas.set_rotate_overlays(True)
        self.title.setText(spec.get("label", "CT long-axis"))
        rot = spec.get("rotator")
        self._rotator = rot if (rot is not None and rot.alive()) else None
        self.rot3d_btn.setVisible(self._rotator is not None)
        self.cur = 0
        self.slider.blockSignals(True)
        self.slider.setEnabled(False)
        self.slider.setRange(0, 0)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.show_frame(0)

    def load_stack(self, spec: dict) -> None:
        """Load a CT short-axis stack (from CTViewer.cpr_cosync_spec) as an
        IVUS-like driver pane: it scrubs the synthetic pull-back and joins the
        landmark grid + rotation 按分 exactly like an IVUS."""
        self.series = None
        self.plane = None
        self._ct_source = spec.get("ct_source")
        self._stack = spec["frames"]
        self.total = int(len(self._stack))
        self.window = float(spec.get("window") or 1.0)
        self.level = float(spec.get("level") or 0.0)
        # RGB frames = the CT HU colour map was on: shown as it was on screen
        self.is_color = bool(spec.get("color"))
        self.is_ivus = True                       # a master/driver like IVUS
        self.canvas.spacing_mm = spec.get("spacing_mm")
        self.master_radio.setVisible(True)
        self._reversed = False
        self.reverse_btn.setVisible(True)         # flip the synthetic pull-back
        self.reverse_btn.setChecked(False)
        self.zoom_btn.setVisible(True)            # Zoom / Move / WL drag modes
        self.move_btn.setVisible(True)
        self.wl_btn.setVisible(True)
        self.canvas.set_coreg_visible(False)      # no guide overlay
        self.canvas.set_free_rotation_enabled(True)   # rotation 按分, IVUS-style
        self.canvas.set_rotate_overlays(False)
        self.title.setText(spec.get("label", "CT short-axis"))
        start = max(0, min(int(spec.get("start", 0)), self.total - 1))
        self.cur = start
        self.slider.blockSignals(True)
        self.slider.setEnabled(self.total > 1)
        self.slider.setRange(0, max(0, self.total - 1))
        self.slider.setValue(start)
        self.slider.blockSignals(False)
        rot = float(spec.get("rotation") or 0.0)
        if rot:
            self.canvas.set_free_rotation(rot)
        self.show_frame(start)

    def _init_wl(self, loaded) -> None:
        """Default window/level: the loaded values when present, else the
        first frame's value range (mirrors what the IVUS viewer does)."""
        self.window = float(loaded.window or 0.0)
        self.level = float(loaded.level or 0.0)
        if self.window <= 0 and self.plane is not None and not self.is_color:
            f = self.plane.frame(0)
            vmin, vmax = float(np.min(f)), float(np.max(f))
            self.window = max(vmax - vmin, 1.0)
            self.level = (vmax + vmin) / 2.0

    def _display_frame(self, idx: int) -> np.ndarray:
        f = self._stack[idx] if self._stack is not None else self.plane.frame(idx)
        if self.is_color:
            return f
        return apply_window(f, self.window, self.level)

    def show_frame(self, idx: int) -> None:
        if self.plane is None and self._stack is None:
            return
        idx = max(0, min(int(idx), self.total - 1))
        self.cur = idx
        self.canvas.set_frame(self._display_frame(idx))
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self.lbl.setText(f"F {idx + 1} / {self.total}")
        self.refresh_angle()

    # ---- events ----
    def _on_slider(self, value: int) -> None:
        if self.plane is None and self._stack is None:
            return
        self.show_frame(int(value))
        if self.is_ivus:
            self.owner._on_ivus_scrub(self.index)

    def _on_master_toggled(self, on: bool) -> None:
        if on:
            self.owner._set_active_ivus(self.index)

    def _toggle_reverse(self) -> None:
        """Flip this pane's play/scroll order (distal↔proximal) in place. Keeps
        the physically-shown frame, mirrors every MultiReg-point frame stored for
        this pane so the points still mark the same cross-sections, then lets
        the window re-range / re-sync. IVUS reverses its plane; a CT short-axis
        reverses its pre-rendered stack."""
        n = self.total
        if n <= 1 or (self.plane is None and self._stack is None):
            self.reverse_btn.setChecked(self._reversed)   # nothing to flip
            return
        self.owner._undo_push()                  # an Undo step (2026-12-23)
        if self._stack is not None:
            self._stack = self._stack[::-1].copy()
        elif self.plane is not None:
            self.plane.reverse()
        self.cur = n - 1 - self.cur
        # Mirror this pane's stored MultiReg-point frames so each point still
        # marks the same physical cross-section after the flip.
        for lm in self.owner._landmarks:
            fr = lm.get("frames", {})
            if self.index in fr:
                fr[self.index] = n - 1 - fr[self.index]
        self._reversed = not self._reversed
        self.reverse_btn.setChecked(self._reversed)
        self.show_frame(self.cur)
        self.owner._on_pane_reversed(self)

    def _on_slider_pressed(self) -> None:
        # Grabbing an IVUS seekbar means the user is positioning for a NEW
        # MultiReg point → drop any landmark selected for modify.
        if self.is_ivus:
            self.owner._on_ivus_grab()

    def _on_wl_drag(self, dx: float, dy: float) -> None:
        """W/L-mode drag: horizontal = window width, vertical = level (drag up
        raises it). Applies to the WHOLE image (all frames re-window)."""
        span = 512.0
        rng = max(1.0, abs(self.window)) + 1.0
        self.window = max(1.0, self.window + dx * (rng / span))
        self.level = self.level - dy * (rng / span)
        self.show_frame(self.cur)


class CoregWindow(QMainWindow):
    """Standalone IVUS–XA co-registration window."""

    #: Marker-style toggles: (state key, English label, default on).
    _MARKER_LABELS = (
        ("guide", "Guide line", True),
        ("point", "Points", True),
        ("cutline", "Cut line", False),
        ("arrow", "Direction arrow", False),
    )

    def __init__(self, pane_specs, parent=None, grid_cells=None):
        """*pane_specs*: list of ``(Series, plane_index)`` — one per pane to
        create, mirroring the source panes on screen. plane_index picks the
        biplane projection (0=Lt, 1=Rt); a biplane pane shown as "Bi"
        contributes two specs (both planes)."""
        super().__init__(parent)
        self.setWindowTitle("MultiReg")
        self.resize(1240, 900)

        self.panes: list[_CoregPane] = []
        #: pane_idx -> {"vertices": [...], "curve": [...]} for angio panes.
        self._guides: dict[int, dict] = {}
        #: landmarks: {"frames": {ivus_idx: frame}, "fracs": {xa_idx: s}}.
        self._landmarks: list[dict] = []
        #: the main window as it was when MultiReg opened (layout + the pane
        #: cell of each source series / CT), kept in the .multireg.json so a
        #: drop puts the sources back where they were (user 2026-12-10)
        self._main_screen: dict | None = None
        self._active_ivus: int = -1
        self._tracing: int = -1          # angio pane-idx being traced, or -1
        self._placing: bool = False      # adding/modifying a MultiReg point
        self._pending_fracs: dict[int, float] = {}   # xa_idx -> provisional s
        self._selected_lm: int = -1      # MultiReg point selected (blue) / modify
        self._renaming: int = -1         # landmark idx being renamed inline
        self._syncing: bool = False      # re-entrancy guard for IVUS↔IVUS sync
        #: What a free-drag does on the panes without Zoom: rotate / move /
        #: wl (all panes together).
        self._drag_mode: str = "rotate"
        #: panes whose Zoom is on (user 2026-12-23: per pane; a zoom drag on
        #: one zooms all of them by the same factor)
        self._zoom_panes: set = set()
        #: CT long-axis panes whose Rotate is on (a drag tilts the plane in
        #: 3-D, user 2026-12-25); _rot3d_due = panes waiting for a coarse cut
        self._rot3d_panes: set = set()
        self._rot3d_due: set = set()
        #: Export MP4's part of the Long-Axis Sync timeline (user 2026-12-25):
        #: (lo, hi) in the master's frame axis; None = that end of the bar.
        #: A new MultiReg window starts with both at the ends.
        self._mp4_glo = None
        self._mp4_ghi = None
        #: Undo / Redo (user 2026-12-23): snapshots of the MultiReg state (the
        #: points, the guides, each pane's rotation / zoom / pan / WL /
        #: reverse) — _undo_snapshot. _undo_armed = the state at the last
        #: mouse press, pushed when that gesture changes something.
        self._undo_stack: list = []
        self._redo_stack: list = []
        self._undo_armed = None
        self._undo_restoring = False
        self._placing_base = None
        #: Global long-axis seekbar state (unified pull-back timeline).
        self._global_flipped = False     # ⇄ reverses distal/proximal
        self._global_gmin = 0            # master-frame-extended range
        self._global_gmax = 0

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # Left column: the pane grid + a full-width global long-axis seekbar
        # under it (spanning the image area, NOT the right control panel).
        left = QWidget()
        lcol = QVBoxLayout(left)
        lcol.setContentsMargins(0, 0, 0, 0)
        lcol.setSpacing(2)
        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        lcol.addWidget(self._grid_host, 1)
        lcol.addWidget(self._build_global_seek())
        root.addWidget(left, 1)
        root.addWidget(self._build_panel())

        self._load_series(pane_specs, grid_cells)
        self._refresh_global_seek()

        # Z / W toggle the drag mode (Zoom / WL) on the IVUS-like panes, so a
        # drag zooms or windows the image instead of spinning it.
        for key, mode in (("Z", "zoom"), ("W", "wl")):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(lambda m=mode: self._toggle_drag_mode(m))
        # Ctrl+Z / Ctrl+Y (⌘Z / ⌘⇧Z on the Mac) — this window only
        for seq, fn in ((QKeySequence.StandardKey.Undo, self._undo),
                        (QKeySequence.StandardKey.Redo, self._redo),
                        (QKeySequence("Ctrl+Y"), self._redo)):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(fn)
        self._undo_sync_buttons()

    def _set_drag_mode(self, mode: str) -> None:
        """Set what a free-drag does: Move / WL (rotate when off) on every
        loaded pane together — they turn every pane's Zoom off; 'zoom' turns
        Zoom on in every pane (Move / WL off). Rotate only actually spins
        the panes that can turn."""
        mode = mode if mode in ("rotate", "zoom", "move", "wl") else "rotate"
        if mode == "zoom":
            self._zoom_panes = {p.index for p in self.panes}
            self._drag_mode = "rotate"
        else:
            if mode in ("move", "wl"):
                self._zoom_panes = set()
            self._drag_mode = mode
        if mode != "rotate":
            self._rot3d_panes = set()
        self._apply_drag_modes()

    def _set_pane_zoom(self, idx: int, on: bool) -> None:
        """Zoom on / off in pane *idx* only (user 2026-12-23). Turning it on
        leaves Move / WL (they are all-pane modes)."""
        if on:
            self._zoom_panes.add(int(idx))
            self._rot3d_panes.discard(int(idx))
            if self._drag_mode in ("move", "wl"):
                self._drag_mode = "rotate"
        else:
            self._zoom_panes.discard(int(idx))
        self._apply_drag_modes()

    def _set_pane_rot3d(self, idx: int, on: bool) -> None:
        """Rotate on / off on CT long-axis pane *idx* (user 2026-12-25). On
        leaves that pane's Zoom and the all-pane Move / WL."""
        p = self.panes[idx] if 0 <= idx < len(self.panes) else None
        if p is None:
            return
        if on and (p._rotator is None or not p._rotator.alive()):
            p._rotator = None
            p.rot3d_btn.setVisible(False)
            self._rot3d_panes.discard(int(idx))
            self._status.setText(t(
                "The 3-D CT of this long axis is no longer open, so it "
                "cannot be rotated."))
            self._apply_drag_modes()
            return
        if on:
            self._rot3d_panes.add(int(idx))
            self._zoom_panes.discard(int(idx))
            if self._drag_mode in ("move", "wl"):
                self._drag_mode = "rotate"
        else:
            self._rot3d_panes.discard(int(idx))
        self._apply_drag_modes()

    def _apply_drag_modes(self) -> None:
        """Each pane's drag mode (zoom where its Zoom is on, else the shared
        mode) and its Zoom / Move / WL buttons."""
        for p in self.panes:
            z = p.index in self._zoom_panes
            r3 = not z and p.index in self._rot3d_panes
            p.canvas.set_drag_mode("zoom" if z else
                                   "rot3d" if r3 else self._drag_mode)
            p.zoom_btn.setChecked(z)
            p.move_btn.setChecked(not z and self._drag_mode == "move")
            p.wl_btn.setChecked(not z and self._drag_mode == "wl")
            p.rot3d_btn.setChecked(r3)

    def _toggle_drag_mode(self, mode: str) -> None:
        """Z / W: toggle into *mode*, or back to rotate if already in it
        (Z: Zoom on in every pane, or off when it already is on in all)."""
        if mode == "zoom":
            every = {p.index for p in self.panes}
            if every and every <= self._zoom_panes:
                self._zoom_panes = set()
                self._apply_drag_modes()
            else:
                self._set_drag_mode("zoom")
            return
        self._set_drag_mode("rotate" if self._drag_mode == mode else mode)

    def _zoom_reset_targets(self, idx: int) -> list:
        """The panes 元の大きさに戻す acts on: every Zoom-on pane when
        pane *idx*'s Zoom is on, else pane *idx* alone."""
        if idx in self._zoom_panes:
            return sorted(self._zoom_panes)
        return [int(idx)]

    def _reset_zoom(self, idx: int) -> None:
        """元の大きさに戻す (user 2026-12-23): ×1, centred (zoom and move
        undone) on _zoom_reset_targets(idx) — one Undo step."""
        cs = [self.panes[i].canvas for i in self._zoom_reset_targets(idx)
              if 0 <= i < len(self.panes)]
        if not any(abs(c._zoom - 1.0) > 1e-9 or any(c._pan) for c in cs):
            return
        self._undo_push()
        for c in cs:
            c.reset_zoom()

    def _zoom_menu(self, idx: int, pos) -> None:
        """Right-click on a pane's Zoom button."""
        from PyQt6.QtWidgets import QMenu
        if not (0 <= idx < len(self.panes)):
            return
        n = len(self._zoom_reset_targets(idx))
        m = QMenu(self)
        a = m.addAction(t("元の大きさに戻す") if n <= 1 else
                        t("元の大きさに戻す（Zoom オンの {n} 画像）", n=n))
        a.triggered.connect(lambda _=False, i=idx: self._reset_zoom(i))
        btn = self.panes[idx].zoom_btn
        m.exec(btn.mapToGlobal(pos))

    #: the coarse cut while dragging Rotate: about this many px wide
    _ROT3D_COARSE_PX = 200

    def _on_rot3d_drag(self, idx: int, dx: float, dy: float) -> None:
        """A Rotate drag step on CT long-axis pane *idx* (user 2026-12-25):
        the plane tilts in 3-D about the point its CT short axis shows (the
        drag read in the image's own axes — the pane may be spun) and is cut
        again, coarse while dragging (_on_rot3d_done cuts it fine)."""
        p = self.panes[idx] if 0 <= idx < len(self.panes) else None
        if p is None or p._rotator is None:
            return
        if not p._rotator.alive():
            self._set_pane_rot3d(idx, True)          # → the note, Rotate off
            return
        self._undo_mark()
        a = math.radians(p.canvas.free_rotation())
        ca, sa = math.cos(a), math.sin(a)
        xi, yi = dx * ca + dy * sa, -dx * sa + dy * ca
        p._rotator.turn(xi, yi, self._linked_index(p))
        if not self._rot3d_due:
            QTimer.singleShot(0, self._rot3d_flush)
        self._rot3d_due.add(idx)

    def _rot3d_flush(self) -> None:
        due, self._rot3d_due = self._rot3d_due, set()
        for idx in due:
            if 0 <= idx < len(self.panes):
                self._rot3d_render(self.panes[idx], full=False)

    def _on_rot3d_done(self, idx: int) -> None:
        self._rot3d_due.discard(idx)
        if 0 <= idx < len(self.panes):
            self._rot3d_render(self.panes[idx], full=True)

    def _rot3d_render(self, p, full: bool) -> None:
        """Cut CT long-axis pane *p* again from its rotator (*full* = the
        export / saved resolution, else coarse) and show it with its guide."""
        rot = p._rotator
        if rot is None:
            return
        k = 1 if full else max(1, int(round(rot.W / self._ROT3D_COARSE_PX)))
        r = rot.render(k)
        if r is None:
            return
        img = np.asarray(r["image"])
        p.is_color = bool(r["color"])
        p._stack = (img.astype(np.uint8) if p.is_color
                    else img.astype(np.float32))[None]
        p.canvas.spacing_mm = r["spacing_mm"]
        curve = [tuple(map(float, q)) for q in r["curve"]]
        g = self._guides.setdefault(p.index, {"vertices": [], "frame": 0,
                                              "auto": True})
        g["curve"] = curve
        p.canvas.set_coreg_guide([], curve)
        p.show_frame(0)
        if full and p._guide_spec is not None:
            p._guide_spec.update({"image": r["image"], "curve": curve,
                                  "color": p.is_color,
                                  "spacing_mm": r["spacing_mm"]})
        self._drive_linked()

    def _on_drag_zoomed(self, idx: int, factor: float) -> None:
        """A zoom drag on pane *idx*: every other Zoom-on pane zooms by the
        same factor, about its centre (user 2026-12-23, as Shift+Zoom)."""
        self._undo_mark()
        if idx not in self._zoom_panes:
            return
        for p in self.panes:
            if p.index != idx and p.index in self._zoom_panes:
                c = p.canvas
                c._apply_zoom(float(factor), c.width() / 2.0, c.height() / 2.0)

    # ------------------------------------------------- Undo / Redo
    #: the most steps kept
    _UNDO_MAX = 100

    def _undo_snapshot(self) -> dict:
        """The MultiReg state an Undo goes back to."""
        import copy
        return {
            "lms": copy.deepcopy(self._landmarks),
            "guides": copy.deepcopy(self._guides),
            "sel": self._selected_lm,
            "placing": bool(self._placing),
            "pending": dict(self._pending_fracs),
            "panes": [{"rot": float(p.canvas.free_rotation()),
                       "zoom": float(p.canvas._zoom),
                       "pan": list(p.canvas._pan),
                       "win": float(p.window), "lev": float(p.level),
                       "rev": bool(p._reversed),
                       "r3": (p._rotator.state() if p._rotator is not None
                              else None)} for p in self.panes],
        }

    def _undo_push(self, snap=None) -> None:
        """Keep the state before an operation (*snap*, else now)."""
        if self._undo_restoring:
            return
        self._undo_stack.append(snap if snap is not None
                                else self._undo_snapshot())
        del self._undo_stack[:-self._UNDO_MAX]
        self._redo_stack.clear()
        self._undo_sync_buttons()

    def _undo_arm(self) -> None:
        """A mouse press on a pane: the state before the gesture."""
        if not self._undo_restoring:
            self._undo_armed = self._undo_snapshot()

    def _undo_mark(self, *_a) -> None:
        """The gesture changed something: its first change makes it an Undo
        step (the state at its press)."""
        snap, self._undo_armed = self._undo_armed, None
        if snap is not None:
            self._undo_push(snap)

    def _undo_end_placing(self, committed: bool) -> None:
        """Leaving 追加・修正: committed → the steps inside it become ONE
        (the state before it); cancelled → they stay (views only)."""
        base, self._placing_base = self._placing_base, None
        if committed:
            while self._undo_stack and self._undo_stack[-1].get("placing"):
                self._undo_stack.pop()
            if base is not None:
                self._undo_push(base)
        else:
            for s in self._undo_stack:
                if s.get("placing"):
                    s["placing"] = False
                    s["pending"] = {}
        self._redo_stack.clear()
        self._undo_sync_buttons()

    def _undo(self) -> None:
        self._undo_step(self._undo_stack, self._redo_stack)

    def _redo(self) -> None:
        self._undo_step(self._redo_stack, self._undo_stack)

    def _undo_step(self, src: list, dst: list) -> None:
        if not src:
            return
        top = src[-1]
        if bool(top.get("placing")) != bool(self._placing):
            # inside 追加・修正 only its own steps; outside it none of them
            self._status.setText(t(
                "MultiReg点の追加・修正中は、その中の操作だけ元に戻せます。"))
            return
        src.pop()
        dst.append(self._undo_snapshot())
        self._undo_restore(top)
        self._undo_armed = None
        self._undo_sync_buttons()

    def _undo_restore(self, s: dict) -> None:
        import copy
        self._undo_restoring = True
        try:
            for p, ps in zip(self.panes, s.get("panes", [])):
                if bool(ps.get("rev")) != bool(p._reversed):
                    p._toggle_reverse()          # (its frames, then the lms)
            self._landmarks = copy.deepcopy(s["lms"])
            self._guides = copy.deepcopy(s["guides"])
            self._selected_lm = (s["sel"] if -1 <= s["sel"]
                                 < len(self._landmarks) else -1)
            self._renaming = -1
            for p, ps in zip(self.panes, s.get("panes", [])):
                r3 = ps.get("r3")
                if r3 is not None and p._rotator is not None:
                    cur = p._rotator.state()
                    if any(not np.allclose(a, b) for a, b in zip(cur, r3)):
                        p._rotator.set_state(r3)
                        self._rot3d_render(p, full=True)
            for p, ps in zip(self.panes, s.get("panes", [])):
                c = p.canvas
                c.set_free_rotation(ps["rot"])
                c._zoom = float(ps["zoom"])
                c._pan = list(ps["pan"])
                c.update()
                p.window, p.level = ps["win"], ps["lev"]
                p.show_frame(p.cur)
                if not p.is_ivus:
                    g = self._guides.get(p.index) or {}
                    c.set_coreg_guide(list(g.get("vertices") or []),
                                      list(g.get("curve") or []))
            if self._placing:
                self._pending_fracs = dict(s.get("pending") or {})
                for p in self.panes:
                    if p.is_ivus or p.excluded() or p.link_ct is not None:
                        continue
                    sv = self._pending_fracs.get(p.index)
                    curve = self._guides.get(p.index, {}).get("curve", [])
                    p.canvas.set_coreg_marker(
                        coreg.point_at_fraction(curve, sv)
                        if (sv is not None and curve) else None)
            self._refresh_list()
            if not self._placing:
                self._drive_markers()
        finally:
            self._undo_restoring = False

    def _undo_sync_buttons(self) -> None:
        for name, stack in (("_undo_btn", self._undo_stack),
                            ("_redo_btn", self._redo_stack)):
            b = getattr(self, name, None)
            if b is not None:
                b.setEnabled(bool(stack))

    #: The side panel's fixed width (px).
    _PANEL_W = 300

    def _io_row_fits(self) -> bool:
        """Do 「Save MultiReg…」 and 「Load MultiReg…」 fit side by side in
        the panel at their full text width (the style's own button size —
        the Mac's buttons are wider than Windows' for the same text)?"""
        avail = self._PANEL_W
        for lay in (getattr(self, "_panel_lay", None),
                    getattr(self, "_cbox_lay", None)):
            if lay is not None:
                m = lay.contentsMargins()
                avail -= m.left() + m.right()
        avail -= 8                               # the group box frame
        sp = self._io_row.spacing()
        need = (self._save_btn.sizeHint().width() + max(0, sp)
                + self._load_btn.sizeHint().width())
        return need <= avail

    def _fit_io_row(self) -> None:
        """Side by side when both fit, else one under the other — never a
        clipped label (user 2026-12-18, Mac)."""
        row = getattr(self, "_io_row", None)
        if row is None:
            return
        row.setDirection(QBoxLayout.Direction.LeftToRight
                         if self._io_row_fits()
                         else QBoxLayout.Direction.TopToBottom)

    # ------------------------------------------------------------- build
    def _build_panel(self) -> QWidget:
        panel = QWidget()
        panel.setFixedWidth(self._PANEL_W)
        v = QVBoxLayout(panel)

        # Guide section — one Trace/Clear row per angio pane (filled later).
        self._gbox = QGroupBox(t("Guide line (vessel trace)"))
        self._guide_box = QVBoxLayout(self._gbox)
        v.addWidget(self._gbox)

        # MultiReg points section.
        self._cbox = QGroupBox(t("MultiReg points"))
        cv = QVBoxLayout(self._cbox)
        # Mode toggle: white = click to enter create/modify (goes blue); blue
        # = click to commit (確定). Modifies the selected MultiReg point, or
        # creates a new one when none is selected.
        self._add_btn = QPushButton(t("Add / edit / commit MultiReg point"))
        self._add_btn.clicked.connect(self._on_mode_button)
        cv.addWidget(self._add_btn)
        # Undo / Redo (user 2026-12-23) — also Ctrl+Z / Ctrl+Y
        ur = QHBoxLayout()
        ur.setContentsMargins(0, 0, 0, 0)
        self._undo_btn = QPushButton(t("Undo"))
        self._undo_btn.setToolTip(t("MultiReg上の操作を1つ元に戻します"
                                    "（Ctrl+Z）"))
        self._undo_btn.clicked.connect(self._undo)
        self._redo_btn = QPushButton(t("Redo"))
        self._redo_btn.setToolTip(t("元に戻した操作をやり直します（Ctrl+Y）"))
        self._redo_btn.clicked.connect(self._redo)
        ur.addWidget(self._undo_btn)
        ur.addWidget(self._redo_btn)
        cv.addLayout(ur)
        self._sort_btn = QPushButton(t("Sort MultiReg points"))
        self._sort_btn.setToolTip(t("Sort by the active IVUS frame order"))
        self._sort_btn.clicked.connect(self._sort_landmarks)
        cv.addWidget(self._sort_btn)
        self._clear_all_btn = QPushButton(t("Delete all MultiReg points"))
        self._clear_all_btn.clicked.connect(self._clear_all_landmarks)
        cv.addWidget(self._clear_all_btn)
        # Persist MultiReg points + guide traces to a file, and reload them
        # (also imports a legacy MultiSync .txt as IVUS-only sync points).
        # (user 2026-12-18: on the Mac the two side by side cut off their
        # text's left end — they go one under the other when they do not fit,
        # _fit_io_row)
        io_row = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        io_row.setContentsMargins(0, 0, 0, 0)
        self._io_row = io_row
        self._panel_lay = v
        self._cbox_lay = cv
        self._save_btn = QPushButton(t("Save MultiReg…"))
        self._save_btn.setToolTip(
            t("Save the MultiReg points and guide traces to a file"))
        self._save_btn.clicked.connect(self._save_coreg)
        io_row.addWidget(self._save_btn)
        self._load_btn = QPushButton(t("Load MultiReg…"))
        self._load_btn.setToolTip(
            t("Load MultiReg points / guide traces from a file "
              "(or import a MultiSync .txt)"))
        self._load_btn.clicked.connect(self._load_coreg)
        io_row.addWidget(self._load_btn)
        cv.addLayout(io_row)
        self._fit_io_row()
        # Record the co-registration in motion: scrub the master IVUS end to
        # end, each frame driving the followers + the angio markers, and write
        # the composite of every pane to an MP4.
        self._mp4_btn = QPushButton(t("Export MP4…"))
        self._mp4_btn.setToolTip(
            t("Scrub the master IVUS start→end and record every pane "
              "(with the moving angio marker) to an MP4"))
        self._mp4_btn.clicked.connect(self._export_mp4)
        cv.addWidget(self._mp4_btn)
        self._cancel_btn = QPushButton(t("Cancel"))
        self._cancel_btn.clicked.connect(self._cancel_placing)
        self._cancel_btn.setVisible(False)
        cv.addWidget(self._cancel_btn)
        # Commit a MultiReg point with NO XA position — for landmarks that are
        # only identifiable on IVUS (used for IVUS↔IVUS sync only).
        self._exclude_xa_cb = QCheckBox(t("Exclude XA (IVUS sync only)"))
        self._exclude_xa_cb.setToolTip(
            t("Don't set a position on XA; use this MultiReg point only for "
              "IVUS sync"))
        self._exclude_xa_cb.setVisible(False)
        cv.addWidget(self._exclude_xa_cb)
        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setStyleSheet("QLabel { color:#0b4f9c; }")
        cv.addWidget(self._status)
        # One row per MultiReg point: [MultiReg-N (jump)] [✕ (delete)].
        self._lm_host = QWidget()
        self._lm_box = QVBoxLayout(self._lm_host)
        self._lm_box.setContentsMargins(0, 0, 0, 0)
        self._lm_box.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._lm_host)
        cv.addWidget(scroll, 1)
        v.addWidget(self._cbox, 1)

        # Marker style toggles. Labels kept as English keys so retranslate_ui
        # can re-apply them on a live language change.
        self._sbox = QGroupBox(t("Marker display"))
        sv = QVBoxLayout(self._sbox)
        self._style_cbs: dict[str, QCheckBox] = {}
        for key, label, on in self._MARKER_LABELS:
            cb = QCheckBox(t(label))
            cb.setChecked(on)
            cb.toggled.connect(self._apply_style)
            sv.addWidget(cb)
            self._style_cbs[key] = cb
        v.addWidget(self._sbox)
        return panel

    def retranslate_ui(self) -> None:
        """Re-apply every persistent string after a LIVE language change (the
        shell calls this via its open-tool-window cascade). On-demand file /
        rename dialogs and the transient status line are left to their next
        use. The window title is the product name (kept)."""
        self._gbox.setTitle(t("Guide line (vessel trace)"))
        self._cbox.setTitle(t("MultiReg points"))
        self._sbox.setTitle(t("Marker display"))
        self._add_btn.setText(t("Add / edit / commit MultiReg point"))
        self._undo_btn.setText(t("Undo"))
        self._undo_btn.setToolTip(t("MultiReg上の操作を1つ元に戻します"
                                    "（Ctrl+Z）"))
        self._redo_btn.setText(t("Redo"))
        self._redo_btn.setToolTip(t("元に戻した操作をやり直します（Ctrl+Y）"))
        self._sort_btn.setText(t("Sort MultiReg points"))
        self._sort_btn.setToolTip(t("Sort by the active IVUS frame order"))
        self._clear_all_btn.setText(t("Delete all MultiReg points"))
        self._save_btn.setText(t("Save MultiReg…"))
        self._save_btn.setToolTip(
            t("Save the MultiReg points and guide traces to a file"))
        self._load_btn.setText(t("Load MultiReg…"))
        self._load_btn.setToolTip(
            t("Load MultiReg points / guide traces from a file "
              "(or import a MultiSync .txt)"))
        self._fit_io_row()
        self._mp4_btn.setText(t("Export MP4…"))
        self._mp4_btn.setToolTip(
            t("Scrub the master IVUS start→end and record every pane "
              "(with the moving angio marker) to an MP4"))
        self._cancel_btn.setText(t("Cancel"))
        self._exclude_xa_cb.setText(t("Exclude XA (IVUS sync only)"))
        self._exclude_xa_cb.setToolTip(
            t("Don't set a position on XA; use this MultiReg point only for "
              "IVUS sync"))
        for key, label, _on in self._MARKER_LABELS:
            cb = self._style_cbs.get(key)
            if cb is not None:
                cb.setText(t(label))
        for pane in self.panes:
            pane.retranslate_ui()
            trace = getattr(pane, "_trace_btn", None)
            if trace is not None:
                trace.setText(t("Trace"))
            clr = getattr(pane, "_clear_btn", None)
            if clr is not None:
                clr.setText(t("Clear"))
        self._refresh_list()          # landmark rows re-render via t()
        self._global_lbl.setText(t("Long-axis sync"))
        self._global_flip_btn.setToolTip(t("Flip the distal/proximal direction"))

    # ------------------------------------------- global long-axis seekbar
    def _build_global_seek(self) -> QWidget:
        """Full-width seekbar under the pane grid: a UNIFIED pull-back timeline
        that scrubs every IVUS/OCT together across the combined distal→proximal
        range (the master's frame axis, extended to cover followers whose
        pull-back reaches beyond it), so a range whose ends live in different
        pull-backs is still traversable with one bar. Separate from the Master
        radio. Hidden with <2 IVUS; greyed until a MultiReg point links them."""
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(6, 0, 6, 2)
        self._global_lbl = QLabel(t("Long-axis sync"))
        self._global_slider = _MarkSlider()
        self._global_slider.setToolTip(t(_MARKS_TIP))
        self._global_slider.valueChanged.connect(self._on_global_seek)
        self._global_slider.marks_changed.connect(self._on_marks_changed)
        self._global_flip_btn = QPushButton("⇄")
        self._global_flip_btn.setFixedWidth(32)
        self._global_flip_btn.setCheckable(True)
        self._global_flip_btn.setToolTip(t("Flip the distal/proximal direction"))
        self._global_flip_btn.toggled.connect(self._on_global_flip)
        row.addWidget(self._global_lbl)
        row.addWidget(self._global_slider, 1)
        row.addWidget(self._global_flip_btn)
        self._global_row = w
        return w

    def _ivus_panes(self):
        return [p for p in self.panes if p.is_ivus and p.total > 0]

    def _global_range(self, R):
        """(gmin, gmax) integer master-frame-extended range covering every
        IVUS's [0, total-1] mapped into master R's frame axis, or None."""
        if R < 0 or R >= len(self.panes):
            return None
        master = self.panes[R]
        gmin, gmax = 0.0, float(master.total - 1)
        for q in self.panes:
            if q is master or not q.is_ivus or q.total < 1:
                continue
            qm = [(lm["frames"][q.index], lm["frames"][R])
                  for lm in self._landmarks
                  if q.index in lm.get("frames", {})
                  and R in lm.get("frames", {})]
            for qf in (0, q.total - 1):
                g = coreg.map_between(qm, qf)
                if g is not None:
                    gmin, gmax = min(gmin, g), max(gmax, g)
        if gmax <= gmin:
            return None
        return int(math.floor(gmin)), int(math.ceil(gmax))

    def _slider_to_g(self, s):
        return (self._global_gmax - s if self._global_flipped
                else self._global_gmin + s)

    def _g_to_slider(self, g):
        return int(round(self._global_gmax - g if self._global_flipped
                         else g - self._global_gmin))

    def _refresh_global_seek(self):
        """Show the bar with ≥2 IVUS; enable + (re)range it once a MultiReg point
        links them; keep the handle on the master's current frame."""
        if not hasattr(self, "_global_slider"):
            return
        self._global_row.setVisible(len(self._ivus_panes()) >= 2)
        R = self._active_ivus
        rng = self._global_range(R) if (R >= 0 and self._landmarks) else None
        on = len(self._ivus_panes()) >= 2 and rng is not None
        for w in (self._global_slider, self._global_flip_btn, self._global_lbl):
            w.setEnabled(on)
        if not on:
            return
        self._global_gmin, self._global_gmax = rng
        self._global_slider.blockSignals(True)
        self._global_slider.setRange(
            0, max(1, self._global_gmax - self._global_gmin))
        self._global_slider.setValue(self._g_to_slider(self.panes[R].cur))
        self._global_slider.blockSignals(False)
        self._place_marks()

    # ---- Export MP4's part of the timeline (the two ▼, user 2026-12-25)
    def _mp4_g_range(self):
        """(lo, hi) of the ▼ marks in the master's frame axis, each end
        clamped into the bar (None marks = the bar's ends)."""
        lo = self._global_gmin if self._mp4_glo is None else self._mp4_glo
        hi = self._global_gmax if self._mp4_ghi is None else self._mp4_ghi
        lo = max(self._global_gmin, min(lo, self._global_gmax))
        hi = max(self._global_gmin, min(hi, self._global_gmax))
        return min(lo, hi), max(lo, hi)

    def _place_marks(self) -> None:
        lo, hi = self._mp4_g_range()
        self._global_slider.set_marks(self._g_to_slider(lo),
                                      self._g_to_slider(hi))

    def _on_marks_changed(self) -> None:
        a, b = (self._slider_to_g(s) for s in self._global_slider.marks())
        lo, hi = min(a, b), max(a, b)
        self._mp4_glo = None if lo <= self._global_gmin else int(lo)
        self._mp4_ghi = None if hi >= self._global_gmax else int(hi)

    def _mp4_part(self):
        """The (lo, hi) part Export MP4 writes, in the master's frame axis,
        or None = every master frame (the ▼ at both ends, or no bar)."""
        sl = getattr(self, "_global_slider", None)
        if (sl is None or not sl.isEnabled()
                or not self._global_row.isVisibleTo(self)
                or (self._mp4_glo is None and self._mp4_ghi is None)):
            return None
        return self._mp4_g_range()

    def _reflect_global(self):
        """Move the global handle to reflect the master's current frame."""
        R = self._active_ivus
        if R < 0 or not self._global_slider.isEnabled():
            return
        self._global_slider.blockSignals(True)
        self._global_slider.setValue(self._g_to_slider(self.panes[R].cur))
        self._global_slider.blockSignals(False)

    def _on_global_flip(self, checked):
        self._global_flipped = bool(checked)
        self._reflect_global()
        if self._global_slider.isEnabled():
            self._place_marks()

    def _on_global_seek(self, s):
        """Drive every IVUS from the unified timeline: the master clamps to its
        own range while a follower whose pull-back extends further keeps moving
        (map_between extrapolates), then markers + rotations follow."""
        if self._syncing or self._placing:
            return
        R = self._active_ivus
        if R < 0:
            return
        self._drive_global(self._slider_to_g(s))

    def _drive_global(self, g) -> None:
        """Every IVUS + marker at unified position *g* (master frame axis)."""
        R = self._active_ivus
        if R < 0:
            return
        self._syncing = True
        try:
            self.panes[R].show_frame(int(round(g)))     # clamps to master range
            for q in self.panes:
                if q is self.panes[R] or not q.is_ivus or q.total < 1:
                    continue
                pairs = [(lm["frames"][R], lm["frames"][q.index])
                         for lm in self._landmarks
                         if R in lm.get("frames", {})
                         and q.index in lm.get("frames", {})]
                f = coreg.map_between(pairs, g)
                if f is not None:
                    q.show_frame(int(round(f)))
        finally:
            self._syncing = False
        for p in self.panes:
            self._apply_rotation(p)
        # Drive the angio marker by the UNIFIED position g (not the master's
        # clamped frame) so the green point sweeps the WHOLE bar range.
        self._drive_markers(g)

    def _load_series(self, pane_specs, grid_cells=None) -> None:
        # A spec is either a (Series, plane, start) tuple or a CT short-axis
        # dict {"kind": "ct_cpr", ...} from CTViewer.cpr_cosync_spec.
        raw = list(pane_specs or [])
        cells_in = list(grid_cells or [])
        keep = [i for i, s in enumerate(raw)
                if s is not None and (isinstance(s, dict) or s[0] is not None)][:6]
        specs = [raw[i] for i in keep]
        cells = ([cells_in[i] for i in keep]
                 if len(cells_in) == len(raw) else None)
        self._grid_pos = self._layout_cells(cells, len(specs))
        for i, spec in enumerate(specs):
            pane = _CoregPane(i, self)
            self.panes.append(pane)
            self._wire_pane_undo(pane)
            r, c = self._grid_pos[i]
            self._grid.addWidget(pane.frame, r, c)
            if isinstance(spec, dict) and spec.get("kind") == "ct_guide":
                # CT long-axis view: its guide = the short-axis centreline
                pane.load_guide(spec)
                pane._link_id = spec.get("link_id")
                self._wire_angio(pane)
                curve = [tuple(map(float, q)) for q in spec.get("curve", [])]
                self._guides[i] = {"vertices": [], "curve": curve,
                                   "frame": 0, "auto": True}
                pane.canvas.set_coreg_guide([], curve)
                continue
            if isinstance(spec, dict):            # CT short-axis stack pane
                pane.load_stack(spec)
                pane._link_id = spec.get("link_id")
                pane._base_rev = bool(spec.get("reversed"))
                continue
            # (series, plane, start[, rotation, reverse]) — the last two carry
            # the source IVUS's display rotation + play-order so the pane opens
            # matching it (older 3-tuples default to no rotation / forward).
            se, pidx, start = spec[0], spec[1], spec[2]
            rot = float(spec[3]) if len(spec) > 3 else 0.0
            rev = bool(spec[4]) if len(spec) > 4 else False
            pane.load(se, pidx, start, rotation=rot, reverse=rev)
            if not pane.is_ivus:
                self._wire_angio(pane)
                self._guides[i] = {"vertices": [], "curve": [], "frame": None}
                self._add_guide_row(pane)
        # Each CT long-axis guide pane → the CT short-axis pane it belongs to.
        for gp in self.panes:
            if gp.is_ivus or gp._link_id is None:
                continue
            for q in self.panes:
                if q.is_ivus and q._stack is not None \
                        and q._link_id == gp._link_id:
                    gp.link_ct = q.index
                    break
        # Pick the first IVUS pane as the active master.
        for pane in self.panes:
            if pane.is_ivus:
                pane.master_radio.setChecked(True)
                break
        self._apply_style()
        self._refresh_list()

    def _wire_pane_undo(self, pane: _CoregPane) -> None:
        """Undo (2026-12-23): a press on the pane keeps the state; a change
        in that gesture (turn, zoom, move, WL, a guide edit, the circle of a
        point being set) makes it a step. A zoom drag also drives the other
        Zoom-on panes (_on_drag_zoomed)."""
        c = pane.canvas
        c.pressed.connect(self._undo_arm)
        c.free_rotation_dragged.connect(self._undo_mark)
        c.drag_panned.connect(self._undo_mark)
        c.wl_dragged.connect(self._undo_mark)
        c.coreg_guide_changed.connect(self._undo_mark)
        c.coreg_slider_moved.connect(self._undo_mark)
        c.drag_zoomed.connect(
            lambda f, pi=pane.index: self._on_drag_zoomed(pi, f))
        c.rot3d_dragged.connect(
            lambda dx, dy, pi=pane.index: self._on_rot3d_drag(pi, dx, dy))
        c.rot3d_finished.connect(
            lambda pi=pane.index: self._on_rot3d_done(pi))

    def _wire_angio(self, pane: _CoregPane) -> None:
        c = pane.canvas
        c.set_coreg_visible(True)
        c.coreg_guide_changed.connect(
            lambda verts, pi=pane.index: self._on_guide_changed(pi, verts))
        c.coreg_guide_finished.connect(
            lambda pi=pane.index: self._on_guide_finished(pi))
        c.coreg_slider_moved.connect(
            lambda s, pi=pane.index: self._on_slider_moved(pi, s))
        c.coreg_anchor_clicked.connect(
            lambda idx, pi=pane.index: self._on_anchor_clicked(pi, idx))
        c.coreg_marker_dragged.connect(
            lambda s, pi=pane.index: self._on_marker_dragged(pi, s))

    def _add_guide_row(self, pane: _CoregPane) -> None:
        row = QHBoxLayout()
        # Number by angio order (#1, #2 …) so it matches the per-guide ✓
        # marks shown on each MultiReg-point row. This pane is already appended.
        angio_no = sum(1 for p in self.panes if not p.is_ivus)
        mod = pane.series.modality.value if pane.series else "?"
        lbl = QLabel(f"#{angio_no} {mod}")
        trace = QPushButton(t("Trace"))
        trace.setCheckable(True)
        trace.toggled.connect(
            lambda on, pi=pane.index: self._toggle_trace(pi, on))
        clr = QPushButton(t("Clear"))
        clr.clicked.connect(lambda _=False, pi=pane.index: self._clear_guide(pi))
        row.addWidget(lbl)
        row.addStretch(1)
        row.addWidget(trace)
        row.addWidget(clr)
        self._guide_box.addLayout(row)
        pane._trace_btn = trace          # keep for programmatic untoggle
        pane._clear_btn = clr            # keep for live retranslate

    # ------------------------------------------------- guide editing
    def _toggle_trace(self, pane_idx: int, on: bool) -> None:
        pane = self.panes[pane_idx]
        if on:
            # Only one pane traces at a time.
            if self._tracing >= 0 and self._tracing != pane_idx:
                self.panes[self._tracing]._trace_btn.setChecked(False)
            self._tracing = pane_idx
            # If a guide already exists, jump back to the frame it was drawn
            # on so the edit happens on the same image.
            g = self._guides.get(pane_idx, {})
            if g.get("vertices") and g.get("frame") is not None:
                pane.show_frame(int(g["frame"]))
            pane.canvas.set_coreg_edit(True)
            pane.canvas.set_coreg_mode("trace")
            # Trace ON → let this angio pane's seekbar move so the user can pick
            # the frame the guide is drawn on.
            pane.slider.setEnabled(pane.total > 1)
            self._status.setText(t(
                "Click to add a vertex, double-click to commit. Once a vertex "
                "turns red, drag to move it / right-click to delete it. "
                "Right-click on the line to add a point."))
        else:
            if self._tracing == pane_idx:
                self._tracing = -1
            pane.canvas.set_coreg_mode("")
            pane.canvas.set_coreg_edit(False)
            # Trace finished → the angio is a still again; grey out its seekbar.
            pane.slider.setEnabled(False)
            self._status.setText("")
        self._update_coreg_controls_enabled()

    def _on_guide_changed(self, pane_idx: int, vertices) -> None:
        verts = [tuple(v) for v in vertices]
        curve = coreg.smooth_curve(verts)
        # Remember the angio frame the trace is drawn on, so re-entering
        # trace later jumps back to the same image.
        self._guides[pane_idx] = {
            "vertices": verts, "curve": curve,
            "frame": self.panes[pane_idx].cur,
        }
        self.panes[pane_idx].canvas.set_coreg_guide(verts, curve)
        self._drive_markers()

    def _on_guide_finished(self, pane_idx: int) -> None:
        btn = getattr(self.panes[pane_idx], "_trace_btn", None)
        if btn is not None:
            btn.setChecked(False)            # triggers _toggle_trace(off)

    def _clear_guide(self, pane_idx: int, undo: bool = True) -> None:
        if undo and (self._guides.get(pane_idx) or {}).get("vertices"):
            self._undo_push()                    # an Undo step (2026-12-23)
        self._guides[pane_idx] = {"vertices": [], "curve": [], "frame": None}
        self.panes[pane_idx].canvas.set_coreg_guide([], [])
        self.panes[pane_idx].canvas.set_coreg_marker(None)
        self.panes[pane_idx].canvas.set_coreg_anchors([])

    # ------------------------------------------------- MultiReg placement
    #: "On" look for the Add/edit/commit button while placing and for the
    #: selected MultiReg-N button: a blue OUTLINE on a light face with dark
    #: text. (A filled blue face with white text read as an inverted, hard to
    #: read button — especially in the macOS style.)
    _BLUE_ON_CSS = ("QPushButton { border:2px solid #2d7ff0; border-radius:4px;"
                    " background:#f4f8ff; color:#0b3f80; font-weight:bold;"
                    " padding:2px 8px; }"
                    "QPushButton:pressed { background:#dce9ff; }")

    def _style_blue(self, btn, on: bool) -> None:
        btn.setStyleSheet(self._BLUE_ON_CSS if on else "")

    def _on_mode_button(self) -> None:
        """Top toggle: white → enter create/modify (blue); blue → commit."""
        if self._placing:
            self._commit_placing()
        else:
            self._start_placing()

    def _start_placing(self) -> None:
        if self._active_ivus < 0:
            QMessageBox.information(self, "MultiReg", t("There is no IVUS."))
            return
        # XA is optional: with no angio panes this is a pure multi-IVUS sync
        # point. (An untraced XA is handled at commit — the marker just has
        # no guide, or the user turns on XA除外.)
        has_angio = any(self._is_manual_angio(p) for p in self.panes)
        self._placing_base = self._undo_snapshot()     # before 追加・修正
        self._redo_stack.clear()
        self._undo_sync_buttons()
        self._placing = True
        modifying = 0 <= self._selected_lm < len(self._landmarks)
        # Modify: seed from the point's existing angio positions. New: empty.
        self._pending_fracs = (
            dict(self._landmarks[self._selected_lm]["fracs"])
            if modifying else {})
        # XA-exclude toggle: only meaningful when angio panes exist; default
        # on when re-editing a point that has no XA position.
        self._exclude_xa_cb.setChecked(
            modifying and not self._landmarks[self._selected_lm]["fracs"])
        self._exclude_xa_cb.setVisible(has_angio)
        lm_sel = self._landmarks[self._selected_lm] if modifying else None
        for p in self.panes:
            if p.link_ct is not None:
                # the CT long-axis guide follows its short-axis by geometry —
                # no position to set for a MultiReg point
                p.set_excluded(True)
                p.excl_btn.setVisible(False)
                p.canvas.set_coreg_edit(False)
                continue
            # 除外: a new point starts with every image in; an edited point
            # starts with the images it already uses (the others excluded).
            if lm_sel is None:
                excl = False
            elif p.is_ivus:
                excl = p.index not in lm_sel["frames"]
            else:
                excl = p.index not in lm_sel["fracs"]
            p.set_excluded(excl)
            p.excl_btn.setVisible(p.total > 0)
            if p.is_ivus:
                # Frame(s) were chosen before entering — lock the seekbars.
                p.slider.setEnabled(False)
            elif excl:
                p.canvas.set_coreg_marker(None)       # not part of this point
                p.canvas.set_coreg_edit(False)
            else:
                p.canvas.set_coreg_edit(True)
                p.canvas.set_coreg_mode("anchor")
                # Keep the 按分 (interpolated) green point as the starting
                # position for a NEW point so it doesn't vanish — adjust from
                # there. Modify: start from the point's existing position.
                s = self._pending_fracs.get(p.index)
                if s is None and not modifying:
                    s = self._interp_frac(p.index)
                    if s is not None:
                        self._pending_fracs[p.index] = s
                curve = self._guides.get(p.index, {}).get("curve", [])
                p.canvas.set_coreg_marker(
                    coreg.point_at_fraction(curve, s)
                    if (s is not None and curve) else None)
        self._style_blue(self._add_btn, True)
        self._cancel_btn.setVisible(True)
        self._sort_btn.setVisible(False)
        self._clear_all_btn.setVisible(False)
        self._update_coreg_controls_enabled()
        if not has_angio:
            self._status.setText(t(
                "Align each IVUS to the landmark frame/rotation, then press "
                "the button again to commit (IVUS sync point)."))
        elif modifying:
            self._status.setText(t(
                "Editing MultiReg-{n}: move the circle on the angio guide to "
                "the target position, then press the button again to commit.",
                n=self._selected_lm + 1))
        else:
            self._status.setText(t(
                "New MultiReg point: on an angio where it can be identified, "
                "move the circle on the guide to the target position, then "
                "press the button again to commit."))

    def _on_slider_moved(self, pane_idx: int, s: float) -> None:
        # Provisional anchor for this angio while placing a MultiReg point.
        if self._placing and not self.panes[pane_idx].excluded():
            self._pending_fracs[pane_idx] = float(s)

    def _on_pane_excluded(self, pane_idx: int, on: bool) -> None:
        """除外 toggled on a pane while placing. An angio drops / regains its
        circle (back at the point's own position, else the 按分 spot); an
        IVUS / CT short-axis is simply left out of (or put back into) the
        point at commit."""
        if not self._placing or not (0 <= pane_idx < len(self.panes)):
            return
        p = self.panes[pane_idx]
        if p.is_ivus:
            return
        if on:
            self._pending_fracs.pop(pane_idx, None)
            p.canvas.set_coreg_marker(None)
            p.canvas.set_coreg_mode("")
            p.canvas.set_coreg_edit(False)
            return
        p.canvas.set_coreg_edit(True)
        p.canvas.set_coreg_mode("anchor")
        sfr = None
        if 0 <= self._selected_lm < len(self._landmarks):
            sfr = self._landmarks[self._selected_lm]["fracs"].get(pane_idx)
        if sfr is None:
            sfr = self._interp_frac(pane_idx)
        curve = self._guides.get(pane_idx, {}).get("curve", [])
        if sfr is not None:
            self._pending_fracs[pane_idx] = float(sfr)
        p.canvas.set_coreg_marker(
            coreg.point_at_fraction(curve, sfr)
            if (sfr is not None and curve) else None)

    def _commit_placing(self) -> None:
        if not self._placing:
            return
        has_angio = any(self._is_manual_angio(p) for p in self.panes)
        # Every angio 除外'd = the same as Exclude XA (an IVUS-only point).
        all_xa_out = has_angio and all(p.excluded() for p in self.panes
                                       if self._is_manual_angio(p))
        exclude_xa = (self._exclude_xa_cb.isChecked() or not has_angio
                      or all_xa_out)
        pending = {i: v for i, v in self._pending_fracs.items()
                   if not self.panes[i].excluded()
                   and self.panes[i].link_ct is None}
        if not exclude_xa and not pending:
            QMessageBox.information(
                self, "MultiReg",
                t("Place the circle on at least one angio (if you cannot "
                  "decide on XA, turn on 'Exclude XA')."))
            return
        fracs = {} if exclude_xa else pending
        if 0 <= self._selected_lm < len(self._landmarks):
            lm = self._landmarks[self._selected_lm]
            # Keep each still-included IVUS's stored frame; one put back in
            # (除外 off) joins at the frame it shows now.
            frames = {p.index: lm["frames"].get(p.index, p.cur)
                      for p in self.panes if p.is_ivus and not p.excluded()}
            if not frames:
                QMessageBox.information(
                    self, "MultiReg", t("Select at least one IVUS to include."))
                return
            lm["frames"] = frames
            lm["fracs"] = fracs
            lm["rots"] = {i: self.panes[i].canvas.free_rotation()
                          for i in frames}
        else:
            frames = {p.index: p.cur for p in self.panes
                      if p.is_ivus and not p.excluded()}
            if not frames:
                QMessageBox.information(
                    self, "MultiReg", t("Select at least one IVUS to include."))
                return
            rots = {i: self.panes[i].canvas.free_rotation() for i in frames}
            self._landmarks.append(
                {"frames": frames, "rots": rots, "fracs": fracs})
        self._end_placing()
        self._undo_end_placing(committed=True)     # one Undo step
        self._refresh_list()
        self._drive_markers()

    def _cancel_placing(self) -> None:
        self._end_placing()
        self._undo_end_placing(committed=False)
        self._refresh_list()
        self._drive_markers()

    def _end_placing(self) -> None:
        self._placing = False
        self._pending_fracs = {}
        self._style_blue(self._add_btn, False)
        self._cancel_btn.setVisible(False)
        self._exclude_xa_cb.setVisible(False)
        self._sort_btn.setVisible(True)
        self._clear_all_btn.setVisible(True)
        self._status.setText("")
        for p in self.panes:
            p.excl_btn.setVisible(False)
            p.set_excluded(False)
            if p.is_ivus:
                p.slider.setEnabled(p.total > 1)
            else:
                p.canvas.set_coreg_mode("")
                p.canvas.set_coreg_edit(False)
        self._update_coreg_controls_enabled()

    # ------------------------------------------------- landmark list
    def _landmark_tip(self, lm) -> str:
        ivus_idx = [p.index for p in self.panes if p.is_ivus]
        xa_idx = [p.index for p in self.panes if self._is_manual_angio(p)]
        fr = " ".join(
            f"I{i + 1}:{lm['frames'][idx] + 1}" if idx in lm["frames"]
            else f"I{i + 1}:–" for i, idx in enumerate(ivus_idx))
        xa = " ".join(
            f"A{i + 1}:{'✓' if idx in lm['fracs'] else '–'}"
            for i, idx in enumerate(xa_idx))
        return f"{fr}   {xa}"

    def _grid_order(self, panes):
        """*panes* in screen order: row 1 left → right, then row 2 …"""
        pos = getattr(self, "_grid_pos", None) or []

        def key(p):
            return (tuple(pos[p.index]) if p.index < len(pos)
                    else divmod(p.index, 3))
        return sorted(panes, key=key)

    def _landmark_texts(self, lm):
        """(one line, one line per row of images, guides line) of a MultiReg
        point (user 2026-12-25): every image with frames, in screen order
        (row 1 left → right, then row 2 …), each as F<frame>/<angle>° ("F–"
        where the point has no frame there); the guides line = a ✓ / · per
        hand-traced angio guide (#1, #2 …), "" when there is none."""
        pos = getattr(self, "_grid_pos", None) or []
        rows: dict = {}
        toks = []
        for p in self._grid_order([p for p in self.panes if p.is_ivus]):
            if p.index in lm["frames"]:
                fr = lm["frames"][p.index] + 1
                rot = lm.get("rots", {}).get(p.index)
                tok = (f"F{fr}/{int(round(rot)) % 360}°" if rot is not None
                       else f"F{fr}")
            else:
                tok = "F–"
            toks.append(tok)
            r = pos[p.index][0] if p.index < len(pos) else p.index // 3
            rows.setdefault(r, []).append(tok)
        xa = [p for p in self.panes if self._is_manual_angio(p)]
        guides = " ".join(
            f"#{k + 1}{'✓' if p.index in lm['fracs'] else '·'}"
            for k, p in enumerate(xa))
        return ("  ".join(toks),
                "\n".join("  ".join(v) for _r, v in sorted(rows.items())),
                guides)

    def _landmark_info(self, lm) -> str:
        """The info text of a MultiReg point on one line (+ the guides)."""
        one, _rows, guides = self._landmark_texts(lm)
        return one + ("\n" + guides if guides else "")

    def _refresh_list(self) -> None:
        while self._lm_box.count():
            it = self._lm_box.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        for n, lm in enumerate(self._landmarks, 1):
            # [✕][MultiReg-N] on top, the frame / angle text under them from
            # the left edge (user 2026-12-25)
            row = QWidget()
            vcol = QVBoxLayout(row)
            vcol.setContentsMargins(0, 0, 0, 4)
            vcol.setSpacing(1)
            h = QHBoxLayout()
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(3)
            vcol.addLayout(h)
            x = QPushButton("✕")          # delete, moved to the left
            x.setFixedWidth(26)
            x.setToolTip(t("Delete this MultiReg point"))
            x.clicked.connect(lambda _c, i=n - 1: self._delete_landmark(i))
            info = _InfoLabel(*self._landmark_texts(lm))
            if (n - 1) == self._renaming:
                # Inline rename: a line edit takes the button's place (≤10 chars).
                ed = QLineEdit(lm.get("name", ""))
                ed.setMaxLength(10)
                ed.setFixedWidth(100)
                ed.returnPressed.connect(
                    lambda e=ed, i=n - 1: self._commit_rename(i, e.text()))
                ed.editingFinished.connect(
                    lambda e=ed, i=n - 1: self._commit_rename(i, e.text()))
                h.addWidget(x)
                h.addWidget(ed)
                h.addStretch(1)
                vcol.addWidget(info)
                self._lm_box.addWidget(row)
                ed.selectAll()
                ed.setFocus()
                continue
            b = QPushButton(lm.get("name") or f"MultiReg-{n}")   # jump / rename
            b.setFixedWidth(100)         # wider: fits a 10-char name
            b.setToolTip(self._landmark_tip(lm) + t("\n(right-click to rename)"))
            b.clicked.connect(lambda _c, i=n - 1: self._goto_landmark(i))
            b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            b.customContextMenuRequested.connect(
                lambda _pos, i=n - 1: self._rename_landmark(i))
            self._style_blue(b, (n - 1) == self._selected_lm)
            h.addWidget(x)
            h.addWidget(b)
            h.addStretch(1)
            vcol.addWidget(info)
            self._lm_box.addWidget(row)
        self._refresh_global_seek()      # landmark set changed → re-range bar

    def _goto_landmark(self, idx: int) -> None:
        """Clicking MultiReg-N selects it (blue) and jumps every IVUS that
        recorded this landmark to its frame; the active IVUS then drives the
        angio markers onto it. Ignored mid-placement."""
        if self._placing or not (0 <= idx < len(self._landmarks)):
            return
        self._selected_lm = idx
        lm = self._landmarks[idx]
        self._syncing = True
        try:
            for pane in self.panes:
                if pane.is_ivus and pane.index in lm["frames"]:
                    pane.show_frame(int(lm["frames"][pane.index]))
        finally:
            self._syncing = False
        for pane in self.panes:
            self._apply_rotation(pane)
        self._drive_markers()
        self._refresh_list()

    def _rename_landmark(self, idx: int) -> None:
        """Right-click a MultiReg button → edit its short name (≤10 chars) INLINE,
        in the button's own place (R1os / LCX / LAD / D9a…). Blank clears it."""
        if not (0 <= idx < len(self._landmarks)):
            return
        self._renaming = idx
        self._refresh_list()

    def _commit_rename(self, idx: int, text: str) -> None:
        """Store the inline-edited name and drop back to the button. Guarded so
        the returnPressed + editingFinished pair (and the refresh's focus loss)
        commit only once."""
        if self._renaming != idx or not (0 <= idx < len(self._landmarks)):
            return
        self._renaming = -1
        name = text.strip()[:10]
        if name != (self._landmarks[idx].get("name") or ""):
            self._undo_push()                    # an Undo step (2026-12-23)
        self._landmarks[idx]["name"] = name
        self._refresh_list()

    def _delete_landmark(self, idx: int) -> None:
        if not (0 <= idx < len(self._landmarks)):
            return
        self._undo_push()                        # an Undo step (2026-12-23)
        del self._landmarks[idx]
        if self._selected_lm == idx:
            self._selected_lm = -1
        elif self._selected_lm > idx:
            self._selected_lm -= 1
        self._renaming = -1
        self._refresh_list()
        self._drive_markers()

    def _sort_landmarks(self) -> None:
        """Order MultiReg points along the active IVUS's pull-back (by its
        frame); points without an active-IVUS frame sort by their smallest
        frame and fall after."""
        R = self._active_ivus

        def key(lm):
            if R in lm["frames"]:
                return (0, lm["frames"][R])
            return (1, min(lm["frames"].values()) if lm["frames"] else 0)

        if len(self._landmarks) > 1:
            self._undo_push()                    # an Undo step (2026-12-23)
        self._landmarks.sort(key=key)
        self._selected_lm = -1
        self._renaming = -1
        self._refresh_list()

    def _clear_all_landmarks(self) -> None:
        if not self._landmarks:
            return
        if QMessageBox.question(
                self, "MultiReg", t("Delete all MultiReg points?")
        ) == QMessageBox.StandardButton.Yes:
            self._undo_push()                    # an Undo step (2026-12-23)
            self._landmarks.clear()
            self._selected_lm = -1
            self._renaming = -1
            self._refresh_list()
            self._drive_markers()

    # ------------------------------------------------- save / load
    def _default_dir(self) -> str:
        """File-dialog start folder: the PARENT of the source DICOM series
        folder (master IVUS first, then the other panes in order); the last
        folder a MultiReg dialog used when no pane has files on disk."""
        order = list(self.panes)
        if 0 <= self._active_ivus < len(order):
            order.insert(0, order[self._active_ivus])
        for pane in order:
            files = getattr(getattr(pane, "series", None), "files", None) or []
            for f in files[:1]:
                folder = os.path.dirname(os.path.abspath(f))
                parent = os.path.dirname(folder)
                if parent and os.path.isdir(parent):
                    return parent
                if folder and os.path.isdir(folder):
                    return folder
        return getattr(self, "_last_dir", "") or ""

    def _remember_dir(self, path: str) -> None:
        if path:
            self._last_dir = os.path.dirname(os.path.abspath(path))

    def _save_coreg(self) -> None:
        """Write the MultiReg points + guide traces to a JSON file. The guide
        curves are NOT stored (re-derived from the vertices on load)."""
        if not self._landmarks and not any(
                g.get("vertices") for g in self._guides.values()):
            QMessageBox.information(
                self, "MultiReg", t("Nothing to save yet."))
            return
        path, _ = QFileDialog.getSaveFileName(
            self, t("Save MultiReg"), self._default_dir(),
            t("MultiReg file (*.multireg.json)"))
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".multireg.json"
        self._remember_dir(path)
        data = {
            "format": "MDV-MultiReg",
            # v2 (user 2026-12-10): each pane records its source (series UID,
            # plane, files — or the CT image itself), play-order (逆順),
            # rotation, zoom / pan, W/L and grid cell, so dropping the file
            # alone rebuilds the window; points are matched by series, not
            # by position.
            "version": 2,
            "master": int(self._active_ivus),
            "global_flip": bool(self._global_flip_btn.isChecked()),
            "main_screen": self._main_screen,
            "panes": [self._pane_record(p) for p in self.panes],
            "guides": {
                str(i): {"vertices": [[float(x), float(y)] for (x, y) in
                                      g.get("vertices", [])],
                         "frame": (g.get("frame") if g.get("frame") is not None
                                   else int(self.panes[i].cur))}
                for i, g in self._guides.items() if g.get("vertices")
            },
            "landmarks": [
                {"frames": {str(k): int(v) for k, v in lm.get("frames", {}).items()},
                 "rots": {str(k): float(v) for k, v in lm.get("rots", {}).items()},
                 "fracs": {str(k): float(v) for k, v in lm.get("fracs", {}).items()},
                 "name": lm.get("name", "")}
                for lm in self._landmarks
            ],
        }
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=1)
        except OSError as exc:
            QMessageBox.warning(self, t("Save MultiReg"), str(exc))
            return
        self._status.setText(
            t("Saved {n} MultiReg point(s).", n=len(self._landmarks)))

    def _load_coreg(self) -> None:
        """Load MultiReg points + guide traces from a native .multireg.json
        (or an older .cosync.json), or import a legacy MultiSync .txt as
        IVUS-only sync points. Each angio pane goes to its saved frame."""
        path, _ = QFileDialog.getOpenFileName(
            self, t("Load MultiReg"), self._default_dir(),
            t("MultiReg / MultiSync (*.json *.txt);;All files (*)"))
        if not path:
            return
        self._remember_dir(path)
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except OSError as exc:
            QMessageBox.warning(self, t("Load MultiReg"), str(exc))
            return
        frames = {}
        if path.lower().endswith(".txt") or text.lstrip().startswith("#"):
            landmarks, guides = self._parse_multisync_txt(text), {}
        else:
            try:
                data = json.loads(text)
            except ValueError as exc:
                QMessageBox.warning(self, t("Load MultiReg"), str(exc))
                return
            landmarks, guides = self._parse_coreg_json(data)
            frames = self._parse_pane_frames(data)
            if landmarks is not None and self.has_sources(data):
                # matched by series (any arrangement), play-order corrected
                landmarks, guides, frames = self._remap_saved(
                    data, self._match_saved_panes(data))
        if landmarks is None:
            QMessageBox.warning(
                self, t("Load MultiReg"), t("Unrecognised MultiReg file."))
            return
        self._apply_loaded(landmarks, guides, frames)

    @staticmethod
    def _parse_pane_frames(data) -> dict:
        """{pane index: frame} saved per pane (files from now on); {} for
        older files, which only carry the frame a guide was drawn on."""
        out = {}
        for pd in (data.get("panes") or []) if isinstance(data, dict) else []:
            try:
                if pd.get("frame") is not None:
                    out[int(pd["index"])] = int(pd["frame"])
            except (TypeError, ValueError, KeyError, AttributeError):
                continue
        return out

    # ---------------------------------------- .multireg.json v2 (sources)
    def _pane_kind(self, p) -> str:
        if p._guide_spec is not None or p.link_ct is not None:
            return "ct_long"
        if p._stack is not None:
            return "ct_short"
        return "series"

    def _pane_record(self, p) -> dict:
        """Everything needed to rebuild pane *p* (user 2026-12-10): the source
        series (UID, plane, files) or the CT image itself, its play-order
        (reverse at load + the 逆順 button), rotation, zoom / pan, W/L."""
        cv = p.canvas
        cw, ch = max(1, cv.width()), max(1, cv.height())
        kind = self._pane_kind(p)
        rec = {
            "index": p.index, "kind": kind, "ivus": bool(p.is_ivus),
            "label": (p.series.label if p.series is not None
                      else p.title.text()),
            "title": p.title.text(),
            "frame": int(p.cur),
            "cell": list(self._grid_pos[p.index])
            if p.index < len(getattr(self, "_grid_pos", []) or []) else None,
            "rotation": float(cv.free_rotation()),
            "win_rev": bool(p._reversed),
            "window": float(p.window), "level": float(p.level),
            "zoom": float(getattr(cv, "_zoom", 1.0)),
            "pan": [float(cv._pan[0]) / cw, float(cv._pan[1]) / ch]
            if hasattr(cv, "_pan") else [0.0, 0.0],
        }
        if kind == "series" and p.series is not None:
            rec.update({
                "series_uid": p.series.series_uid,
                "plane": int(p._plane_index),
                "load_rev": bool(p._load_rev),
                "files": [os.path.abspath(f)
                          for f in (getattr(p.series, "files", None) or [])],
            })
        elif kind == "ct_short":
            st = p._stack[::-1] if p._reversed else p._stack
            rec.update({"stack": _pack_arr(st), "base_rev": bool(p._base_rev),
                        "ct_source": p._ct_source,
                        "color": bool(p.is_color),
                        "spacing_mm": p.canvas.spacing_mm,
                        "link_id": (str(p._link_id) if p._link_id is not None
                                    else None)})
        elif kind == "ct_long":
            g = p._guide_spec or {}
            rec.update({"image": _pack_arr(g.get("image", p._stack[0])),
                        "curve": [[float(x), float(y)]
                                  for x, y in g.get("curve", [])],
                        "color": bool(p.is_color),
                        "spacing_mm": p.canvas.spacing_mm,
                        "link_id": (str(p._link_id) if p._link_id is not None
                                    else None)})
        return rec

    @staticmethod
    def has_sources(data) -> bool:
        """A .multireg.json that records its source images (from v2 on)."""
        return (isinstance(data, dict)
                and any(isinstance(pd, dict) and pd.get("kind")
                        for pd in data.get("panes") or []))

    @staticmethod
    def saved_series_needs(data) -> list:
        """[(series_uid, plane, files, label)] of a v2 file's series panes."""
        out = []
        for pd in data.get("panes") or []:
            if pd.get("kind") == "series" and pd.get("series_uid"):
                out.append((str(pd["series_uid"]), int(pd.get("plane", 0)),
                            list(pd.get("files") or []),
                            str(pd.get("label", ""))))
        return out

    @staticmethod
    def specs_from_saved(data, lookup):
        """(specs, cells, saved_indices, missing_labels) to open a CoregWindow
        from a v2 file. *lookup(uid, plane)* → Series or None. A pane whose
        series is not found is left out (and listed)."""
        specs, cells, idx, missing = [], [], [], []
        for pd in data.get("panes") or []:
            kind = pd.get("kind")
            frame = int(pd.get("frame", 0))
            try:
                if kind == "series":
                    se = lookup(str(pd.get("series_uid", "")),
                                int(pd.get("plane", 0)))
                    if se is None:
                        missing.append(str(pd.get("label", "")))
                        continue
                    spec = (se, int(pd.get("plane", 0)), frame,
                            float(pd.get("rotation", 0.0)),
                            bool(pd.get("load_rev", False)))
                elif kind == "ct_short":
                    spec = {"frames": _unpack_arr(pd["stack"]),
                            "window": pd.get("window"),
                            "level": pd.get("level"),
                            "spacing_mm": pd.get("spacing_mm"),
                            "rotation": pd.get("rotation", 0.0),
                            "start": frame,
                            "label": pd.get("title") or "CT short-axis",
                            "reversed": bool(pd.get("base_rev", False)),
                            "color": bool(pd.get("color", False)),
                            "link_id": pd.get("link_id"),
                            "ct_source": pd.get("ct_source")}
                elif kind == "ct_long":
                    spec = {"kind": "ct_guide",
                            "image": _unpack_arr(pd["image"]),
                            "curve": pd.get("curve") or [],
                            "color": bool(pd.get("color", False)),
                            "window": pd.get("window"),
                            "level": pd.get("level"),
                            "spacing_mm": pd.get("spacing_mm"),
                            "link_id": pd.get("link_id"),
                            "label": pd.get("title") or "CT long-axis"}
                else:
                    continue
            except (KeyError, ValueError, TypeError, zlib.error):
                missing.append(str(pd.get("label", "") or kind))
                continue
            specs.append(spec)
            c = pd.get("cell")
            cells.append(tuple(c) if isinstance(c, (list, tuple))
                         and len(c) == 2 else None)
            idx.append(int(pd.get("index", len(idx))))
        if any(c is None for c in cells):
            cells = None
        return specs, cells, idx, missing

    def _match_saved_panes(self, data) -> dict:
        """{saved pane index: current pane index}, matched by WHAT the pane
        shows (series UID + plane; CT short / long axis in order) — never by
        position, so a re-arranged window still gets every point right."""
        used, out = set(), {}

        def ident(p):
            k = self._pane_kind(p)
            if k == "series" and p.series is not None:
                return ("series", p.series.series_uid, int(p._plane_index))
            return (k,)

        cur = [(p.index, ident(p)) for p in self.panes]
        for pd in data.get("panes") or []:
            k = pd.get("kind")
            if k == "series":
                want = ("series", str(pd.get("series_uid", "")),
                        int(pd.get("plane", 0)))
            else:
                want = (k,)
            hit = None
            for i, idn in cur:
                if i in used:
                    continue
                if idn == want:
                    hit = i
                    break
            if hit is None and k == "series":         # '#'-split UID variants
                for i, idn in cur:
                    if (i not in used and idn[0] == "series"
                            and _uid_base(idn[1]) == _uid_base(want[1])
                            and idn[2] == want[2]):
                        hit = i
                        break
            if hit is not None:
                used.add(hit)
                out[int(pd.get("index", -1))] = hit
        return out

    def _eff_rev(self, p) -> bool:
        """Is pane *p* shown in the reverse of its source order?"""
        base = p._base_rev if p._stack is not None and p.series is None \
            else p._load_rev
        return bool(base) != bool(p._reversed)

    def _remap_saved(self, data, mapping):
        """(landmarks, guides, frames) of a v2 file re-keyed to the current
        panes via *mapping*; a frame saved on a pane shown in the other
        play-order than now is mirrored, so it marks the same section."""
        recs = {int(pd.get("index", -1)): pd for pd in data.get("panes") or []}

        def flip_needed(si, ci):
            pd, p = recs.get(si), self.panes[ci]
            if pd is None or p.total <= 1:
                return False
            if pd.get("kind") == "ct_short":
                saved = bool(pd.get("base_rev")) != bool(pd.get("win_rev"))
            else:
                saved = bool(pd.get("load_rev")) != bool(pd.get("win_rev"))
            return saved != self._eff_rev(p)

        def fr(si, ci, f):
            f = int(f)
            return (self.panes[ci].total - 1 - f) if flip_needed(si, ci) else f

        lms_in, guides_in = self._parse_coreg_json(data)
        lms = []
        for lm in lms_in or []:
            frames = {mapping[k]: fr(k, mapping[k], v)
                      for k, v in lm["frames"].items() if k in mapping}
            rots = {mapping[k]: v for k, v in lm["rots"].items()
                    if k in mapping}
            fracs = {mapping[k]: v for k, v in lm["fracs"].items()
                     if k in mapping}
            if frames or fracs:
                lms.append({"frames": frames, "rots": rots, "fracs": fracs,
                            "name": lm.get("name", "")})
        guides = {mapping[k]: g for k, g in (guides_in or {}).items()
                  if k in mapping}
        frames = {mapping[k]: v for k, v in
                  self._parse_pane_frames(data).items() if k in mapping}
        return lms, guides, frames

    def restore_saved(self, data, saved_indices) -> None:
        """After opening from a dropped v2 .multireg.json: each pane's 逆順,
        W/L, zoom / pan and rotation as saved, the master, the ⇄ flip, then
        the MultiReg points / guides / frames."""
        recs = {int(pd.get("index", -1)): pd for pd in data.get("panes") or []}
        if isinstance(data.get("main_screen"), dict):
            self._main_screen = data["main_screen"]      # kept on a re-save
        mapping = {si: ci for ci, si in enumerate(saved_indices)
                   if ci < len(self.panes)}
        for si, ci in mapping.items():
            pd, p = recs.get(si), self.panes[ci]
            if pd is None:
                continue
            if bool(pd.get("win_rev")) and not p._reversed and p.total > 1:
                p._toggle_reverse()            # (no points yet: nothing mirrored)
            try:
                if pd.get("window") is not None and not p.is_color:
                    p.window = float(pd["window"])
                    p.level = float(pd.get("level", p.level))
            except (TypeError, ValueError):
                pass
            p.show_frame(int(pd.get("frame", p.cur)))
            if pd.get("rotation") is not None:     # (the angio's too)
                p.canvas.set_free_rotation(float(pd["rotation"]))
        master = data.get("master")
        if isinstance(master, int) and master in mapping:
            self.panes[mapping[master]].master_radio.setChecked(True)
        if data.get("global_flip") is not None:
            self._global_flip_btn.setChecked(bool(data.get("global_flip")))
        lms, guides, frames = self._remap_saved(data, mapping)
        self._apply_loaded(lms, guides, frames)
        # zoom / pan need the laid-out canvas size → once it is shown
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._restore_views(recs, mapping))

    def _restore_views(self, recs, mapping) -> None:
        for si, ci in mapping.items():
            pd = recs.get(si)
            if pd is None or ci >= len(self.panes):
                continue
            cv = self.panes[ci].canvas
            try:
                z = float(pd.get("zoom", 1.0))
                pan = pd.get("pan") or [0.0, 0.0]
                if abs(z - 1.0) > 1e-6 or any(abs(float(v)) > 1e-9 for v in pan):
                    cv._zoom = max(0.25, min(8.0, z))
                    cv._pan = [float(pan[0]) * max(1, cv.width()),
                               float(pan[1]) * max(1, cv.height())]
                    if hasattr(cv, "_clamp_pan"):
                        cv._clamp_pan()
                    cv.update()
            except (TypeError, ValueError):
                continue

    def _parse_coreg_json(self, data):
        """(landmarks, guides) from a native file, with int-keyed maps —
        or (None, None) if the file is not a MultiReg file."""
        # Accept the current format and the pre-rename "MDV-CoReg" files.
        if (not isinstance(data, dict)
                or data.get("format") not in ("MDV-MultiReg", "MDV-CoSync",
                                               "MDV-CoReg")):
            return None, None
        lms = []
        for lm in data.get("landmarks", []):
            lms.append({
                "frames": {int(k): int(v) for k, v in lm.get("frames", {}).items()},
                "rots": {int(k): float(v) for k, v in lm.get("rots", {}).items()},
                "fracs": {int(k): float(v) for k, v in lm.get("fracs", {}).items()},
                "name": str(lm.get("name", "")),
            })
        guides = {}
        for k, g in data.get("guides", {}).items():
            verts = [tuple(v) for v in g.get("vertices", [])]
            if verts:
                guides[int(k)] = {"vertices": verts, "frame": g.get("frame")}
        return lms, guides

    def _parse_multisync_txt(self, text: str):
        """Import a MultiSync '# MultiSync settings v1' .txt: each SyncPoint's
        per-slot frame/rotation becomes an IVUS-only MultiReg landmark. Slot k
        maps to the k-th IVUS pane on screen (best effort; no XA fracs)."""
        ivus_panes = [p.index for p in self.panes if p.is_ivus]
        lms = []
        in_pts = False
        for raw in text.splitlines():
            line = raw.rstrip("\n")
            if line.startswith("[SyncPoints]"):
                in_pts = True
                continue
            if line.startswith("[") and line != "[SyncPoints]":
                in_pts = False
            if not in_pts or not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            name = cols[0].strip()
            rest = cols[1:]
            half = len(rest) // 2
            frames_raw, rots_raw = rest[:half], rest[half:]
            frames, rots = {}, {}
            for slot, fv in enumerate(frames_raw):
                if slot >= len(ivus_panes) or fv.strip() in ("", "-"):
                    continue
                pi = ivus_panes[slot]
                try:
                    frames[pi] = int(float(fv))
                    if slot < len(rots_raw):
                        rots[pi] = float(rots_raw[slot])
                except ValueError:
                    continue
            if frames:
                lms.append({"frames": frames, "rots": rots,
                            "fracs": {}, "name": name[:8]})
        return lms

    def _apply_loaded(self, landmarks, guides, frames=None) -> None:
        """Replace the current MultiReg points + guides with loaded ones and
        redraw. Guide curves are re-derived from vertices here. Each ANGIO
        pane goes to its saved frame: the frame its guide was drawn on, else
        the pane frame stored in the file (*frames*)."""
        self._undo_push()                        # a load can be undone too
        self._landmarks = landmarks
        self._selected_lm = -1
        self._renaming = -1
        # Guides: keep only those whose pane still exists and is an angio pane.
        valid = {p.index for p in self.panes if self._is_manual_angio(p)}
        for i in list(self._guides):
            if i in valid:
                self._clear_guide(i, undo=False)     # (one step: the load)
        for i, g in (guides or {}).items():
            if i not in valid:
                continue
            verts = [tuple(v) for v in g["vertices"]]
            curve = coreg.smooth_curve(verts)
            self._guides[i] = {"vertices": verts, "curve": curve,
                               "frame": g.get("frame")}
            self.panes[i].canvas.set_coreg_guide(verts, curve)
        for pane in self.panes:
            if pane.is_ivus or pane.index not in valid:
                continue
            g = (guides or {}).get(pane.index) or {}
            f = g.get("frame")
            if f is None:
                f = (frames or {}).get(pane.index)
            if f is not None and pane.total > 0:
                try:
                    pane.show_frame(int(f))
                except (TypeError, ValueError):
                    pass
        self._refresh_list()
        self._drive_markers()
        # Show the TOP MultiReg point at once, so it is obvious the
        # registration came back (not the panes' arbitrary frames).
        # Only the view jumps — the point is NOT left selected (blue), so the
        # next "Add" still makes a new point instead of editing this one.
        if self._landmarks:
            self._goto_landmark(0)
            self._selected_lm = -1
            self._refresh_list()
        self._status.setText(
            t("Loaded {n} MultiReg point(s).", n=len(self._landmarks)))

    # ------------------------------------------------- MP4 export
    @staticmethod
    def _qimage_to_rgb(img: QImage) -> np.ndarray:
        """QImage → owned contiguous (H, W, 3) uint8 RGB (a real copy, not a
        view — see the MultiSync note: a view aliases freed pixel memory)."""
        img = img.convertToFormat(QImage.Format.Format_RGB888)
        w, h = img.width(), img.height()
        bpl = img.bytesPerLine()
        ptr = img.constBits()
        ptr.setsize(h * bpl)
        arr = np.frombuffer(ptr, np.uint8).reshape(h, bpl)
        return np.array(arr[:, :w * 3].reshape(h, w, 3))

    @staticmethod
    def _layout_cells(cells, n: int) -> list:
        """Grid (row, col) per pane: the cells the panes had on the main screen
        (empty rows / columns squeezed out), so MultiReg keeps that layout; the
        plain reading-order grid when there are none or two share a cell (a
        biplane shown as Bi)."""
        ok = (cells is not None and len(cells) == n and n > 0
              and len(set(map(tuple, cells))) == n)
        if ok:
            rows = sorted({int(r) for r, _c in cells})
            cols = sorted({int(c) for _r, c in cells})
            return [(rows.index(int(r)), cols.index(int(c))) for r, c in cells]
        nc = _grid_dims(n)
        return [divmod(i, nc) for i in range(n)]

    #: ui_state key — the last MP4 text-overlay choice (title / frame).
    _MP4_TEXT_KEY = "multireg_mp4_text"
    #: x264 speed preset for the MultiReg MP4 (CRF mode).
    _MP4_PRESET = "veryfast"

    #: MP4 text: the size as a share of the old one (user 2026-12-23: 75-80 %)
    _MP4_TEXT_SCALE = 0.624         # 0.78 × 0.8 (user 2026-12-23, again)
    #: the MP4 text colour: a light grey, less loud than white (2026-12-23)
    _MP4_TEXT_COLOR = "#c4c4c4"
    #: MP4 text placement choices (the dialog's values)
    _MP4_TEXT_MODES = ("none", "overlay", "outside")

    @staticmethod
    def _mp4_text_mode(v) -> str:
        """'none' / 'overlay' / 'outside' from a dialog value or an old
        saved bool (True = shown → 'overlay', user 2026-12-23)."""
        if v is True:
            return "overlay"
        return v if v in ("overlay", "outside") else "none"

    @staticmethod
    def _mp4_cell(panes, cols: int, max_w: int = 3840) -> int:
        """The MP4 cell width: the widest canvas in DEVICE pixels, so each
        tile is the canvas 1 : 1 as it is on the monitor (user 2026-12-23:
        the old ≤ 1024 px logical cell resampled the IVUS — its speckle
        came out soft); smaller only when the video would pass *max_w*
        (gutters = cell / 4). Even (yuv420p)."""
        big = 0
        for p in panes:
            c = p.canvas
            try:
                dpr = float(c.devicePixelRatioF())
            except Exception:                            # noqa: BLE001
                dpr = 1.0
            big = max(big, int(round(c.width() * dpr)))
        cell = big or 512
        n = max(1, int(cols))
        if n * cell + (n - 1) * (((cell // 12) & ~1) * 3) > max_w:
            cell = int(max_w / (n + (n - 1) * 0.25))
        cell = max(64, cell)
        return cell - cell % 2

    def _compose_coreg_frame(self, cell: int, cols: int, title=False,
                             frame_info=False, angle_info=False) -> np.ndarray:
        """Grab every pane's canvas — the image area EXACTLY as it is seen on
        the monitor (zoom / pan / rotation, guide, moving marker; user
        2026-12-10: a zoomed CT came out small when only its image rect was
        cut out) — and tile them into a cols-wide grid. Each cell is *cell* px
        wide with the canvases' on-screen aspect, so a wide pane stays wide.
        The pane controls (master / reverse / Zoom / WL / slider) and the side
        panel are not part of it. *title* (the pane title: modality / side /
        series name), *frame_info* (the "F n / N" label, left below the
        image) and *angle_info* (its display angle, right below it — user
        2026-12-25): 'outside' (or
        True) = a text band above / below the image, 'overlay' = on the
        image (top-left / bottom-left, outlined; the image keeps the whole
        cell — user 2026-12-23), 'none' / False = not shown. A canvas the
        cell's size (±1 %) is drawn 1 : 1 — never resampled."""
        tmode = ("outside" if title is True
                 else CoregWindow._mp4_text_mode(title))
        fmode = ("outside" if frame_info is True
                 else CoregWindow._mp4_text_mode(frame_info))
        amode = ("outside" if angle_info is True
                 else CoregWindow._mp4_text_mode(angle_info))
        pos = getattr(self, "_grid_pos", None)
        if not pos or len(pos) != len(self.panes):
            pos = [divmod(k, cols) for k in range(len(self.panes))]
        cols = max(c for _r, c in pos) + 1 if pos else cols
        rows = max(r for r, _c in pos) + 1 if pos else 1
        # Black gutters between cells so the tiles don't run together. The
        # horizontal (column) gutter is 3× the vertical one — the left/right
        # halves read as clearly separated. Kept even for yuv420p.
        gap_y = (cell // 12) & ~1
        gap_x = (gap_y * 3) & ~1
        # text band height (even): 78 % of the old max(18, cell / 22)
        band = int(round(max(18, cell // 22)
                         * CoregWindow._MP4_TEXT_SCALE)) & ~1
        top = band if tmode == "outside" else 0
        bot = band if "outside" in (fmode, amode) else 0
        # image height of a cell: the canvases' on-screen aspect (median —
        # the grid's panes share a size), even for yuv420p
        asp = sorted(p.canvas.height() / p.canvas.width()
                     for p in self.panes
                     if p.canvas.width() > 0 and p.canvas.height() > 0)
        a = asp[len(asp) // 2] if asp else 1.0
        cell_ih = max(2, int(round(cell * a)) & ~1)
        cell_h = top + cell_ih + bot
        W = cols * cell + (cols - 1) * gap_x
        H = rows * cell_h + (rows - 1) * gap_y
        img = QImage(W, H, QImage.Format.Format_RGB888)
        img.fill(QColor("#000000"))
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        try:
            for k, pane in enumerate(self.panes):
                canvas = pane.canvas
                # the whole canvas as seen (no crop to the image rect)
                qimg = canvas.grab().toImage()
                w, h = qimg.width(), qimg.height()
                if w <= 0 or h <= 0:
                    continue
                qimg.setDevicePixelRatio(1.0)    # its pixels, as they are
                r, c = pos[k]
                tx, ty0 = c * (cell + gap_x), r * (cell_h + gap_y)
                ty = ty0 + top
                if top or bot:
                    self._draw_band_text(p, tx, ty0, cell, top,
                                         pane.title.text() if top else "")
                    self._draw_band_text(
                        p, tx, ty + cell_ih, cell, bot,
                        pane.lbl.text() if fmode == "outside" else "")
                    self._draw_band_text(
                        p, tx, ty + cell_ih, cell, bot,
                        pane.ang_lbl.text() if amode == "outside" else "",
                        right=True)
                scale = min(cell / w, cell_ih / h)
                p.save()
                p.setClipRect(tx, ty, cell, cell_ih)
                if 0.99 <= scale <= 1.01:
                    # the canvas' own pixels (a pixel or two cropped at most)
                    p.drawImage(int(tx + (cell - w) // 2),
                                int(ty + (cell_ih - h) // 2), qimg)
                else:
                    dw, dh = w * scale, h * scale
                    p.drawImage(
                        QRectF(tx + (cell - dw) / 2.0,
                               ty + (cell_ih - dh) / 2.0, dw, dh), qimg)
                p.restore()
                # on the image (overlay): the band's text size, outlined
                if tmode == "overlay":
                    self._draw_band_text(p, tx, ty, cell, band,
                                         pane.title.text(), outline=True)
                if fmode == "overlay":
                    self._draw_band_text(p, tx, ty + cell_ih - band, cell,
                                         band, pane.lbl.text(), outline=True)
                if amode == "overlay":
                    self._draw_band_text(p, tx, ty + cell_ih - band, cell,
                                         band, pane.ang_lbl.text(),
                                         outline=True, right=True)
        finally:
            p.end()
        return self._qimage_to_rgb(img)

    @staticmethod
    def _draw_band_text(p: QPainter, x: int, y: int, w: int, h: int,
                        text: str, outline: bool = False,
                        right: bool = False) -> None:
        """Light-grey text (_MP4_TEXT_COLOR), left-aligned (*right*: right-
        aligned) and elided, in an (x, y, w, h) band.
        *outline*: a dark rim round each letter (text ON the image — readable
        on a bright angio too)."""
        if h <= 0 or not text or text == "—":
            return
        from PyQt6.QtCore import QRect
        from PyQt6.QtGui import QFont, QFontMetrics
        p.save()
        f = QFont(p.font())
        f.setPixelSize(max(8, int(h * 0.72)))
        p.setFont(f)
        r = QRect(int(x) + 4, int(y), max(0, int(w) - 8), int(h))
        flags = int((Qt.AlignmentFlag.AlignRight if right
                     else Qt.AlignmentFlag.AlignLeft)
                    | Qt.AlignmentFlag.AlignVCenter)
        s = QFontMetrics(f).elidedText(text, Qt.TextElideMode.ElideRight,
                                       r.width())
        if outline:
            p.setPen(QColor(0, 0, 0, 150))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (1, 1), (-1, 1), (1, -1)):
                p.drawText(r.translated(dx, dy), flags, s)
        p.setPen(QColor(CoregWindow._MP4_TEXT_COLOR))
        p.drawText(r, flags, s)
        p.restore()

    def _export_mp4(self) -> None:
        """Scrub the master IVUS from its first to last frame; each frame drives
        the follower IVUS + the angio markers (the live co-registration), and
        the composite of every pane is streamed to an MP4."""
        if self._placing:
            return
        if self._active_ivus < 0:
            QMessageBox.information(
                self, "MultiReg", t("Select a master IVUS first."))
            return
        master = self.panes[self._active_ivus]
        if not master.is_ivus or master.total < 1:
            QMessageBox.information(
                self, "MultiReg", t("The master IVUS has no frames."))
            return

        from multi_dicomviewer.core import settings as _settings
        from multi_dicomviewer.ui.export_dialog import ExportDialog
        last = _settings.load_ui_state(self._MP4_TEXT_KEY, {}) or {}
        if not isinstance(last, dict):
            last = {}
        # each text: not shown / on the image (default) / outside it (user
        # 2026-12-23); an old saved True = shown → on the image
        opts = [("none", t("表示しない")),
                ("overlay", t("画像に重ねる")),
                ("outside", t("画像の外"))]
        # the frame rate: the master's own (user 2026-12-23: every master
        # frame is one video frame, so this plays it in real time)
        m_fps = float(getattr(master, "fps", 0.0) or 0.0)
        dlg_cfg = ExportDialog(
            "mp4", 1, default_fps=(m_fps if m_fps > 0 else 15.0),
            default_bitrate=40, default_crf=10,
            show_filename_fields=False,
            title_override=t("Export MultiReg MP4"),
            extra_choices=[
                ("title", t("Source info above each image (series name)"),
                 opts, self._mp4_text_mode(last.get("title", False))),
                ("frame", t("Frame info left below each image"),
                 opts, self._mp4_text_mode(last.get("frame", False))),
                ("angle", t("Angle info right below each image"),
                 opts, self._mp4_text_mode(last.get("angle", False))),
            ],
            extra_title=t("Text in the video (none = images only)"),
            parent=self)
        if dlg_cfg.exec() != dlg_cfg.DialogCode.Accepted:
            return
        cfg = dlg_cfg.result_settings()
        text_opts = {k: self._mp4_text_mode(v)
                     for k, v in dlg_cfg.extra_chosen().items()}
        _settings.save_ui_state(self._MP4_TEXT_KEY, {
            "title": text_opts.get("title", "none"),
            "frame": text_opts.get("frame", "none"),
            "angle": text_opts.get("angle", "none")})

        path, _ = QFileDialog.getSaveFileName(
            self, t("Export MultiReg MP4"), self._default_dir(),
            t("MP4 video (*.mp4)"))
        if not path:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"
        self._remember_dir(path)

        cols = _grid_dims(len(self.panes))
        pos = getattr(self, "_grid_pos", None)
        if pos and len(pos) == len(self.panes):
            cols = max(c for _r, c in pos) + 1
        # Cell WIDTH = the widest pane canvas in device pixels (1 : 1 with the
        # monitor, user 2026-12-23), even; its height follows the canvases'
        # on-screen aspect.
        cell = self._mp4_cell(self.panes, cols)

        # the part between the two ▼ on Long-Axis Sync (user 2026-12-25), or
        # every master frame when they sit at the bar's ends
        part = self._mp4_part()
        steps = (list(range(int(math.ceil(part[0])),
                            int(math.floor(part[1])) + 1))
                 if part is not None else list(range(master.total)))
        if not steps:
            steps = [int(round(part[0]))] if part is not None else [0]
        total = len(steps)
        prog = QProgressDialog(
            t("Exporting MultiReg MP4…"), t("Cancel"), 0, total, self)
        prog.setWindowModality(Qt.WindowModality.ApplicationModal)
        prog.setMinimumDuration(0)

        from multi_dicomviewer.core import export as exporter
        try:
            # Speed: x264 "veryfast" — about 2× faster than "medium" at the
            # same CRF, with about the same file size on these composites.
            stream = exporter.open_mp4_stream(
                path, fps=cfg.fps, bitrate_mbps=cfg.bitrate_mbps, crf=cfg.crf,
                preset=self._MP4_PRESET)
        except Exception as e:      # noqa: BLE001
            prog.close()
            QMessageBox.critical(
                self, t("Export MultiReg MP4"),
                t("Encoding failed:\n{e}", e=e))
            return

        saved = master.cur
        written, cancelled = 0, False
        try:
            for k, f in enumerate(steps):
                if prog.wasCanceled():
                    cancelled = True
                    break
                if part is None:
                    master.show_frame(f)
                    self._on_ivus_scrub(master.index)   # followers + markers
                else:
                    self._drive_global(f)       # as the Long-Axis Sync bar
                frame = self._compose_coreg_frame(
                    cell, cols, title=text_opts.get("title", "none"),
                    frame_info=text_opts.get("frame", "none"),
                    angle_info=text_opts.get("angle", "none"))
                stream.add(frame)
                written += 1
                if k % 8 == 0:
                    prog.setValue(k)
                    QApplication.processEvents()
        except Exception as e:      # noqa: BLE001
            stream.abort()
            prog.close()
            self._restore_master(master, saved)
            QMessageBox.critical(
                self, t("Export MultiReg MP4"),
                t("Encoding failed:\n{e}", e=e))
            return
        prog.close()
        self._restore_master(master, saved)

        if cancelled or written == 0:
            stream.abort()
            return
        try:
            stream.close()
        except Exception as e:      # noqa: BLE001
            QMessageBox.critical(
                self, t("Export MultiReg MP4"),
                t("Encoding failed:\n{e}", e=e))
            return
        self._status.setText(
            t("Exported {n} frame(s) to MP4.", n=written))

    def _restore_master(self, master, frame: int) -> None:
        master.show_frame(frame)
        self._on_ivus_scrub(master.index)

    def _on_ivus_grab(self) -> None:
        # User grabbed an IVUS seekbar (not during placement) → they are
        # positioning for a NEW point, so drop the modify selection.
        if self._placing:
            return
        if self._selected_lm != -1:
            self._selected_lm = -1
            self._refresh_list()

    def _update_coreg_controls_enabled(self) -> None:
        """Trace and MultiReg-point editing are mutually exclusive: while a
        guide trace is active the MultiReg-point controls are disabled. During
        placement the mode (確定) button stays enabled; sort / clear are
        hidden then, and the landmark rows are left enabled but their clicks
        are ignored (see _goto_landmark)."""
        tracing = self._tracing >= 0
        self._add_btn.setEnabled(not tracing)
        for b in (self._sort_btn, self._clear_all_btn):
            b.setEnabled(not tracing and not self._placing)
        self._lm_host.setEnabled(not tracing)

    # ------------------------------------------------- driving
    def _set_active_ivus(self, pane_idx: int) -> None:
        self._active_ivus = pane_idx
        self._drive_markers()
        self._refresh_global_seek()      # master changed → re-range on its axis

    def _on_pane_reversed(self, pane) -> None:
        """A pane flipped its play-order (its stored MultiReg-point frames were
        already mirrored): refresh the point list's frame labels, re-range the
        global seek (its axis may have flipped if it's the master), then re-apply
        the rotation 按分 and re-drive the markers so everything stays in step."""
        self._refresh_list()
        self._refresh_global_seek()
        for p in self.panes:
            self._apply_rotation(p)
        self._drive_markers()

    def _on_ivus_scrub(self, pane_idx: int) -> None:
        """Scrubbing the MASTER IVUS moves the others in lockstep (once ≥2
        MultiReg points exist) via the frames they share on the landmarks, then
        drives the angio markers. A non-master IVUS scrubs independently —
        it moves only itself and does not touch the markers."""
        if self._placing or self._syncing:
            return
        # Every scrubbed IVUS (master or not) updates its own 按分 rotation.
        self._apply_rotation(self.panes[pane_idx])
        if pane_idx != self._active_ivus:
            self._drive_linked()
            return
        self._syncing = True
        try:
            self._sync_ivus_from(pane_idx)
        finally:
            self._syncing = False
        for p in self.panes:
            self._apply_rotation(p)
        self._drive_markers()
        self._reflect_global()           # keep the global handle in step

    def _apply_rotation(self, pane) -> None:
        """Set *pane*'s IVUS display rotation to the angle interpolated from
        the MultiReg landmarks at its current frame (按分). No-op when no
        rotation has been recorded (leaves the user's manual rotation)."""
        if not pane.is_ivus:
            return
        pairs = [(lm["frames"][pane.index], lm["rots"][pane.index])
                 for lm in self._landmarks
                 if pane.index in lm.get("frames", {})
                 and pane.index in lm.get("rots", {})]
        ang = coreg.map_rotation(pairs, pane.cur)
        if ang is not None:
            pane.canvas.set_free_rotation(ang)

    def _sync_ivus_from(self, src_idx: int) -> None:
        src = self.panes[src_idx]
        if not src.is_ivus:
            return
        for q in self.panes:
            if q is src or not q.is_ivus:
                continue
            pairs = [(lm["frames"][src_idx], lm["frames"][q.index])
                     for lm in self._landmarks
                     if src_idx in lm["frames"] and q.index in lm["frames"]]
            f = coreg.map_between(pairs, src.cur)
            if f is not None:
                q.show_frame(max(0, min(int(round(f)), q.total - 1)))

    def _interp_frac(self, pane_idx: int):
        """The 按分 (interpolated) guide fraction for angio *pane_idx* at the
        active IVUS's current frame, or None (too few anchors). Used to seed
        a new MultiReg point's marker so it starts on the interpolated spot."""
        R = self._active_ivus
        if R < 0:
            return None
        anchors = [(lm["frames"][R], lm["fracs"][pane_idx])
                   for lm in self._landmarks
                   if R in lm["frames"] and pane_idx in lm["fracs"]]
        return coreg.map_frame_to_fraction(anchors, self.panes[R].cur)

    def _drive_markers(self, frame_override=None) -> None:
        """For every angio pane, map the active IVUS's frame to a point on that
        view's guide (from the landmarks common to the pair) and push the
        marker + the anchor foot-points to its canvas.

        *frame_override* lets the global long-axis seekbar drive the marker by
        the UNIFIED position (which can run past the master's own range): the
        fraction extrapolates and clamps to the guide ends, so the marker keeps
        moving over the WHOLE bar instead of freezing where the master clamps."""
        self._drive_linked()
        if self._active_ivus < 0 or self._placing:
            return
        R = self._active_ivus
        fR = self.panes[R].cur if frame_override is None else frame_override
        for pane in self.panes:
            if pane.is_ivus or pane.link_ct is not None:
                continue
            curve = self._guides.get(pane.index, {}).get("curve", [])
            # Anchor foot-points on this guide (for the amber dots).
            feet = [coreg.point_at_fraction(curve, lm["fracs"][pane.index])
                    for lm in self._landmarks
                    if pane.index in lm["fracs"] and curve]
            pane.canvas.set_coreg_anchors([f for f in feet if f is not None])
            anchors = [(lm["frames"][R], lm["fracs"][pane.index])
                       for lm in self._landmarks
                       if R in lm["frames"] and pane.index in lm["fracs"]]
            s = coreg.map_frame_to_fraction(anchors, fR)
            pane.canvas.set_coreg_marker(
                None if (s is None or not curve)
                else coreg.point_at_fraction(curve, s))

    def _is_manual_angio(self, p) -> bool:
        """An angio pane whose guide is traced by hand (not a CT long-axis
        guide that follows its short-axis by geometry)."""
        return (not p.is_ivus) and p.link_ct is None

    def _linked_index(self, gp):
        """Centreline index (= guide curve point) of the CT short-axis section
        that guide pane *gp* belongs to, or None."""
        if gp.link_ct is None or not (0 <= gp.link_ct < len(self.panes)):
            return None
        ct = self.panes[gp.link_ct]
        n = len(self._guides.get(gp.index, {}).get("curve", []))
        if n == 0 or ct.total <= 0:
            return None
        i = max(0, min(int(ct.cur), ct.total - 1))
        if bool(ct._base_rev) != bool(ct._reversed):     # shown distal→prox
            i = ct.total - 1 - i
        return max(0, min(i, n - 1))

    def _drive_linked(self) -> None:
        """CT long-axis guide panes: the marker sits exactly at the section
        their CT short-axis shows (its own centreline point)."""
        for gp in self.panes:
            if gp.link_ct is None:
                continue
            curve = self._guides.get(gp.index, {}).get("curve", [])
            i = self._linked_index(gp)
            gp.canvas.set_coreg_anchors([])
            gp.canvas.set_coreg_marker(
                None if i is None else tuple(curve[i]))

    def _on_anchor_clicked(self, pane_idx: int, idx: int) -> None:
        """Review: clicking this view's idx-th amber anchor jumps the active
        IVUS to that landmark's frame, so the green marker lands on the dot."""
        if self._active_ivus < 0:
            return
        R = self._active_ivus
        lms = [lm for lm in self._landmarks if pane_idx in lm["fracs"]]
        if 0 <= idx < len(lms) and R in lms[idx]["frames"]:
            self.panes[R].slider.setValue(int(lms[idx]["frames"][R]))

    def _on_marker_dragged(self, pane_idx: int, s: float) -> None:
        """Review: dragging the green marker maps the guide fraction back to
        an IVUS frame and scrubs the active IVUS (reverse driving)."""
        gp = self.panes[pane_idx]
        if gp.link_ct is not None and not self._placing:
            # dragging the CT long-axis marker scrolls its short-axis there
            curve = self._guides.get(pane_idx, {}).get("curve", [])
            ct = self.panes[gp.link_ct]
            if len(curve) >= 2 and ct.total > 0:
                cum = np.concatenate([[0.0], np.cumsum(np.hypot(
                    *np.diff(np.asarray(curve, float), axis=0).T))])
                tot = float(cum[-1]) or 1.0
                i = int(np.argmin(np.abs(cum / tot - float(s))))
                if bool(ct._base_rev) != bool(ct._reversed):
                    i = ct.total - 1 - i
                ct.slider.setValue(max(0, min(i, ct.total - 1)))
                self._drive_linked()
            return
        if self._active_ivus < 0 or self._placing:
            return
        R = self._active_ivus
        anchors = [(lm["frames"][R], lm["fracs"][pane_idx])
                   for lm in self._landmarks
                   if R in lm["frames"] and pane_idx in lm["fracs"]]
        f = coreg.map_fraction_to_frame(anchors, s)
        if f is None:
            return
        total = self.panes[R].total
        self.panes[R].slider.setValue(max(0, min(int(round(f)), total - 1)))

    def _apply_style(self, *_a) -> None:
        style = {k: cb.isChecked() for k, cb in self._style_cbs.items()}
        for pane in self.panes:
            if not pane.is_ivus:
                pane.canvas.set_coreg_style(style)
