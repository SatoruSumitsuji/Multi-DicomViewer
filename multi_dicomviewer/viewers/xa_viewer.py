"""XA angiography viewer: multiframe cine + window/level + calibrated tools.

Handles single-plane and biplane acquisitions. Biplane series carry an
in-pane "Plane:" bar (Bi / Lt / Rt) so each pane independently shows both
planes side by side (Bi) or a single plane (Lt = plane 0, Rt = plane 1).
"""
from __future__ import annotations

import math
import time

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import (QColor, QFont, QIcon, QImage, QPainter, QPen, QPixmap,
                         QPolygon, QPolygonF)
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)

from multi_dicomviewer.config import DEFAULT_CINE_FPS
from multi_dicomviewer.core.study_model import Modality
from multi_dicomviewer.i18n import t
from multi_dicomviewer.core import image_quality
from multi_dicomviewer.core import settings
from multi_dicomviewer.core.ecg import ECGTrace, read_ecg
from multi_dicomviewer.core.dicom_io import (
    LoadedSeries,
    XAPlane,
    prefetch_planes,
)
from multi_dicomviewer.core.dicom_tags import overlay_lines
from multi_dicomviewer.core.image_export import export_image_as, safe_basename
from multi_dicomviewer.ui.tag_font import (
    TAG_FONT_PT_DEFAULT, build_tag_font_control,
)
from multi_dicomviewer.ui.viewer_base import AbstractViewer
from multi_dicomviewer.viewers.image_canvas import ImageCanvas

#: Inner-blue-dot blue used on the seek-bar handle (the "中青○" mark). The
#: Play range start/end triangle markers reuse this exact hue so they read
#: as the same control family.
_SEEK_DOT_BLUE = "#1c6fd0"

#: Slider look matching the Windows build: light-grey groove, blue filled
#: (sub-page) track, and a handle that is a white circle with a blue dot in
#: the centre. Applied to the W/L sliders. The inner blue dot here is the
#: SMALL one (radius ratio 0.32) — swapped with the seek bar's, which now
#: carries the LARGE inner dot. Handle pixel size is unchanged (16 px).
_SLIDER_QSS = (
    "QSlider::groove:horizontal {"
    " height:5px; background:#c9c9c9; border-radius:2px; }"
    "QSlider::sub-page:horizontal {"
    " background:#2f7fd1; border-radius:2px; }"
    "QSlider::handle:horizontal {"
    " width:16px; height:16px; margin:-6px 0; border-radius:8px;"
    " border:1px solid #9a9a9a;"
    " background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,"
    " stop:0 #2f7fd1, stop:0.32 #2f7fd1, stop:0.40 #ffffff, stop:1 #ffffff); }"
)

#: Qt's "no maximum" sentinel for clearing a setMaximumHeight/Width.
_QWIDGETSIZE_MAX = 16777215

#: Seek-bar stylesheet — full-size (handle 18 px) vs compact (handle 12 px,
#: used in multi-row layouts so the transport strip is roughly half height).
_SEEK_QSS = (
    "QSlider::groove:horizontal{height:6px;border-radius:3px;"
    "background:#c4c4c4;}"
    "QSlider::handle:horizontal{width:18px;height:18px;"
    "margin:-6px 0;border:1px solid #6a6a6a;border-radius:9px;"
    "background:qradialgradient(cx:0.5,cy:0.5,radius:0.5,"
    "fx:0.5,fy:0.5,stop:0 #1c6fd0,stop:0.55 #1c6fd0,"
    "stop:0.60 #ffffff,stop:1 #ffffff);}"
)
_SEEK_QSS_COMPACT = (
    "QSlider::groove:horizontal{height:4px;border-radius:2px;"
    "background:#c4c4c4;}"
    "QSlider::handle:horizontal{width:12px;height:12px;"
    "margin:-4px 0;border:1px solid #6a6a6a;border-radius:6px;"
    "background:qradialgradient(cx:0.5,cy:0.5,radius:0.5,"
    "fx:0.5,fy:0.5,stop:0 #1c6fd0,stop:0.55 #1c6fd0,"
    "stop:0.60 #ffffff,stop:1 #ffffff);}"
)
#: Grey inner dot for the same handle — used on single-frame series, where
#: there is nothing to play and the Play button is greyed out. A blue dot there
#: looked "active" and was mistaken for a live control, so it is desaturated to
#: match the disabled Play button.
_SEEK_DOT_GREY = "#9a9a9a"
_SEEK_QSS_DISABLED = _SEEK_QSS.replace(_SEEK_DOT_BLUE, _SEEK_DOT_GREY)
_SEEK_QSS_COMPACT_DISABLED = _SEEK_QSS_COMPACT.replace(
    _SEEK_DOT_BLUE, _SEEK_DOT_GREY)


def _magnifier_icon(px: int = 16) -> QIcon:
    """The 🔍 magnifier as an icon with a real greyed-out (black & white, pale)
    disabled look. As button TEXT the colour emoji stays coloured even when the
    button is disabled, so a greyed-out 🔍+ / 🔍− / 🔍⬚ (mouse grid ON) was hard
    to tell from an active one (user 2026-11-22)."""
    sc = 3                                   # render big → crisp on HiDPI
    img = QImage(px * sc, px * sc, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    f = QFont()
    f.setPixelSize(int(px * sc * 0.85))
    p.setFont(f)
    p.drawText(img.rect(), int(Qt.AlignmentFlag.AlignCenter), "🔍")
    p.end()
    gray = img.convertToFormat(QImage.Format.Format_ARGB32)
    for y in range(gray.height()):
        for x in range(gray.width()):
            c = gray.pixelColor(x, y)
            a = c.alpha()
            if a == 0:
                continue
            g = int(0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue())
            g = 150 + g * 80 // 255          # pale grey, like disabled text
            gray.setPixelColor(x, y, QColor(g, g, g, a * 3 // 4))
    icon = QIcon()
    pm = QPixmap.fromImage(img)
    pm.setDevicePixelRatio(sc)
    icon.addPixmap(pm, QIcon.Mode.Normal)
    pg = QPixmap.fromImage(gray)
    pg.setDevicePixelRatio(sc)
    icon.addPixmap(pg, QIcon.Mode.Disabled)
    return icon


class _RangeMarks(QWidget):
    """Interactive strip drawn directly above the cine seek bar carrying two
    draggable down-triangle (▽) markers: the Play range START and END.

    Both triangles are painted in the seek handle's inner-blue
    (:data:`_SEEK_DOT_BLUE`) so they read as part of the same control. The
    strip shares the slider's x / width (they are stacked in one column),
    so the slider's groove geometry maps directly onto this widget's
    coordinates — the same trick MultiSync's mark strip uses.

    Dragging a marker bounds where Play loops and how far the handle can be
    scrubbed; the MP4 export honours the same [start, end] range. The DICOM
    export is unaffected (always full series, by design)."""

    range_changed = pyqtSignal(int, int)   # (start, end), 0-based frame idx
    angle_mark_clicked = pyqtSignal(int)   # click a ▽/▲ → jump to that frame
    angle_mark_delete = pyqtSignal(int)    # right-click ▸ Delete that keyframe
    range_reset = pyqtSignal()             # right-click a range ▽ → full range

    _TRI_HW = 6        # triangle half-width, px
    _TRI_H = 11        # triangle height, px (drawn bottom-anchored on the strip)
    #: Extra clickable height ABOVE the triangle (toward the image). Keeps the
    #: triangle's bottom edge (apex) as the LOWEST grab point so the strip never
    #: reaches down onto the seek handle's blue dot, while giving a little more
    #: room to grab from the image side ("上は画像の下境界まで").
    _GRAB_TOP_PAD = 5
    #: Horizontal grab radius around a triangle's centre: the triangle itself
    #: (±_TRI_HW) plus one triangle-WIDTH (2·_TRI_HW) of margin on each side, so
    #: only a click on/near a triangle grabs it. Clicking elsewhere on the strip
    #: (e.g. over the seek handle's column) no longer snatches the nearest
    #: triangle — that wide reach was the "反応範囲が大きすぎ" complaint.
    _GRAB_HX = 3 * _TRI_HW

    def __init__(self, slider: QSlider, parent=None):
        super().__init__(parent)
        self._slider = slider
        self._start = 0
        self._end = 0
        self._drag: str | None = None      # "start" | "end" | None
        # IVUS angle keyframes: hollow ▽ markers at each keyed frame (▲ ON TOP
        # when the keyframe sits on the first/last frame, where the solid Play-
        # range ▽ already is). Empty for XA (no such feature).
        self._angle_frames: list[int] = []
        self._amin = 0
        self._amax = 0
        self._top_band = 0                 # extra height reserved for ▲ markers
        # Strip = triangle height + a little top grab room (toward the image).
        self.setFixedHeight(self._TRI_H + self._GRAB_TOP_PAD)
        self.setMouseTracking(True)

    def set_bounds(self, start: int, end: int) -> None:
        self._start, self._end = int(start), int(end)
        self.update()

    def set_angle_marks(self, frames, fmin: int, fmax: int) -> None:
        """IVUS angle keyframes to mark. *frames* = keyed frame indices;
        *fmin*/*fmax* = the series' first/last frame (a keyframe on either is
        drawn ON TOP so it clears the solid Play-range triangle there). While
        any keyframe exists the strip grows a top band for the ▲ markers."""
        self._angle_frames = sorted({int(f) for f in frames})
        self._amin, self._amax = int(fmin), int(fmax)
        self._top_band = (self._TRI_H + 3) if self._angle_frames else 0
        self.setFixedHeight(self._top_band + self._TRI_H + self._GRAB_TOP_PAD)
        self.update()

    # -- value <-> pixel mapping (mirrors the slider's own geometry) ----
    def _span_base(self) -> tuple[int, float]:
        sl = self._slider
        opt = QStyleOptionSlider()
        sl.initStyleOption(opt)
        style = sl.style()
        groove = style.subControlRect(
            QStyle.ComplexControl.CC_Slider, opt,
            QStyle.SubControl.SC_SliderGroove, sl,
        )
        handle = style.subControlRect(
            QStyle.ComplexControl.CC_Slider, opt,
            QStyle.SubControl.SC_SliderHandle, sl,
        )
        span = groove.width() - handle.width()
        base = groove.x() + handle.width() / 2.0
        return span, base

    def _value_x(self, value: int) -> float:
        sl = self._slider
        span, base = self._span_base()
        pos = QStyle.sliderPositionFromValue(
            sl.minimum(), sl.maximum(), int(value), span
        )
        return base + pos

    def _x_value(self, x: float) -> int:
        sl = self._slider
        span, base = self._span_base()
        return QStyle.sliderValueFromPosition(
            sl.minimum(), sl.maximum(), int(round(x - base)), span
        )

    def paintEvent(self, _e) -> None:
        sl = self._slider
        if sl.maximum() <= sl.minimum():
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        blue = QColor(_SEEK_DOT_BLUE)
        h = self.height()
        w = self._TRI_HW
        base_y = h - self._TRI_H        # bottom-anchored: apex sits at h-1
        # Solid Play-range ▽ markers.
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(blue)
        for val in (self._start, self._end):
            cx = self._value_x(val)
            p.drawPolygon(QPolygon([
                QPoint(int(round(cx - w)), base_y),
                QPoint(int(round(cx + w)), base_y),
                QPoint(int(round(cx)), h - 1),
            ]))
        # Hollow angle-keyframe markers: ▽ at the bottom for interior frames,
        # ▲ in the top band for a keyframe on the first/last frame (so it clears
        # the solid range triangle sitting there).
        if self._angle_frames:
            p.setPen(QPen(blue, 1.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for f in self._angle_frames:
                cx = self._value_x(f)
                if f in (self._amin, self._amax) and self._top_band:
                    p.drawPolygon(QPolygon([          # ▲ on top
                        QPoint(int(round(cx - w)), self._TRI_H),
                        QPoint(int(round(cx + w)), self._TRI_H),
                        QPoint(int(round(cx)), 0),
                    ]))
                else:
                    p.drawPolygon(QPolygon([          # ▽ at bottom
                        QPoint(int(round(cx - w)), base_y),
                        QPoint(int(round(cx + w)), base_y),
                        QPoint(int(round(cx)), h - 1),
                    ]))

    def resizeEvent(self, _e) -> None:
        self.update()

    def _angle_hit(self, x: float, y: float):
        """Frame of the angle-keyframe marker under (x, y), or None. First/last
        keys live as ▲ in the top band; interior keys as ▽ at the bottom, so the
        y band disambiguates a first/last key from the solid range ▽ beneath."""
        if not self._angle_frames:
            return None
        base_y = self.height() - self._TRI_H
        for f in self._angle_frames:
            if abs(x - self._value_x(f)) > self._TRI_HW + 2:
                continue
            if f in (self._amin, self._amax) and self._top_band:
                if y <= self._TRI_H + 2:            # ▲ on top
                    return f
            elif y >= base_y - 2:                   # ▽ at bottom
                return f
        return None

    def mousePressEvent(self, e) -> None:
        sl = self._slider
        if sl.maximum() <= sl.minimum():
            return
        x = e.position().x()
        # Angle-keyframe markers take priority: left-click jumps to that frame,
        # right-click offers Delete. Only fall through to the Play-range drag
        # when the press isn't on an angle marker.
        f = self._angle_hit(x, e.position().y())
        if f is not None:
            if e.button() == Qt.MouseButton.RightButton:
                menu = QMenu(self)
                act = menu.addAction(t("Delete"))
                if menu.exec(e.globalPosition().toPoint()) is act:
                    self.angle_mark_delete.emit(int(f))
            else:
                self.angle_mark_clicked.emit(int(f))
            return
        ds = abs(x - self._value_x(self._start))
        de = abs(x - self._value_x(self._end))
        if e.button() == Qt.MouseButton.RightButton:
            # Right-click on either range ▽ (user 2026-11-23): both ends jump
            # back to the very first / last frame.
            if min(ds, de) <= self._GRAB_HX:
                self.range_reset.emit()
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        # Only grab when the press is within a triangle's horizontal reach
        # (_GRAB_HX). A click elsewhere on the strip does nothing, so it can no
        # longer drag a far triangle or fight the seek handle below.
        if min(ds, de) > self._GRAB_HX:
            return
        # Grab the nearer triangle. When both ends sit on the same frame
        # (a fresh full range collapses start==end only for 1-frame cines,
        # which hide the strip) bias to whichever side the press is toward.
        if ds <= de:
            self._drag = "start"
        else:
            self._drag = "end"
        self._apply_drag(x)

    def mouseMoveEvent(self, e) -> None:
        if self._drag is not None:
            self._apply_drag(e.position().x())

    def mouseReleaseEvent(self, _e) -> None:
        self._drag = None

    def _apply_drag(self, x: float) -> None:
        sl = self._slider
        v = max(sl.minimum(), min(self._x_value(x), sl.maximum()))
        if self._drag == "start":
            self._start = min(v, self._end)     # start never passes end
        else:
            self._end = max(v, self._start)     # end never passes start
        self.update()
        self.range_changed.emit(self._start, self._end)


class _EcgStrip(QWidget):
    """A physiological ECG strip drawn below the angio image.

    Shows the whole embedded ECG trace (read from the DICOM Waveform
    Sequence or legacy Curve Data) as a green polyline, with a yellow
    cursor that tracks the cine frame. The cursor position is given as a
    0–1 fraction by the viewer, which knows the frame↔time mapping; the
    strip itself just draws. Hidden until the user presses W on a series
    that actually carries an ECG."""

    _PAD = 5

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(78)
        self._label = ""
        self._cursor = 0.0           # 0..1 across the trace
        self._xs: np.ndarray | None = None   # 0..1 sample x positions
        self._ys: np.ndarray | None = None   # 0..1 amplitude (1 = peak)

    def set_trace(self, trace: ECGTrace | None) -> None:
        """Cache a down-sampled, amplitude-normalised polyline for *trace*
        (None blanks the strip)."""
        self._xs = self._ys = None
        self._label = ""
        if trace is not None and trace.n >= 2:
            s = np.asarray(trace.samples, dtype=np.float32)
            lo = float(np.nanmin(s))
            hi = float(np.nanmax(s))
            rng = (hi - lo) if hi > lo else 1.0
            yn = (s - lo) / rng                       # 0..1, 1 = peak
            n = yn.shape[0]
            cap = 3000                                # plenty for any width
            if n > cap:
                idx = np.linspace(0, n - 1, cap).astype(np.int64)
                self._xs = (idx / (n - 1)).astype(np.float32)
                self._ys = yn[idx]
            else:
                self._xs = np.linspace(0.0, 1.0, n, dtype=np.float32)
                self._ys = yn
            self._label = trace.label or "ECG"
        self.update()

    def set_cursor_fraction(self, f: float) -> None:
        f = max(0.0, min(float(f), 1.0))
        if f != self._cursor:
            self._cursor = f
            self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0e1216"))
        w, h = self.width(), self.height()
        if self._xs is None or self._ys is None:
            # No waveform in this series — keep the (ON) strip visible with a
            # clear "No ECG" so the user knows the toggle is still on.
            p.setPen(QColor("#cfe8ff"))
            p.drawText(6, 15, "ECG")
            p.setPen(QColor("#888"))
            p.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter, t("No ECG")
            )
            return
        pad = self._PAD
        top, bot = pad, h - pad
        span = max(1, bot - top)
        # Baseline (mid-line).
        p.setPen(QPen(QColor(70, 110, 85), 1, Qt.PenStyle.DashLine))
        p.drawLine(0, h // 2, w, h // 2)
        # Waveform polyline.
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor("#36e07a"), 1.3))
        xw = max(1, w - 1)
        poly = QPolygonF([
            QPointF(float(x) * xw, bot - float(y) * span)
            for x, y in zip(self._xs, self._ys)
        ])
        p.drawPolyline(poly)
        # Frame cursor.
        cx = int(round(self._cursor * xw))
        p.setPen(QPen(QColor(255, 210, 0, 230), 2))
        p.drawLine(cx, 0, cx, h)
        # Caption.
        p.setPen(QColor("#cfe8ff"))
        p.drawText(6, 15, f"ECG · {self._label}")


class _ClickLabel(QLabel):
    """A QLabel that emits ``clicked`` on a left mouse press. Used for the
    "frame/total" readout so a single click on it resets the Play range to
    the full clip."""

    clicked = pyqtSignal()

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(e)


class _AutoHideLabel(QLabel):
    """A QLabel that collapses (hides) when its text is empty, so an idle
    status line reserves NO height. Used for the bottom readout — otherwise
    an empty label left a one-line gap under the seek bar."""

    def setText(self, text) -> None:
        super().setText(text)
        self.setVisible(bool(text))


class _Prefetcher(QThread):
    """Decodes the remaining cine frames off the UI thread."""

    def __init__(self, planes: list[XAPlane], is_playing, parent=None):
        super().__init__(parent)
        self._planes = planes
        self._is_playing = is_playing      # () -> bool, the cine timer state
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        # Frame-major across planes so a biplane cine (which needs frame i
        # of BOTH planes before it can show i) advances in lockstep instead
        # of freezing at frame 0 until plane 0 is fully decoded.
        prefetch_planes(
            self._planes, lambda: self._stop, self._is_playing
        )


def apply_window(vol_frame: np.ndarray, window: float, level: float) -> np.ndarray:
    lo = level - window / 2.0
    out = (vol_frame - lo) / max(window, 1e-6)
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def _build_wl_lut(vmin, vmax, window, level):
    """uint8 lookup table so per-frame windowing is a single array gather
    (`lut[frame + offset]`) instead of float math every frame — the main
    cine-playback speed-up.

    *vmin*/*vmax* are the inclusive integer value bounds the table must
    cover. They span EVERY plane of the series (see _refresh_wl_lut), so a
    series mixing integer widths — e.g. an 8-bit and a 16-bit copy of the
    same still under one SeriesUID — gets one table wide enough for all of
    them; sizing to a single plane's 8-bit range (256 entries) let a 16-bit
    frame index past the end and crash. Returns (lut, offset) or None when
    the combined range is too wide to table (caller falls back to
    apply_window)."""
    vmin, vmax = int(vmin), int(vmax)
    n = vmax - vmin + 1
    if n <= 0 or n > (1 << 16):             # e.g. int32 / mixed sign — don't table
        return None
    vals = np.arange(vmin, vmax + 1, dtype=np.float64)
    lo = level - window / 2.0
    out = (vals - lo) / max(window, 1e-6)
    lut = (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)
    return lut, -vmin


class XAViewer(AbstractViewer):
    handles_modality = "XA"

    #: emitted by the series-navigation buttons ("first"/"prev"/"next"/"last")
    series_nav = pyqtSignal(str)

    #: emitted when the user clicks "DICOM Tags…" (shell opens the picker)
    tags_requested = pyqtSignal()

    #: emitted when the tag-text-size slider moves (shell broadcasts the new
    #: pt to every viewer so the overlay size stays uniform across modalities)
    overlay_font_changed = pyqtSignal(int)

    #: emitted on every completed measurement (shell logs it per study)
    measurement_added = pyqtSignal(object)

    #: emitted when the user clicks "Measure History"
    history_requested = pyqtSignal()

    #: emitted whenever the displayed frame index changes (slider scrub or
    #: cine playback). MultiSync uses this to mirror the pane's frame into
    #: the matching slot. _suspend_frame_signal guards against echo when
    #: MultiSync drove the change itself.
    frame_changed = pyqtSignal(int)

    #: emitted when the Play range markers move (or on series load), so the
    #: shell can remember per-series [start, end] for the MP4 export.
    #: (series_uid, start, end, total_frames) — all 0-based frame indices.
    play_range_changed = pyqtSignal(str, int, int, int)

    #: image right-click ▸ Export DICOM / MP4 / CSV — asks the shell to run
    #: that export scoped to the clicked image. Args: (fmt, series_uid,
    #: plane_path). plane_path is the clicked biplane plane's own .dcm file
    #: ("" = whole series, e.g. single-plane / IVUS).
    plane_export_requested = pyqtSignal(str, str, str)
    #: right-click ▸ "Open as Intravascular Image" (True) / "Open as Original
    #: Image" (False): the shell re-opens this series in the matching viewer.
    intravascular_requested = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._planes: list[XAPlane] = []
        self._frame = 0
        self._reversed = False    # frame order flipped (distal↔proximal)
        self._loaded_uid = ""     # SeriesInstanceUID of the loaded series
        #: per-series remembered frame index, so navigating between
        #: series and back resumes at the LAST frame the user saw
        #: ("本当に最後に見ていた画像").
        self._frame_by_series: dict[str, int] = {}
        #: per-series Play range [start, end] (0-based frame indices). Bounds
        #: cine looping + handle scrubbing and drives the MP4 export range.
        #: Defaults to the full series; remembered across series switches.
        self._range_by_series: dict[str, tuple[int, int]] = {}
        self._range_start = 0
        self._range_end = 0
        self._active = 0          # plane shown in single layout
        self._want_dual = False   # set by the shell (XA-only + biplane)
        self._window = 1.0
        self._level = 0.5
        #: Manual W/L "override": once the user drags the popup sliders, that
        #: (window, level) is applied to EVERY series/image loaded afterwards
        #: (clamped to each one's range) — the same W/L stays until the popup's
        #: Reset clears it, when each series reverts to its own default. None =
        #: no override (use each series' own default).
        self._wl_override: tuple[float, float] | None = None
        # Load-time W/L baseline — what "Reset" in the W/L popup restores.
        self._window_init = 1.0
        self._level_init = 0.5
        #: Compact (half-height) transport — set by the shell in multi-row
        #: layouts so the Play/seek strip doesn't crowd the smaller panes.
        self._compact = False
        self._is_color = False
        self._wl_lut = None          # (uint8 lut, offset) or None
        self._wl_off = 0
        self._prefetch: _Prefetcher | None = None
        self._header = None                 # metadata of loaded series
        self._tag_keywords: list[str] = []  # overlay selection (shell-owned)
        self._anon = False                  # anonymized display toggle
        # Re-entrancy guard: True while MultiSync (or any other external
        # driver) is pushing a frame in, so the resulting _frame change
        # does NOT echo back via frame_changed.
        self._suspend_frame_signal = False
        #: Wall-clock cine baseline: the perf_counter time and frame index when
        #: the cine timer was last (re)started. _next_frame advances to the
        #: frame real time says we should be on (not strictly +1/tick), so a
        #: late timer tick — macOS starves timers while the mouse moves —
        #: catches up instead of slowing/stalling the cine.
        self._cine_t0 = 0.0
        self._cine_f0 = 0
        #: True while a coalesced seek render is queued (see _seek): a long
        #: pull-back's slider fires many valueChanged per mouse move; we render
        #: once per event-loop pass instead of per step so the handle keeps up.
        self._seek_render_pending = False
        # Persisted image-quality toggles (default all-OFF = current look) plus
        # the fine-grained "Advanced" enhancement params (XA/IVUS only).
        self._dq = settings.load_display_quality()
        self._adv = settings.load_advanced_quality()

        self.canvas = ImageCanvas()    # primary / Front
        self.canvas2 = ImageCanvas()   # Lateral, only in side-by-side
        # Apply the persisted image-quality choices to both canvases. Set the
        # enhance params BEFORE the denoise master so the first build uses them.
        for _c in (self.canvas, self.canvas2):
            _c.set_hq_cine(bool(self._dq.get("xa_hq_cine")))
            _c.set_smooth(bool(self._dq.get("xa_smooth")))
            _c.set_enhance_params(self._adv["denoise"], self._adv["sharpen"],
                                  self._adv["clahe"])
            _c.set_denoise(bool(self._dq.get("xa_denoise")))
        self.canvas2.hide()

        self.title_label = QLabel("—")
        self.title_label.setStyleSheet("color:#ccc; padding:2px 6px;")
        self.readout = _AutoHideLabel("")
        self.readout.setStyleSheet("color:#27e0c0; padding:2px 6px;")
        self.readout.setVisible(False)   # empty → no wasted line under the seek bar

        # cine timer
        self._timer = QTimer(self)
        # Windows' default (coarse) timer coalesces to ~15 ms, so a 20-30
        # fps cine plays unevenly and slower than its rate; precise keeps it.
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._next_frame)
        # Cheap poll that holds Play in a "Buffering..." state until the
        # prefetch has a playback lead, so the GIL-heavy decoding happens
        # while nothing is animating instead of stuttering live playback.
        self._buffer_timer = QTimer(self)
        self._buffer_timer.setInterval(40)
        self._buffer_timer.timeout.connect(self._buffer_poll)
        #: Optional shell callback (viewer) -> bool that vetoes STARTING
        #: playback when too many panes already play at once (set via
        #: set_play_gate). None = no limit.
        self._play_gate = None
        self._fps = DEFAULT_CINE_FPS
        # Cine speed multiplier toggled by D (1.0 = 1×, 2.0 = 2×).
        self._play_speed: float = 1.0
        #: True after a manual Pause/Stop → the next Play RESUMES from the
        #: current frame; False (fresh series / never played) → Play starts
        #: from the Play-range start. CT-2D-style transport semantics.
        self._play_resume = False
        # ECG strip (V key): the trace read from this series' DICOM, the
        # per-frame time step used to drive the cursor, and visibility.
        #: User's ON/OFF choice — PERSISTS across series (Next/Prev) until the
        #: user toggles it. When ON, the strip stays shown on every series; a
        #: series without an ECG shows "No ECG" rather than hiding the strip.
        self._ecg_on: bool = False
        self._ecg_visible: bool = False
        self._ecg_trace: ECGTrace | None = None
        self._ecg_available: bool = False
        self._ecg_frame_time_ms: float = 0.0
        self._ecg_strip = _EcgStrip()
        self._ecg_strip.setVisible(False)

        img_row = QHBoxLayout()
        img_row.setContentsMargins(0, 0, 0, 0)
        img_row.addWidget(self.canvas, 1)
        img_row.addWidget(self.canvas2, 1)
        # Wrap the cross-section row in a QWidget so subclasses (IVUS)
        # can swap it into a QSplitter without touching XAViewer.
        self._canvas_area = QWidget()
        self._canvas_area.setLayout(img_row)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addLayout(self._build_series_nav())
        # Sub-bar with the 4 tool buttons + Clear, placed directly under
        # the series-nav row so it appears one row below the Measure
        # toggle (which now sits next to the Last button — CT-style).
        self._measure_bar = self._build_measure_bar()
        self._measure_bar.setVisible(False)
        layout.addWidget(self._measure_bar)
        layout.addWidget(self.title_label)
        layout.addWidget(self._canvas_area, 1)
        # ECG strip sits directly under the angio image (hidden until V
        # toggles it on, and only on series that carry an ECG waveform).
        layout.addWidget(self._ecg_strip)
        # Below-image bars (Plane / transport / readout) go in a height-cappable
        # scroll container so multi-pane (compact) mode keeps ≥50% for the image
        # — overflow scrolls (see ImageFloorMixin).
        self._below_wrap = QWidget()
        _bc = QVBoxLayout(self._below_wrap)
        _bc.setContentsMargins(0, 0, 0, 0)
        _bc.setSpacing(0)
        _bc.addWidget(self._build_plane_bar())
        # Transport (Play + seek) wrapped in a widget flagged to SURVIVE the
        # shell's "Max Image" (Hide Buttons) so playback stays usable while
        # the rest of the chrome is hidden.
        self._transport_bar = QWidget()
        self._transport_bar.setLayout(self._build_transport())
        self._transport_bar._mdv_keep_on_max = True
        _bc.addWidget(self._transport_bar)
        # W/L is rarely used on XA/IVUS and ate a permanent toolbar row, so it
        # now lives in a small popup opened from the image right-click ▸
        # Change W/L (built here so the sliders exist before load_series).
        self._build_wl_dialog()
        _bc.addWidget(self.readout)
        self._below_scroll = self._make_chrome_scroll(self._below_wrap)
        layout.addWidget(self._below_scroll)
        # Left-align every toolbar button's caption so a too-narrow button shows
        # the START of its label (e.g. "Clear All Result", the tool names) rather
        # than centring it and clipping both ends. Include VERTICAL padding: a
        # stylesheet turns off the native macOS button height, so without it the
        # button collapses and the text overflows top/bottom.
        # Rounded-corner buttons (match the CT viewer's shape). The base rule
        # only sets shape/border/neutral background, so per-button background
        # colours (Clear All Result, the active tool) still apply over it.
        self.setStyleSheet(
            "QPushButton {"
            " text-align: left; padding: 3px 8px;"
            " border: 1px solid #c8c8c8; border-radius: 6px;"
            " background: #ededed; color: #101010; }"
            # greyed out (e.g. the zoom / W/L modes while the mouse grid is on)
            "QPushButton:disabled {"
            " background: #f6f6f6; color: #a8a8a8; border-color: #dedede; }")

        self.canvas.measurement_done.connect(self._on_measurement)
        self.canvas2.measurement_done.connect(self._on_measurement)
        # Right-click ▸ Change W/L on either canvas opens the W/L popup.
        self.canvas.wl_change_requested.connect(self.show_wl_dialog)
        self.canvas2.wl_change_requested.connect(self.show_wl_dialog)
        self.canvas.wl_dragged.connect(self._on_wl_drag)
        self.canvas2.wl_dragged.connect(self._on_wl_drag)
        self.canvas.export_requested.connect(self._on_export_image)
        self.canvas2.export_requested.connect(self._on_export_image)
        self.canvas.arrow_pressed.connect(self._on_canvas_arrow)
        self.canvas2.arrow_pressed.connect(self._on_canvas_arrow)
        # Space on a focused cine image toggles play/stop (XA/IVUS/OCT/OFDI).
        self.canvas.play_toggle_requested.connect(self._toggle_play_key)
        self.canvas2.play_toggle_requested.connect(self._toggle_play_key)

        # Mouse-operation grid (3×3): load persisted state, push the layout + the
        # click-action dispatcher onto both canvases, and reflect the toggle.
        self._mouse_grid = settings.load_mouse_grid()
        for _c in (self.canvas, self.canvas2):
            _c._grid.set_layout(self._mouse_grid["layout"])
            _c._grid_dispatch_cb = self._on_grid_action
            _c.set_grid_hover_delay(self._mouse_grid.get("reveal_ms", 200))
            _c.set_grid_display_time(self._mouse_grid.get("display_ms", 1000))
            _c.set_grid_lines(self._mouse_grid.get("lines", True))
        self._grid_btn.setChecked(bool(self._mouse_grid["on"]))
        self._sync_mouse_grid()

    # ----------------------------------------------- mouse-operation grid
    def _toggle_mouse_grid(self) -> None:
        self._on_user_interaction()
        self._mouse_grid["on"] = self._grid_btn.isChecked()
        settings.save_mouse_grid(self._mouse_grid)     # persist across restarts
        self._sync_mouse_grid()

    def _sync_mouse_grid(self) -> None:
        """Grid is active only when its toggle is ON and Measure is OFF (Measure
        needs free drawing, so it suspends the grid)."""
        on = self._grid_btn.isChecked() and not self._meas_btn.isChecked()
        for _c in (self.canvas, self.canvas2):
            _c.set_grid_enabled(on)
        # While the grid is in use (user 2026-11-22) the magnifier +/-/range
        # and the drag Zoom / W/L modes are greyed out: the grid owns the left
        # button, so those modes could not work anyway.
        if on:
            self._clear_zoom_click()
            self._clear_zoom_rect()
            self._clear_drag_modes()
        for b in self._grid_locked_btns():
            b.setEnabled(not on)

    def _grid_locked_btns(self):
        return [b for b in (getattr(self, n, None) for n in (
            "_zoom_in_btn", "_zoom_out_btn", "_zoom_rect_btn",
            "_drag_zoom_btn", "_drag_wl_btn")) if b is not None]

    def reload_mouse_grid(self) -> None:
        """Re-read the grid prefs (Settings ▸ layout change); keep the persisted
        toggle state."""
        self._mouse_grid = settings.load_mouse_grid()
        for _c in (self.canvas, self.canvas2):
            _c._grid.set_layout(self._mouse_grid["layout"])
            _c.set_grid_hover_delay(self._mouse_grid.get("reveal_ms", 200))
            _c.set_grid_display_time(self._mouse_grid.get("display_ms", 1000))
            _c.set_grid_lines(self._mouse_grid.get("lines", True))
        self._grid_btn.setChecked(bool(self._mouse_grid["on"]))
        self._sync_mouse_grid()

    def _on_grid_action(self, action, arg=None) -> None:
        """A grid cell was clicked / dragged (series / frame / play-seek).
        Pan / Zoom / W-L are applied on the canvas itself. `playseek` is the
        combined cell: a CLICK (arg is None) toggles play/stop; a DRAG (arg = a
        0..1 fraction) scrubs the seek bar."""
        if action == "prev_series":
            self.series_nav.emit("prev")
        elif action == "next_series":
            self.series_nav.emit("next")
        elif action == "first_series":          # Shift+click on ◀ シリーズ
            self.series_nav.emit("first")
        elif action == "last_series":           # Shift+click on シリーズ ▶
            self.series_nav.emit("last")
        elif action == "prev_frame":
            self.step_frame(-1)
        elif action == "next_frame":
            self.step_frame(+1)
        elif action == "first_frame":           # Shift+click on ◀ フレーム
            self.frame_slider.setValue(0)
        elif action == "last_frame":            # Shift+click on フレーム ▶
            self.frame_slider.setValue(self.frame_slider.maximum())
        elif action == "playseek":
            if arg is None:
                self._grid_play_toggle()
            else:
                mx = self.frame_slider.maximum()
                self.frame_slider.setValue(int(round(float(arg) * mx)))
        elif action == "ensure_play":           # ◀/▶シリーズ セルのダブルクリック
            self._grid_play_ensure()
        elif action == "reset_wl":              # 階調セルの左ダブルクリック
            self._reset_wl()

    def _grid_play_toggle(self) -> None:
        """Combined play/seek cell click: toggle play ⇄ stop (1× only — the 2×
        step was removed)."""
        self._play_speed = 1.0
        self.play_btn.setChecked(not self.play_btn.isChecked())   # toggled → play/stop

    def _grid_play_ensure(self) -> None:
        """Double-click on ◀シリーズ / シリーズ▶: ENSURE playback (never a
        toggle). The series switch already happened on the first click's release,
        carrying the prior play/stop state; this starts it playing if it is not
        already — so a double-click from a stopped image plays the new series,
        while from a playing image it stays playing. No-op on an unplayable
        (single-frame) series, whose Play button is disabled."""
        self._play_speed = 1.0
        if self.play_btn.isEnabled() and not self.play_btn.isChecked():
            self.play_btn.setChecked(True)

    def _toggle_play_key(self) -> None:
        """Space on a focused cine image: toggle play ⇄ stop (XA/IVUS/OCT/OFDI).
        No-op on an unplayable single-frame series (Play is disabled)."""
        if self.play_btn.isEnabled():
            self.play_btn.setChecked(not self.play_btn.isChecked())

    def _on_canvas_arrow(self, direction: str) -> None:
        """Arrow key on a focused cine image: Up/Down step Prev/Next series,
        Left/Right step one frame back/forward. Left/Right are a no-op on a
        single-frame image (step_frame clamps), matching 'no seek bar → no
        left/right' from the spec; Up/Down always navigate series."""
        if direction == "up":
            self.series_nav.emit("prev")
        elif direction == "down":
            self.series_nav.emit("next")
        elif direction == "left":
            self.step_frame(-1)
        elif direction == "right":
            self.step_frame(+1)

    def _on_measurement(self, m):
        self.readout.setText(f"{m.kind}: {m.label()}")
        self.measurement_added.emit(m)

    def _on_export_image(self, fmt_key):
        """Right-click export on a canvas (no active measure tool).

        PNG/JPEG/TIFF save exactly what's on the clicked canvas (WYSIWYG).
        DICOM/MP4/CSV are routed to the shell scoped to the RIGHT-CLICKED
        plane: for a biplane series we pass that plane's own .dcm file so
        only that side is exported; single-plane / IVUS export the whole
        series."""
        if fmt_key in ("iv-open", "iv-orig"):
            self.intravascular_requested.emit(fmt_key == "iv-open")
            return
        canvas = self.sender()
        if not isinstance(canvas, ImageCanvas):
            canvas = self.canvas
        if fmt_key in ("dicom", "mp4", "csv", "anon-dicom"):
            self.plane_export_requested.emit(
                fmt_key, getattr(self, "_loaded_uid", ""),
                self._clicked_plane_path(canvas),
            )
            return
        # grab() captures the painted widget verbatim (WYSIWYG), at the
        # display's devicePixelRatio so Retina exports stay full-res.
        export_image_as(self, canvas.grab(), fmt_key, self._export_basename())

    def _set_iv_menu_item(self, loaded) -> None:
        """Image right-click item (user 2026-11-24): a non-XA image shown here
        (US / OT … that the app did not recognise as intravascular) offers
        "Open as Intravascular Image"; one the user opened that way offers
        "Open as Original Image". Never offered on a real XA angiogram or on
        a genuine IVUS / OCT / OFDI."""
        item = None
        mod = getattr(loaded, "modality", None)
        if mod is Modality.OTHER:
            item = (t("Open as Intravascular Image"), "iv-open")
        elif mod is Modality.IVUS and getattr(loaded, "iv_forced", False):
            item = (t("Open as Original Image"), "iv-orig")
        for c in (self.canvas, self.canvas2):
            c.iv_menu_item = item

    def _clicked_plane_path(self, canvas) -> str:
        """The .dcm file backing the right-clicked canvas, but only for a
        biplane series (so the export targets just that plane). Returns ""
        for single-plane series — the shell then exports the whole series."""
        if not self._is_biplane:
            return ""
        # canvas2 always shows plane 1 (Rt); canvas shows plane 0 in Bi mode
        # or the active plane in single (Lt/Rt) mode.
        if canvas is self.canvas2:
            pidx = 1
        else:
            pidx = 0 if self._dual else self._active
        if 0 <= pidx < len(self._planes):
            return getattr(self._planes[pidx], "path", "") or ""
        return ""

    def _export_basename(self) -> str:
        """Suggested filename stem from the loaded series + current frame."""
        h = self._header
        parts: list[object] = []
        if h is not None:
            parts.append(getattr(h, "PatientID", "") or "")
            parts.append(getattr(h, "Modality", "") or "")
            parts.append(getattr(h, "AcquisitionDate", "")
                         or getattr(h, "StudyDate", "") or "")
        parts.append(f"frame{self._frame + 1}")
        return safe_basename(*parts)

    # ----------------------------------------------------------- UI builders
    def _build_series_nav(self):
        row = QHBoxLayout()
        row.setContentsMargins(2, 0, 2, 0)
        self._series_nav_lbl = QLabel(t("Series:"))
        row.addWidget(self._series_nav_lbl)
        self._nav_btns: list[QPushButton] = []
        # Icons sit LEFT of the text on every button: in narrow multi-pane
        # layouts the label elides from the right, so a right-side ▶/⏭ was
        # the first thing to disappear — leaving four look-alike buttons.
        for label, where, tip in (
            ("⏮ First", "first", t("First series — shortcut: Shift+A")),
            ("◀ Prev (A)", "prev", t("Previous series — shortcut: A")),
            ("▶ Next (F)", "next", t("Next series — shortcut: F")),
            ("⏭ Last", "last", t("Last series — shortcut: Shift+F")),
        ):
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(
                lambda _c, w=where: (self._on_user_interaction(),
                                     self.series_nav.emit(w)))
            self._nav_btns.append(b)
            row.addWidget(b)
        # Measure toggle right after the Last button (CT-style placement);
        # the sub-bar (4 tool buttons + Clear) lives directly below this
        # row and only appears when Measure is checked.
        self._meas_btn = QPushButton(t("📏 Measure"))
        self._meas_btn.setCheckable(True)
        self._meas_btn.setMinimumWidth(110)
        self._meas_btn.setStyleSheet(
            "QPushButton { font-weight: bold; }"
            "QPushButton:checked { background:#1f77b4; color:black; }"
        )
        self._meas_btn.setToolTip(
            t("Toggle the measure bar (Line / Polyline / Ellipse / Polygon)")
        )
        self._meas_btn.clicked.connect(self._toggle_measure)
        row.addWidget(self._meas_btn)

        # Mouse-operation grid toggle (3×3 click/drag zones = mouse-only control).
        # Off by default, persisted across restarts; Measure-ON suspends it.
        self._grid_btn = QPushButton(t("マウス操作グリッド"))
        self._grid_btn.setCheckable(True)
        self._grid_btn.setToolTip(
            t("画像を3×3のゾーンに分けてマウスだけで操作（シリーズ/フレーム/再生/"
              "シーク/Pan/Zoom/WL）。Measure中は自動で解除。配置は Settings で変更可。"))
        self._grid_btn.setStyleSheet(
            "QPushButton:checked{background:#ff8c00;color:white;font-weight:bold;}")
        self._grid_btn.clicked.connect(self._toggle_mouse_grid)
        row.addWidget(self._grid_btn)

        # Magnifier (click-to-zoom) buttons, right of Measure. 🔍+ / 🔍−
        # are sticky modes: after pressing one, each click on the image
        # zooms about that point (×1.1 / ×0.9). 🔍1 resets to the original
        # fit. Mutually exclusive with the measure tools.
        # The 🔍 is an ICON (not emoji text) so that it turns grey too when
        # the button is greyed out (mouse grid ON).
        _mag = _magnifier_icon()
        self._zoom_in_btn = QPushButton("+")
        self._zoom_in_btn.setIcon(_mag)
        self._zoom_in_btn.setCheckable(True)
        self._zoom_in_btn.setToolTip(
            t("Click-to-zoom IN — then click a point on the image to magnify "
              "×1.1 centred on it (click again to zoom further)")
        )
        self._zoom_in_btn.clicked.connect(lambda: self._set_zoom_click("in"))
        row.addWidget(self._zoom_in_btn)

        self._zoom_reset_btn = QPushButton("1")
        self._zoom_reset_btn.setIcon(_mag)
        self._zoom_reset_btn.setToolTip(t("Reset zoom to the original fit"))
        self._zoom_reset_btn.clicked.connect(self._reset_zoom)
        row.addWidget(self._zoom_reset_btn)

        self._zoom_out_btn = QPushButton("−")
        self._zoom_out_btn.setIcon(_mag)
        self._zoom_out_btn.setCheckable(True)
        self._zoom_out_btn.setToolTip(
            t("Click-to-zoom OUT — then click a point on the image to shrink "
              "×0.9 centred on it")
        )
        self._zoom_out_btn.clicked.connect(lambda: self._set_zoom_click("out"))
        row.addWidget(self._zoom_out_btn)

        # Rubber-band zoom: drag a dotted rectangle over the image and that
        # region is magnified to fill the view. Sticky (each drag zooms);
        # mutually exclusive with click-to-zoom and the measure tools.
        self._zoom_rect_btn = QPushButton("⬚")
        self._zoom_rect_btn.setIcon(_mag)
        self._zoom_rect_btn.setCheckable(True)
        self._zoom_rect_btn.setToolTip(
            t("Drag-zoom — drag a rectangle over the image to magnify that "
              "region to fill the view")
        )
        self._zoom_rect_btn.clicked.connect(self._set_zoom_rect)
        row.addWidget(self._zoom_rect_btn)

        # 2-D image transforms (rotate 90° / flip), right of the zoom buttons.
        # Useful mainly for static Secondary-Capture (SC) images. "Mirror" ==
        # Flip-H (a left-right mirror), so it is not a separate button.
        self._orient_btns = []
        for label, kind, tip in (
            (t("Rt90°"), "rt90", t("Rotate the image 90° clockwise")),
            (t("Lt90°"), "lt90", t("Rotate the image 90° counter-clockwise")),
            (t("Flip-H"), "fliph", t("Flip horizontally (left-right mirror)")),
            (t("Flip-V"), "flipv", t("Flip vertically (top-bottom)")),
        ):
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c, k=kind: self._image_transform(k))
            self._orient_btns.append(b)
            row.addWidget(b)

        # Grayscale invert (black<->white negative) — right of Flip-V, matching
        # the CT 2-D toolbar. Mainly for chest X-ray (CXp) and other static
        # Secondary-Capture / DX stills. A plain toggle (not an orientation), so
        # "Reset" leaves it alone.
        self._wb_btn = QPushButton(t("WB reverse"))
        self._wb_btn.setCheckable(True)
        self._wb_btn.setStyleSheet(
            "QPushButton:checked { background:#1f77b4; color:white; }")
        self._wb_btn.setToolTip(t("Invert grayscale (black↔white negative)"))
        self._wb_btn.toggled.connect(self._toggle_wb_reverse)
        row.addWidget(self._wb_btn)

        # "Reset" — undo every display transform (Rt90/Lt90/Flip-H/Flip-V and
        # the IVUS free drag-rotation) back to the originally-loaded orientation.
        self._reset_orient_btn = QPushButton(t("Reset"))
        self._reset_orient_btn.setToolTip(
            t("Reset: put the view back as it was loaded — zoom / pan, "
              "Rt90°/Lt90°/Flip, free rotation, WB reverse and W/L"))
        self._reset_orient_btn.clicked.connect(self._reset_transform)

        # High-quality cine: keep frames bilinear-smooth even during playback
        # (default OFF = fast nearest-neighbour cine; ON costs more per frame —
        # for fast machines). Persisted across restarts.
        self._hq_cine_btn = QPushButton("S-Cine")
        self._hq_cine_btn.setCheckable(True)
        # The viewer's base QPushButton stylesheet de-natives the checked look,
        # so style the active state explicitly (same blue as Measure).
        self._hq_cine_btn.setStyleSheet(
            "QPushButton:checked { background:#1f77b4; color:white; }")
        self._hq_cine_btn.setToolTip(
            t("Smooth Cine: keep frames bilinear-smooth even during cine playback "
              "(paused frames are already smooth). Default off (fast nearest-"
              "neighbour cine). This affects motion only — for sharper enlarged "
              "stills use S-Zoom."))
        self._hq_cine_btn.setChecked(bool(self._dq.get("xa_hq_cine")))
        self._hq_cine_btn.toggled.connect(self._toggle_hq_cine)

        # S-Zoom: high-quality (Lanczos) upscaling of the enlarged image —
        # sharper than the default bilinear. Denoise: edge-preserving (bilateral)
        # noise reduction that calms speckle/quantum noise while keeping vessel
        # borders crisp. Both default OFF, opt-in (heavier; for fast machines),
        # OpenCV-backed, and persisted across restarts.
        _have_cv2 = image_quality.available()
        _q_css = "QPushButton:checked { background:#1f77b4; color:white; }"

        self._smooth_btn = QPushButton("S-Zoom")
        self._smooth_btn.setCheckable(True)
        self._smooth_btn.setStyleSheet(_q_css)
        self._smooth_btn.setToolTip(
            t("Smooth Zoom: high-quality (Lanczos) upscaling — sharper image when "
              "enlarged (vs the default bilinear). Default off. For fast machines."))
        self._smooth_btn.setChecked(bool(self._dq.get("xa_smooth")))
        self._smooth_btn.setEnabled(_have_cv2)
        self._smooth_btn.toggled.connect(self._toggle_smooth)

        self._denoise_btn = QPushButton(t("Denoise"))
        self._denoise_btn.setCheckable(True)
        self._denoise_btn.setStyleSheet(_q_css)
        self._denoise_btn.setToolTip(
            t("Edge-preserving noise reduction: calms speckle / quantum noise "
              "while keeping vessel and catheter edges crisp. Default off."))
        self._denoise_btn.setChecked(bool(self._dq.get("xa_denoise")))
        self._denoise_btn.setEnabled(_have_cv2)
        self._denoise_btn.toggled.connect(self._toggle_denoise)
        if not _have_cv2:
            for _b in (self._smooth_btn, self._denoise_btn):
                _b.setToolTip(_b.toolTip() + t("  (OpenCV not available)"))

        # Drag-to-adjust modes (right of Denoise): while Zoom is armed a left-
        # drag on the image zooms it; while W/L is armed a left-drag changes
        # window (horizontal) / level (vertical). Mutually exclusive with each
        # other and with the measure / click-zoom / rect-zoom modes. No OpenCV
        # needed (unlike S-Zoom / Denoise).
        _mode_css = "QPushButton:checked { background:#1f77b4; color:black; }"
        self._drag_zoom_btn = QPushButton(t("Zoom"))
        self._drag_zoom_btn.setCheckable(True)
        self._drag_zoom_btn.setStyleSheet(_mode_css)
        self._drag_zoom_btn.setToolTip(
            t("Zoom mode: drag up/down on the image to zoom in/out."))
        self._drag_zoom_btn.clicked.connect(self._toggle_drag_zoom)

        self._drag_wl_btn = QPushButton(t("W/L"))
        self._drag_wl_btn.setCheckable(True)
        self._drag_wl_btn.setStyleSheet(_mode_css)
        self._drag_wl_btn.setToolTip(
            t("W/L mode: drag on the image to change window (left/right) and "
              "level (up/down)."))
        self._drag_wl_btn.clicked.connect(self._toggle_drag_wl)

        # Toolbar order right of the Flip buttons: the drag Zoom / W/L toggles,
        # a small gap, Reset, another gap, then the quality toggles
        # (S-Cine / S-Zoom / Denoise). Grouped with spacers so the three
        # clusters read apart at a glance.
        row.addWidget(self._drag_zoom_btn)
        row.addWidget(self._drag_wl_btn)
        row.addSpacing(16)
        row.addWidget(self._reset_orient_btn)
        # S-Cine / S-Zoom / Denoise moved to the shell's "Settings" popup
        # (Angio image quality). The buttons are still built above so the
        # settings + reload_display_quality keep working, just not shown here.
        self._hq_cine_btn.hide()
        self._smooth_btn.hide()
        self._denoise_btn.hide()

        # Exposed so subclasses (IVUS) can insert their own toggles into
        # this toolbar via ``_insert_series_nav_widget`` — they land just
        # left of the flush-right Measure-History / DICOM-Tags group below.
        self._series_nav_row = row
        row.addStretch(1)
        # DICOM Tags / Measure History sit flush-right in the top toolbar so
        # they land at the image's top-right corner — matching the CT viewer.
        # DICOM Tags is on the LEFT of the pair (always visible / more useful);
        # Measure History — less critical — sits to its right. The tag-text-size
        # slider is stacked ABOVE the Tags button (shared across modalities).
        tags_box, self._tag_font_slider, self._tags_font_btn = (
            build_tag_font_control(TAG_FONT_PT_DEFAULT)
        )
        tags_btn = self._tags_font_btn
        tags_btn.clicked.connect(self.tags_requested.emit)
        self._tag_font_slider.valueChanged.connect(self.overlay_font_changed.emit)
        row.addWidget(tags_box)
        # The DICOM-tag controls now live in the shell's global top row; the
        # per-viewer copy is kept (for set_overlay_font_pt sync) but hidden.
        tags_box.setVisible(False)
        self._series_nav_right_anchor = tags_box   # left edge of the pair
        self._hist_btn = QPushButton(t("Measure History"))
        self._hist_btn.setToolTip(t("Show this study's measurement history"))
        self._hist_btn.clicked.connect(self.history_requested.emit)
        row.addWidget(self._hist_btn)
        return row

    def set_overlay_font_pt(self, pt: int) -> None:
        """Apply the shared DICOM-tag text size (pt) to both canvases and sync
        the slider. Called by the shell so every viewer stays in step."""
        pt = int(pt)
        sl = getattr(self, "_tag_font_slider", None)
        if sl is not None and sl.value() != pt:
            sl.blockSignals(True)
            sl.setValue(pt)
            sl.blockSignals(False)
        for c in (self.canvas, self.canvas2):
            c.set_overlay_font_pt(pt)

    def _insert_series_nav_widget(self, widget) -> None:
        """Insert *widget* into the top series-nav toolbar, just left of
        the spacer that pushes the flush-right Measure-History / DICOM-Tags
        group to the corner. Subclasses (IVUS) use this so their toggles
        stay on the left while those two actions remain top-right."""
        row = self._series_nav_row
        anchor = row.indexOf(self._series_nav_right_anchor)
        row.insertWidget(max(0, anchor - 1), widget)

    def _build_plane_bar(self) -> QWidget:
        """In-pane Plane switch: Bi (both planes), Lt (left/plane 0), Rt
        (right/plane 1). Positional labels — not Front/Lateral — so they
        stay unambiguous regardless of how the planes map to the canvases.
        Shown only for biplane series; hidden for single-plane cine."""
        self.plane_bar = QWidget()
        row = QHBoxLayout(self.plane_bar)
        row.setContentsMargins(2, 0, 2, 0)
        self._plane_nav_lbl = QLabel(t("Plane:"))
        row.addWidget(self._plane_nav_lbl)
        self._plane_group = QButtonGroup(self)
        self._plane_group.setExclusive(True)
        self._side_btns: dict[str, QPushButton] = {}
        for key in ("Bi", "Lt", "Rt"):
            btn = QPushButton(key)
            btn.setCheckable(True)
            # Blue background on the checked button so the pane ALWAYS shows
            # its current state at a glance: Bi = both planes, Lt = left
            # only, Rt = right only (the plain checkable look was too subtle).
            btn.setStyleSheet(
                "QPushButton:checked { background:#2d7ff0; color:white;"
                " font-weight:bold; }")
            btn.clicked.connect(lambda _c, k=key: self.set_side(k, True))
            self._plane_group.addButton(btn)
            self._side_btns[key] = btn
            row.addWidget(btn)
        row.addStretch(1)
        self.plane_bar.hide()
        return self.plane_bar

    def _build_transport(self):
        row = QHBoxLayout()
        # No top/bottom padding — the default layout margins (≈11 px each on
        # macOS) otherwise opened a gap between the image and the seek bar.
        row.setContentsMargins(4, 0, 4, 0)
        self.play_btn = QPushButton("▶ Play (D)")
        self.play_btn.setCheckable(True)
        self.play_btn.toggled.connect(self._toggle_play)
        # Play is the primary transport control, so it stays a touch larger
        # than the default — ~1.3× the default font (scaling the font grows
        # the whole button, click area included, and adapts to the
        # ▶ Play / ⏸ Pause label swap).
        _pf = self.play_btn.font()
        _ps = _pf.pointSizeF()
        if _ps > 0:
            _pf.setPointSizeF(_ps * 1.3)
            self.play_btn.setFont(_pf)
        # Remember the natural Play-button point size so set_compact() can
        # scale it down (multi-row layouts) and back without drift.
        self._play_base_pt = self.play_btn.font().pointSizeF()

        # Reverse the frame order (distal↔proximal) — for IVUS/OCT whose
        # pull-back runs the other way, or to match a reversed CT short-axis.
        self.reverse_btn = QPushButton(t("Reverse"))
        self.reverse_btn.setCheckable(True)
        # Coloured while Reverse is applied (user 2026-11-22) — the viewer's
        # base button rule would otherwise flatten the checked look.
        self.reverse_btn.setStyleSheet(
            "QPushButton:checked { background:#1f77b4; color:white;"
            " font-weight:bold; }")
        self.reverse_btn.setToolTip(t(
            "Reverse the play/scroll direction (distal↔proximal) — for "
            "IVUS/OCT where the pull-back runs the other way."))
        self.reverse_btn.toggled.connect(self._toggle_reverse)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.valueChanged.connect(self._seek)
        # True while the user is dragging the seek handle — render with fast
        # (nearest) upscaling during the drag so scrubbing a long pull-back is
        # smooth, then settle to crisp bilinear on release.
        self._seeking = False
        self.frame_slider.sliderPressed.connect(self._on_seek_begin)
        self.frame_slider.sliderReleased.connect(self._on_seek_end)
        # Enlarge just the draggable handle (~1.2×) for an easier grab,
        # styled like the W/L sliders' native thumb — a white disc with a
        # blue inner dot (radial gradient) and a thin ring. We reserve
        # enough widget height so the taller handle is never clipped top /
        # bottom, while the groove keeps a normal height and the widget
        # spans the same width, so the click / seek reaction range along
        # the bar is unchanged.
        self.frame_slider.setMinimumHeight(24)
        # Seek-bar handle now carries the LARGE inner blue dot (radius ratio
        # 0.55) — swapped with the W/L sliders, which took the small one.
        # The 18 px handle pixel size is unchanged; only the inner-dot
        # proportion (the "mark") moved here. set_compact() swaps in a
        # smaller-handle stylesheet for multi-row layouts.
        # Track compact / playable state so the handle dot (blue when a cine
        # can play, grey when single-frame) and the compact size stay in sync
        # whichever changes. Start grey: no multi-frame series is loaded yet.
        self._seek_compact = False
        self._seek_playable = False
        self._refresh_seek_style()

        # Draggable Play-range start/end triangles, painted on a thin strip
        # directly above the seek bar and sharing its x / width so they line
        # up with the slider positions.
        self._range_marks = _RangeMarks(self.frame_slider)
        self._range_marks.range_changed.connect(self._on_range_marks_changed)
        self._range_marks.range_reset.connect(self._reset_play_range)
        self._range_marks.setVisible(False)   # shown once a cine loads
        seek_col = QVBoxLayout()
        seek_col.setContentsMargins(0, 0, 0, 0)
        seek_col.setSpacing(0)
        seek_col.addWidget(self._range_marks)
        seek_col.addWidget(self.frame_slider)

        # Clicking the "frame/total" readout resets the Play range to the
        # full clip (one-click "select all"). Hand cursor + tooltip hint it.
        self.frame_lbl = _ClickLabel("0/0")
        self.frame_lbl.setMinimumWidth(70)
        self.frame_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        self.frame_lbl.setToolTip(
            t("Click to reset the playback range to the full range "
              "(click to reset the Play range to the whole clip)")
        )
        self.frame_lbl.clicked.connect(self._reset_play_range)

        # Series position within the current study's same-modality cine list
        # (what First/Prev/Next/Last step through) — shown just right of the
        # frame counter, e.g. "3/9" = 3rd of 9 series. The shell feeds it via
        # set_series_position; empty until a series with a known position
        # loads, so it adds no clutter for a lone series.
        self.series_lbl = QLabel("")
        self.series_lbl.setToolTip(
            t("Series position in this study (current / total) — "
              "use First/Prev/Next/Last to move between series")
        )
        # Make the series counter stand out: 1.5× the natural size and bold
        # (fits the max "999/999" comfortably). Remember the ENLARGED size as
        # the base so set_compact scales relative to it.
        _sf = self.series_lbl.font()
        _sp = _sf.pointSizeF()
        if _sp > 0:
            _sf.setPointSizeF(_sp * 1.5)
        _sf.setBold(True)
        self.series_lbl.setFont(_sf)
        self.series_lbl.setMinimumWidth(66)
        self._series_lbl_base_pt = self.series_lbl.font().pointSizeF()

        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(1.0, 60.0)
        self.fps_spin.setValue(DEFAULT_CINE_FPS)
        self.fps_spin.setSuffix(" fps")
        self.fps_spin.valueChanged.connect(self._set_fps)

        # Remember the natural fonts so set_compact() can shrink the frame
        # counter + fps box to match the smaller Play/seek and back.
        self._frame_lbl_base_pt = self.frame_lbl.font().pointSizeF()
        self._fps_base_pt = self.fps_spin.font().pointSizeF()

        row.addWidget(self.play_btn)
        row.addWidget(self.reverse_btn)
        row.addLayout(seek_col, 1)
        row.addWidget(self.frame_lbl)
        row.addWidget(self.series_lbl)
        row.addWidget(self.fps_spin)
        return row

    def set_series_position(self, index: int, total: int) -> None:
        """Show '<index+1>/<total>' for the series counter beside the frame
        counter (1-based). *index* is the 0-based position of the shown series
        in its study's same-modality cine list; <0 or total<=0 clears it
        (e.g. a single ungrouped image, or a kind that doesn't navigate)."""
        lbl = getattr(self, "series_lbl", None)
        if lbl is None:
            return
        if total > 0 and 0 <= index < total:
            lbl.setText(f"{index + 1}/{total}")
        else:
            lbl.setText("")

    def _build_wl_dialog(self) -> None:
        """Create the small, non-modal Window/Level popup. The sliders are
        the same objects the rest of the viewer drives (load_series ranges,
        the IVUS colour toggle …); only their home changed — from a permanent
        toolbar row to this popup, opened from the image right-click ▸ Change
        W/L. A numeric label beside each slider shows the current value."""
        dlg = QDialog(self)
        dlg.setWindowTitle(t("Window / Level"))
        dlg.setWindowFlag(Qt.WindowType.Tool, True)
        grid = QGridLayout(dlg)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setHorizontalSpacing(8)

        grid.addWidget(QLabel("W"), 0, 0)
        self.win_slider = QSlider(Qt.Orientation.Horizontal)
        self.win_slider.setStyleSheet(_SLIDER_QSS)
        self.win_slider.setMinimumWidth(240)
        self.win_slider.valueChanged.connect(self._wl_changed)
        grid.addWidget(self.win_slider, 0, 1)
        self._win_val_lbl = QLabel("—")
        self._win_val_lbl.setMinimumWidth(52)
        grid.addWidget(self._win_val_lbl, 0, 2)

        grid.addWidget(QLabel("L"), 1, 0)
        self.lvl_slider = QSlider(Qt.Orientation.Horizontal)
        self.lvl_slider.setStyleSheet(_SLIDER_QSS)
        self.lvl_slider.setMinimumWidth(240)
        self.lvl_slider.valueChanged.connect(self._wl_changed)
        grid.addWidget(self.lvl_slider, 1, 1)
        self._lvl_val_lbl = QLabel("—")
        self._lvl_val_lbl.setMinimumWidth(52)
        grid.addWidget(self._lvl_val_lbl, 1, 2)

        self._wl_reset_btn = QPushButton(t("Reset"))
        self._wl_reset_btn.setToolTip(
            t("Reset W/L to each series' own default (also clears the sticky "
              "W/L applied across images)"))
        self._wl_reset_btn.clicked.connect(self._reset_wl)
        grid.addWidget(
            self._wl_reset_btn, 2, 1, 1, 2, Qt.AlignmentFlag.AlignRight
        )

        self._wl_dialog = dlg

    def _reset_wl(self) -> None:
        """Reset (popup ▸ Reset): drop the sticky override and restore THIS
        series' load-time baseline. From now on each series shows its own
        default W/L again until the user changes it."""
        if not self.win_slider.isEnabled():
            return
        self._wl_override = None                 # stop applying the sticky W/L
        # Set the baseline without re-arming the override (block signals, then
        # apply once). A programmatic setValue that re-fired _wl_changed would
        # otherwise immediately re-create the override we just cleared.
        for s, val in ((self.win_slider, self._window_init),
                       (self.lvl_slider, self._level_init)):
            s.blockSignals(True)
            s.setValue(int(val))
            s.blockSignals(False)
        self._window = float(self.win_slider.value())
        self._level = float(self.lvl_slider.value())
        self._update_wl_labels()
        self._refresh_wl_lut()
        self._render()

    def show_wl_dialog(self) -> None:
        """Open the Window/Level popup (image right-click ▸ Change W/L).
        No-op while W/L is disabled (e.g. a colour series has no W/L)."""
        if not self.win_slider.isEnabled():
            self.readout.setText(t("This series has no W/L setting"))
            return
        self._update_wl_labels()
        self._wl_dialog.show()
        self._wl_dialog.raise_()
        self._wl_dialog.activateWindow()

    def _update_wl_labels(self) -> None:
        """Refresh the popup's numeric W/L readout from the current state."""
        if hasattr(self, "_win_val_lbl"):
            self._win_val_lbl.setText(f"{int(self._window)}")
            self._lvl_val_lbl.setText(f"{int(self._level)}")

    def _sync_wl_enabled(self) -> None:
        """Mirror W/L availability onto the canvases so the image right-click
        ▸ Change W/L greys out when W/L doesn't apply (e.g. a colour IVUS)."""
        on = self.win_slider.isEnabled()
        for c in (self.canvas, self.canvas2):
            c.wl_enabled = on

    def set_compact(self, on: bool) -> None:
        """Shrink the Play/seek transport to ~half height (and a smaller Play
        button) for multi-row layouts; restore full size when off. Called by
        the shell from _apply_layout. W/L already moved to a popup, so the
        transport row is the only height left to reclaim for the image."""
        on = bool(on)
        if self._compact == on:
            return
        self._compact = on
        # Play button: scale the (1.3×) natural font down, cap its size.
        if self._play_base_pt and self._play_base_pt > 0:
            f = self.play_btn.font()
            f.setPointSizeF(self._play_base_pt * (0.85 if on else 1.0))
            self.play_btn.setFont(f)
        self.play_btn.setMaximumHeight(22 if on else _QWIDGETSIZE_MAX)
        # Seek slider: shorter groove + smaller handle.
        self.frame_slider.setMinimumHeight(16 if on else 24)
        self.frame_slider.setMaximumHeight(16 if on else _QWIDGETSIZE_MAX)
        self._seek_compact = on
        self._refresh_seek_style()
        # Frame counter + fps box: match the shrunk Play/seek (smaller font,
        # capped height) so they don't tower over the compact transport.
        for widget, base in (
            (self.frame_lbl, self._frame_lbl_base_pt),
            (self.series_lbl, self._series_lbl_base_pt),
            (self.fps_spin, self._fps_base_pt),
        ):
            if base and base > 0:
                f = widget.font()
                f.setPointSizeF(base * (0.8 if on else 1.0))
                widget.setFont(f)
            widget.setMaximumHeight(18 if on else _QWIDGETSIZE_MAX)
        self.frame_lbl.setMinimumWidth(48 if on else 70)
        self.series_lbl.setMinimumWidth(50 if on else 66)
        # Trim the Play-range strip's spare grab room (the mostly-empty band
        # above the seek bar) so the seek bar hugs the image.
        self._range_marks.setFixedHeight(
            _RangeMarks._TRI_H if on
            else _RangeMarks._TRI_H + _RangeMarks._GRAB_TOP_PAD
        )
        # Collapse the inter-row spacing of the viewer's main column so no gap
        # is left between the image and the transport strip.
        lay = self.layout()
        if lay is not None:
            if not hasattr(self, "_base_layout_spacing"):
                self._base_layout_spacing = lay.spacing()
            lay.setSpacing(0 if on else self._base_layout_spacing)
        # Cap the below-image bars so ≥50% of the pane stays image.
        self._mdv_compact = on
        self._apply_image_floor()

    def showEvent(self, e):  # noqa: N802 (Qt override)
        """Recompute the image-floor once we're actually on screen.

        The shell calls load_series (and set_compact) while this viewer is
        still a hidden page of the pane's QStackedWidget, so _apply_image_floor
        runs against height≈0 and caps the below-image chrome to its 24 px
        floor — leaving the seek-bar row and everything under it clipped until
        the next resize. Re-apply it (deferred so Qt has settled the real
        geometry) so the chrome fits from the first frame."""
        super().showEvent(e)
        # Re-apply the image-floor cap + repaint the seek bar as the geometry
        # settles. On a fresh QStackedWidget page the real height isn't final at
        # the first event-loop tick — worse for a BIPLANE pane (two canvases lay
        # out later) — so a single singleShot(0) left the chrome capped to its
        # 24px floor with the seek bar clipped until an interaction. Re-run across
        # a few ticks so the full bar shows from the first frame.
        for _delay in (0, 30, 120):
            QTimer.singleShot(_delay, self._settle_chrome)

    def _settle_chrome(self) -> None:
        """Re-cap the below-image chrome to the now-final height and repaint the
        seek bar, so the transport strip isn't clipped on first show."""
        try:
            self._apply_image_floor()
            sc = getattr(self, "_below_scroll", None)
            if sc is not None:
                sc.updateGeometry()
        except Exception:                                # noqa: BLE001
            pass
        self._settle_seek_bar()

    def _settle_seek_bar(self) -> None:
        """Repaint the seek slider + its Play-range ▽ strip against the now-final
        geometry, so the bar shows correctly from the first frame (no nudge)."""
        try:
            self.frame_slider.update()
            rm = getattr(self, "_range_marks", None)
            if rm is not None:
                rm.update()
        except Exception:                                # noqa: BLE001
            pass

    def _refresh_seek_style(self) -> None:
        """Apply the seek-bar stylesheet for the current compact + playable
        state: blue inner dot when a multi-frame cine can play, grey when the
        series is single-frame (Play greyed out)."""
        compact = getattr(self, "_seek_compact", False)
        playable = getattr(self, "_seek_playable", False)
        if playable:
            qss = _SEEK_QSS_COMPACT if compact else _SEEK_QSS
        else:
            qss = _SEEK_QSS_COMPACT_DISABLED if compact else _SEEK_QSS_DISABLED
        self.frame_slider.setStyleSheet(qss)

    def _clear_measurements(self):
        for c in (self.canvas, self.canvas2):
            c.clear_measurements()

    def _on_user_interaction(self) -> None:
        """Hook called from the transport / measure / zoom / orientation entry
        points on any user action. Base no-op; the IVUS viewer overrides it to
        dismiss its transient 'no colour information' readout."""

    # -------------------------------------------- 2-D image transforms (SC)
    def _image_transform(self, kind: str) -> None:
        """Rotate 90° / flip the shown image(s). Applied to both canvases so a
        biplane pair stays consistent; for single-plane SC only canvas matters."""
        self._on_user_interaction()
        for c in (self.canvas, self.canvas2):
            c.apply_orient(kind)

    def _reset_transform(self) -> None:
        """"Reset" button: undo every display transform — the 90°/flip
        orientation, the IVUS free drag-rotation, the zoom / pan, WB reverse
        and the W/L — restoring the
        originally-loaded view. Applied to both canvases."""
        self._on_user_interaction()
        for c in (self.canvas, self.canvas2):
            c.reset_orient()
            c.set_free_rotation(0.0)
            c.reset_zoom()          # zoom / pan back to the fit too (user 2026-11-22)
        # ... and WB reverse + W/L back to the series' defaults (user 2026-11-22)
        wb = getattr(self, "_wb_btn", None)
        if wb is not None and wb.isChecked():
            wb.setChecked(False)            # toggled → canvases un-invert
        self._reset_wl()                    # no-op for a series without W/L

    def _toggle_hq_cine(self, on: bool) -> None:
        """High-quality cine toggle: smooth frames during playback on both
        canvases, and persist the choice across restarts."""
        on = bool(on)
        for c in (self.canvas, self.canvas2):
            c.set_hq_cine(on)
        self._dq["xa_hq_cine"] = on
        settings.save_display_quality(self._dq)

    def _toggle_wb_reverse(self, on: bool) -> None:
        """WB reverse: invert the grayscale (black<->white negative) on both
        canvases. Matches the CT 2-D 'WB reverse' button; mainly for chest
        X-ray (CXp) and other still images. Not persisted (a per-view choice)."""
        on = bool(on)
        for c in (self.canvas, self.canvas2):
            c.set_invert(on)

    def _toggle_smooth(self, on: bool) -> None:
        """Lanczos high-quality upscaling toggle (both canvases), persisted."""
        on = bool(on)
        for c in (self.canvas, self.canvas2):
            c.set_smooth(on)
        self._dq["xa_smooth"] = on
        settings.save_display_quality(self._dq)

    def _toggle_denoise(self, on: bool) -> None:
        """Edge-preserving denoise toggle (both canvases), persisted."""
        on = bool(on)
        for c in (self.canvas, self.canvas2):
            c.set_denoise(on)
        self._dq["xa_denoise"] = on
        settings.save_display_quality(self._dq)

    def reload_display_quality(self) -> None:
        """Re-read the app-wide image-quality prefs (e.g. after they were
        changed in the shell's Settings dialog) and apply them to this viewer's
        canvases and its S-Cine / S-Zoom / Denoise toolbar buttons — without
        re-firing the per-button save handlers (signals are blocked)."""
        self._dq = settings.load_display_quality()
        self._adv = settings.load_advanced_quality()
        for c in (self.canvas, self.canvas2):
            c.set_hq_cine(bool(self._dq.get("xa_hq_cine")))
            c.set_smooth(bool(self._dq.get("xa_smooth")))
            c.set_enhance_params(self._adv["denoise"], self._adv["sharpen"],
                                 self._adv["clahe"])
            c.set_denoise(bool(self._dq.get("xa_denoise")))
            c.update()
        for btn, key in ((self._hq_cine_btn, "xa_hq_cine"),
                         (self._smooth_btn, "xa_smooth"),
                         (self._denoise_btn, "xa_denoise")):
            btn.blockSignals(True)
            btn.setChecked(bool(self._dq.get(key)))
            btn.blockSignals(False)

    # ----------------------------------------------- zoom (Z / Shift+Z)
    def zoom_in(self) -> None:
        for c in (self.canvas, self.canvas2):
            c.zoom_in()

    def zoom_out(self) -> None:
        for c in (self.canvas, self.canvas2):
            c.zoom_out()

    # --------------------------------------------------- biplane / planes
    @property
    def _is_biplane(self) -> bool:
        return len(self._planes) >= 2

    @property
    def _dual(self) -> bool:
        """Effective side-by-side layout (only possible when biplane)."""
        return self._want_dual and self._is_biplane

    # -- Bi / Lt / Rt --------------------------------------------------
    @property
    def supports_side(self) -> bool:
        """True iff Bi/Lt/Rt has anything to switch (biplane only)."""
        return self._is_biplane

    def set_side(self, side: str, allow_dual: bool = True) -> None:
        """In-pane Plane switch (Bi/Lt/Rt):

        * ``Bi`` — both planes side by side (``allow_dual`` is accepted for
          API parity but ignored: "Bi" always means both, even when small).
        * ``Lt`` — single plane 0.
        * ``Rt`` — single plane 1.

        Single-plane series ignore this (nothing to switch)."""
        if not self._is_biplane:
            return
        if side == "Bi":
            self._want_dual = True
        elif side == "Lt":
            self._want_dual = False
            self._active = 0
        elif side == "Rt":
            self._want_dual = False
            self._active = 1
        self._relayout()

    def current_side(self) -> str | None:
        """Current Bi/Lt/Rt state. None when not biplane (nothing to
        switch)."""
        if not self._is_biplane:
            return None
        if self._dual:
            return "Bi"
        return "Lt" if self._active == 0 else "Rt"

    def _refresh_side_buttons(self) -> None:
        """Check the Bi/Lt/Rt button matching the current side."""
        side = self.current_side()
        for key, btn in self._side_btns.items():
            btn.setChecked(side == key)

    def _relayout(self) -> None:
        """Apply the current layout decision to the widgets. The Plane bar
        stays visible for any biplane series (so Bi↔Lt↔Rt is always one
        click away); only the second canvas toggles with Bi/single."""
        self.canvas2.setVisible(self._dual)
        self.plane_bar.setVisible(self._is_biplane)
        self._refresh_side_buttons()
        # The active plane may have changed (Lt↔Rt), so the DICOM-tag overlay
        # must follow it.
        self._refresh_overlay()
        self._render()

    # ------------------------------------------------- AbstractViewer impl.
    def load_series(self, loaded: LoadedSeries, title: str) -> None:
        self._set_iv_menu_item(loaded)
        # Same series as the one already loaded? Preserve everything —
        # frame index, W/L, measurements, zoom — so returning to this
        # series from a different modality resumes exactly where the
        # user left off instead of restarting from frame 0.
        #
        # Use the SHELL's series UID (carries the synthesized "<orig>#N"
        # for packed-XA splits), NOT the DICOM file's SeriesInstanceUID
        # which is identical across every split row and would falsely
        # short-circuit reloads to "same series, skip".
        new_uid = (
            loaded.series_uid
            or (str(getattr(loaded.header, "SeriesInstanceUID", ""))
                if loaded.header is not None else "")
        )
        if (self._planes and new_uid
                and getattr(self, "_loaded_uid", "") == new_uid):
            return
        # A genuinely new series starts in its native orientation (clear any
        # Rt90/flip AND free drag-rotation left over from the previous image).
        for c in (self.canvas, self.canvas2):
            c.reset_orient()
            c.set_free_rotation(0.0)
        # Switching to a DIFFERENT series within the same viewer: save
        # the frame we were on for the outgoing series so a later
        # return to it picks up at that frame, not frame 0.
        if self._loaded_uid and self._planes:
            self._frame_by_series[self._loaded_uid] = self._frame
            self._range_by_series[self._loaded_uid] = (
                self._range_start, self._range_end
            )
        self._loaded_uid = new_uid
        self._stop_prefetch()
        self._buffer_timer.stop()
        self._planes = list(loaded.xa_planes or [])
        # A freshly loaded series starts forward; reset the Reverse toggle
        # silently (don't fire _toggle_reverse — the planes are already fwd).
        self._reversed = False
        self.reverse_btn.blockSignals(True)
        self.reverse_btn.setChecked(False)
        self.reverse_btn.blockSignals(False)
        self._header = loaded.header
        # Remembered frame for the incoming series (clamped below once we
        # know its length); a NEVER-visited series starts on its MIDDLE
        # frame (CT-2D-style initial preview — applied once n is known).
        remembered = self._frame_by_series.get(new_uid)
        self._frame = remembered if remembered is not None else 0
        self._active = 0
        # A freshly loaded biplane series defaults to "Bi" (both planes);
        # single-plane series ignore this (_dual gates on _is_biplane).
        self._want_dual = True
        self._window = loaded.window or 1.0
        self._level = loaded.level or 0.0
        # Remember this load's W/L so the popup's Reset can restore it.
        self._window_init = self._window
        self._level_init = self._level
        self._fps = loaded.cine_fps or DEFAULT_CINE_FPS
        self._is_color = bool(loaded.is_color)

        # Window/level is meaningless for RGB — disable the sliders for
        # color series; otherwise base their span on the decoded frame 0.
        for s in (self.win_slider, self.lvl_slider):
            s.blockSignals(True)
        if self._is_color:
            self.win_slider.setEnabled(False)
            self.lvl_slider.setEnabled(False)
        else:
            self.win_slider.setEnabled(True)
            self.lvl_slider.setEnabled(True)
            stacked = np.concatenate(
                [p.volume[0].ravel() for p in self._planes]
            )
            vmin = float(stacked.min())
            vmax = float(stacked.max())
            span = max(vmax - vmin, 1.0)
            self.win_slider.setRange(1, int(span * 2))
            self.lvl_slider.setRange(int(vmin - span), int(vmax + span))
            # Sticky override: if the user has set a custom W/L, apply it here
            # (clamped to this series' slider range) instead of the series'
            # own default — so the same W/L carries across every image until
            # Reset. _window_init/_level_init keep the SERIES default so Reset
            # still restores it.
            if self._wl_override is not None:
                ow, ol = self._wl_override
                self._window = float(min(max(int(round(ow)),
                                             self.win_slider.minimum()),
                                         self.win_slider.maximum()))
                self._level = float(min(max(int(round(ol)),
                                            self.lvl_slider.minimum()),
                                        self.lvl_slider.maximum()))
            self.win_slider.setValue(int(self._window))
            self.lvl_slider.setValue(int(self._level))
        for s in (self.win_slider, self.lvl_slider):
            s.blockSignals(False)
        self._sync_wl_enabled()
        self._refresh_wl_lut()

        n = max(p.volume.shape[0] for p in self._planes)
        if remembered is None and not self.play_btn.isChecked():
            # First open of this series (and not mid-playback of a series
            # switch): show the MIDDLE frame as the initial preview. Play
            # rewinds to the Play-range start anyway (see _toggle_play).
            self._frame = n // 2
        # Clamp the remembered frame index to the new series' length.
        self._frame = max(0, min(self._frame, n - 1))
        self.frame_slider.blockSignals(True)
        self.frame_slider.setMaximum(n - 1)
        self.frame_slider.setValue(self._frame)
        self.frame_slider.blockSignals(False)
        # A single-image series (seek bar 1/1) can't play — grey out Play and
        # stop any running playback; multi-frame cines re-enable it. Modality-
        # agnostic: every cine (XA/IVUS/US/NM/…) loads through here.
        single = n <= 1
        if single and self.play_btn.isChecked():
            self.play_btn.setChecked(False)
        self.play_btn.setEnabled(not single)
        # A newly loaded series always starts playback from the Play-range
        # start; "resume from Pause" only applies within one series. (Set
        # AFTER the setChecked above, whose toggled handler flips it True.)
        self._play_resume = False
        # Grey the seek handle's inner dot when there's nothing to play, so it
        # no longer looks like an active control next to the greyed Play button.
        self._seek_playable = not single
        self._refresh_seek_style()
        self.fps_spin.setValue(self._fps)

        # Restore (or default-to-full) this series' Play range and sync the
        # marker strip. Single-frame series have no range to set — hide the
        # strip. Tell the shell either way so its MP4-range map is current.
        lo, hi = self._range_by_series.get(new_uid, (0, n - 1))
        lo = max(0, min(int(lo), n - 1))
        hi = max(lo, min(int(hi), n - 1))
        self._range_start, self._range_end = lo, hi
        self._range_marks.set_bounds(lo, hi)
        self._range_marks.setVisible(not single)
        self.play_range_changed.emit(new_uid, lo, hi, n)

        for c in (self.canvas, self.canvas2):
            c.set_spacing(loaded.spacing_mm)
            c.clear_measurements()

        kind = (
            f"{t('biplane')}: {' + '.join(p.name for p in self._planes)}"
            if self._is_biplane
            else t("single plane")
        )
        cal = t("calibrated") if loaded.spacing_mm else t("uncalibrated (px)")
        tone = t("color") if self._is_color else t("grayscale")
        self.title_label.setText(
            f"{title}   |   {t('{n} frame(s)', n=n)}   |   {kind}   "
            f"|   {tone}   |   {cal}"
        )

        self._relayout()
        self._refresh_overlay()
        # Re-cap the chrome + repaint the seek bar once the (re)layout settles,
        # so a series loaded into an already-visible pane also shows the full bar
        # with no nudge (showEvent covers the first-show case). Multi-tick for a
        # biplane pane whose two canvases lay out over a couple of ticks.
        for _delay in (0, 30, 120):
            QTimer.singleShot(_delay, self._settle_chrome)
        # Read this series' ECG (if any) and prime the strip — hidden until V.
        self._read_ecg_for_series()

        # Warm the rest of the cine in the background for smooth playback;
        # any frame reached before that is decoded on demand by .frame().
        self._prefetch = _Prefetcher(
            self._planes, lambda: self._timer.isActive(), self
        )
        self._prefetch.start()

    def snapshot(self):
        """A QPixmap of just the cine image(s) — no toolbars — for the shell's
        memory-saving 'still' pane. The XA canvas is plain-Qt painting so a
        direct grab is reliable and WYSIWYG (correct aspect, overlay at its
        displayed size). Only visible plane canvases are captured (both, side by
        side, in biplane Bi view)."""
        from PyQt6.QtGui import QColor, QImage, QPainter, QPixmap
        cs = [c for c in (self.canvas, self.canvas2)
              if c is not None and c.isVisible()]
        imgs = [p.toImage() for p in (c.grab() for c in cs)
                if p is not None and not p.isNull()]
        if not imgs:
            return None
        if len(imgs) == 1:
            return QPixmap.fromImage(imgs[0])
        h = max(i.height() for i in imgs)
        w = sum(i.width() for i in imgs) + 2 * (len(imgs) - 1)
        out = QImage(w, h, QImage.Format.Format_RGB32)
        out.fill(QColor(0, 0, 0))
        painter = QPainter(out)
        x = 0
        for i in imgs:
            painter.drawImage(x, 0, i)
            x += i.width() + 2
        painter.end()
        return QPixmap.fromImage(out)

    def clear(self) -> None:
        self._timer.stop()
        self._buffer_timer.stop()
        self.play_btn.setChecked(False)
        self._stop_prefetch()
        self._planes = []
        self._header = None
        self._loaded_uid = ""
        self._frame_by_series.clear()
        self._range_by_series.clear()
        self._range_start = self._range_end = 0
        self._range_marks.setVisible(False)
        self._ecg_trace = None
        self._ecg_available = False
        self._ecg_visible = False
        self._ecg_strip.set_trace(None)
        self._ecg_strip.setVisible(False)
        self.canvas2.hide()
        self.plane_bar.hide()
        self.title_label.setText("—")
        self.readout.setText("")
        for c in (self.canvas, self.canvas2):
            c.set_overlay([])

    # ----------------------------------------------------- DICOM-tag overlay
    def current_header(self):
        """Metadata of the loaded series (None if nothing loaded)."""
        return self._header

    def set_tag_keywords(self, keywords) -> None:
        """Set which DICOM tags overlay the image (shell-owned selection)."""
        self._tag_keywords = list(keywords or [])
        self._refresh_overlay()

    def set_anonymized(self, on: bool) -> None:
        self._anon = bool(on)
        self._refresh_overlay()

    def _refresh_overlay(self) -> None:
        # Map each canvas to the plane it is ACTUALLY showing so the DICOM-tag
        # overlay matches the image. In Bi mode canvas→plane 0, canvas2→plane
        # 1; in single (Lt/Rt) mode the visible canvas shows self._active, so
        # Rt must read plane 1's header (not plane 0's). Each XAPlane keeps
        # its own ``_ds``.
        if self._dual:
            plane_for = {0: 0, 1: 1}
        else:
            active = (min(self._active, len(self._planes) - 1)
                      if self._planes else 0)
            plane_for = {0: active}
        for ci, c in enumerate((self.canvas, self.canvas2)):
            pi = plane_for.get(ci)
            if pi is not None and pi < len(self._planes):
                ds = self._planes[pi]._ds
            else:
                ds = self._header
            c.set_overlay(
                overlay_lines(ds, self._tag_keywords, anonymized=self._anon)
            )

    # ----------------------------------------------------- play/stop API
    def play(self) -> None:
        self.play_btn.setChecked(True)

    def stop(self) -> None:
        self.play_btn.setChecked(False)

    # ----------------------------------------------- step / speed API (T/R/D/S)
    def step_frame(self, delta: int) -> None:
        """One-frame nudge in either direction. Stops playback so the
        user can scrub past the last frame without it wrapping back
        round (matches the spec: T = +1, R = -1)."""
        if not self._planes:
            return
        self.stop()
        n = max(p.volume.shape[0] for p in self._planes)
        if n < 1:
            return
        # Nudge stays inside the Play range, matching the scrub clamp.
        self._frame = max(
            self._range_start,
            min(self._frame + int(delta), self._range_end),
        )
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(self._frame)
        self.frame_slider.blockSignals(False)
        self._render()
        if not self._suspend_frame_signal:
            self.frame_changed.emit(self._frame)

    def toggle_play_speed(self) -> None:
        """D: stopped → play 1×; 1× → 2×; 2× → 1×. (S = stop separately.)"""
        if not self._planes:
            return
        if not self.play_btn.isChecked():
            # Not playing: start at 1×.
            self._play_speed = 1.0
            self._apply_play_interval()
            self.play()
            return
        # Already playing: cycle 1 ↔ 2.
        self._play_speed = 2.0 if self._play_speed < 1.5 else 1.0
        self._apply_play_interval()
        # Live-update the timer if it is currently active.
        if self._timer.isActive():
            self._start_cine_timer()

    def toggle_ecg(self) -> None:
        """V: turn the ECG strip ON/OFF. The choice PERSISTS across series
        (Next/Prev) until toggled again. When ON the strip stays visible on
        every series — showing that series' ECG, or 'No ECG' if it has none."""
        self._ecg_on = not self._ecg_on
        self._apply_ecg_visibility()
        if self._ecg_on:
            lab = (self._ecg_trace.label if (self._ecg_available
                                             and self._ecg_trace) else "No ECG")
            self.readout.setText(f"ECG: ON · {lab}")
        else:
            self.readout.setText("ECG: OFF")

    def _frame_time_ms(self, ds) -> float:
        """Per-frame duration (ms) for mapping a frame onto the ECG time
        axis: the DICOM FrameTime when present, else 1000 / cine-fps."""
        if ds is not None:
            ft = getattr(ds, "FrameTime", None)
            try:
                if ft is not None:
                    v = float(ft)
                    if v > 0:
                        return v
            except (TypeError, ValueError):
                pass
        fps = float(self._fps or 0.0)
        return 1000.0 / fps if fps > 0 else 0.0

    def _ecg_fraction(self, frame: int) -> float:
        """Cursor position (0..1) along the ECG for cine *frame*.

        When the ECG sampling rate and the cine frame time are both known,
        map by absolute acquisition time (frame i → i·FrameTime → t/duration)
        so the cursor lands on the physiologically correct sample. Otherwise
        (legacy curves with no stated rate) fall back to a proportional map
        that stretches the trace across the whole cine."""
        n = max((p.volume.shape[0] for p in self._planes), default=1)
        if n <= 1:
            return 0.0
        t = self._ecg_trace
        if (t is not None and t.fs > 0 and self._ecg_frame_time_ms > 0
                and t.duration_s > 0):
            sec = frame * self._ecg_frame_time_ms / 1000.0
            return max(0.0, min(sec / t.duration_s, 1.0))
        return frame / (n - 1)

    def _read_ecg_for_series(self) -> None:
        """Read this series' ECG (Waveform Sequence or legacy Curve Data)
        from the metadata header and prime the strip, then RE-APPLY the user's
        persistent ON/OFF choice — so navigating Next/Prev keeps the strip on
        (showing this series' ECG, or 'No ECG' if it has none) instead of
        resetting it off each time."""
        self._ecg_trace = None
        self._ecg_available = False
        ds = self._header
        if ds is None and self._planes:
            ds = getattr(self._planes[0], "_ds", None)
        self._ecg_frame_time_ms = self._frame_time_ms(ds)
        trace = None
        try:
            trace = read_ecg(ds)
        except Exception:
            trace = None
        if trace is not None and trace.n >= 2:
            self._ecg_trace = trace
            self._ecg_available = True
            self._ecg_strip.set_trace(trace)
        else:
            self._ecg_strip.set_trace(None)      # strip paints "No ECG"
        self._apply_ecg_visibility()

    def _apply_ecg_visibility(self) -> None:
        """Show/hide the ECG strip per the persistent ON/OFF choice. When ON the
        strip is always shown (it renders the trace, or 'No ECG' if absent)."""
        self._ecg_visible = self._ecg_on
        self._ecg_strip.setVisible(self._ecg_on)
        if self._ecg_on and self._ecg_available and self._ecg_trace is not None:
            self._ecg_strip.set_cursor_fraction(self._ecg_fraction(self._frame))

    def _effective_fps(self) -> float:
        return float(self._fps) * float(getattr(self, "_play_speed", 1.0))

    def _apply_play_interval(self) -> None:
        """No-op when the timer is stopped; live-changes the cine speed
        when playing. Kept so toggle_play_speed reads as intent."""
        return

    # ------------------------------------------------------------- internals
    def _stop_prefetch(self) -> None:
        """Signal the prefetch thread to stop AND schedule its destruction,
        so stepping through many series never accumulates finished threads.

        IMPORTANT: a QThread that is only *parented* to the viewer is NOT
        reaped when it finishes — Qt destroys children only when the PARENT
        dies. The viewer is reused for the whole session, so every prefetcher
        ever created used to survive as a live child, each pinning its series'
        full decoded frame volumes (the ``np.zeros`` clip buffer) plus the
        retained pydicom datasets. Stepping through dozens of series with F/A
        then grew host memory without bound — and left several detached threads
        decoding at once (JPEG decode holds the GIL) → rendering freeze → crash.
        Fix: explicitly ``deleteLater()`` the thread — at once if it already
        stopped, otherwise on its ``finished`` signal — which frees the QThread
        object and everything it retained as soon as ``run()`` returns.

        We still don't BLOCK the UI thread: prefetch_planes checks
        ``should_stop`` between frames (~10-30 ms), so a short best-effort
        ``wait`` covers a single in-flight decode while keeping rapid
        Next/Prev feeling instant."""
        pf = self._prefetch
        self._prefetch = None
        if pf is None:
            return
        pf.stop()
        # Reap when run() returns (covers the still-decoding case without
        # blocking here). Safe to also deleteLater() below if it's already
        # done — Qt collapses repeated deleteLater() into one deletion.
        pf.finished.connect(pf.deleteLater)
        # 80 ms is comfortably above one decoded frame on the slow JPEG paths
        # and well below the user's perceived-instant ~150 ms threshold.
        pf.wait(80)
        if not pf.isRunning():
            pf.deleteLater()

    def _refresh_wl_lut(self) -> None:
        """(Re)build the W/L lookup table for the current grayscale
        cine. Call when the series or window/level changes."""
        self._wl_lut = None
        if self._is_color or not self._planes:
            return
        # Size the table to cover EVERY plane's value range, not just
        # plane 0's. Planes can differ in integer width (some vendors store
        # an 8-bit and a 16-bit copy of the same still under one SeriesUID);
        # a table built for the 8-bit plane (256 entries) crashed when a
        # 16-bit frame indexed past its end. A non-integer (float) plane
        # can't be tabled at all → leave the LUT off (apply_window path).
        dts = [p.volume.dtype for p in self._planes]
        if not all(np.issubdtype(dt, np.integer) for dt in dts):
            return
        vmin = min(int(np.iinfo(dt).min) for dt in dts)
        vmax = max(int(np.iinfo(dt).max) for dt in dts)
        built = _build_wl_lut(vmin, vmax, self._window, self._level)
        if built is not None:
            self._wl_lut, self._wl_off = built

    def _frame_of(self, plane: XAPlane) -> np.ndarray:
        f = plane.frame(self._frame)
        if getattr(plane, "is_color", False):
            return f  # already display-ready uint8 RGB
        if (
            self._wl_lut is not None
            and np.issubdtype(f.dtype, np.integer)
        ):
            # Fast path: one array gather instead of float math/clip. Index in
            # a wide int — a signed dtype (e.g. int16 MR/PSIR, _wl_off=32768)
            # would otherwise overflow when the offset is added (NumPy 2 / NEP50
            # raises OverflowError instead of upcasting), which crashed the app.
            if self._wl_off:
                return self._wl_lut[f.astype(np.intp) + self._wl_off]
            return self._wl_lut[f]
        return apply_window(f, self._window, self._level)

    @staticmethod
    def _plane_angles(plane) -> tuple[float, float] | None:
        """(PositionerPrimary, Secondary) of a plane's dataset, or None when
        either tag is missing — used to stamp the angle onto measurements so
        Coaxial-Eval knows the exact view each line was drawn on."""
        ds = getattr(plane, "_ds", None)
        if ds is None:
            return None

        def _f(name):
            try:
                v = float(getattr(ds, name, float("nan")))
                return None if math.isnan(v) else v
            except (TypeError, ValueError):
                return None

        b = _f("PositionerPrimaryAngle")
        a = _f("PositionerSecondaryAngle")
        return (b, a) if (b is not None and a is not None) else None

    @classmethod
    def _proj_angle(cls, plane) -> tuple[float, float] | None:
        """The angle 「Copy Proj.Angle」 copies: the plane's, or None for a
        rotational run (its angle changes frame by frame — user
        2027-01-02)."""
        from multi_dicomviewer.ui import proj_angle as _pa
        if _pa.is_rotational(getattr(plane, "_ds", None)):
            return None
        return cls._plane_angles(plane)

    def _render(self):
        if not self._planes:
            return
        # Nearest-neighbour upscaling while the cine timer runs (smoothing every
        # frame is a real per-frame cost on a high-DPI display); crisp bilinear
        # when paused. set_fast_scaling only repaints on an actual change, so
        # this is free to call each frame.
        fast = self._timer.isActive() or self._seeking
        self.canvas.set_fast_scaling(fast)
        self.canvas2.set_fast_scaling(fast)
        if self._dual:
            self.canvas.set_frame(self._frame_of(self._planes[0]))
            self.canvas2.set_frame(self._frame_of(self._planes[1]))
            self.canvas.view_angles = self._plane_angles(self._planes[0])
            self.canvas2.view_angles = self._plane_angles(self._planes[1])
            self.canvas.proj_angle = self._proj_angle(self._planes[0])
            self.canvas2.proj_angle = self._proj_angle(self._planes[1])
        else:
            self._active = min(self._active, len(self._planes) - 1)
            self.canvas.set_frame(self._frame_of(self._planes[self._active]))
            self.canvas.view_angles = self._plane_angles(
                self._planes[self._active]
            )
            self.canvas.proj_angle = self._proj_angle(
                self._planes[self._active])
        n = max(p.volume.shape[0] for p in self._planes)
        # Reverse keeps the ORIGINAL frame numbers (user 2026-11-22): seek bar
        # at the left end = frame n, right end = frame 1.
        shown = (n - self._frame) if self._reversed else (self._frame + 1)
        self.frame_lbl.setText(f"{shown}/{n}")
        # Keep the ECG cursor in step with the displayed frame.
        if self._ecg_visible and self._ecg_trace is not None:
            self._ecg_strip.set_cursor_fraction(self._ecg_fraction(self._frame))

    def _next_frame(self):
        if not self._planes:
            return
        # Loop within the Play range [start, end] instead of the whole
        # series, so playback stays inside the user-set window.
        lo, hi = self._range_start, self._range_end
        span = hi - lo + 1
        if span <= 1:
            return
        # Wall-clock target: advance to the frame real time says we should be
        # on, given the tempo set when the timer (re)started. A timer tick that
        # arrives late — macOS starves timers while the mouse is moving — then
        # jumps to the right position instead of the cine slowing to a crawl /
        # stalling. On Windows (precise, on-time ticks) this resolves to the
        # usual +1 per tick, so behaviour there is unchanged.
        fps = max(self._effective_fps(), 1e-3)
        elapsed = int((time.perf_counter() - self._cine_t0) * fps)
        nxt = lo + (self._cine_f0 - lo + max(0, elapsed)) % span
        if nxt == self._frame:
            return                      # not yet time for a new frame
        if self._dual:
            shown = self._planes
        else:
            self._active = min(self._active, len(self._planes) - 1)
            shown = [self._planes[self._active]]
        # Don't decode on the UI thread mid-cine: if the prefetch hasn't
        # warmed the target frame yet, hold (the timer keeps firing and
        # re-checks). The paced prefetch warms far faster than any cine fps,
        # so this only briefly holds at the very start; once warm it plays
        # straight from cache.
        if not all(p.is_ready(nxt) for p in shown):
            return
        self._frame = nxt
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(self._frame)
        self.frame_slider.blockSignals(False)
        self._render()
        if not self._suspend_frame_signal:
            self.frame_changed.emit(self._frame)

    def _shown_planes(self) -> list[XAPlane]:
        if self._dual:
            return self._planes
        self._active = min(self._active, len(self._planes) - 1)
        return [self._planes[self._active]]

    def _buffered_enough(self) -> bool:
        """True once the prefetch has decoded ~1 s of cine ahead of the
        play head on every shown plane (so playback runs from cache and
        the prefetch is finishing the tail far ahead, never contending
        with the timer). prefetch is strictly in index order, so the
        furthest needed frame being ready implies all earlier ones are."""
        if not self._planes:
            return False
        n = max(p.volume.shape[0] for p in self._planes)
        need = min(n - 1, max(2, int(round(self._fps))))
        last = min(self._frame + need, n - 1)
        return all(p.is_ready(last) for p in self._shown_planes())

    def set_play_gate(self, fn) -> None:
        """Shell sets a callback ``fn(viewer) -> bool``; returning False vetoes
        starting playback (e.g. the simultaneous-play cap). fn shows its own
        message."""
        self._play_gate = fn

    def is_playing(self) -> bool:
        """True while this viewer's cine is engaged (Play button down)."""
        return self.play_btn.isChecked()

    def _toggle_play(self, on: bool):
        self._on_user_interaction()
        n = max((p.volume.shape[0] for p in self._planes), default=0)
        if n < 2:
            self.play_btn.setChecked(False)
            return
        # Shell cap on simultaneous playback: if vetoed, snap the button back
        # to "Play" and do nothing (the gate already told the user why).
        if on and self._play_gate is not None and not self._play_gate(self):
            self.play_btn.blockSignals(True)
            self.play_btn.setChecked(False)
            self.play_btn.blockSignals(False)
            self.play_btn.setText("▶ Play (D)")
            return
        self.play_btn.setText("⏸ Pause (S)" if on else "▶ Play (D)")
        if on:
            if not self._play_resume and self._frame != self._range_start:
                # Fresh play (not a resume after Pause): start from the
                # Play-range start, CT-2D-style — the mid-clip frame shown
                # on first open is only the initial preview.
                self.frame_slider.setValue(self._range_start)
            # Snap into the Play range before looping so a handle parked
            # outside [start, end] doesn't crawl up to it one frame at a time.
            if self._frame < self._range_start or self._frame > self._range_end:
                self.frame_slider.setValue(
                    max(self._range_start,
                        min(self._frame, self._range_end))
                )
            if self._buffered_enough():
                self._start_cine()
            else:
                self.frame_lbl.setText(t("⏳ Buffering…"))
                self._buffer_timer.start()
        else:
            # A manual Pause/Stop: the next Play resumes from this frame.
            # Forced stops that must NOT resume (new series) reset this in
            # load_series after their setChecked(False).
            self._play_resume = True
            self._buffer_timer.stop()
            self._timer.stop()
            if self._planes:
                self._render()                  # restore the "i/n" label

    def _buffer_poll(self):
        # Wait for a lead, but never wait past the prefetch finishing.
        if not self.play_btn.isChecked():       # paused while buffering
            self._buffer_timer.stop()
            return
        done = self._prefetch is None or not self._prefetch.isRunning()
        if self._buffered_enough() or done:
            self._buffer_timer.stop()
            self._start_cine()

    def _start_cine(self):
        self._render()                          # also restores the label
        self._start_cine_timer()

    def _start_cine_timer(self) -> None:
        """(Re)start the cine timer AND reset the wall-clock baseline to the
        current frame/time. Call this anywhere the timer (re)starts (play,
        speed change, fps change) so _next_frame's catch-up maths reference the
        new tempo from 'now', not a stale origin."""
        self._cine_t0 = time.perf_counter()
        self._cine_f0 = self._frame
        self._timer.start(int(1000.0 / max(self._effective_fps(), 1e-3)))

    def _on_seek_begin(self) -> None:
        """Seek handle pressed — switch the cross-section to fast upscaling so
        scrubbing a long pull-back stays smooth (see _render)."""
        self._on_user_interaction()
        self._seeking = True

    def _on_seek_end(self) -> None:
        """Seek handle released — settle the final frame at crisp bilinear,
        cancelling any pending coalesced render."""
        self._seeking = False
        self._seek_render_pending = False
        self._render()
        if not self._suspend_frame_signal:
            self.frame_changed.emit(self._frame)

    def _seek(self, value: int):
        # Keep the handle inside the Play range — dragging past either
        # marker sticks at it ("シークバーの移動範囲も開始点と終了点の範囲に").
        clamped = max(self._range_start, min(int(value), self._range_end))
        if clamped != value:
            self.frame_slider.blockSignals(True)
            self.frame_slider.setValue(clamped)
            self.frame_slider.blockSignals(False)
            value = clamped
        self._frame = value
        # If the user seeks WHILE playing, re-base the wall-clock so the cine
        # continues from the new position instead of _next_frame snapping back
        # to where the old baseline says it should be.
        if self._timer.isActive():
            self._cine_t0 = time.perf_counter()
            self._cine_f0 = self._frame
        # Coalesce: a 4000+-frame slider fires many valueChanged per mouse
        # move; rendering each one can't keep up and the handle lags the
        # cursor. Update the model now but render once on the next event-loop
        # pass, collapsing a burst of steps into a single paint of the latest
        # frame. The slider widget itself repaints immediately, so the handle
        # tracks the mouse while the image catches up a tick later.
        if not self._seek_render_pending:
            self._seek_render_pending = True
            QTimer.singleShot(0, self._flush_seek_render)

    def _flush_seek_render(self) -> None:
        """Render the latest sought frame (deferred from _seek). A no-op if a
        release already settled it (pending cleared in _on_seek_end)."""
        if not self._seek_render_pending:
            return
        # While the handle is held, NEVER block-decode a cold frame on the UI
        # thread: a compressed frame is ~10-15 ms and the JPEG codec holds the
        # GIL, and XAPlane.frame() takes a lock shared with the background
        # prefetch — so a synchronous decode here stalls the whole window. With
        # several series loaded across a multi-pane (2×3) grid the prefetch is
        # spread thin, scrub targets are far more often cold, and the stalls
        # pile up into a freeze. Hold instead: poll until the prefetch warms the
        # target (the strip keeps showing the last decoded frame), and let
        # _on_seek_end settle — and decode once — on release.
        if self._seeking and not self._seek_frame_ready():
            self._seek_render_pending = True
            QTimer.singleShot(40, self._flush_seek_render)
            return
        self._seek_render_pending = False
        self._render()
        if not self._suspend_frame_signal:
            self.frame_changed.emit(self._frame)

    def _seek_frame_ready(self) -> bool:
        """True when the current frame is already decoded on every shown plane
        — so rendering it won't block-decode on the UI thread."""
        return all(p.is_ready(self._frame) for p in self._shown_planes())

    def _toggle_reverse(self, on: bool) -> None:
        """Reverse the whole cine's frame order in place (distal↔proximal), so
        play / seek / CoSync all run the other way. The physically-shown frame
        is kept, and the Play range is mirrored. No-op with no multi-frame
        cine."""
        self._reversed = bool(on)
        if not self._planes:
            return
        n = max((p.total_frames for p in self._planes), default=0)
        if n <= 1:
            return
        self._stop_prefetch()                     # pause background decode
        for p in self._planes:
            p.reverse()
        self._frame = n - 1 - self._frame         # keep the same frame on screen
        self._range_start, self._range_end = (n - 1 - self._range_end,
                                              n - 1 - self._range_start)
        if self._loaded_uid:
            self._range_by_series[self._loaded_uid] = (self._range_start,
                                                       self._range_end)
        self._range_marks.set_bounds(self._range_start, self._range_end)
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(self._frame)
        self.frame_slider.blockSignals(False)
        self.play_range_changed.emit(self._loaded_uid, self._range_start,
                                     self._range_end, n)
        self._render()
        # Restart the background prefetch over the reversed frames.
        self._prefetch = _Prefetcher(
            self._planes, lambda: self._timer.isActive(), self)
        self._prefetch.start()
        if not self._suspend_frame_signal:
            self.frame_changed.emit(self._frame)

    def _reset_play_range(self) -> None:
        """One-click reset of the Play range back to the whole clip — fired
        by clicking the 'frame/total' readout. No-op for single-frame
        series (which have no range)."""
        n = max((p.volume.shape[0] for p in self._planes), default=0)
        if n <= 1:
            return
        lo, hi = 0, n - 1
        if (self._range_start, self._range_end) == (lo, hi):
            return                              # already full — nothing to do
        self._range_start, self._range_end = lo, hi
        if self._loaded_uid:
            self._range_by_series[self._loaded_uid] = (lo, hi)
        self._range_marks.set_bounds(lo, hi)
        self.play_range_changed.emit(self._loaded_uid, lo, hi, n)
        self.readout.setText(t("Play range reset: all {n} frames", n=n))

    def _on_range_marks_changed(self, start: int, end: int) -> None:
        """A Play-range triangle was dragged. Store the new bounds, pull the
        current frame back inside them if it fell out, and tell the shell so
        the MP4 export range stays in step."""
        self._range_start, self._range_end = int(start), int(end)
        if self._loaded_uid:
            self._range_by_series[self._loaded_uid] = (start, end)
        if self._frame < start or self._frame > end:
            # setValue → _seek re-clamps and re-renders.
            self.frame_slider.setValue(max(start, min(self._frame, end)))
        n = max((p.volume.shape[0] for p in self._planes), default=0)
        self.play_range_changed.emit(self._loaded_uid, start, end, n)
        self.readout.setText(
            t("Play range: frames {a}–{b} ({count} of {n})",
              a=start + 1, b=end + 1, count=end - start + 1, n=n)
        )

    def goto_frame(self, idx: int) -> None:
        """External entry point (used by MultiSync) to move to a frame
        without re-emitting frame_changed — prevents an A→B→A echo loop
        when both views drive each other."""
        if not self._planes:
            return
        n = max(p.volume.shape[0] for p in self._planes)
        idx = max(0, min(int(idx), n - 1))
        if idx == self._frame:
            return
        self._suspend_frame_signal = True
        try:
            self._frame = idx
            self.frame_slider.blockSignals(True)
            self.frame_slider.setValue(self._frame)
            self.frame_slider.blockSignals(False)
            self._render()
        finally:
            self._suspend_frame_signal = False

    # ---- Case Presentation: full 2-D view-state capture / restore ------
    def capture_view_state(self) -> dict:
        """Full 2-D display state for the Case Presentation tool: frame +
        zoom/pan + window/level. (IVUS extends this with the long-axis angle.)"""
        st = {
            "kind": "xa",
            "frame": int(getattr(self, "_frame", 0)),
            "window": float(self._window),
            "level": float(self._level),
            "zoom": float(getattr(self.canvas, "_zoom", 1.0)),
            "pan": list(getattr(self.canvas, "_pan", [0.0, 0.0])),
        }
        if self._wl_override is not None:
            st["wl_override"] = [float(self._wl_override[0]),
                                 float(self._wl_override[1])]
        return st

    def restore_view_state(self, st: dict) -> None:
        """Re-apply a state from capture_view_state (best effort — never
        raises so a re-display always at least shows the series)."""
        if not isinstance(st, dict):
            return
        try:
            w, lv = st.get("window"), st.get("level")
            if w is not None and lv is not None:
                self._window, self._level = float(w), float(lv)
                self._wl_override = (self._window, self._level)
                for sl, val in (
                        (getattr(self, "win_slider", None), self._window),
                        (getattr(self, "lvl_slider", None), self._level)):
                    if sl is not None:
                        sl.blockSignals(True)
                        sl.setValue(int(val))
                        sl.blockSignals(False)
                if hasattr(self, "_update_wl_labels"):
                    self._update_wl_labels()
                self._refresh_wl_lut()
            zoom, pan = st.get("zoom"), st.get("pan")
            for c in (getattr(self, "canvas", None),
                      getattr(self, "canvas2", None)):
                if c is None:
                    continue
                if zoom is not None:
                    c._zoom = float(zoom)
                if pan is not None and len(pan) == 2:
                    c._pan = [float(pan[0]), float(pan[1])]
            fr = st.get("frame")
            if fr is not None:
                self.goto_frame(int(fr))
            self._render()
            for c in (getattr(self, "canvas", None),
                      getattr(self, "canvas2", None)):
                if c is not None:
                    c.update()
        except Exception:                                # noqa: BLE001
            pass

    def _set_fps(self, fps: float):
        self._fps = fps
        if self._timer.isActive():
            self._start_cine_timer()

    def _wl_changed(self):
        self._window = float(self.win_slider.value())
        self._level = float(self.lvl_slider.value())
        # A user W/L change becomes the sticky override applied to every series
        # loaded afterwards, until Reset. (Programmatic slider sets during load
        # block signals, so this only fires on a real user drag.)
        self._wl_override = (self._window, self._level)
        self._update_wl_labels()
        self._refresh_wl_lut()
        self._render()

    # -------------------------------------------------- measure toolbar
    def _build_measure_bar(self) -> QWidget:
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(6, 2, 6, 2)
        self._measure_lbl = QLabel(t("Measure:"))
        row.addWidget(self._measure_lbl)
        self._meas_btns: dict[str, QPushButton] = {}
        for label, key in (
            ("Line", "line"), ("Polyline", "polyline"),
            ("Ellipse", "ellipse"), ("Polygon", "polygon"),
            ("Angle", "angle"),
        ):
            b = QPushButton(label)
            b.setCheckable(True)
            b.clicked.connect(lambda _c, k=key: self._set_measure_type(k))
            self._meas_btns[key] = b
            row.addWidget(b)
        # Compare two Ellipse/Polygon: %Area (%PA) and/or radial gap (Thickness)
        # — same flow as the CT viewers. Right of Angle, Clear All Result after.
        self._cmp_btn = QPushButton(t("Compare"))
        self._cmp_btn.setCheckable(True)
        self._cmp_btn.setToolTip(
            t("Compare two Ellipse/Polygon: click the two shapes, then pick %PA "
              "and/or Thickness"))
        self._cmp_btn.clicked.connect(self._toggle_compare)
        row.addWidget(self._cmp_btn)
        # Hide/Show ALL results (lines + region colours + text) at once, between
        # Compare and Clear All Result. Disabled when there is nothing to hide.
        self._hideall_btn = QPushButton(t("Hide All Result"))
        self._hideall_btn.setToolTip(
            t("Hide / Show every measurement line, region colour and result text"))
        self._hideall_btn.setStyleSheet(                      # light grey, black
            "background:#bdbdbd;color:#101010;")
        self._hideall_btn.clicked.connect(self._toggle_hide_all)
        row.addWidget(self._hideall_btn)
        self._clearall_btn = QPushButton(t("Clear All Result"))
        self._clearall_btn.setToolTip(
            t("Clear all measurements and comparison results"))
        self._clearall_btn.setStyleSheet(
            "background:#6e6e6e;color:#d8d8d8;")  # dark grey, white
        self._clearall_btn.clicked.connect(self._clear_measurements)
        row.addWidget(self._clearall_btn)
        self._meas_hint_lbl = QLabel(
            t("  Left-click = add point /"
              " right-click finishes Polyline / Polygon")
        )
        row.addWidget(self._meas_hint_lbl)
        row.addStretch(1)
        # A canvas that finishes/cancels a Compare un-checks the button; any
        # change to the result set refreshes the Hide/Show-All button.
        for c in (self.canvas, self.canvas2):
            c.compare_finished.connect(self._on_compare_finished)
            c.results_changed.connect(self._update_hideall_btn)
            c.measurement_done.connect(lambda _m: self._update_hideall_btn())
        self._update_hideall_btn()
        return bar

    def _toggle_hide_all(self):
        hide = not getattr(self.canvas, "_results_hidden", False)
        for c in (self.canvas, self.canvas2):
            c._results_hidden = hide
            if not hide:
                # Show All → reveal EVERYTHING, including results that were
                # individually hidden, regardless of their per-item Hide.
                for m in c.measures:
                    m.pop("hidden", None)
                for cmp in c._compares:
                    cmp.pop("hidden", None)
            c.update()
        self._update_hideall_btn()

    def _update_hideall_btn(self):
        btn = getattr(self, "_hideall_btn", None)
        if btn is None:
            return
        has = any(c.measures or c._compares
                  for c in (self.canvas, self.canvas2))
        hidden = getattr(self.canvas, "_results_hidden", False)
        btn.setEnabled(has)
        btn.setText(t("Show All Result") if hidden else t("Hide All Result"))

    def _toggle_compare(self):
        on = self._cmp_btn.isChecked()
        for c in (self.canvas, self.canvas2):
            c.set_compare_mode(on)

    def _on_compare_finished(self):
        self._cmp_btn.setChecked(False)
        for c in (self.canvas, self.canvas2):
            c.set_compare_mode(False)

    def _toggle_measure(self):
        self._on_user_interaction()
        on = self._meas_btn.isChecked()
        self._measure_bar.setVisible(on)
        if hasattr(self, "_grid_btn"):
            self._sync_mouse_grid()     # Measure-ON suspends the grid (and back)
        if on:
            self._clear_zoom_click()
            self._clear_zoom_rect()
            self._clear_drag_modes()
        if not on:
            for c in (self.canvas, self.canvas2):
                c.set_measure_type("")
                c.set_compare_mode(False)
            self._cmp_btn.setChecked(False)
            for b in self._meas_btns.values():
                b.setChecked(False)
                b.setStyleSheet("")

    def _set_measure_type(self, key: str):
        self._on_user_interaction()
        # Choosing a drawing tool cancels any active click-to-zoom / drag-zoom.
        self._clear_zoom_click()
        self._clear_zoom_rect()
        self._clear_drag_modes()
        for k, b in self._meas_btns.items():
            b.setChecked(k == key)
            b.setStyleSheet(
                "background:#1f77b4;color:black;" if k == key else ""
            )
        for c in (self.canvas, self.canvas2):
            c.set_measure_type(key)

    # -------------------------------------------------- click-to-zoom
    def _set_zoom_click(self, mode: str):
        """Toggle the 🔍+ / 🔍− click-to-zoom mode. Re-clicking the active
        button turns it off; switching modes turns the other off; enabling
        either cancels the measure tools."""
        self._on_user_interaction()
        btn = self._zoom_in_btn if mode == "in" else self._zoom_out_btn
        other = self._zoom_out_btn if mode == "in" else self._zoom_in_btn
        new_mode = mode if btn.isChecked() else ""
        other.setChecked(False)
        if new_mode:
            self._clear_zoom_rect()          # click-zoom cancels drag-zoom
            self._clear_drag_modes()
            if self._meas_btn.isChecked():
                self._meas_btn.setChecked(False)
                self._toggle_measure()
        self._style_zoom_btns()
        for c in (self.canvas, self.canvas2):
            c.set_zoom_click_mode(new_mode)

    def _clear_zoom_click(self):
        self._zoom_in_btn.setChecked(False)
        self._zoom_out_btn.setChecked(False)
        self._style_zoom_btns()
        for c in (self.canvas, self.canvas2):
            c.set_zoom_click_mode("")

    def _set_zoom_rect(self):
        """Toggle rubber-band (drag) zoom. Enabling it cancels click-to-zoom
        and the measure tools; each drag magnifies the boxed region."""
        self._on_user_interaction()
        on = self._zoom_rect_btn.isChecked()
        if on:
            self._clear_zoom_click()
            self._clear_drag_modes()
            if self._meas_btn.isChecked():
                self._meas_btn.setChecked(False)
                self._toggle_measure()
        self._style_zoom_btns()
        for c in (self.canvas, self.canvas2):
            c.set_zoom_rect_mode(on)

    def _clear_zoom_rect(self):
        btn = getattr(self, "_zoom_rect_btn", None)
        if btn is not None:
            btn.setChecked(False)
            self._style_zoom_btns()
        for c in (self.canvas, self.canvas2):
            c.set_zoom_rect_mode(False)

    def _style_zoom_btns(self):
        btns = [self._zoom_in_btn, self._zoom_out_btn]
        rb = getattr(self, "_zoom_rect_btn", None)
        if rb is not None:
            btns.append(rb)
        for b in btns:
            b.setStyleSheet(
                "background:#1f77b4;color:black;" if b.isChecked() else ""
            )

    def _reset_zoom(self):
        self._on_user_interaction()
        for c in (self.canvas, self.canvas2):
            c.reset_zoom()

    # -------------------------------------------------- drag zoom / W-L
    def _toggle_drag_zoom(self):
        """Arm/disarm drag-to-zoom (a left-drag on the image zooms). Turning it
        on cancels W/L-drag, click-zoom, rect-zoom and the measure tools."""
        self._on_user_interaction()
        if self._drag_zoom_btn.isChecked():
            self._drag_wl_btn.setChecked(False)
            self._clear_zoom_click()
            self._clear_zoom_rect()
            if self._meas_btn.isChecked():
                self._meas_btn.setChecked(False)
                self._toggle_measure()
        self._apply_drag_mode()

    def _toggle_drag_wl(self):
        """Arm/disarm drag-to-W/L (a left-drag changes window/level). Turning it
        on cancels Zoom-drag, click-zoom, rect-zoom and the measure tools."""
        self._on_user_interaction()
        if self._drag_wl_btn.isChecked():
            self._drag_zoom_btn.setChecked(False)
            self._clear_zoom_click()
            self._clear_zoom_rect()
            if self._meas_btn.isChecked():
                self._meas_btn.setChecked(False)
                self._toggle_measure()
        self._apply_drag_mode()

    def _apply_drag_mode(self):
        """Push the armed drag mode (zoom / wl / none) onto both canvases and
        restyle the buttons."""
        mode = ("zoom" if self._drag_zoom_btn.isChecked()
                else "wl" if self._drag_wl_btn.isChecked() else "rotate")
        for c in (self.canvas, self.canvas2):
            c.set_drag_mode(mode)
        self._style_drag_btns()

    def _style_drag_btns(self):
        for b in (getattr(self, "_drag_zoom_btn", None),
                  getattr(self, "_drag_wl_btn", None)):
            if b is not None:
                b.setStyleSheet(
                    "background:#1f77b4;color:black;" if b.isChecked()
                    else "QPushButton:checked { background:#1f77b4; color:black; }")

    def _clear_drag_modes(self):
        """Turn off both drag modes (called when another mouse mode takes over)."""
        for b in (getattr(self, "_drag_zoom_btn", None),
                  getattr(self, "_drag_wl_btn", None)):
            if b is not None:
                b.setChecked(False)
        self._style_drag_btns()
        for c in (self.canvas, self.canvas2):
            c.set_drag_mode("rotate")

    def _on_wl_drag(self, dx: float, dy: float):
        """W/L-mode drag: horizontal = window width, vertical = level (drag up
        raises it). Mirrors slider changes so the popup stays in sync and the
        change becomes the sticky override (applied to later series until
        Reset), matching a manual slider edit."""
        if not self.win_slider.isEnabled():
            return
        span = 512.0
        rng = max(1.0, abs(self._window)) + 1.0
        step = rng / span
        new_w = self._window + dx * step
        new_l = self._level - dy * step
        for s, val in ((self.win_slider, new_w), (self.lvl_slider, new_l)):
            v = int(round(max(s.minimum(), min(s.maximum(), val))))
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        self._window = float(self.win_slider.value())
        self._level = float(self.lvl_slider.value())
        self._wl_override = (self._window, self._level)
        self._update_wl_labels()
        self._refresh_wl_lut()
        self._render()

    # ------------------------------------------------------ live language switch
    def retranslate_ui(self) -> None:
        """Re-apply every persistent, user-facing string this viewer builds so a
        runtime language switch takes effect without a restart. Mirrors the
        constructor's ``t()`` calls exactly; two-state labels/tooltips are
        re-derived from the CURRENT state (never flipped). Safe to call with or
        without a series loaded — the toolbar may be built lazily, so every ref
        is guarded."""
        # ---- top series-nav toolbar ------------------------------------
        lbl = getattr(self, "_series_nav_lbl", None)
        if lbl is not None:
            lbl.setText(t("Series:"))
        nav_btns = getattr(self, "_nav_btns", None)
        if nav_btns:
            for b, tip in zip(nav_btns, (
                t("First series — shortcut: Shift+A"),
                t("Previous series — shortcut: A"),
                t("Next series — shortcut: F"),
                t("Last series — shortcut: Shift+F"),
            )):
                b.setToolTip(tip)

        btn = getattr(self, "_meas_btn", None)
        if btn is not None:
            btn.setText(t("📏 Measure"))
            btn.setToolTip(
                t("Toggle the measure bar (Line / Polyline / Ellipse / Polygon)")
            )
        btn = getattr(self, "_zoom_in_btn", None)
        if btn is not None:
            btn.setToolTip(
                t("Click-to-zoom IN — then click a point on the image to magnify "
                  "×1.1 centred on it (click again to zoom further)")
            )
        btn = getattr(self, "_zoom_reset_btn", None)
        if btn is not None:
            btn.setToolTip(t("Reset zoom to the original fit"))
        btn = getattr(self, "_zoom_out_btn", None)
        if btn is not None:
            btn.setToolTip(
                t("Click-to-zoom OUT — then click a point on the image to shrink "
                  "×0.9 centred on it")
            )
        btn = getattr(self, "_zoom_rect_btn", None)
        if btn is not None:
            btn.setToolTip(
                t("Drag-zoom — drag a rectangle over the image to magnify that "
                  "region to fill the view")
            )

        orient_btns = getattr(self, "_orient_btns", None)
        if orient_btns:
            for b, (label, tip) in zip(orient_btns, (
                (t("Rt90°"), t("Rotate the image 90° clockwise")),
                (t("Lt90°"), t("Rotate the image 90° counter-clockwise")),
                (t("Flip-H"), t("Flip horizontally (left-right mirror)")),
                (t("Flip-V"), t("Flip vertically (top-bottom)")),
            )):
                b.setText(label)
                b.setToolTip(tip)
        btn = getattr(self, "_wb_btn", None)
        if btn is not None:
            btn.setText(t("WB reverse"))
            btn.setToolTip(t("Invert grayscale (black↔white negative)"))
        btn = getattr(self, "_reset_orient_btn", None)
        if btn is not None:
            btn.setText(t("Reset"))
            btn.setToolTip(
                t("Reset: put the view back as it was loaded — zoom / pan, "
                  "Rt90°/Lt90°/Flip, free rotation, WB reverse and W/L"))

        # S-Cine / S-Zoom / Denoise. The OpenCV-unavailable note is appended
        # exactly as the constructor does when the codec is missing.
        have_cv2 = image_quality.available()
        note = t("  (OpenCV not available)")
        btn = getattr(self, "_hq_cine_btn", None)
        if btn is not None:
            btn.setToolTip(
                t("Smooth Cine: keep frames bilinear-smooth even during cine playback "
                  "(paused frames are already smooth). Default off (fast nearest-"
                  "neighbour cine). This affects motion only — for sharper enlarged "
                  "stills use S-Zoom."))
        btn = getattr(self, "_smooth_btn", None)
        if btn is not None:
            tip = t("Smooth Zoom: high-quality (Lanczos) upscaling — sharper image when "
                    "enlarged (vs the default bilinear). Default off. For fast machines.")
            btn.setToolTip(tip + note if not have_cv2 else tip)
        btn = getattr(self, "_denoise_btn", None)
        if btn is not None:
            btn.setText(t("Denoise"))
            tip = t("Edge-preserving noise reduction: calms speckle / quantum noise "
                    "while keeping vessel and catheter edges crisp. Default off.")
            btn.setToolTip(tip + note if not have_cv2 else tip)

        btn = getattr(self, "_drag_zoom_btn", None)
        if btn is not None:
            btn.setText(t("Zoom"))
            btn.setToolTip(t("Zoom mode: drag up/down on the image to zoom in/out."))
        btn = getattr(self, "_drag_wl_btn", None)
        if btn is not None:
            btn.setText(t("W/L"))
            btn.setToolTip(
                t("W/L mode: drag on the image to change window (left/right) and "
                  "level (up/down)."))

        # DICOM-tag overlay font control (build_tag_font_control): the slider
        # tooltip AND the stacked "DICOM Tags" button (text + tooltip).
        sl = getattr(self, "_tag_font_slider", None)
        if sl is not None:
            sl.setToolTip(t("DICOM tag text size"))
        btn = getattr(self, "_tags_font_btn", None)
        if btn is not None:
            btn.setText(t("DICOM Tags"))
            btn.setToolTip(t("Choose DICOM tags to overlay on the image"))

        btn = getattr(self, "_hist_btn", None)
        if btn is not None:
            btn.setText(t("Measure History"))
            btn.setToolTip(t("Show this study's measurement history"))

        # ---- Plane bar (biplane only) ----------------------------------
        lbl = getattr(self, "_plane_nav_lbl", None)
        if lbl is not None:
            lbl.setText(t("Plane:"))

        # ---- transport (Play + seek) -----------------------------------
        # Play button text is a two-state toggle: re-render for the state it is
        # already in (read isChecked, never flip it).
        btn = getattr(self, "play_btn", None)
        if btn is not None:
            btn.setText("⏸ Pause (S)" if btn.isChecked() else "▶ Play (D)")
        lbl = getattr(self, "frame_lbl", None)
        if lbl is not None:
            lbl.setToolTip(
                t("Click to reset the playback range to the full range "
                  "(click to reset the Play range to the whole clip)")
            )
        lbl = getattr(self, "series_lbl", None)
        if lbl is not None:
            lbl.setToolTip(
                t("Series position in this study (current / total) — "
                  "use First/Prev/Next/Last to move between series")
            )

        # ---- Window/Level popup (persistent) ---------------------------
        dlg = getattr(self, "_wl_dialog", None)
        if dlg is not None:
            dlg.setWindowTitle(t("Window / Level"))
        btn = getattr(self, "_wl_reset_btn", None)
        if btn is not None:
            btn.setText(t("Reset"))
            btn.setToolTip(t("Reset W/L to the default setting"))

        # ---- measure sub-bar -------------------------------------------
        lbl = getattr(self, "_measure_lbl", None)
        if lbl is not None:
            lbl.setText(t("Measure:"))
        btn = getattr(self, "_cmp_btn", None)
        if btn is not None:
            btn.setText(t("Compare"))
            btn.setToolTip(
                t("Compare two Ellipse/Polygon: click the two shapes, then pick %PA "
                  "and/or Thickness"))
        btn = getattr(self, "_hideall_btn", None)
        if btn is not None:
            btn.setToolTip(
                t("Hide / Show every measurement line, region colour and result text"))
        btn = getattr(self, "_clearall_btn", None)
        if btn is not None:
            btn.setText(t("Clear All Result"))
            btn.setToolTip(t("Clear all measurements and comparison results"))
        lbl = getattr(self, "_meas_hint_lbl", None)
        if lbl is not None:
            lbl.setText(
                t("  Left-click = add point /"
                  " right-click finishes Polyline / Polygon")
            )
        # Two-state Hide/Show-All label: re-derive from the current state.
        if hasattr(self, "_update_hideall_btn"):
            self._update_hideall_btn()

        # ---- repaint image canvases so on-image overlays redraw --------
        for c in (getattr(self, "canvas", None), getattr(self, "canvas2", None)):
            if c is None:
                continue
            rt = getattr(c, "retranslate_ui", None)
            if callable(rt):
                rt()
            c.update()
        self.update()
