"""Application shell: study browser + a configurable viewer grid.

The screen is split into 1×1, 1×2, 2×1 or 2×2 panes. Each pane is modality
agnostic: drag a series from the left info panel onto a pane and the pane
spins up the viewer that matches the series' modality (XA / CT today;
IVUS, OCT/OFDI, NM slot in via _VIEWER_FACTORY as they land). A patient
with both a CCTA and an invasive angiogram can therefore be correlated by
dropping each study into its own pane.
"""
from __future__ import annotations

import math
import os
import itertools
import sys
import traceback

from PyQt6.QtCore import (
    QElapsedTimer, QEvent, QMimeData, QObject, QPoint, QRect, QSize, Qt,
    QThread, QTimer, pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QDrag,
    QDragEnterEvent,
    QDropEvent,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from multi_dicomviewer.config import (
    APP_NAME,
    APP_VERSION,
    BLOCK_CT,
    BLOCK_CT_MESSAGE,
    build_string,
)
from multi_dicomviewer import i18n
from multi_dicomviewer.i18n import t
from multi_dicomviewer.core import anonymize, dicom_io, settings
from multi_dicomviewer.core.dicom_tags import (
    default_overlay_keywords,
    upgrade_private_literal,
)
from multi_dicomviewer.core.study_model import Modality, Series
from multi_dicomviewer.ui.history_dialog import MeasureHistoryDialog
from multi_dicomviewer.ui.study_browser import (
    SERIES_MIME,
    STUDY_MIME,
    FitButton,
    OutlineWhenOffButton,
    StudyPanel,
)
from multi_dicomviewer.ui.tag_dialog import TagSelectionDialog
from multi_dicomviewer.ui.tag_font import (
    TAG_FONT_PT_DEFAULT, TAG_FONT_PT_MAX, TAG_FONT_PT_MIN,
)
from multi_dicomviewer.viewers.ivus_viewer import IVUSViewer
from multi_dicomviewer.viewers.sr_viewer import SRViewer
from multi_dicomviewer.viewers.xa_viewer import XAViewer
from multi_dicomviewer.ui.retranslate_walk import install as _i18n_install

_i18n_install()   # widgets remember their t() key: exact live language switch

# CT's render backend is heavy and slow to import (VTK on Windows/Linux —
# hundreds of DLLs; pygfx/wgpu on macOS). Importing it at startup was most of
# the perceived launch delay (worst on Windows, where a freshly-downloaded,
# unsigned build also gets a one-time Defender scan of those DLLs). Import it
# LAZILY — only when the first CT study is opened — so the main window appears
# immediately; users who never open a CT never pay the cost. Cached after the
# first call.
_CTViewer = None            # the CTViewer class, imported on first CT open
_CT_IMPORT_ERROR = ""       # set if the backend can't be imported


def _ct_viewer():
    global _CTViewer, _CT_IMPORT_ERROR
    if _CTViewer is None and not _CT_IMPORT_ERROR:
        try:
            # macOS renders CT with pygfx (wgpu→Metal): VTK's OpenGL→Metal path
            # hangs. Windows/Linux keep the proven VTK viewer. Both expose the
            # same CTViewer interface, so only the import target differs.
            if sys.platform == "darwin":
                from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
            else:
                from multi_dicomviewer.viewers.ct_viewer import CTViewer
            _CTViewer = CTViewer
        except Exception as exc:  # backend missing/broken — keep app usable for XA.
            _CT_IMPORT_ERROR = str(exc) or "unknown import error"
    if _CTViewer is None:
        hint = ("pip install -r requirements-mac.txt" if sys.platform == "darwin"
                else "pip install vtk")
        raise RuntimeError(
            t("CT viewer unavailable — its render backend failed to import:\n"
              "{err}\n\n{hint}", err=_CT_IMPORT_ERROR, hint=hint)
        )
    _oplog("CT viewer created")
    return _CTViewer()


def _oplog(text: str) -> None:
    """An operation record in the session log (crash_log.op) — what was
    done before a VTK error / a crash (user 2026-12-23). Never raises."""
    try:
        from multi_dicomviewer.core import crash_log
        crash_log.op(text)
    except Exception:                                    # noqa: BLE001
        pass


#: modality -> zero-arg factory building its viewer. Add OCT / NM here as
#: those viewer modules land; nothing else needs to change. OTHER (dose /
#: exposure summary pages, secondary captures, and not-yet-special-cased
#: kinds) falls back to the generic grayscale cine/image viewer so it is
#: still viewable rather than "unsupported".
_VIEWER_FACTORY = {
    Modality.XA: XAViewer,
    Modality.CT: _ct_viewer,
    Modality.IVUS: IVUSViewer,
    Modality.SR: SRViewer,      # structured reports (dose report etc.)
    Modality.OTHER: XAViewer,
}

#: Max grid the visual layout picker offers (rows × cols). 6×6 = up to 36 panes.
_MAX_GRID_ROWS = 6
_MAX_GRID_COLS = 6
#: layout key "RxC" -> (rows, cols, pane-count). Every R∈1..6, C∈1..6 combo is a
#: valid layout, chosen from the visual grid picker (no more 1×2-vs-2×1 button
#: confusion). Panes fill left-to-right, top-to-bottom.
_LAYOUTS = {
    f"{r}x{c}": (r, c, r * c)
    for r in range(1, _MAX_GRID_ROWS + 1)
    for c in range(1, _MAX_GRID_COLS + 1)
}
#: The full _MAX_GRID_ROWS×_MAX_GRID_COLS grid is the MASTER arrangement. Every
#: other (non-1×1) layout shows the TOP-LEFT R×C sub-block of it, identified by
#: the canonical cell indices (row*_MAX_GRID_COLS + col, reading order). Because
#: the canonical column count is fixed, a given pane always sits in the same
#: on-screen spot no matter which layout you reached it from. 1×1 is special
#: (shows the active pane).
_LAYOUT_CELLS = {
    f"{r}x{c}": [rr * _MAX_GRID_COLS + cc
                 for rr in range(r) for cc in range(c)]
    for r in range(1, _MAX_GRID_ROWS + 1)
    for c in range(1, _MAX_GRID_COLS + 1)
}
#: Multi-pane layouts (used to gate MultiSync, which needs 2+ panes).
_MULTI_PANE = tuple(k for k, (_r, _c, n) in _LAYOUTS.items() if n >= 2)
#: Max cine viewers (panes) allowed to play at once. Starting a play beyond this
#: is refused with a message — guards against multi-pane decode/render overload.
_PLAY_CAP = 4
#: Separator between fields in a pane's top-band title (kept short — a long
#: em-dash read too wide). e.g. "● Pane 1 - YAMADA TARO - 20260615 - 3/12".
_PANE_SEP = " - "
#: Enough panes for the largest layout (6×6 = 36).
_MAX_PANES = max(c for _r, _c, c in _LAYOUTS.values())
#: Grid dimensions of the largest layout — used to reset stretch on every
#: row/col when shrinking back to a smaller grid.
_GRID_MAX_ROWS = max(r for r, _c, _cnt in _LAYOUTS.values())
_GRID_MAX_COLS = max(c for _r, c, _cnt in _LAYOUTS.values())

#: drag payload (source pane index) for swapping pane positions
PANE_MIME = "application/x-mdv-pane"


class _LayoutButton(QPushButton):
    """Top-bar "Layout ▾" button. The picker opens on HOVER (after a short
    delay); a plain single click is inert; a DOUBLE click requests auto-fit
    (the smallest layout that contains every pane holding an image).

    Double-click is detected MANUALLY (two clicks within the system interval)
    so it works even when the picker popup is already open: the popup grabs the
    mouse, so the first click of the pair reaches us via ``eventFilter`` on the
    menu (which also dismisses it) and the second directly — both feed the same
    counter. This fixes "double-click only registers after several clicks"."""
    hover_requested = pyqtSignal()
    auto_fit_requested = pyqtSignal()
    _HOVER_MS = 220

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self._menu = None
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.timeout.connect(self.hover_requested)
        self._click_clock = QElapsedTimer()
        self._armed_click = False

    def attach_menu(self, menu) -> None:
        """Watch the hover popup so a click on the button while it is open still
        counts toward a double-click (the popup's grab would swallow it)."""
        self._menu = menu
        menu.installEventFilter(self)

    def eventFilter(self, obj, ev):  # noqa: N802
        if obj is self._menu and ev.type() in (
                QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            gp = ev.globalPosition().toPoint()
            if self.rect().contains(self.mapFromGlobal(gp)):
                self._menu.hide()
                self._register_click()
                return True
        return super().eventFilter(obj, ev)

    def enterEvent(self, e):  # noqa: N802 (Qt override)
        self._hover_timer.start(self._HOVER_MS)
        super().enterEvent(e)

    def leaveEvent(self, e):  # noqa: N802
        self._hover_timer.stop()
        self._armed_click = False
        super().leaveEvent(e)

    def mousePressEvent(self, e):  # noqa: N802
        # Single click is inert (the picker is hover-driven); cancel any pending
        # hover-open, and feed the manual double-click counter.
        self._hover_timer.stop()
        self._register_click()
        e.accept()

    def mouseDoubleClickEvent(self, e):  # noqa: N802
        # Fires for a clean double-click while the popup is closed.
        self._hover_timer.stop()
        self._armed_click = False
        self.auto_fit_requested.emit()
        e.accept()

    def _register_click(self) -> None:
        if (self._armed_click
                and self._click_clock.elapsed()
                <= QApplication.doubleClickInterval()):
            self._armed_click = False
            self.auto_fit_requested.emit()
        else:
            self._armed_click = True
            self._click_clock.restart()


class LayoutGridPicker(QWidget):
    """Office-"insert table"-style visual layout chooser over a ROWS×COLS grid.
    DRAG to select ANY contiguous rectangle of cells (not just the top-left
    block): press a corner, drag to the opposite corner, release to pick. A
    single click picks that one cell. The "R×C" caption tracks the selection.
    Cells with a loaded pane are shaded brighter so you can see where to drag."""

    #: emitted with the 0-based inclusive rectangle (r0, c0, r1, c1) picked
    picked = pyqtSignal(int, int, int, int)

    _CELL = 22
    _GAP = 4
    _MARGIN = 7
    _CAPTION_H = 18

    def __init__(self, rows: int, cols: int, parent=None):
        super().__init__(parent)
        self._rows = rows
        self._cols = cols
        #: 0-based (row, col) drag anchor (None = not dragging) and the cell the
        #: cursor is over (None = not hovering). Both feed the highlight rect.
        self._anchor: tuple | None = None
        self._cur: tuple | None = None
        #: The layout currently in effect, as a 0-based inclusive rectangle —
        #: highlighted while the picker rests (no hover/drag) so you can see the
        #: on-screen arrangement, including a 1×1's specific pane cell.
        self._current_rect = (0, 0, 0, 0)
        #: 0-based (row, col) cells whose backing pane currently holds data.
        self._occupied: set = set()
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        w = 2 * self._MARGIN + self._cols * self._CELL + (self._cols - 1) * self._GAP
        h = (2 * self._MARGIN + self._rows * self._CELL
             + (self._rows - 1) * self._GAP + self._CAPTION_H)
        return QSize(w, h)

    def set_current_rect(self, r0: int, c0: int, r1: int, c1: int) -> None:
        """The applied layout's 0-based inclusive master-grid rectangle."""
        self._current_rect = (r0, c0, r1, c1)
        self.update()

    def set_occupancy(self, occupied) -> None:
        """*occupied* = iterable of 0-based (row, col) cells that hold data."""
        self._occupied = set(occupied)
        self.update()

    def _cell_rect(self, r: int, c: int) -> QRect:
        x = self._MARGIN + c * (self._CELL + self._GAP)
        y = self._MARGIN + r * (self._CELL + self._GAP)
        return QRect(x, y, self._CELL, self._CELL)

    def _cell_at(self, x: float, y: float):
        """0-based (row, col) under (x, y), or None."""
        for r in range(self._rows):
            for c in range(self._cols):
                if self._cell_rect(r, c).adjusted(
                        -self._GAP // 2, -self._GAP // 2,
                        self._GAP // 2, self._GAP // 2).contains(int(x), int(y)):
                    return r, c
        return None

    @staticmethod
    def _norm(a, b):
        """Two 0-based cells → inclusive rectangle (r0, c0, r1, c1)."""
        return (min(a[0], b[0]), min(a[1], b[1]),
                max(a[0], b[0]), max(a[1], b[1]))

    def _hi_rect(self):
        """The rectangle to FILL blue as 'would apply': the live drag, else the
        hovered single cell. None at rest — so the resting grid shows pane
        occupancy (which panes hold an image) instead of a blue block covering
        it; the applied layout is drawn as an outline in paintEvent instead."""
        if self._anchor is not None and self._cur is not None:
            return self._norm(self._anchor, self._cur)
        if self._cur is not None:
            return (self._cur[0], self._cur[1], self._cur[0], self._cur[1])
        return None

    def mousePressEvent(self, e):
        hit = self._cell_at(e.position().x(), e.position().y())
        if hit is not None:
            self._anchor = self._cur = hit
            self.update()

    def mouseMoveEvent(self, e):
        hit = self._cell_at(e.position().x(), e.position().y())
        if hit is not None and hit != self._cur:
            self._cur = hit
            self.update()

    def mouseReleaseEvent(self, e):
        if self._anchor is None:
            return
        hit = self._cell_at(e.position().x(), e.position().y()) or self._cur \
            or self._anchor
        r0, c0, r1, c1 = self._norm(self._anchor, hit)
        self._anchor = None
        self.update()
        self.picked.emit(r0, c0, r1, c1)

    def leaveEvent(self, _e):
        if self._anchor is None:                    # keep the drag rect while held
            self._cur = None
            self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#2b2b2b"))
        hi = self._hi_rect()
        on = QColor("#4a90d9")          # inside the selection (would apply)
        off_data = QColor("#8a8a8a")    # pane HAS data (image loaded)
        off_empty = QColor("#3a3a3a")   # pane is empty
        edge = QColor("#1f1f1f")
        for r in range(self._rows):
            for c in range(self._cols):
                sel = (hi is not None and hi[0] <= r <= hi[2]
                       and hi[1] <= c <= hi[3])
                brush = on if sel else (
                    off_data if (r, c) in self._occupied else off_empty)
                p.setPen(QPen(edge, 1))
                p.setBrush(brush)
                p.drawRoundedRect(self._cell_rect(r, c), 3, 3)
        # At rest (no hover/drag) the applied layout is shown as an OUTLINE so it
        # doesn't cover the occupancy shading underneath; the caption tracks it.
        if hi is None:
            r0, c0, r1, c1 = self._current_rect
            tl, br = self._cell_rect(r0, c0), self._cell_rect(r1, c1)
            p.setPen(QPen(on, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(
                QRect(tl.left(), tl.top(),
                      br.right() - tl.left(), br.bottom() - tl.top()), 3, 3)
        else:
            r0, c0, r1, c1 = hi
        # caption "R×C"
        p.setPen(QColor("#e0e0e0"))
        p.drawText(
            QRect(0, self.height() - self._CAPTION_H,
                  self.width(), self._CAPTION_H),
            Qt.AlignmentFlag.AlignCenter,
            f"{r1 - r0 + 1}×{c1 - c0 + 1}",
        )


def _viewer_chrome_widgets(viewer) -> list:
    """Every toolbar/control widget of *viewer* — i.e. all leaf widgets in
    its top-level layout EXCEPT the image area. The image area is the one
    top-level item carrying a stretch factor (`addWidget(canvas, 1)` /
    `addLayout(imgrow, 1)`), which every viewer (XA, IVUS, CT-VTK, CT-pygfx)
    uses, so it is kept while the rest is hidden for "Max Image". Bare
    sub-layouts (XA's series-nav / transport rows added via addLayout) are
    walked recursively so their buttons toggle too."""
    lay = viewer.layout()
    out: list = []
    if lay is None:
        return out

    def add_widget(w):
        # A height-cap scroll container (ImageFloorMixin) holds real chrome
        # bars — recurse into it so each bar (and its _mdv_keep_on_max flag)
        # is handled individually instead of hiding the whole container.
        if getattr(w, "_mdv_chrome_scroll", False):
            inner = w.widget() if hasattr(w, "widget") else None
            if inner is not None and inner.layout() is not None:
                walk(inner.layout())
            return
        if not getattr(w, "_mdv_keep_on_max", False):
            out.append(w)

    def walk(layout):
        for i in range(layout.count()):
            item = layout.itemAt(i)
            w = item.widget()
            if w is not None:
                add_widget(w)
            elif item.layout() is not None:
                walk(item.layout())

    for i in range(lay.count()):
        if lay.stretch(i) > 0:
            continue                       # the image area — keep it visible
        item = lay.itemAt(i)
        w = item.widget()
        if w is not None:
            add_widget(w)
        elif item.layout() is not None:
            walk(item.layout())
    return out


def set_viewer_chrome_visible(viewer, visible: bool) -> None:
    """Hide (False) / restore (True) a viewer's toolbars for "Max Image".
    On hide, each chrome widget's own shown/hidden state is remembered (via
    isHidden(), which ignores ancestor visibility) so restoring brings back
    exactly what was showing — e.g. a collapsed Measure bar stays collapsed.
    Restoring is a no-op when the viewer was never hidden, so it can be called
    unconditionally (e.g. on every layout change) without forcing default-
    hidden rows (Measure bar, ECG strip) back on."""
    if not visible:
        widgets = _viewer_chrome_widgets(viewer)
        if not getattr(viewer, "_mdv_chrome_hidden", False):
            viewer._mdv_chrome_saved = {
                id(w): (not w.isHidden()) for w in widgets
            }
            viewer._mdv_chrome_hidden = True
        for w in widgets:
            w.setVisible(False)
    else:
        if not getattr(viewer, "_mdv_chrome_hidden", False):
            return                       # never hidden — leave widgets as-is
        saved = getattr(viewer, "_mdv_chrome_saved", None) or {}
        for w in _viewer_chrome_widgets(viewer):
            w.setVisible(saved.get(id(w), True))
        viewer._mdv_chrome_hidden = False
        viewer._mdv_chrome_saved = None


class _DragTitle(QLabel):
    """Pane title bar. Click activates the pane; dragging it onto another
    pane asks the shell to swap the two panes' grid positions."""

    def __init__(self, pane: "ViewerPane"):
        super().__init__(pane._idle_title())
        self._pane = pane
        self._press = None

    def mousePressEvent(self, e) -> None:
        # Shift+click: choose / unchoose the pane for ペイン別の表示 (user
        # 2027-01-02) — no drag, no activation
        if (e.button() == Qt.MouseButton.LeftButton
                and e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self._press = None
            self._pane.disp_select_toggled.emit(self._pane)
            return
        if e.button() == Qt.MouseButton.LeftButton:
            self._press = e.position().toPoint()
        self._pane.activated.emit(self._pane)

    def mouseMoveEvent(self, e) -> None:
        if self._press is None:
            return
        if (
            e.position().toPoint() - self._press
        ).manhattanLength() < 12:
            return
        self._press = None
        md = QMimeData()
        md.setData(PANE_MIME, str(self._pane.index).encode("ascii"))
        drag = QDrag(self._pane)
        drag.setMimeData(md)
        drag.exec(Qt.DropAction.MoveAction)

    def mouseReleaseEvent(self, e) -> None:
        self._press = None

    def contextMenuEvent(self, e) -> None:
        # right-click on the band → 「ペイン名を設定…」 (user 2027-01-02)
        self._press = None
        self._pane.name_menu_requested.emit(self._pane, e.globalPos())
        e.accept()


def _is_xa(viewer) -> bool:
    """True only for the XA viewer. IVUSViewer subclasses XAViewer, so an
    isinstance() check would wrongly match IVUS — gate on the modality the
    viewer declares instead."""
    return getattr(viewer, "handles_modality", "") == "XA"


def _is_cine(viewer) -> bool:
    """True for the cine viewers (XA and IVUS) that share the
    First/Prev/Next/Last transport and the F/A/Home/End/D/S keys."""
    return getattr(viewer, "handles_modality", "") in ("XA", "IVUS")


def _is_ct(viewer) -> bool:
    """True for the CT viewer — it has its own Series First/Prev/Next/Last
    row and shares the F/A/Home/End navigation keys with the cine viewers
    (but none of the cine transport keys, which CT uses for its tools)."""
    return getattr(viewer, "handles_modality", "") == "CT"


class _Placeholder(QWidget):
    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        self._label = QLabel(text)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setWordWrap(True)
        self._label.setStyleSheet("color:#888; font-size:13px;")
        lay.addWidget(self._label)

    def set_text(self, text: str) -> None:
        self._label.setText(text)


#: a unique id per background worker — its signals carry it (see below)
_WORKER_TOKENS = itertools.count(1)


class _DockShowWatch(QObject):
    """Event filter: call *on_show* when the watched dock is shown."""

    def __init__(self, parent, on_show):
        super().__init__(parent)
        self._on_show = on_show

    def eventFilter(self, obj, e):  # noqa: N802 (Qt override)
        if e.type() == QEvent.Type.Show:
            self._on_show()
        return False


class _SeriesLoadWorker(QObject):
    """Reads + decodes a series off the GUI thread.

    The heavy part of opening a study — reading every slice and decoding the
    pixel data into a numpy HU volume (tens of seconds for a 600+ slice cardiac
    CT) — is pure CPU/IO with no Qt objects, so it runs here in a worker thread
    while the main window stays responsive. Only the returned LoadedSeries
    (numpy volume + header) crosses back; the GPU/VTK pipeline is built by the
    main thread in the ``done`` slot (Qt/GL objects must live on the GUI
    thread). The progress callback fires on THIS thread, so it emits a queued
    signal rather than touching the dialog directly.

    Every signal carries the worker's TOKEN first: the main window matches it
    against its registry instead of calling sender(), which hands back a
    dangling pointer once the worker is gone (a Windows access violation in
    _scan_entry_for_sender, user 2026-12-10)."""

    progress = pyqtSignal(int, str, int, int)     # token, phase, done, total
    done = pyqtSignal(int, object)                 # token, LoadedSeries
    failed = pyqtSignal(int, str)                  # token, formatted error

    def __init__(self, series):
        super().__init__()
        self._series = series
        self.token = next(_WORKER_TOKENS)

    def run(self) -> None:
        tok = self.token
        try:
            loaded = dicom_io.load_series(
                self._series,
                progress=lambda phase, d, tot: self.progress.emit(
                    tok, phase, d, tot),
            )
        except Exception as exc:                          # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(tok, str(exc))
            return
        self.done.emit(tok, loaded)


class _FolderScanWorker(QObject):
    """Scans / indexes a DICOM folder off the GUI thread.

    Reading a large study's per-file metadata (``scan_folder`` /
    ``index_files``) is pure pydicom + dataclass work with no Qt objects, so
    it runs here while the shell stays responsive — the user can pick another
    folder, drag series, etc. while a big CT study is still being indexed
    (the scan used to run on the GUI thread behind an app-modal dialog, which
    froze the whole window, including the native folder picker). The built
    Patient tree crosses back via ``done``; it's merged on the GUI thread.
    Signals carry the worker's token first (see _SeriesLoadWorker)."""

    progress = pyqtSignal(int, int, int)     # token, done, total
    done = pyqtSignal(int, object)            # token, patients dict
    failed = pyqtSignal(int, str)             # token, error

    def __init__(self, scan_fn):
        super().__init__()
        self._scan_fn = scan_fn
        self.token = next(_WORKER_TOKENS)

    def run(self) -> None:
        tok = self.token
        try:
            patients = self._scan_fn(
                lambda done, total: self.progress.emit(tok, done, total))
        except Exception as exc:                          # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(tok, str(exc))
            return
        self.done.emit(tok, patients)


class _StillLabel(QLabel):
    """A demoted pane's frozen last image.

    When a pane is put to sleep to free memory (its heavy CT volume / XA clip
    is released) the last image it showed is kept here as a plain pixmap.
    Selecting the pane (a click) both activates it AND reloads its series — the
    user asked that picking a pane always make it the live/active one, even for
    CT (where only one is kept live at a time, so the previous CT sleeps). A
    mouse-wheel does the same. Double-click is left to the pane's own 1×1
    maximise handler."""

    def __init__(self, pane):
        super().__init__(pane)
        self._pane = pane
        self._src = None                       # unscaled source pixmap
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background:#000;")

    def set_image(self, pixmap) -> None:
        self._src = pixmap
        self._rescale()

    def _rescale(self) -> None:
        if self._src is None or self._src.isNull():
            return
        super().setPixmap(self._src.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, e):                    # noqa: N802 (Qt override)
        super().resizeEvent(e)
        self._rescale()

    def mousePressEvent(self, ev):               # noqa: N802 (Qt override)
        # Selecting a still pane makes it active AND reloads it (promote is a
        # no-op if it's mid-load). activated fires first so it's the active
        # pane before the load starts.
        self._pane.activated.emit(self._pane)
        self._pane.promote_requested.emit(self._pane)

    def wheelEvent(self, ev):                    # noqa: N802 (Qt override)
        self._pane.promote_requested.emit(self._pane)


class ViewerPane(QFrame):
    """One grid cell. Modality agnostic: it caches one viewer per modality
    and shows whichever the dropped/loaded series needs."""

    activated = pyqtSignal(object)            # this pane was clicked/used
    series_dropped = pyqtSignal(object, str)  # (pane, series_uid)
    study_dropped = pyqtSignal(object, str, str)  # (pane, study_uid, kind)
    paths_dropped = pyqtSignal(list)          # DICOM folder(s) and/or file(s)
    viewer_ready = pyqtSignal(object)         # a viewer was just created
    pane_move_requested = pyqtSignal(int, int)  # (src index, dest index)
    pane_cleared = pyqtSignal(object)         # the ✕ emptied this pane
    maximize_requested = pyqtSignal(object)   # 1×1 button / double-click → 1×1
    promote_requested = pyqtSignal(object)    # a demoted still pane was used
    disp_select_toggled = pyqtSignal(object)  # Shift+click on the title bar
    name_menu_requested = pyqtSignal(object, object)  # right-click: (pane, pos)

    def __init__(self, index: int, parent=None):
        super().__init__(parent)
        self.index = index
        self._viewers: dict[Modality, object] = {}
        self._cur_viewer = None
        self._shown_uid: str | None = None  # series currently displayed
        self.setAcceptDrops(True)
        # No native QFrame frame: the pane border is painted in paintEvent so it
        # renders IDENTICALLY on Windows and macOS. (A QSS `border` on a QFrame
        # is honoured by the Windows style but NOT reliably by the macOS native
        # style, which is why Mac showed no pane frame — user report.)
        self.setFrameShape(QFrame.Shape.NoFrame)
        #: Border colour, updated by _refresh_border (None while full-bleed).
        self._border_color = QColor("#444")
        # Let the grid divide width / height EQUALLY in 1×2 / 2×2 even
        # when a loaded viewer's toolbar would otherwise demand a large
        # minimum (series-nav row + Measure + DICOM Tags ≈ 700 px).
        # With this tiny pane minimum the grid honours the stretch=1
        # split; viewer toolbars stay one row and just clip horizontally
        # if the pane is narrower than the toolbar's natural width —
        # acceptable, and unblocks the Studies dock to expand wide
        # enough for 10 thumbnails in a row.
        self.setMinimumSize(80, 80)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )

        # Title BAR = the dark grey band: a draggable title label (left) and
        # a close ✕ (right). The ✕ empties just THIS pane (keeps the grid
        # layout) so a new series can be dropped in.
        self._title = _DragTitle(self)
        self._title.setToolTip(
            t("Drag and drop onto another pane to swap their positions")
        )
        self._title.setStyleSheet(
            "padding:2px 6px; color:#ccc; background:transparent;"
        )
        # (The per-pane "1×1" button was removed — double-clicking the pane
        # still maximises it, and "Layout 1×1" is in the top bar.)
        self._close_btn = QPushButton("✕")
        self._close_btn.setToolTip(
            t("Close this pane's image (keeps the layout; returns to drop-waiting state)")
        )
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.setFixedWidth(26)
        self._close_btn.setFlat(True)
        self._close_btn.setStyleSheet(
            "QPushButton{color:#ccc; border:none; font-weight:bold;}"
            "QPushButton:hover{color:#fff; background:#c0392b;}"
        )
        self._close_btn.clicked.connect(self._on_close_clicked)
        self._title_bar = QWidget()
        self._title_bar.setStyleSheet("background:#2a2a2a;")
        _tb = QHBoxLayout(self._title_bar)
        _tb.setContentsMargins(0, 0, 0, 0)
        _tb.setSpacing(0)
        _tb.addWidget(self._title, 1)
        _tb.addWidget(self._close_btn)

        self._idle = _Placeholder(
            t("Pane {n}\n\n"
              "Drag & drop a series from the Info panel,\n"
              "or a DICOM folder, here", n=index + 1)
        )
        self._stack = QStackedWidget()
        self._stack.addWidget(self._idle)
        # "Still" page: a memory-light snapshot of a demoted (slept) pane. It
        # holds the last image the pane showed as a plain pixmap while the heavy
        # viewer (CT volume / XA clip) is freed; a data-needing interaction
        # reloads the real series (see promote_requested / _promote_pane).
        self._still = _StillLabel(self)
        self._stack.addWidget(self._still)
        self._still_series = None      # Series to reload on promote (None → live)
        self._still_state = None       # best-effort view snapshot (Phase 3)
        self._series_ref = None        # Series currently shown (for LRU/demote)
        self._volume_bytes = 0         # est. live volume size (bytes), mem budget

        self._box = QVBoxLayout(self)
        # 2 px all round so the painted 2 px border is never overpainted by the
        # title bar / viewer stack (keeps the frame fully visible on both OSes).
        self._box.setContentsMargins(2, 2, 2, 2)
        self._box.setSpacing(0)
        self._box.addWidget(self._title_bar)
        self._box.addWidget(self._stack, 1)
        self._active_on = False
        self._full_bleed = False
        #: ペイン別の表示 (user 2027-01-02, ui.pane_disp): this pane's own
        #: DICOM情報 / タグサイズ / 文字サイズ / 画像の不透明度 (a key present
        #: overrides the top bar), and whether it is chosen (Shift+click on
        #: the title bar) for the top bar's four controls.
        self._mdv_disp: dict = {}
        self._disp_sel = False
        #: "Hide Buttons (Max Image)" state for this pane — hides the current
        #: viewer's toolbars (the title bar stays). Stored so it re-applies
        #: when the pane swaps to another modality's cached viewer.
        self._chrome_visible = True
        #: Compact transport (half-height) — on in multi-row layouts.
        self._compact = False
        self._refresh_border()
        # Catch drops over the title bar / placeholder too (viewers added
        # later are covered in _viewer_for).
        self._install_dnd(self)

    # ---------------------------------------------------------- appearance
    def _idle_title(self) -> str:
        return "● " + t("Pane {n}", n=self.index + 1) + _PANE_SEP + t("empty")

    def _set_pane_title(self, body: str) -> None:
        """Set the top-band title to "● Pane N - <body>" (or just "● Pane N"
        when body is empty)."""
        body = (body or "").strip()
        head = "● " + t("Pane {n}", n=self.index + 1)
        self._title.setText(
            f"{head}{_PANE_SEP}{body}" if body else head
        )

    def retranslate_ui(self) -> None:
        """Re-apply this pane's persistent strings after a live language
        change, and cascade to every cached viewer."""
        self._title.setToolTip(
            t("Drag and drop onto another pane to swap their positions")
        )
        self._close_btn.setToolTip(
            t("Close this pane's image (keeps the layout; returns to "
              "drop-waiting state)")
        )
        self._idle.set_text(
            t("Pane {n}\n\n"
              "Drag & drop a series from the Info panel,\n"
              "or a DICOM folder, here", n=self.index + 1)
        )
        if self._cur_viewer is None:
            self._title.setText(self._idle_title())
        for v in self._viewers.values():
            if v is not None and hasattr(v, "retranslate_ui"):
                v.retranslate_ui()

    def set_active(self, on: bool) -> None:
        self._active_on = on
        self._refresh_border()

    def set_full_bleed(self, on: bool) -> None:
        """1×1 mode: drop the border/margins so the viewer fills the central
        frame. The title bar (pane info + ✕ close) STAYS visible in 1×1 too, per
        user request, matching the multi-pane layouts."""
        self._full_bleed = on
        self._title_bar.setVisible(True)
        m = 0 if on else 1
        self._box.setContentsMargins(m, m, m, m)
        self._refresh_border()

    def set_chrome_visible(self, visible: bool) -> None:
        """Show / hide the current viewer's toolbars for the shell-wide
        "Max Image" toggle. The title bar (top band) stays visible so the
        pane number / patient name remain readable."""
        self._chrome_visible = visible
        v = self._cur_viewer
        if v is not None:
            set_viewer_chrome_visible(v, visible)

    def _on_close_clicked(self) -> None:
        """✕ on the title bar — empty THIS pane (keep its grid slot) so a new
        series can be dropped. The pane's cached viewers are released; the
        shell re-syncs nav/MultiSync via pane_cleared."""
        self.activated.emit(self)        # make this the active pane first
        self.reset()
        self.pane_cleared.emit(self)

    def set_compact(self, on: bool) -> None:
        """Half-height transport for multi-row layouts (viewers that support
        it expose set_compact; others are left unchanged)."""
        self._compact = on
        v = self._cur_viewer
        if v is not None and hasattr(v, "set_compact"):
            v.set_compact(on)

    def _apply_pane_state(self, viewer) -> None:
        """Re-apply this pane's Max-Image / compact state to *viewer* — used
        when a (possibly cached) viewer becomes the shown one."""
        if viewer is None:
            return
        set_viewer_chrome_visible(viewer, self._chrome_visible)
        if hasattr(viewer, "set_compact"):
            viewer.set_compact(self._compact)

    def _refresh_border(self) -> None:
        # Border is painted in paintEvent (reliable on Windows AND macOS); here
        # we just pick the colour (blue = active pane, grey = inactive) or clear
        # it for full-bleed, then repaint.
        if self._full_bleed:
            self._border_color = None
        elif getattr(self, "_disp_sel", False):
            self._border_color = QColor(self._DISP_SEL_COLOR)   # chosen
        else:
            self._border_color = QColor("#3b82f6" if self._active_on else "#444")
        self.update()

    #: ペイン別の表示: a chosen pane's frame and title bar
    _DISP_SEL_COLOR = "#22d3ee"
    _DISP_SEL_TITLE_BG = "#0e5563"

    def set_disp_selected(self, on: bool) -> None:
        """Chosen (Shift+click on the title bar) for the top bar's display
        controls: a cyan frame and a teal title bar."""
        self._disp_sel = bool(on)
        self._title_bar.setStyleSheet(
            "background:%s;" % (self._DISP_SEL_TITLE_BG if self._disp_sel
                                else "#2a2a2a"))
        self._refresh_border()

    def paintEvent(self, ev) -> None:
        """Draw the pane's own 2 px border. QFrame's native/QSS frame is NOT used
        (macOS doesn't render a QSS border on a QFrame), so the frame is drawn
        here to look the same on every platform. Children paint on top; the 2 px
        content margin keeps this edge clear."""
        super().paintEvent(ev)
        col = self._border_color
        if col is None:
            return
        p = QPainter(self)
        pen = QPen(col)
        pen.setWidth(2)
        p.setPen(pen)
        # Inset by 1 px so a 2 px stroke sits fully inside the widget rect.
        r = self.rect().adjusted(1, 1, -1, -1)
        p.drawRect(r)
        p.end()

    # ------------------------------------------------------------- viewers
    def _viewer_for(self, modality: Modality):
        """Return the cached viewer for *modality*, building it on first
        use. Returns None (and the pane shows the error) if unsupported."""
        if modality in self._viewers:
            return self._viewers[modality]
        factory = _VIEWER_FACTORY.get(modality)
        if factory is None:
            return None
        try:
            viewer = factory()
        except Exception as exc:
            self._show_message(str(exc))
            self._viewers[modality] = None
            return None
        self._viewers[modality] = viewer
        self._stack.addWidget(viewer)
        self._install_dnd(viewer)
        self.viewer_ready.emit(viewer)
        return viewer

    def show_series(self, loaded, title: str,
                    pane_label: str | None = None) -> None:
        """Load *loaded* into this pane. *title* is the viewer's own header
        (kept descriptive); *pane_label* is the top-band body
        ("Name - YYYYMMDD - SeriesNo/InstanceNo"), defaulting to *title*."""
        viewer = self._viewer_for(loaded.modality)
        if viewer is None:
            mod = loaded.modality.value
            # A viewer that exists but failed to build has already shown its
            # real error (_viewer_for) — don't mask it as "not implemented".
            if loaded.modality not in _VIEWER_FACTORY:
                self._show_message(
                    t("{mod} viewer is not implemented.\n"
                      "(Supported: XA, CT, IVUS/OCT/OFDI.)", mod=mod)
                )
            self._cur_viewer = None
            self._set_pane_title(t("{mod} (unsupported)", mod=mod))
            return
        # Make the viewer the current (visible) stack page BEFORE loading, so
        # every setVisible() inside load_series()/_relayout() runs against an
        # on-screen parent. On a freshly built viewer the page is otherwise
        # still hidden, and macOS (Cocoa) can drop the show of a child toggled
        # visible under a hidden QStackedWidget page — that's why a biplane XA's
        # Bi/Lt/Rt bar failed to appear on first load until a re-drop forced a
        # second _relayout. Already-current viewers make this a no-op.
        self._stack.setCurrentWidget(viewer)
        _oplog(f"show {getattr(loaded.modality, 'value', '?')} in pane "
               f"{self.index + 1}")
        viewer.load_series(loaded, title)
        self._cur_viewer = viewer
        self._clear_still()          # a live load supersedes any frozen snapshot
        self._set_pane_title(pane_label if pane_label is not None else title)
        # A freshly built or re-shown viewer must match this pane's current
        # Max-Image / compact state.
        self._apply_pane_state(viewer)

    def _show_message(self, text: str) -> None:
        # Reuse the idle widget's label to surface load/availability errors.
        self._idle.findChild(QLabel).setText(text)
        self._stack.setCurrentWidget(self._idle)

    def current_viewer(self):
        return self._cur_viewer

    def has_data(self) -> bool:
        """True if this pane currently shows a loaded series (drives the
        layout-picker's bright-vs-dark cell shading). A demoted "still" pane
        still counts as having data — its series is just frozen to save
        memory, not gone."""
        return self._cur_viewer is not None or self._still_series is not None

    def is_still(self) -> bool:
        """True while this pane is a memory-freed frozen snapshot."""
        return self._still_series is not None

    def demote_to_still(self, series, state=None) -> bool:
        """Sleep this pane: keep its last image on screen as a static pixmap
        but free the live viewer's volume/clip. Returns False if there was
        nothing live to demote (e.g. still loading). *series* is what to
        reload on promote; *state* is an optional view snapshot for restore."""
        v = self._cur_viewer
        if v is None or series is None:
            return False
        # Prefer a viewer-provided snapshot() (needed where a GL/GPU surface —
        # VTK on Windows, wgpu on Mac — doesn't render into QWidget.grab());
        # fall back to grabbing the widget for plain-Qt viewers (XA canvas).
        if hasattr(v, "snapshot"):
            try:
                pix = v.snapshot()
            except Exception:
                pix = v.grab()
        else:
            pix = v.grab()
        if pix is None or pix.isNull():
            return False
        self._still.set_image(pix)
        self._still_series = series
        self._still_state = state
        # Release the heavy data. CT's VTK clear() frees the volume but leaves
        # _loaded_uid set, which would make _open_series' fast-path show an
        # empty viewer on reload — force a real reload by clearing it. (XA's
        # clear() already resets _loaded_uid.)
        v.clear()
        try:
            v._loaded_uid = ""
        except Exception:
            pass
        self._cur_viewer = None
        self._stack.setCurrentWidget(self._still)
        return True

    def _clear_still(self) -> None:
        self._still_series = None
        self._still_state = None
        self._still.set_image(QPixmap())

    def is_loaded(self, modality, series_uid: str) -> bool:
        """True if this pane already has *series_uid* loaded into the
        cached viewer for *modality* — lets the shell skip the whole
        disk-read + decode + viewer-rebuild pipeline when the user
        returns to a series they were already viewing."""
        v = self._viewers.get(modality)
        return v is not None and getattr(v, "_loaded_uid", "") == series_uid

    def switch_to_loaded(self, modality, pane_label: str) -> None:
        """Bring the cached viewer for *modality* to the front without
        calling load_series. Caller must verify with is_loaded() first.
        *pane_label* is the top-band body (see show_series)."""
        viewer = self._viewers.get(modality)
        if viewer is None:
            return
        self._stack.setCurrentWidget(viewer)
        self._cur_viewer = viewer
        self._clear_still()          # returning to a live viewer ends still mode
        self._set_pane_title(pane_label)

    def set_shown_series(self, uid: str | None) -> None:
        self._shown_uid = uid

    def shown_series_uid(self) -> str | None:
        return self._shown_uid

    def all_viewers(self) -> list:
        return [v for v in self._viewers.values() if v is not None]

    def reset(self) -> None:
        for v in self.all_viewers():
            v.clear()
            # CT's VTK clear() frees the volume but leaves _loaded_uid set (and a
            # CT viewer keeps its VR / territory-review display state too), which
            # would let _open_series' fast-path resurrect this now-empty viewer —
            # VR and all — on a later re-drop of the same series. Force a real
            # reload by clearing _loaded_uid (load_series then rebuilds clean MPR
            # and drops any VR/territory via _reset_coronary_vr_display). Same fix
            # demote_to_still already applies; XA's clear() already resets it.
            try:
                v._loaded_uid = ""
            except Exception:                            # noqa: BLE001
                pass
        self._cur_viewer = None
        self._shown_uid = None
        self._series_ref = None
        self._clear_still()
        self._idle.findChild(QLabel).setText(
            t("Pane {n}\n\n"
              "Drag & drop a series from the Info panel,\n"
              "or a DICOM folder, here", n=self.index + 1)
        )
        self._stack.setCurrentWidget(self._idle)
        self._title.setText(self._idle_title())

    # ------------------------------------------------------ click / drop
    def mousePressEvent(self, _event) -> None:
        self.activated.emit(self)

    def mouseDoubleClickEvent(self, _event) -> None:
        # Double-clicking the bare pane frame does NOT maximise: switching to
        # 1×1 is reserved for a double-click on the header band ("● Pane N …",
        # handled in eventFilter). A double-click on the image must stay with
        # the viewer (e.g. move the CT centreline) instead of collapsing the
        # multi-pane layout.
        pass

    def _is_titlebar(self, obj) -> bool:
        """True if *obj* is the pane's header band ("● Pane N …") or a widget
        inside it — EXCEPT the ✕ close button (which keeps its own click
        action). Only a double-click on the header maximises to 1×1; a
        double-click on the image or controls must fall through to the viewer
        (so it moves the CT centreline instead of collapsing the layout)."""
        if obj is self._close_btn:
            return False
        w = obj
        while isinstance(w, QWidget):
            if w is self._title_bar:
                return True
            w = w.parentWidget()
        return False

    def _install_dnd(self, widget) -> None:
        """Make *widget* and every descendant forward drags to this pane.

        Once a viewer is loaded its child widgets (image canvas, sliders…)
        sit on top of the pane; they don't accept drops, and Qt does not
        reliably bubble a drop up to the pane through them. Enabling
        acceptDrops + an event filter on the whole subtree guarantees a
        folder/series dropped anywhere on the pane is still caught here,
        so a 2nd/3rd study can be dropped while one is already showing."""
        widget.setAcceptDrops(True)
        widget.installEventFilter(self)
        for child in widget.findChildren(QWidget):
            child.setAcceptDrops(True)
            child.installEventFilter(self)

    def _dispatch_mime(self, md) -> bool:
        """Route a dropped pane/series/folder to the shell. True if used."""
        if md.hasFormat(PANE_MIME):
            src = int(bytes(md.data(PANE_MIME)).decode("ascii"))
            self.pane_move_requested.emit(src, self.index)
            return True
        if md.hasFormat(SERIES_MIME):
            uid = bytes(md.data(SERIES_MIME)).decode("utf-8")
            self.activated.emit(self)
            self.series_dropped.emit(self, uid)
            return True
        if md.hasFormat(STUDY_MIME):
            study_uid, _, kind = bytes(
                md.data(STUDY_MIME)).decode("utf-8").partition("\x1f")
            self.activated.emit(self)
            self.study_dropped.emit(self, study_uid, kind)
            return True
        # DICOM folder(s)/file(s) dropped onto the pane. A FOLDER drop loads
        # the whole folder; a FILE drop loads ONLY the dropped file(s) — not
        # the rest of their containing folder. Dropping SEVERAL folders spreads
        # them across panes from here on (see MainWindow._spread_panes).
        paths = [u.toLocalFile() for u in md.urls()]
        paths = [p for p in paths if p]
        if paths:
            # Make this the active pane first so the first series auto-opens
            # here, not in some other pane.
            self.activated.emit(self)
            self.paths_dropped.emit(paths)
            return True
        return False

    def _wants(self, md) -> bool:
        return (
            md.hasFormat(PANE_MIME)
            or md.hasFormat(SERIES_MIME)
            or md.hasFormat(STUDY_MIME)
            or md.hasUrls()
        )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._wants(event.mimeData()):
            event.acceptProposedAction()

    def dragMoveEvent(self, event: QDragEnterEvent) -> None:
        event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        if self._dispatch_mime(event.mimeData()):
            event.acceptProposedAction()

    def eventFilter(self, obj, event) -> bool:
        """Catch drags/drops AND mouse clicks on the loaded viewer's
        child widgets and treat them as if they landed on the pane
        itself — so clicking anywhere on the image (not just the
        control strip) makes this the active pane."""
        t = event.type()
        if t in (QEvent.Type.DragEnter, QEvent.Type.DragMove):
            if self._wants(event.mimeData()):
                event.acceptProposedAction()
                return True
        elif t == QEvent.Type.Drop:
            if self._dispatch_mime(event.mimeData()):
                event.acceptProposedAction()
                return True
        elif t == QEvent.Type.MouseButtonPress:
            # Activate the pane, but DON'T consume the event — the click
            # must still reach the viewer (measure, crosshair, etc.).
            self.activated.emit(self)
        elif t == QEvent.Type.MouseButtonDblClick:
            # Maximise to 1×1 ONLY when the double-click lands on the header
            # band ("● Pane N …"). A double-click on the image / controls /
            # placeholder must fall through to the viewer (e.g. move the CT
            # centreline intersection) rather than collapse the multi-pane
            # view. Suppressed in 1×1 so viewer double-click actions (e.g.
            # committing a polygon measurement) still work.
            if not self._full_bleed and self._is_titlebar(obj):
                self.maximize_requested.emit(self)
                return True
        return super().eventFilter(obj, event)


#: The left dock's tab bar (Studies / Case Presentation / Coronary Tree):
#: selected = the teal of a selected CT mode button (ct_mode_bar._MODE_CSS).
DOCK_TAB_CSS = (
    "QMainWindow > QTabBar::tab {"
    " background:#e4e4e4; color:#303030; border:1px solid #b8b8b8;"
    " border-bottom:none; border-top-left-radius:5px;"
    " border-top-right-radius:5px; padding:5px 12px; margin-right:2px;"
    " font-size:10pt;"
    "}"
    "QMainWindow > QTabBar::tab:hover:!selected { background:#d0e8ec; }"
    "QMainWindow > QTabBar::tab:selected {"
    " background:#2a7f8f; color:white; font-weight:bold;"
    " border-color:#2a7f8f;"
    "}"
)


#: 最少ブレ位相: the indent of a phase's lead over #1 (its own line)
PHASE_MOTION_LEAD_INDENT = "\u3000\u3000\u3000"


def phase_motion_result_dialog(parent, title: str, main: str,
                               notes: str = ""):
    """最少ブレ位相: the result dialog, built not shown (user 2026-12-23:
    QMessageBox wrapped it at ~500 px, hard to read — #1 on one line,
    #2 … on two). ``main`` (the
    headline + the ranking) is NOT wrapped: the dialog as wide as its
    longest line (up to 90 % of the screen, past that it wraps); ``notes``
    (the 'about the same' note, what the score is) wraps to that width."""
    from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QStyle
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    row = QHBoxLayout()
    icon = QLabel()
    ic = dlg.style().standardIcon(
        QStyle.StandardPixmap.SP_MessageBoxInformation)
    icon.setPixmap(ic.pixmap(32, 32))
    icon.setAlignment(Qt.AlignmentFlag.AlignTop)
    row.addWidget(icon)
    col = QVBoxLayout()
    lab = QLabel(main)
    lab.setObjectName("phase_motion_main")
    lab.setTextFormat(Qt.TextFormat.PlainText)
    lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    lab.setWordWrap(False)
    scr = (parent.screen() if isinstance(parent, QWidget) else None) \
        or QApplication.primaryScreen()
    cap = int(scr.availableGeometry().width() * 0.9) - 80 if scr else 0
    if cap > 0 and lab.sizeHint().width() > cap:  # longer than the screen
        lab.setWordWrap(True)
        lab.setMinimumWidth(cap)
    col.addWidget(lab)
    if notes:
        nl = QLabel(notes)
        nl.setObjectName("phase_motion_notes")
        nl.setTextFormat(Qt.TextFormat.PlainText)
        nl.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        nl.setWordWrap(True)
        col.addSpacing(8)
        col.addWidget(nl)
    row.addLayout(col, 1)
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
    box.accepted.connect(dlg.accept)
    outer = QVBoxLayout(dlg)
    outer.addLayout(row)
    outer.addWidget(box)
    return dlg


def show_phase_motion_result(parent, title: str, main: str,
                             notes: str = "") -> None:
    """最少ブレ位相: :func:`phase_motion_result_dialog` shown (modal)."""
    phase_motion_result_dialog(parent, title, main, notes).exec()


class MainWindow(QMainWindow):
    #: ui_state.json keys: the Anonymize / DICOM Info (shown / hidden)
    #: choice kept across a restart (user 2026-12-19)
    _ANON_STATE_KEY = "anonymize_on"
    _OVERLAY_HIDDEN_KEY = "dicom_overlay_hidden"

    def __init__(self, initial_folder: str | None = None):
        super().__init__()
        # Resolve the UI language FIRST — before any dock / layout-bar / pane /
        # menu is constructed — because each string is translated when its
        # widget is created. (A language change still applies on next launch.)
        i18n.set_language(settings.load_language())
        self.setWindowTitle(f"{APP_NAME}  {build_string()}")
        self.resize(1500, 950)
        self.setAcceptDrops(True)  # drop a DICOM folder anywhere on the window
        self._patients = {}
        self._series_by_uid: dict[str, Series] = {}
        self._cur_xa: Series | None = None
        # Last opened series per modality, so each modality's series-nav
        # (First / Prev / Next / Last) resumes from where the user left
        # it after switching panes/modalities.
        self._last_by_modality: dict[str, Series] = {}
        # Last opened series per study NODE, so clicking a Study row (not a
        # specific series) restores the LAST series the user was on in that
        # study instead of always jumping back to series #1. Keyed by
        # (study_uid, kind) — NOT study_uid alone — because one study_uid
        # can appear as two nodes (e.g. XA + OT acquired the same date);
        # keying by uid only let an XA-node click resume the sibling OT
        # series (the "clicking XA jumps to OT" bug).
        self._last_by_study: dict[tuple[str, str], Series] = {}
        # Anonymize toggle (display only) at start-up: Settings ▸ 起動時匿名化
        # DICOMタグ表示設定 — on / off / as it was when the app was last
        # closed (user 2026-12-19 kept it; 2026-12-30 the choice, default on)
        self._anon = settings.startup_anon_on(
            bool(settings.load_ui_state(self._ANON_STATE_KEY, False)))
        # DICOM tags overlaid on images — restored from the previous run
        # and remembered per modality so XA / IVUS / CT each keep their
        # own preferred tag list (the same list also seeds the
        # Export-DICOM dialog's filename fields).
        self._tag_keywords_by_modality: dict[str, list[str]] = (
            settings.load_tag_keywords_by_modality()
        )
        # Per-modality Export-DICOM dialog field selection, also
        # remembered across sessions.
        self._export_fields_by_modality: dict[str, list[str]] = (
            settings.load_export_fields_by_modality()
        )
        # Anonymization profile (which tags the Anonymize toggle / Export
        # (Anon DICOM) blank). Load the saved one, else the built-in default,
        # and push it into the anonymize module so display + export agree.
        _anon_saved = settings.load_anon_profile()
        if _anon_saved is not None:
            self._anon_tags, self._anon_emptify_private = _anon_saved
        else:
            self._anon_tags = list(anonymize.DEFAULT_ANON_TAGS)
            self._anon_emptify_private = anonymize.DEFAULT_EMPTIFY_PRIVATE
        anonymize.set_anon_profile(self._anon_tags, self._anon_emptify_private)
        # hide the on-image tag text (DICOM Info off) at start-up: the same
        # setting — show / hide / as last closed (default show)
        self._overlay_hidden = settings.startup_tags_hidden(
            bool(settings.load_ui_state(self._OVERLAY_HIDDEN_KEY, False)))
        # Measurement log, keyed by StudyInstanceUID, kept until the app
        # exits (survives folder reloads / series switches).
        self._measure_history: dict[str, list] = {}
        self._study_by_series_uid: dict[str, str] = {}
        self._cur_study_uid: str | None = None
        self._hist_dialog: MeasureHistoryDialog | None = None
        # Background series loads in flight: pane -> (thread, worker, dialog).
        # A series load runs off the GUI thread (see _open_series) so the app
        # stays usable while a big CT reads; this tracks the live jobs so a
        # pane isn't double-loaded and the threads aren't GC'd mid-run.
        self._loads: dict[object, tuple] = {}
        # Background folder-scan/index jobs (worker -> (thread, dlg, open_in_pane,
        # spread_roots)) so the scan runs off the GUI thread and its threads
        # aren't GC'd mid-run.
        self._scans: dict[object, tuple] = {}
        # every export dialog starts at the parent of the shown image's source
        # folder (user 2026-11-30) — image_export asks us which folder that is
        from multi_dicomviewer.core import image_export as _ie
        _ie.set_source_dir_resolver(self._export_source_dir)
        # Per-series MP4 export range [start, end] (0-based frame indices),
        # reported by a cine viewer's Play-range markers. A series only
        # appears here while its range is narrower than the full clip; a
        # full range is removed so the export defaults to every frame.
        self._mp4_ranges: dict[str, tuple[int, int]] = {}

        # --- study browser dock ---
        self.browser = StudyPanel()
        self.browser.series_chosen.connect(self._on_series_chosen)
        self.browser.paths_dropped.connect(self._on_paths_dropped)
        self.browser.study_clicked.connect(self._on_study_clicked)
        self.browser.delete_requested.connect(self._delete_node)
        self.browser.delete_all_requested.connect(self._delete_all_nodes)
        self.browser.export_requested.connect(self._on_export_requested)
        from multi_dicomviewer.ui.snap_dock import SnapDock
        # SnapDock: when floated, the Studies panel gains title-double-click
        # maximize + drag-to-edge vertical maximize (a plain QDockWidget float
        # is a tool window without those).
        dock = SnapDock(t("Studies"), self)
        dock.setWidget(self.browser)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self._studies_dock = dock
        # Tabs for the LEFT dock (Studies / Case Presentation / Coronary Tree)
        # sit at the TOP (user 2026-12-01: at the bottom they were hard to
        # find) — tab, then its panel, as in a browser.
        self.setTabPosition(Qt.DockWidgetArea.LeftDockWidgetArea,
                            QTabWidget.TabPosition.North)
        # 「LV/Coronary/Territory」 (6.1.0, user 2026-12-02): the active
        # pane's CT analysis — files, LV, Coronary, Territory — as the 2nd
        # tab (Studies / LV/Coronary/Territory / CoronaryTree).
        from multi_dicomviewer.ui.analysis_panel import AnalysisPanel
        self._analysis_panel = AnalysisPanel(self)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea,
                           self._analysis_panel)
        self.tabifyDockWidget(dock, self._analysis_panel)
        dock.raise_()                            # Studies in front at start
        # 「×」 on the dock tabs (user 2026-12-25): LV/Coronary/Territory,
        # Coronary Tree … can be closed when not needed (Tools menu shows them
        # again); Studies has none — always shown.
        from multi_dicomviewer.ui.dock_tab_close import DockTabCloser
        self._dock_tab_closer = DockTabCloser(
            self, lambda: [getattr(self, "_studies_dock", None)])

        # Dock separator (the drag handle between the Studies dock and the
        # central viewer grid). Qt's default 4 px is hard to grab; 8 px is a
        # thin line that still reads as inert until the cursor hovers (then
        # blue). The separator's width is BOTH its look and its hit zone in
        # QMainWindow, so this stays thin to avoid eating content width.
        self.setStyleSheet(
            "QMainWindow::separator {"
            " background:#a8a8a8; width:8px; height:8px;"
            "}"
            "QMainWindow::separator:hover {"
            " background:#4a90d9;"
            "}"
            # Rounded "Layout 1×3" dropdown (and any other top-bar combo) so it
            # matches the rounded buttons across the panes.
            "QComboBox {"
            " border:1px solid #c8c8c8; border-radius:6px;"
            " padding:2px 8px; background:#ededed; color:#101010;"
            "}"
            # The left dock's tabs (user 2026-12-01): the selected one in the
            # teal of the selected mode button, white bold; the others grey —
            # so which panel is shown, and that the tabs switch, is obvious.
            # (QMainWindow > QTabBar = only the dock tab bars.)
            + DOCK_TAB_CSS
        )

        # --- configurable viewer grid ---
        self._layout_key = "1x1"
        #: Master-grid cell indices currently shown, in reading order — the
        #: selected (possibly non-top-left) rectangle. Set by _apply_layout;
        #: unused in the special 1×1 layout (which shows the active pane).
        self._layout_cells = [0]
        #: "Max Image" (toolbars hidden) state, shared across every pane.
        self._chrome_hidden = False
        # Bi / Lt / Rt is per-pane now (each viewer stores its own plane
        # choice); the toolbar buttons mirror whichever pane is active.
        #: Shared DICOM-tag overlay text size (pt) for every viewer/modality.
        self._tag_font_pt = TAG_FONT_PT_DEFAULT
        #: Debounce for the Tag-size slider. Applying a new size touches EVERY
        #: viewer in EVERY pane (each XA/IVUS canvas repaints; a CT pane does a
        #: full VTK render). Doing that on every valueChanged froze a 2x3 grid
        #: while dragging — so we collapse a drag into a single apply ~160 ms
        #: after the last change (and on release).
        self._tag_font_timer = QTimer(self)
        self._tag_font_timer.setSingleShot(True)
        self._tag_font_timer.setInterval(160)
        self._tag_font_timer.timeout.connect(self._apply_tag_font_pt)
        self._panes: list[ViewerPane] = []
        for i in range(_MAX_PANES):
            pane = ViewerPane(i)
            pane.activated.connect(self._set_active_pane)
            pane.series_dropped.connect(self._on_series_dropped)
            pane.study_dropped.connect(self._on_study_dropped)
            # Folder/file dropped ON a pane → import AND open into THAT pane
            # (several folders → one per pane, from this one on).
            pane.paths_dropped.connect(
                lambda paths, p=pane: self._load_paths(paths, p))
            pane.viewer_ready.connect(self._wire_viewer)
            pane.pane_move_requested.connect(self._swap_panes)
            pane.pane_cleared.connect(self._on_pane_cleared)
            pane.maximize_requested.connect(self._maximize_pane)
            pane.promote_requested.connect(self._promote_pane)
            pane.disp_select_toggled.connect(self._disp_select_toggle)
            pane.name_menu_requested.connect(self._pane_name_menu_exec)
            self._panes.append(pane)
        # Panes in grid-slot order (drag a title onto another to swap).
        self._order: list[ViewerPane] = list(self._panes)
        self._active = self._panes[0]
        # LRU bookkeeping for the memory cap: a monotonic "use clock" stamped on
        # each pane whenever it's loaded or activated. When more than the cap of
        # a modality is live at once, the least-recently-used one is demoted to a
        # frozen still (its volume/clip freed) so many series can stay on screen
        # without exhausting memory. See _touch_pane / _enforce_live_caps.
        self._use_seq = 0
        self._pane_touch: dict[ViewerPane, int] = {}
        self._live_cap = self._load_live_caps()   # {Modality: live-at-once cap}
        # ONE memory budget (bytes of estimated RAM) for EVERY live pane — CT,
        # angio, IVUS together (user 2026-12-09: the limit is the amount of
        # image data, not the number of studies — a 150-slice LV CT is a third
        # of a 500-slice one). Settings → 表示数とメモリ; auto = a share of the
        # PC's RAM (core.mem_budget). Over it, the least-recently-used live
        # panes become memory-light stills. The CT COUNT cap stays (each live
        # 3DCT holds GL render windows — too many go black, whatever the RAM).
        self._mem_budget = settings.mem_budget_bytes()

        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(2)
        # Each grid ROW holds ONE horizontal QSplitter spanning its columns, so
        # the column dividers are draggable and INDEPENDENT per row (rows keep
        # the equal-height grid behaviour). Remember each row's dragged widths by
        # (layout_key, row) so they survive a layout switch.
        self._pane_splitters: list = []
        self._split_sizes: dict = {}

        central = QWidget()
        col = QVBoxLayout(central)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        # Wrap the top layout bar in a width-decoupled scroll container so it
        # does NOT pin the central area's minimum width. Otherwise the bar's
        # full-width minimum capped how wide the Studies dock could grow (worst
        # at small logical resolutions, e.g. 1920×1080 at 150% scaling). The
        # bar's buttons elide as the area narrows; only at extreme narrowness
        # does a horizontal scrollbar appear. Height stays one row.
        _bar = self._build_layout_bar()
        _bar_scroll = QScrollArea()
        _bar_scroll.setWidget(_bar)
        _bar_scroll.setWidgetResizable(True)
        _bar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        _bar_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        _bar_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        _bar_scroll.setMinimumWidth(0)       # don't pin the central min width
        _bar_scroll.setFixedHeight(_bar.sizeHint().height())
        col.addWidget(_bar_scroll)
        # LV-CoSync control bar (hidden until a Diastole/Systole CT link is on).
        col.addWidget(self._build_lv_cosync_bar())
        # SyncCT control bar (hidden until SyncCT is on).
        col.addWidget(self._build_syncview_bar())
        col.addWidget(self._grid_host, 1)
        self.setCentralWidget(central)
        # Studies dock: minimum width = roughly one minimum-size
        # thumbnail (_THUMB_MIN_PX 80 + item padding + spacing +
        # scrollbar + frames). The tree just gets its own horizontal
        # scrollbar when this narrow; default opens at a comfy 380.
        self._studies_dock.setMinimumWidth(140)
        self.resizeDocks(
            [self._studies_dock], [380], Qt.Orientation.Horizontal
        )

        self.browser.anonymize_toggled.connect(self._set_anonymized)
        self.browser.anon_settings_requested.connect(self._open_anon_settings)
        self.browser.fit_dock_width_requested.connect(
            self._fit_studies_dock_width
        )
        self.browser.resize_dock_step_requested.connect(
            self._step_studies_dock_width
        )
        self.browser.dicom_info_toggled.connect(self._on_dicom_info_btn)
        self.browser.dicom_tags_requested.connect(self._open_tag_dialog_active)

        self._build_menu()
        self._build_shortcuts()
        self._restore_display_state()       # Anonymize / DICOM Info as last
        self._apply_layout(self._layout_key)
        self.statusBar().showMessage(t("Open a DICOM folder to begin."))

        if initial_folder and os.path.isdir(initial_folder):
            self._load_folder(initial_folder)

    # ------------------------------------------------------------------ menu
    def _build_language_menu(self) -> None:
        """Language menu: pick the UI language. Items are shown in each
        language's own native name; the current one is checked. The change is
        persisted and applied LIVE (see retranslate_ui) — no restart."""
        lm = self.menuBar().addMenu(t("&Language"))
        group = QActionGroup(self)
        group.setExclusive(True)
        cur = i18n.get_language()
        for code, name in i18n.enabled_languages().items():
            act = QAction(name, self, checkable=True)
            act.setChecked(code == cur)
            act.triggered.connect(lambda _c=False, cc=code: self._set_language(cc))
            group.addAction(act)
            lm.addAction(act)

    def _set_language(self, code: str) -> None:
        if code == i18n.get_language():
            return
        settings.save_language(code)
        i18n.set_language(code)
        # Live switch: re-apply every persistent string in place (dialogs and
        # right-click menus are rebuilt on open, so they pick up the new
        # language for free; on-image overlays re-evaluate t() on repaint).
        self.retranslate_ui()

    def _rebuild_menu(self) -> None:
        """Tear the menu bar down and build it fresh in the current language.
        The menu's checkable actions carry state (Anonymize, Hide overlay), so
        it is rebuilt rather than text-patched; that state is restored after."""
        mb = self.menuBar()
        for top in mb.actions():
            menu = top.menu()
            if menu is None:
                continue
            for a in menu.actions():
                # Drop shortcuts BEFORE the replacements are created so Qt
                # never sees two actions claiming the same key.
                a.setShortcut(QKeySequence())
                a.setShortcuts([])
                a.setParent(None)
                a.deleteLater()
            menu.setParent(None)
            menu.deleteLater()
        mb.clear()
        self._build_menu()
        # Restore checkable state without re-firing the toggles.
        for act, state in (
            (self._anon_act, self._anon),
            (self._hide_overlay_act, self._overlay_hidden),
        ):
            act.blockSignals(True)
            act.setChecked(state)
            act.blockSignals(False)

    def retranslate_ui(self) -> None:
        """Apply the active language to every PERSISTENT widget in place, so a
        language change takes effect immediately (no restart). On-demand
        dialogs / windows and right-click menus are constructed fresh each time
        they open, so they need nothing here; on-image overlays re-evaluate
        t() on their next repaint (forced below)."""
        self._rebuild_menu()
        self.setWindowTitle(f"{APP_NAME}  {build_string()}")
        self._studies_dock.setWindowTitle(t("Studies"))

        # Top layout bar.
        self._update_info_btn_text()
        self._info_btn.setHelpToolTip(
            t("Show/hide the left Info window (study tree)")
        )
        self._layout_btn.setText(self._layout_btn_text())
        self._layout_btn.setToolTip(t(
            "Hover to open the grid, then click/drag to show any block of panes. "
            "Double-click to auto-fit the panes that hold images."))
        self._pane_step_btn.setText(t("Pane →"))
        self._pane_step_btn.setHelpToolTip(
            t("Flip the fullscreen (1×1) view to the next loaded pane; wraps "
              "around from the last back to the first. Available only in the "
              "1×1 layout.")
        )
        self._clear_all_btn.setText(t("✕ Clear All Images"))
        self._clear_all_btn.setHelpToolTip(
            t("Clear the image from every pane (same as each pane's ✕). "
              "The layout and the studies list are kept.")
        )
        self._sync_chrome_buttons()
        self._hide_btns_btn.setHelpToolTip(t("Hide / show every pane's toolbars and title (hidden = the image is maximised, for presentation). Applies to all panes."))
        self._anon_btn.setText(t("Anonymous"))
        self._anon_btn.setHelpToolTip(t('Left-click: mask patient/case info on all on-screen displays (files unchanged).\nRight-click: choose which tags to anonymize (also used by Export (Anon DICOM)).'))
        self._tags_btn.setText(t("DICOM Info"))
        self._tags_btn.setHelpToolTip(
            t("Left-click: show/hide DICOM info on the image\n"
              "Right-click: choose which tag data to show")
        )
        self._tagsz_lbl.setText(t("Tag size:"))
        self._tag_font_slider.setToolTip(t("DICOM tag text size (all panes)"))
        self._textsz_lbl.setText(t("Text size:"))
        self._text_size_slider.setToolTip(t(
            "On-image text size except the DICOM tags (results, WW/WL, "
            "angles, labels …), all panes"))
        self._imgop_lbl.setText(t("Image opacity:"))
        self._img_opacity_slider.setToolTip(t(
            "Image opacity (all panes): fades the images, not the lines and "
            "texts on them (100 % = as usual)"))
        self._settings_btn.setText(t("Settings"))
        self._settings_btn.setToolTip(
            t("Display count, angio image quality, CT colour map"))

        # Panes (placeholders, tooltips) + every cached viewer.
        for pane in self._panes:
            pane.retranslate_ui()
        # Re-derive the "● Pane N — <series>" titles of loaded panes.
        self._refresh_pane_titles()

        # Study tree / thumbnail browser.
        if hasattr(self.browser, "retranslate_ui"):
            self.browser.retranslate_ui()

        # Open non-modal tool windows follow the language live too (modal
        # dialogs can't be reached while the language menu is open, so they
        # just pick it up next open). Only those that implement retranslate_ui.
        for attr in ("_coreg_win", "_rupture_win", "_ortho_win",
                     "_dicommanager_win", "_hist_dialog"):
            win = getattr(self, attr, None)
            if (win is not None and hasattr(win, "retranslate_ui")
                    and win.isVisible()):
                win.retranslate_ui()

        # Safety net: every widget of every window (hidden ones and the
        # cached viewers too) whose label / tooltip is still a translation in
        # another language (a control no retranslate_ui names).
        from multi_dicomviewer.ui.retranslate_walk import retranslate_widgets
        retranslate_widgets()
        self.update()

    def _build_menu(self) -> None:
        # Mnemonic is Alt+E (Fil&e), not Alt+F: Alt+F was Case Presentation's
        # next-series shortcut (Shift+F since 2026-10-01) and is kept free.
        # Alt+E is otherwise unused among the top-level menus.
        m = self.menuBar().addMenu(t("Fil&e"))

        open_act = QAction(t("&Open DICOM folder…"), self)
        open_act.setShortcut("Ctrl+O")
        open_act.triggered.connect(self._choose_folder)
        m.addAction(open_act)

        open_file_act = QAction(t("Open DICOM &file…"), self)
        open_file_act.setShortcut("Ctrl+Shift+O")
        open_file_act.setToolTip(
            t("Open one or more individual DICOM files (not the whole folder)")
        )
        open_file_act.triggered.connect(self._choose_files)
        m.addAction(open_file_act)

        clear_act = QAction(t("&Clear viewers"), self)
        clear_act.triggered.connect(self._clear_all)
        m.addAction(clear_act)

        m.addSeparator()
        quit_act = QAction(t("&Quit"), self)
        quit_act.setShortcut("Ctrl+Q")
        quit_act.triggered.connect(self.close)
        m.addAction(quit_act)

        self._build_language_menu()

        vm = self.menuBar().addMenu(t("&View"))
        self._anon_act = QAction(t("&Anonymize"), self)
        self._anon_act.setCheckable(True)
        self._anon_act.setShortcut("Ctrl+Shift+A")
        self._anon_act.setToolTip(t(
            "Mask patient/case info on all on-screen displays "
            "(files unchanged)"
        ))
        self._anon_act.toggled.connect(self._set_anonymized)
        vm.addAction(self._anon_act)

        tags_act = QAction(t("DICOM tag overlay items…"), self)
        tags_act.triggered.connect(self._tags_for_active_pane)
        vm.addAction(tags_act)

        self._hide_overlay_act = QAction(t("Hide DICOM overlay"), self)
        self._hide_overlay_act.setCheckable(True)
        # Q is the quick single-key toggle (shown in the menu); Ctrl+H
        # kept so the old shortcut still works. (D used to do this — it
        # is now unbound on CT and serves the cine play/2x toggle on
        # XA/IVUS panes via _build_shortcuts below.)
        self._hide_overlay_act.setShortcuts(
            [QKeySequence("Q"), QKeySequence("Ctrl+H")]
        )
        self._hide_overlay_act.setToolTip(t(
            "Show/hide the DICOM tag text drawn on the image (Q)"
        ))
        self._hide_overlay_act.toggled.connect(self._toggle_overlay_hidden)
        vm.addAction(self._hide_overlay_act)

        vm.addSeparator()
        exp_act = QAction(t("Export DICOM tag overlay settings…"), self)
        exp_act.triggered.connect(self._export_tag_conditions)
        vm.addAction(exp_act)

        imp_act = QAction(t("Import DICOM tag overlay settings…"), self)
        imp_act.triggered.connect(self._import_tag_conditions)
        vm.addAction(imp_act)

        # The left tabs by name (user 2027-01-02: a safety net — a tab gone
        # for any reason comes back from here). ✓ = shown; a click shows it
        # and brings it to the front (tucked away by 「情報タブを隠す」,
        # closed, or floating off the screen); closing stays its tab's 「×」
        # — the menu never hides one. (Moved here from Tools.)
        vm.addSeparator()
        self._studies_tab_act = QAction(t("Studies"), self, checkable=True)
        self._studies_tab_act.triggered.connect(
            lambda *_a: self._open_studies_tab())
        self._analysis_act = QAction(t("LV/Coronary/Territory"), self,
                                     checkable=True)
        self._analysis_act.triggered.connect(
            lambda *_a: self._open_analysis_tab())
        self._corotree_act = QAction(t("Coronary Tree"), self, checkable=True)
        self._corotree_act.triggered.connect(
            lambda *_a: self._open_coronary_tree())
        self._casepres_act = QAction(t("Case Presentation"), self,
                                     checkable=True)
        self._casepres_act.triggered.connect(
            lambda *_a: self._open_case_presentation())
        for a in (self._studies_tab_act, self._analysis_act,
                  self._corotree_act, self._casepres_act):
            a.triggered.connect(lambda *_a: self._sync_tab_menu())
            vm.addAction(a)
        self._all_tabs_act = QAction(t("Show all tabs"), self)
        self._all_tabs_act.triggered.connect(lambda *_a: self._show_all_tabs())
        vm.addAction(self._all_tabs_act)
        vm.aboutToShow.connect(self._sync_tab_menu)

        tm = self.menuBar().addMenu(t("&Tools"))
        # MultiSync-Viewer retired 2026-07-09: its capabilities (multi-IVUS
        # frame+rotation sync, save/load, MP4 export) are now the CoSync
        # tool below (a strict superset). The old window (multisync_window.py)
        # and _open_multisync are kept on disk but no longer reachable.
        self._rupture_act = QAction(t("Rupture-Predictor…"), self)
        self._rupture_act.triggered.connect(self._open_rupture_predictor)
        self._ortho_act = QAction(t("Orthogonal-View…"), self)
        self._ortho_act.setToolTip(t(
            "Pick a vector on the active XA image and get the two C-arm "
            "angles whose view is orthogonal to it "
            "(available whenever the active pane shows an XA series "
            "with C-arm positioner angles)"
        ))
        self._ortho_act.triggered.connect(self._open_orthogonal_view)
        self._coaxial_act = QAction(t("Coaxial Eval…"), self)
        self._coaxial_act.setToolTip(t(
            "Draw a labelled Line (GC / proxLAD / …) on the same vessel in "
            "2+ angio views, then compute the 3-D GC-to-vessel angle "
            "(available whenever a visible pane shows an XA series with "
            "C-arm positioner angles)"
        ))
        self._coaxial_act.triggered.connect(self._open_coaxial_eval)
        self._coreg_act = QAction(t("MultiReg…"), self)
        self._coreg_act.setToolTip(t(
            "Multi-registration of IVUS / coronary-CT short-axis / XA angio: "
            "trace a guide, pin MultiReg landmarks, then scrubbing a driver "
            "moves a marker along the angio (needs at least one pull-back / "
            "short-axis or XA series shown)"
        ))
        self._coreg_act.triggered.connect(self._open_coreg)
        # Calibration (user 2026-11-18): calibrate first (2 points / catheter /
        # DICOM), then distance / polyline length / FWHM diameter — kept apart
        # from the ordinary Measure (which trusts the DICOM pixel size).
        self._calmeas_act = QAction(t("Calibration…"), self)
        self._calmeas_act.setToolTip(t(
            "Calibrate the image of the active pane (2 points / catheter / "
            "DICOM) and measure distance, polyline length and FWHM diameter "
            "(XA, echo and other 2-D series); saved as .CalMeas.json"))
        self._calmeas_act.triggered.connect(self._open_calmeas)
        self._syncview_act = QAction(t("SyncCT"), self)
        self._syncview_act.setCheckable(True)
        self._syncview_act.setToolTip(t(
            "Compare two 3-D CTs side by side under identical manipulation: "
            "align both views manually, then turn SyncCT ON — every "
            "pan / rotate / zoom / paging / W-L in one pane is mirrored to the "
            "other as the same delta (needs two CT panes shown)"
        ))
        self._syncview_act.triggered.connect(self._toggle_syncview)
        # 最少ブレ位相 (user 2026-12-21): the phase of one examination with
        # the least motion, among the 3DCTs shown side by side
        self._phase_motion_act = QAction(t("最少ブレ位相の自動選択…"), self)
        self._phase_motion_act.setToolTip(t(
            "横に並べて表示した同じ検査の異なるフェーズの3DCT（同じ断面数、"
            "最大CT表示数まで）から、最もブレが少ないフェーズを選びます。"
            "上下中央付近の200断面それぞれで、前後1枚の断面との HU の差"
            "（断面全体の平均）を求め、その平均が最も小さいフェーズが1位です"))
        self._phase_motion_act.triggered.connect(self._phase_motion_run)
        # (Case Presentation / CoroTree Tab / LV/Coronary/Territory Tab moved
        # to 表示 ▸ the tab names, user 2027-01-02 — see the View menu)
        self._mplv_act = QAction(t("MultiPhase-LV…"), self)
        self._mplv_act.setToolTip(t(
            "Drop several phases' .FullLv.json (max 20): their LV results "
            "(no CT) on a short + long axis, switched by a phase slider"))
        self._mplv_act.triggered.connect(self._open_multiphase_lv)
        self._dicommanager_act = QAction(t("DicomManager…"), self)
        self._dicommanager_act.setToolTip(t(
            "Drop a folder to delete non-DICOM files AND organize the DICOM files "
            "into sub-folders — DicomCheck + DicomFolder in one window"
        ))
        self._dicommanager_act.triggered.connect(self._open_dicom_manager)
        self._bintag_act = QAction(t("Export Binary DICOM tag…"), self)
        self._bintag_act.setToolTip(t(
            "Write a binary VR tag (OB/OW/UN — shown as <binary>) to text "
            "as hex / Base64 / Latin-1"
        ))
        self._bintag_act.triggered.connect(self._open_bintag_export)
        # JSON匿名化 (user 2026-12-16): drop any of this app's .json files →
        # a copy without the patient name / IDs / dates / UIDs / folders
        self._jsonanon_act = QAction(t("JSON Anonymizer…"), self)
        self._jsonanon_act.setToolTip(t(
            "Drop .json files (EpiLv, FullLv, corotree …): each is saved again "
            "without the patient name / IDs, dates, UIDs and folder paths, "
            "under a new name (the original is kept)"))
        self._jsonanon_act.triggered.connect(self._open_json_anonymizer)
        # The Tools order (user 2026-12-13): image tools, then the case /
        # panel / file tools
        for a in (self._rupture_act, self._ortho_act, self._coaxial_act,
                  self._coreg_act, self._syncview_act,
                  self._phase_motion_act, self._mplv_act,
                  self._calmeas_act):
            tm.addAction(a)
        tm.addSeparator()
        for a in (self._dicommanager_act, self._bintag_act,
                  self._jsonanon_act):
            tm.addAction(a)
        self._sync_layout_gate()

    def _sync_layout_gate(self) -> None:
        """Gate Tools menu items by current layout / contents:
        Orthogonal-View needs at least one VISIBLE pane to hold an XA series
        with C-arm positioner angles (it works on every visible pane — angio
        panes are pickable, the rest open view-only)."""
        if hasattr(self, "_ortho_act"):
            self._ortho_act.setEnabled(self._any_visible_pane_has_angles())
        if hasattr(self, "_coaxial_act"):
            self._coaxial_act.setEnabled(self._any_visible_pane_has_angles())

    @staticmethod
    def _viewer_has_positioner_angles(v) -> bool:
        """True iff *v* is an XA viewer whose first plane has both
        PositionerPrimaryAngle and PositionerSecondaryAngle present."""
        if not _is_xa(v):
            return False
        planes = getattr(v, "_planes", []) or []
        for p in planes:
            ds = getattr(p, "_ds", None)
            if ds is None:
                continue
            if (getattr(ds, "PositionerPrimaryAngle", None) is not None
                    and getattr(ds, "PositionerSecondaryAngle",
                                  None) is not None):
                return True
        return False

    def _any_visible_pane_has_angles(self) -> bool:
        """True iff at least one currently visible pane shows an XA
        series with C-arm angles — the gate for Orthogonal-View."""
        if self._layout_key == "1x1":
            v = (self._active.current_viewer()
                 if self._active is not None else None)
            return self._viewer_has_positioner_angles(v)
        for pane in self._shown_panes():
            if not pane.isVisible():
                continue
            if self._viewer_has_positioner_angles(pane.current_viewer()):
                return True
        return False

    def _open_multisync(self) -> None:
        """Launch the MultiSync IVUS window, carrying over the current
        1×2 / 2×2 layout and the IVUS series shown in the panes."""
        from multi_dicomviewer.ui.multisync_window import MultiSyncWindow
        if self._layout_key not in _MULTI_PANE:
            return
        ivus = [
            se
            for p in self._patients.values()
            for st in p.studies.values()
            for se in st.series.values()
            if se.modality == Modality.IVUS
        ]
        if not ivus:
            QMessageBox.information(
                self, t("MultiSync"),
                t("No IVUS series are loaded. Open a folder with IVUS "
                  "pull-backs first."),
            )
            return
        # Pre-fill each slot from the matching pane (in display order);
        # non-IVUS panes leave their slot empty. We also hand over the
        # pane's current frame index AND its viewer instance so MultiSync
        # can (a) open the slot on the same frame the pane is showing and
        # (b) live-mirror frame changes both ways while the window is up.
        preset: list = []
        preset_frames: list = []
        preset_viewers: list = []
        for pane in self._shown_panes():
            se = self._series_by_uid.get(pane.shown_series_uid())
            if se is not None and se.modality == Modality.IVUS:
                v = pane.current_viewer()
                preset.append(se)
                preset_frames.append(int(getattr(v, "_frame", 0)))
                preset_viewers.append(v)
            else:
                preset.append(None)
                preset_frames.append(0)
                preset_viewers.append(None)
        # MultiSync uses 2 slots for a 2-pane main layout (1×2 / 2×1) and 4
        # otherwise. len(preset) == the current layout's pane count (preset has
        # one entry per shown pane).
        self._multisync = MultiSyncWindow(
            ivus,
            layout_count=len(preset),
            preset=preset,
            preset_frames=preset_frames,
            preset_viewers=preset_viewers,
        )
        self._as_taskbar_window(self._multisync)
        # Open maximized so the synchronised grid + sync editor have
        # room without the user resizing first.
        self._multisync.showMaximized()
        self._multisync.raise_()

    def _build_lv_cosync_bar(self):
        """The thin control strip shown ONLY while an LV-CoSync (Diastole/Systole)
        CT link is active: a 左室長補正 toggle (mm ↔ apex→base fraction) and a
        CoSync解除 button. Hidden otherwise."""
        self._lv_cosync_link = None
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 2, 8, 2)
        lay.setSpacing(8)
        lay.addWidget(QLabel(t("LV-CoSync (Diastole↔Systole)")))
        self._lv_cosync_corr_btn = QPushButton(t("左室長補正"))
        self._lv_cosync_corr_btn.setCheckable(True)
        self._lv_cosync_corr_btn.setToolTip(t(
            "OFF: 同じmm(心尖からの絶対距離)で連動＝左室長の差が見える。"
            "ON: apex→base 分率で連動＝全長を揃える。"))
        self._lv_cosync_corr_btn.toggled.connect(self._lv_cosync_set_correct)
        lay.addWidget(self._lv_cosync_corr_btn)
        self._lv_cosync_exit_btn = QPushButton(t("CoSync解除"))
        self._lv_cosync_exit_btn.clicked.connect(self._lv_cosync_stop)
        lay.addWidget(self._lv_cosync_exit_btn)
        lay.addStretch(1)
        self._lv_cosync_bar = bar
        bar.setVisible(False)
        return bar

    def _lv_cosync_set_correct(self, on: bool) -> None:
        if self._lv_cosync_link is not None:
            self._lv_cosync_link.set_length_correct(bool(on))

    def _lv_cosync_stop(self) -> None:
        """Tear down the active LV-CoSync link and hide the control bar."""
        if self._lv_cosync_link is not None:
            self._lv_cosync_link.teardown()
            self._lv_cosync_link = None
        if getattr(self, "_lv_cosync_bar", None) is not None:
            self._lv_cosync_bar.setVisible(False)
        self.statusBar().showMessage(t("LV-CoSync を解除しました。"), 4000)

    def _lv_cosync_ct_viewers(self) -> list:
        """The shown CT viewers eligible for an LV-CoSync link (in LV Vol mode
        with a valid long axis), in reading order — at most the first two."""
        out = []
        for pane in self._shown_panes():
            v = pane.current_viewer() if hasattr(pane, "current_viewer") else None
            if (v is not None and getattr(v, "handles_modality", "") == "CT"
                    and hasattr(v, "lv_cosync_available")
                    and v.lv_cosync_available()):
                out.append(v)
        return out

    def _start_lv_cosync(self, viewers) -> None:
        """Start the CT-主体 branch of CoSync: a live Diastole/Systole link on the
        two shown LV-analysed CT panes."""
        from multi_dicomviewer.ui.lv_cosync import LvCosyncLink
        if self._lv_cosync_link is not None:
            self._lv_cosync_stop()
        self._lv_cosync_link = LvCosyncLink(viewers[0], viewers[1], self)
        if getattr(self, "_lv_cosync_corr_btn", None) is not None:
            self._lv_cosync_corr_btn.blockSignals(True)
            self._lv_cosync_corr_btn.setChecked(False)   # mm by default
            self._lv_cosync_corr_btn.blockSignals(False)
        if getattr(self, "_lv_cosync_bar", None) is not None:
            self._lv_cosync_bar.setVisible(True)
        self.statusBar().showMessage(
            t("LV-CoSync 開始: 2つのCTを同一縮尺・G同時ページング(mm)で連動。"
              "左室長補正で分率連動に切替。"), 6000)

    def _open_calmeas(self) -> None:
        """Tools ▸ Calibration: hand the series of the active pane (every
        frame; the plane(s) it shows) to the Calibration window, starting on
        the frame shown."""
        from multi_dicomviewer.ui.calmeas_window import CalMeasWindow
        v = (self._active.current_viewer()
             if getattr(self, "_active", None) is not None else None)
        if (v is None or getattr(v, "handles_modality", "") != "XA"
                or not getattr(v, "_planes", None)):
            QMessageBox.information(
                self, t("Calibration"),
                t("Calibration は XA・エコーなどの 2D 画像のペインで使います。"
                  "対象の画像を表示したペインを選んでから実行してください。"))
            return
        shown = v._shown_planes()
        planes = [{"plane": pl, "index": v._planes.index(pl),
                   "name": str(getattr(pl, "name", "") or "")}
                  for pl in shown]
        title = ""
        try:
            title = v.title_label.text().split("   |")[0].strip()
        except Exception:                                # noqa: BLE001
            title = ""
        ds = getattr(shown[0], "_ds", None)
        mod = str(getattr(ds, "Modality", "") or "") if ds is not None else ""
        win = CalMeasWindow(
            planes, frame=int(getattr(v, "_frame", 0)),
            window=(None if getattr(v, "_is_color", False)
                    else getattr(v, "_window", None)),
            level=(None if getattr(v, "_is_color", False)
                   else getattr(v, "_level", None)),
            title=title, series_uid=str(getattr(v, "_loaded_uid", "") or ""),
            modality=mod, parent=self)
        self._calmeas_wins = [w for w in getattr(self, "_calmeas_wins", [])
                              if w.isVisible()] + [win]
        win.show()
        win.raise_()

    def _open_coreg(self) -> None:
        """Tools ▸ MultiReg — the IVUS / XA / coronary-CT co-registration window
        (CoregWindow). (The former Diastole↔Systole 2-CT branch is retired; a
        separate SyncCT tool will handle 3-D CT compare.)"""
        self._open_coreg_ivus()

    def _open_coreg_ivus(self) -> None:
        """Launch the CoSync window, seeded with the IVUS and XA
        series currently shown in the panes (IVUS pull-backs + the
        representative angio view[s]). Needs ≥1 IVUS and ≥1 XA."""
        from multi_dicomviewer.ui.coreg_window import CoregWindow
        # One CoSync pane per shown pane holding an IVUS/XA series, mirroring
        # the on-screen arrangement 1:1 (no series_uid de-dup, which dropped
        # a pane when two shown panes shared a UID, e.g. biplane). Each spec
        # is (series, plane_index): for a biplane pane we send exactly the
        # projection(s) actually displayed — Lt→plane 0, Rt→plane 1, and Bi
        # (both shown) → both planes as two CoSync views.
        # ONE pass in on-screen order (a CT short-axis included IN PLACE, not
        # appended), and each spec's grid cell in the current layout, so the
        # MultiReg grid matches the screen (2×2 XA | IVUS / CT | IVUS stays so).
        specs: list = []
        cells: list = []
        # where each source sits in THIS window (kept in the .multireg.json:
        # a drop puts them back there; user 2026-12-10)
        screen_items: list = []

        def note(kind, uid, pane):
            if uid and pane in self._order and not any(
                    it["uid"] == uid and it["kind"] == kind
                    for it in screen_items):
                screen_items.append({"kind": kind, "uid": str(uid),
                                     "cell": self._order.index(pane)})
        r0, c0 = self._current_layout_rect()[:2]
        for pane in self._shown_panes():
            if self._layout_key == "1x1" or pane not in self._order:
                cell = (0, 0)
            else:
                r, c = divmod(self._order.index(pane), _MAX_GRID_COLS)
                cell = (r - r0, c - c0)
            v = pane.current_viewer()
            if getattr(v, "handles_modality", "") == "CT" \
                    and hasattr(v, "cpr_active") and v.cpr_active():
                spec = v.cpr_cosync_spec()
                if spec is not None:
                    # the CT + CPR line it comes from (kept in .multireg.json)
                    if hasattr(v, "cpr_source_record"):
                        try:
                            spec["ct_source"] = v.cpr_source_record()
                        except Exception:                # noqa: BLE001
                            spec["ct_source"] = None
                    specs.append(spec)
                    cells.append(cell)
                    note("ct", (spec.get("ct_source") or {}).get("series_uid")
                         or pane.shown_series_uid(), pane)
                    # + its long-axis view (MPR / slab MIP as shown) with the
                    # centreline as an automatic guide — only when that view
                    # is ON SCREEN (Bi, or long axis only; user 2026-12-10).
                    # Short axis only → a plain short-axis co-registration.
                    # (A VR long axis gives no guide: spec None.) A long axis
                    # shown alone still brings its short axis: the guide's
                    # marker follows the short-axis section.
                    long_on = (hasattr(v, "cpr_long_axis_shown")
                               and v.cpr_long_axis_shown())
                    g = (v.cpr_cosync_guide_spec()
                         if long_on and hasattr(v, "cpr_cosync_guide_spec")
                         else None)
                    if g is not None:
                        specs.append(g)
                        cells.append(cell)
                continue
            se = self._series_by_uid.get(pane.shown_series_uid())
            # No Modality limit (user 2026-11-19: an IVUS may be stored as
            # "US"): XA = angio, anything else with images = a pull-back.
            # Only a plain CT (not in short-axis, handled above) and an SR
            # (no pixels) are left out.
            if se is None or se.modality in (Modality.CT, Modality.SR):
                continue
            v = pane.current_viewer()
            fr = int(getattr(v, "_frame", 0))    # keep the frame on screen now
            # Carry the source IVUS's display ROTATION and play-order (Reverse)
            # so the CoSync pane opens matching what the user set up — the same
            # way a CT short-axis already carries its rotation (angio panes have
            # neither: rotation 0, not reversed).
            cv = getattr(v, "canvas", None)
            rot = (float(cv.free_rotation())
                   if cv is not None and hasattr(cv, "free_rotation") else 0.0)
            rev = bool(getattr(v, "_reversed", False))
            note("series", se.series_uid, pane)
            side = v.current_side() if hasattr(v, "current_side") else None
            if side == "Bi":
                specs.append((se, 0, fr, rot, rev))
                specs.append((se, 1, fr, rot, rev))
                cells += [cell, cell]            # two views, one cell → no grid
            elif side == "Rt":
                specs.append((se, 1, fr, rot, rev))
                cells.append(cell)
            else:                                # "Lt", single-plane, or none
                specs.append((se, 0, fr, rot, rev))
                cells.append(cell)
        # (A CT pane in short-axis (Stretch MPR) mode joined above, in place, as
        # a synthetic pull-back — landmark-synced like an IVUS.)
        # No IVUS-required gate any more: MultiReg co-registers ANY mix of an
        # IVUS pull-back, a coronary-CT short-axis (a driver too), and XA angio —
        # e.g. CT-MPR + XA with no IVUS. Only require SOMETHING to show.
        specs, cells = specs[:6], cells[:6]
        if not specs:
            QMessageBox.information(
                self, t("MultiReg"),
                t("Show at least one IVUS pull-back, a coronary CT short-axis, "
                  "or an XA angio in the panes first, then press MultiReg."),
            )
            return
        self._coreg_win = CoregWindow(specs, grid_cells=cells)
        self._coreg_win._main_screen = {
            "layout": self._layout_key,
            "cells": list(self._layout_cells),
            "active": (self._order.index(self._active)
                       if self._active in self._order else 0),
            "items": screen_items}
        self._as_taskbar_window(self._coreg_win)
        self._coreg_win.showMaximized()
        self._coreg_win.raise_()

    # ============================ SyncCT =============================
    def _syncview_ct_viewers(self) -> list:
        """The shown CT viewers eligible for a SyncCT link (plain-MPR / 2-D
        CT with an image), in reading order (the link takes up to
        _syncview_max() of them)."""
        out = []
        for pane in self._shown_panes():
            v = pane.current_viewer() if hasattr(pane, "current_viewer") else None
            if (v is not None and getattr(v, "handles_modality", "") == "CT"
                    and hasattr(v, "sync_view_available")
                    and v.sync_view_available()):
                out.append(v)
        return out

    @staticmethod
    def _syncview_max() -> int:
        """How many CTs one SyncCT link takes: the live-3DCT-pane count of
        Settings, at least 2 (user 2026-12-21: 3 or 4 CTs as well as 2)."""
        try:
            return max(2, int(settings.load_live_caps().get("CT", 2)))
        except Exception:                                # noqa: BLE001
            return 2

    # ============================ 最少ブレ位相 ==========================
    def _phase_motion_candidates(self) -> list:
        """[(pane, viewer)] of the 3DCTs shown (reading order, a volume
        loaded), at most the live-3DCT count (_syncview_max)."""
        out = []
        for pane in self._shown_panes():
            v = pane.current_viewer() if hasattr(pane, "current_viewer") \
                else None
            if (v is None or getattr(v, "handles_modality", "") != "CT"
                    or getattr(v, "_vol", None) is None):
                continue
            out.append((pane, v))
        return out[:self._syncview_max()]

    def _phase_motion_label(self, pane) -> str:
        """「画面 n  Se… description」 of a pane."""
        lab = t("画面 {n}", n=int(getattr(pane, "index", 0)) + 1)
        uid = pane.shown_series_uid() if hasattr(pane, "shown_series_uid") \
            else None
        for p in (getattr(self, "_patients", None) or {}).values():
            for st in p.studies.values():
                se = st.series.get(uid) if uid else None
                if se is not None:
                    return f"{lab}  Se{se.number}  {se.description}".rstrip()
        return lab

    def _phase_motion_run(self) -> None:
        """Tools ▸ 最少ブレ位相の自動選択 (user 2026-12-21): each shown 3DCT
        phase scored (core.phase_motion: the HU difference of each of the
        200 middle slices to the slice before / after, the whole slice);
        the ranking shown, the phase with the least motion made the active
        pane."""
        from multi_dicomviewer.core import phase_motion as pm
        cand = self._phase_motion_candidates()
        if len(cand) < 2:
            QMessageBox.information(
                self, t("最少ブレ位相"),
                t("同じ検査の異なるフェーズの3DCTを2つ以上、横に並べて表示"
                  "してから実行してください。"))
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = pm.rank_phases([(i, v._vol) for i, (_p, v) in
                                  enumerate(cand)])
        finally:
            QApplication.restoreOverrideCursor()
        ranked, skipped = res["ranked"], res["skipped"]
        lines = []
        s0 = ranked[0][1] if ranked else 0.0
        # 3 decimals, 4 when 3 would still show two the same (user
        # 2026-12-21: the numbers themselves shown)
        dg = pm.display_digits([s for _i, s in ranked])

        def num(x):
            return f"{x:.{dg}f}"
        for r, (i, s) in enumerate(ranked, 1):
            lab = self._phase_motion_label(cand[i][0])
            if r == 1:
                lines.append(t("{r}位  ★ {lab}  ブレの指標 {s} HU",
                               r=r, lab=lab, s=num(s)))
            else:                # how far behind the first (user 2026-12-21)
                d = s - s0
                p = 100.0 * d / s0 if s0 > 0 else 0.0
                lines.append(t("{r}位  {lab}  ブレの指標 {s} HU",
                               r=r, lab=lab, s=num(s)))
                # the lead on a line of its own (user 2026-12-21: easier
                # to read)
                lines.append(PHASE_MOTION_LEAD_INDENT
                             + t("（1位より +{d} HU、+{p}%）",
                                 d=num(d), p=num(p)))
        for i, why in skipped:
            lines.append(t("対象外  {lab}  （{why}）",
                           lab=self._phase_motion_label(cand[i][0]),
                           why=t("断面の枚数が違います") if why == "slices"
                           else t("画像がありません")))
        if len(ranked) < 2:
            show_phase_motion_result(
                self, t("最少ブレ位相"),
                t("断面の枚数が同じ3DCTが2つ以上必要です。") + "\n\n"
                + "\n".join(lines))
            return
        best = cand[ranked[0][0]][0]
        try:
            self._set_active_pane(best)          # the best one framed
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
        n = len(range(*pm.slice_range(res["slices"] or 0)))
        s1 = ranked[1][1]
        gap = 100.0 * (s1 - s0) / s0 if s0 > 0 else 0.0
        near = (t("1位と2位の差は {p}% しかありません。ほぼ同等"
                  "で、この指標ではブレの差ははっきりしません。",
                  p=num(gap)) + "\n\n") if gap < pm.NEAR_PCT else ""
        # the ranking unwrapped (#1 one line, #2 … two), the notes wrapped
        # (user 2026-12-23)
        show_phase_motion_result(
            self, t("最少ブレ位相"),
            t("最もブレが少ないフェーズ: {lab}",
              lab=self._phase_motion_label(best)) + "\n\n"
            + "\n".join(lines),
            near
            + t("上下中央付近の {n} 断面それぞれと前後1枚の断面との HU の差"
                "（断面全体の平均）。小さいほどブレが少ない。", n=n))

    @staticmethod
    def _sv_sep():
        ln = QFrame()
        ln.setFrameShape(QFrame.Shape.VLine)
        ln.setFrameShadow(QFrame.Shadow.Sunken)
        return ln

    def _build_syncview_bar(self):
        """The unified SyncCT toolbar, shown ONLY while SyncCT is active: ONE
        control set that drives BOTH panes (per-pane toolbars are hidden). Row 1 =
        view controls (Bi/Lt/Rt, CenterLine, Measure, the interaction tools, the
        2-D transforms, Undo/Redo). Row 2 = SyncCT meta (level-sync 按分/mm,
        match-scale, End). Hidden otherwise. SyncCT is view-only — no image or
        border editing (Measure prompts to leave SyncCT).

        The buttons are FitButtons (user 2026-12-11): plain push buttons
        never shrink, so the two rows needed ~1.9k px — on a narrower screen
        the maximized window grew past it and the right edge of the images
        was cut off. Now a narrow window elides the labels instead, and the
        bar never widens the window (its horizontal minimum is ignored: what
        still does not fit is cut at the bar's right end, not the images)."""
        self._syncview_link = None
        bar = QWidget()
        bar.setSizePolicy(QSizePolicy.Policy.Ignored,
                          QSizePolicy.Policy.Preferred)
        outer = QVBoxLayout(bar)
        outer.setContentsMargins(8, 2, 8, 2)
        outer.setSpacing(2)
        r1 = QHBoxLayout(); r1.setSpacing(4)
        r2 = QHBoxLayout(); r2.setSpacing(8)
        outer.addLayout(r1)
        outer.addLayout(r2)

        # ---- Row 1: the shared view controls (both panes) ----
        self._sv_side_btns = {}
        for side, lab in (("Bi", "Bi"), ("Lt", "Lt"), ("Rt", "Rt")):
            b = FitButton(t(lab)); b.setCheckable(True)
            b.setMaximumWidth(40)                 # 2-char label → narrow
            b.setToolTip(t("Show both / left / right MPR pane in BOTH viewers"))
            b.clicked.connect(lambda _c, s=side: self._sv_side(s))
            self._sv_side_btns[side] = b
            r1.addWidget(b)
        # Reset + Color (view utilities) drive BOTH panes, next to Bi/Lt/Rt.
        self._sv_reset_btn = FitButton(t("Reset"))
        self._sv_reset_btn.setToolTip(t(
            "両ペインの表示位置をリセット（初期位置で再クリックすると W/L も）"))
        self._sv_reset_btn.clicked.connect(self._sv_reset)
        r1.addWidget(self._sv_reset_btn)
        self._sv_color_btn = FitButton(t("Color")); self._sv_color_btn.setCheckable(True)
        self._sv_color_btn.setStyleSheet(
            "QPushButton:checked{background:#e3ddaa;color:#101010;}")
        self._sv_color_btn.setToolTip(t("両ペインのHU疑似カラー表示を切替"))
        self._sv_color_btn.clicked.connect(self._sv_color)
        r1.addWidget(self._sv_color_btn)
        r1.addWidget(self._sv_sep())
        self._sv_cl_btn = FitButton(t("CenterLine")); self._sv_cl_btn.setCheckable(True)
        self._sv_cl_btn.setChecked(True)
        self._sv_cl_btn.setToolTip(t("Show/hide the crosshair on both panes"))
        self._sv_cl_btn.clicked.connect(self._sv_centerline)
        r1.addWidget(self._sv_cl_btn)
        self._sv_meas_btn = FitButton(t("📏 Measure"))
        self._sv_meas_btn.setToolTip(t(
            "Measuring is per-pane — it needs SyncCT off. Click to leave "
            "SyncCT (re-enter later via Tools ▸ SyncCT)."))
        self._sv_meas_btn.clicked.connect(self._sv_measure)
        r1.addWidget(self._sv_meas_btn)
        # Slab厚 (both panes): a display + selector to the right of Measure.
        self._sv_slab_lbl = QLabel(t("Slab(mm):"))
        r1.addWidget(self._sv_slab_lbl)
        self._sv_slab_spin = QDoubleSpinBox()
        self._sv_slab_spin.setRange(0.0, 50.0)
        self._sv_slab_spin.setSingleStep(0.5)
        self._sv_slab_spin.setDecimals(1)
        self._sv_slab_spin.setMaximumWidth(66)
        self._sv_slab_spin.setToolTip(t("両ペインのSlab-MIP厚 (0=薄いMPR)"))
        self._sv_slab_spin.valueChanged.connect(self._sv_slab)
        r1.addWidget(self._sv_slab_spin)
        r1.addWidget(self._sv_sep())
        # Interaction tools (same set as a CT viewer's row 2).
        self._sv_tool_btns = {}
        for name, lab in (("ZOOM", "Zoom"), ("MOVE", "Move"), ("ROTATE", "Rotate"),
                          ("SPIN", "Spin"), ("PAGING", "Paging"),
                          ("THICK", "Thick"), ("WL", "WL")):
            b = FitButton(t(lab)); b.setCheckable(True)
            b.clicked.connect(lambda _c, n=name: self._sv_tool(n))
            self._sv_tool_btns[name] = b
            r1.addWidget(b)
        r1.addWidget(self._sv_sep())
        for kind, lab in (("rt90", "Rt90°"), ("lt90", "Lt90°"),
                          ("fliph", "Flip-H"), ("flipv", "Flip-V")):
            b = FitButton(t(lab))
            b.setMaximumWidth(58)                 # compact — free width for r1
            b.clicked.connect(lambda _c, k=kind: self._sv_action("transform", k))
            r1.addWidget(b)
        _spin = FitButton(t("Spin+"))
        _spin.setMaximumWidth(52)
        _spin.clicked.connect(lambda: self._sv_action("spin_snap"))
        r1.addWidget(_spin)
        # Spin= (as in the CT viewers, right of Spin+): head up / feet down
        self._sv_spin_eq_btn = FitButton(t("Spin="))
        self._sv_spin_eq_btn.setMaximumWidth(58)
        self._sv_spin_eq_btn.setToolTip(t("Spin=：断面の中で画像を回し、体の頭側を上・尾側を下にそろえます（左室短軸なら肝臓側の下縁が水平に）。Shift+クリックで両ペイン"))
        self._sv_spin_eq_btn.clicked.connect(
            lambda: self._sv_action("spin_eq_snap"))
        r1.addWidget(self._sv_spin_eq_btn)
        self._sv_wb_btn = FitButton(t("WB reverse")); self._sv_wb_btn.setCheckable(True)
        self._sv_wb_btn.clicked.connect(self._sv_wb)
        r1.addWidget(self._sv_wb_btn)
        r1.addWidget(self._sv_sep())
        self._sv_undo_btn = FitButton(t("Undo"))
        self._sv_undo_btn.clicked.connect(self._sv_undo)
        r1.addWidget(self._sv_undo_btn)
        self._sv_redo_btn = FitButton(t("Redo"))
        self._sv_redo_btn.clicked.connect(self._sv_redo)
        r1.addWidget(self._sv_redo_btn)
        r1.addStretch(1)

        # ---- Row 2: SyncCT meta ----
        lbl = QLabel("🔗 " + t("SyncCT"))
        f = lbl.font(); f.setBold(True); lbl.setFont(f)
        r2.addWidget(lbl)
        r2.addSpacing(10)
        # Redo the start-up choices without leaving SyncCT (user 2026-11-23):
        # 位置合わせ = the 「画像位置合わせ」 dialog, 縮尺合わせ = same zoom.
        self._sv_align_btn = FitButton(t("位置合わせ"))
        self._sv_align_btn.setToolTip(t(
            "画像位置合わせをやり直す（今のまま / MV-AoV点 / Apex点 / 再設定）"))
        self._sv_align_btn.clicked.connect(self._sv_realign)
        r2.addWidget(self._sv_align_btn)
        self._sv_scale_btn = FitButton(t("縮尺合わせ"))
        self._sv_scale_btn.setToolTip(t(
            "両ペインを同じズームに合わせ直す（各自でズームした後に）"))
        self._sv_scale_btn.clicked.connect(self._sv_match_scale)
        r2.addWidget(self._sv_scale_btn)
        r2.addSpacing(10)
        self._sv_level_cap = QLabel(t("レベル同期:"))
        r2.addWidget(self._sv_level_cap)
        self._sv_frac_btn = FitButton(t("按分")); self._sv_frac_btn.setCheckable(True)
        self._sv_frac_btn.setToolTip(t(
            "apex→M弁中心を 0〜100% で対応（左室長が違っても同じ相対レベルを"
            "並べる＝フェーズ間比較向け）"))
        self._sv_frac_btn.clicked.connect(lambda: self._sv_set_level_mode(True))
        r2.addWidget(self._sv_frac_btn)
        self._sv_mm_btn = FitButton(t("mm")); self._sv_mm_btn.setCheckable(True)
        self._sv_mm_btn.setToolTip(t("MV-AoV点からの絶対 mm で対応（左室長の差が見える）"))
        self._sv_mm_btn.clicked.connect(lambda: self._sv_set_level_mode(False))
        r2.addWidget(self._sv_mm_btn)
        # Shown (in black) INSTEAD of the 按分/mm buttons when the LV long axis
        # isn't defined yet — so the row always reads something in black.
        self._sv_level_na = QLabel(t("MV・Apex未設定"))
        self._sv_level_na.setStyleSheet("color:black;")
        r2.addWidget(self._sv_level_na)
        r2.addSpacing(16)
        self._sv_exit_btn = FitButton(t("SyncCT終了"))
        self._sv_exit_btn.clicked.connect(self._stop_syncview)
        r2.addWidget(self._sv_exit_btn)
        r2.addStretch(1)

        self._syncview_bar = bar
        bar.setVisible(False)
        return bar

    # ---- SyncCT shared-toolbar actions (drive BOTH linked viewers) ----
    def _sv_viewers(self) -> list:
        link = getattr(self, "_syncview_link", None)
        return link.viewers() if link is not None else []

    def _sv_action(self, name: str, arg=None) -> None:
        for v in self._sv_viewers():
            try:
                v.sync_action(name, arg)
            except Exception:                            # noqa: BLE001
                pass
        # Tool selection doesn't change the view; the others (transform / side /
        # centreline / WB / spin-snap) do → make them undoable too.
        if name != "tool":
            link = getattr(self, "_syncview_link", None)
            if link is not None:
                link.note_view_change()

    def _sv_side(self, side: str) -> None:
        for s, b in self._sv_side_btns.items():
            b.setChecked(s == side)
        self._sv_action("side", side)

    def _sv_centerline(self) -> None:
        self._sv_action("centerline", self._sv_cl_btn.isChecked())

    def _sv_wb(self) -> None:
        self._sv_action("wb", self._sv_wb_btn.isChecked())

    def _sv_tool(self, name: str) -> None:
        for n, b in self._sv_tool_btns.items():
            b.setChecked(n == name)
        self._sv_action("tool", name)

    def _sv_reset(self) -> None:
        self._sv_action("reset")

    def _sv_color(self) -> None:
        self._sv_action("color", self._sv_color_btn.isChecked())

    def _sv_slab(self, mm) -> None:
        self._sv_action("slab", float(mm))

    def _sv_measure(self) -> None:
        """Measure is per-pane → leave SyncCT to measure."""
        if QMessageBox.question(
                self, t("SyncCT"),
                t("Measuring is per-pane and needs SyncCT OFF. Exit SyncCT "
                  "to measure?  (Re-enter later via Tools ▸ SyncCT.)"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
        ) == QMessageBox.StandardButton.Yes:
            self._stop_syncview()

    def _sv_undo(self) -> None:
        link = getattr(self, "_syncview_link", None)
        if link is not None:
            link.undo()

    def _sv_redo(self) -> None:
        link = getattr(self, "_syncview_link", None)
        if link is not None:
            link.redo()

    def _sv_update_undo_buttons(self) -> None:
        link = getattr(self, "_syncview_link", None)
        self._sv_undo_btn.setEnabled(link is not None and link.can_undo())
        self._sv_redo_btn.setEnabled(link is not None and link.can_redo())

    def _sv_set_level_mode(self, fraction: bool) -> None:
        """レベル同期 按分/mm selector clicked."""
        if getattr(self, "_syncview_link", None) is not None:
            self._syncview_link.set_level_fraction(fraction)
        self._sv_update_level_buttons(fraction)

    def _sv_update_level_buttons(self, fraction: bool) -> None:
        active = "background:#1f77b4;color:white;"
        self._sv_frac_btn.setChecked(fraction)
        self._sv_mm_btn.setChecked(not fraction)
        self._sv_frac_btn.setStyleSheet(active if fraction else "")
        self._sv_mm_btn.setStyleSheet("" if fraction else active)

    def _sv_sync_bar_state(self) -> None:
        """Level-sync row: when an LV long axis exists show the 按分/mm selector
        (one filled); otherwise show a black 'MV・Apex未設定' label instead. The
        'レベル同期:' caption is ALWAYS black (never greyed)."""
        link = getattr(self, "_syncview_link", None)
        lvl = link is not None and link.level_link_active()
        self._sv_level_cap.setEnabled(True)          # caption always black
        self._sv_frac_btn.setVisible(lvl)
        self._sv_mm_btn.setVisible(lvl)
        self._sv_level_na.setVisible(not lvl)
        if lvl:
            self._sv_update_level_buttons(link.level_fraction)
            self._sv_mm_btn.setToolTip(
                t("MV-AoV点からの絶対 mm で対応（左室長の差が見える）")
                if getattr(link, "mm_ref", "mv") == "mv"
                else t("apex からの絶対 mm で対応（左室長の差が見える）"))

    def _sv_match_scale(self) -> None:
        if getattr(self, "_syncview_link", None) is not None:
            self._syncview_link.match_scale()
            self._sv_set_scale_matched(True)

    def _sv_realign(self) -> None:
        """位置合わせ (SyncCT bar): the start-up 「画像位置合わせ」 again — move
        both CTs onto the MV-AoV / Apex point (the mm level link then counts
        from it), or leave them (今のまま / 再設定). SyncCT stays on."""
        link = getattr(self, "_syncview_link", None)
        if link is None:
            return
        from multi_dicomviewer.ui import sync_view as _sv
        viewers = link.viewers()
        how = self._sv_ask_start_mode(
            {w: _sv.point_available(viewers, w) for w in _sv.LANDMARKS})
        if how not in _sv.LANDMARKS:
            return
        try:
            ok = _sv.center_on_point(viewers, how)
        except Exception:                                # noqa: BLE001
            ok = False
        if not ok:
            QMessageBox.warning(self, t("SyncCT"),
                                t("Could not move the images to the chosen point."))
            return
        self._sv_spin_left(viewers)          # as at the start: Spin= on the left
        if link.level_link_active():
            link.set_mm_ref(how)
            link.set_level_fraction(False)
        link.note_view_change()
        self._sv_sync_bar_state()

    def _sv_spin_left(self, viewers) -> None:
        """Spin= on the LEFT pane ("A") of each CT (user 2026-12-11): in the
        usual SyncCT use the left pane is the short axis and the right the
        long axis, so the first SyncCT view shows both short axes head up /
        feet down. A pane with no head-foot direction is left as it is."""
        for v in viewers:
            try:
                if (v._spin_eq_foot_dir("A") is not None
                        and v._spin_eq_snap_pane("A")):
                    v._view_initial = False
                    v._spin_eq_refresh(("A",))
            except Exception:                            # noqa: BLE001
                traceback.print_exc()

    def _sv_set_scale_matched(self, matched: bool) -> None:
        """Tint the '縮尺を合わせる' button green while both panes share one scale
        (a synced zoom keeps them matched), so 'already same scale' is visible."""
        b = getattr(self, "_sv_scale_btn", None)
        if b is None:
            return
        if matched:
            b.setStyleSheet("background:#2e7d32;color:white;")
            b.setText(t("縮尺一致中"))
        else:
            b.setStyleSheet("")
            b.setText(t("縮尺合わせ"))

    def _toggle_syncview(self) -> None:
        """Tools ▸ SyncCT (checkable): link / unlink the two shown CTs so mouse
        / keyboard operations in either are mirrored to the other."""
        if getattr(self, "_syncview_link", None) is not None:
            self._stop_syncview()
            return
        viewers = self._syncview_ct_viewers()
        if len(viewers) < 2:
            self._syncview_act.setChecked(False)
            QMessageBox.information(
                self, t("SyncCT"),
                t("Show two CT series (one per pane) first, then turn "
                  "SyncCT on."),
            )
            return
        viewers = viewers[:self._syncview_max()]  # 2 … N (user 2026-12-21)
        from multi_dicomviewer.ui import sync_view as _sv
        # 1) Image alignment (user 2026-11-23): keep the current views, or move
        #    each CT so its MV-AoV point / Apex point is the image centre, or
        #    back out to re-adjust by hand (再設定).
        how = self._sv_ask_start_mode(
            {w: _sv.point_available(viewers, w) for w in _sv.LANDMARKS})
        if how not in ("current",) + _sv.LANDMARKS:
            self._syncview_act.setChecked(False)
            return
        if how in _sv.LANDMARKS:
            try:
                ok = _sv.center_on_point(viewers, how)
            except Exception:                            # noqa: BLE001
                ok = False
            if not ok:
                self._syncview_act.setChecked(False)
                QMessageBox.warning(
                    self, t("SyncCT"),
                    t("Could not move the images to the chosen point."))
                return
        # The left pane (the short axis in the usual SyncCT use) of BOTH CTs
        # starts with Spin= (head up / feet down) — before the link, so the
        # roll isn't mirrored onto the other CT a second time.
        self._sv_spin_left(viewers)
        self._syncview_link = _sv.SyncViewLink(list(viewers), self)
        self._syncview_link.set_undo_callback(self._sv_update_undo_buttons)
        if self._syncview_link.level_link_active():
            if how in _sv.LANDMARKS:
                # Aligned on a point → the level link counts mm FROM that point.
                self._syncview_link.set_mm_ref(how)
                self._syncview_link.set_level_fraction(False)
            else:
                # Default 按分 (fraction) — the phase-comparison case.
                self._syncview_link.set_level_fraction(True)
        # 2) Offer the same-scale lock.
        if QMessageBox.question(
                self, t("SyncCT"),
                t("Match the two CTs to the same zoom (scale) now?\n"
                  "Choose No to keep each view's current zoom."),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
        ) == QMessageBox.StandardButton.Yes:
            self._syncview_link.match_scale()
            self._sv_set_scale_matched(True)
        else:
            self._sv_set_scale_matched(False)
        # Hide each pane's own toolbar / below bars — the shared bar drives both.
        for v in viewers:
            try:
                v.set_syncview_ui(True)
            except Exception:                            # noqa: BLE001
                pass
        self._syncview_active = True
        self._sv_set_tool_shortcuts(True)    # Z/V/R/S/G/T/W → shared tools
        self._sync_xa_shortcuts()            # keep cine keys off during SyncCT
        self._sv_init_bar_state(viewers[0])
        self._syncview_act.setChecked(True)
        self._syncview_bar.setVisible(True)
        self._sv_sync_bar_state()
        self._sv_update_undo_buttons()
        self._refresh_active_pane_border()

    def _sv_ask_start_mode(self, points_ok: dict):
        """SyncCT start: 「画像位置合わせ」. Returns "current" (keep the two
        panes' views), "mv" / "apex" (move each CT so that LV point is the image
        centre — offered only when BOTH CTs have it; *points_ok* = {"mv": bool,
        "apex": bool}) or None (再設定: back out, adjust by hand, start again)."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(t("SyncCT"))
        txt = t("Image alignment: how should the two CTs be lined up?")
        if not all(points_ok.get(w) for w in ("mv", "apex")):
            txt += "\n\n" + t("(A point that is not set on both CTs cannot "
                              "be chosen.)")
        box.setText(txt)
        b_cur = box.addButton(t("As it is"), QMessageBox.ButtonRole.AcceptRole)
        b_cur.setToolTip(t("Start from the two panes' current views."))
        btn = {}
        for w, lab in (("mv", "MV-AoV point"), ("apex", "Apex point")):
            b = box.addButton(t(lab), QMessageBox.ButtonRole.AcceptRole)
            b.setEnabled(bool(points_ok.get(w)))
            b.setToolTip(t(
                "Turn each CT onto its Apex→MV-AoV line (right pane: long axis, "
                "the line vertical; left pane: short axis ⟂ the line) through "
                "this point at the image centre; zoom unchanged. The mm level "
                "link counts from this point."))
            btn[w] = b
        b_redo = box.addButton(t("Re-adjust"), QMessageBox.ButtonRole.RejectRole)
        b_redo.setToolTip(t("Don't start yet — adjust the views by hand, then "
                            "turn SyncCT on again."))
        box.setDefaultButton(b_cur)
        box.setEscapeButton(b_redo)
        box.exec()
        c = box.clickedButton()
        if c is b_cur:
            return "current"
        for w, b in btn.items():
            if c is b and points_ok.get(w):
                return w
        return None

    def _sv_init_bar_state(self, v) -> None:
        """Reflect viewer *v*'s current side / CenterLine / tool on the shared
        bar so the toolbar matches what's on screen at SyncCT start."""
        try:
            side = v.current_side() if hasattr(v, "current_side") else "Bi"
        except Exception:                                # noqa: BLE001
            side = "Bi"
        for s, b in self._sv_side_btns.items():
            b.setChecked(s == (side if side in self._sv_side_btns else "Bi"))
        cl = bool(getattr(getattr(v, "_cl_btn", None), "isChecked", lambda: True)())
        self._sv_cl_btn.setChecked(cl)
        tool = getattr(v, "_tool", "PAGING")
        for n, b in self._sv_tool_btns.items():
            b.setChecked(n == tool)
        # Reflect Color + Slab厚 from the reference viewer.
        if getattr(self, "_sv_color_btn", None) is not None:
            self._sv_color_btn.setChecked(bool(getattr(v, "_color", False)))
        if getattr(self, "_sv_slab_spin", None) is not None:
            try:
                k = v._sv_shown_pane() if hasattr(v, "_sv_shown_pane") else "A"
                mm = float(getattr(v, "_thick", {}).get(k, 0.0))
            except Exception:                            # noqa: BLE001
                mm = 0.0
            self._sv_slab_spin.blockSignals(True)
            self._sv_slab_spin.setValue(mm)
            self._sv_slab_spin.blockSignals(False)

    def _stop_syncview(self) -> None:
        """Drop the SyncCT link (from the menu toggle, the bar, or when the
        panes change)."""
        link = getattr(self, "_syncview_link", None)
        viewers = link.viewers() if link is not None else []
        if link is not None:
            link.teardown()
            self._syncview_link = None
        for v in viewers:
            try:
                v.set_syncview_ui(False)
            except Exception:                            # noqa: BLE001
                pass
        self._syncview_active = False
        self._sv_set_tool_shortcuts(False)   # release Z/V/R/S/G/T/W
        self._sync_xa_shortcuts()            # restore cine keys per active pane
        if getattr(self, "_syncview_act", None) is not None:
            self._syncview_act.setChecked(False)
        if getattr(self, "_syncview_bar", None) is not None:
            self._syncview_bar.setVisible(False)
        self._refresh_active_pane_border()

    # ============================ Case Presentation ====================
    def _open_case_presentation(self) -> None:
        """Tools ▸ Case Presentation — a time-ordered table of the open series
        with comments; each row's 表示 button re-displays that image exactly as
        captured. A single window instance is kept so the list survives closing."""
        from multi_dicomviewer.ui.case_presentation_window import (
            CasePresentationWindow)
        w = getattr(self, "_casepres_win", None)
        if w is None:
            # Dockable panel: registered in the LEFT area and tabbed with the
            # Studies dock by DEFAULT (bottom tabs switch Studies / Case
            # Presentation / Coronary Tree). Floating is still available — drag
            # the tab out, or double-click its title bar, to float it.
            w = CasePresentationWindow(self)
            self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, w)
            if getattr(self, "_studies_dock", None) is not None:
                self.tabifyDockWidget(self._studies_dock, w)
            self._casepres_win = w
            w.resize(760, 520)
            # While this panel is open it owns Shift+F / Shift+A (次/前シリーズ);
            # free them from the viewer's last/first-image binding so Qt doesn't go
            # ambiguous. Restored when the panel is hidden/closed.
            try:
                w.visibilityChanged.connect(
                    lambda *_: self._sync_casepres_nav())
            except Exception:                            # noqa: BLE001
                pass
        self._sync_casepres_nav()
        self._info_tabs_unfold(front=w)
        # Robust restore: a title-bar double-click toggles float/dock and can
        # leave the panel closed, hidden behind the Studies tab, shrunk, or
        # off-screen. Always bring it back visible with a sane geometry.
        if not w.isVisible():
            w.show()
        if w.isFloating():
            too_small = w.width() < 240 or w.height() < 160
            scr = self.screen().availableGeometry() if self.screen() else None
            off = scr is not None and not scr.intersects(w.frameGeometry())
            if too_small or off:
                w.resize(760, 520)
                c = self.geometry().center()
                w.move(max(0, c.x() - 380), max(0, c.y() - 260))
        w.show()
        w.raise_()
        w.activateWindow()
        return w

    def _sync_casepres_nav(self) -> None:
        """Disable the viewer's Shift+F / Shift+A (last/first image) while the Case
        Presentation panel is OPEN (visible) — the panel reuses those keys for
        次/前シリーズ, and two app-wide shortcuts on one key go ambiguous in Qt.
        Re-enabled when the panel is hidden / closed / tabbed away."""
        w = getattr(self, "_casepres_win", None)
        open_ = self._casepres_open()
        if w is not None:                                # panel 次/前シリーズ
            for sc in getattr(w, "_series_nav_scs", []):
                try:
                    sc.setEnabled(open_)
                except Exception:                        # noqa: BLE001
                    pass
        # the viewer's pair: off while the panel is open, else as the active
        # pane allows (_sync_xa_shortcuts gates both)
        try:
            self._sync_xa_shortcuts()
        except Exception:                                # noqa: BLE001
            for sc in getattr(self, "_nav_shift_scs", []):
                sc.setEnabled(not open_)

    def _casepres_open(self) -> bool:
        """Is the Case Presentation panel open (visible)?"""
        w = getattr(self, "_casepres_win", None)
        try:
            return w is not None and w.isVisible()
        except RuntimeError:                             # (deleted)
            return False

    def _tab_menu_docks(self) -> list:
        """(表示 menu action, its dock or None) for every left tab."""
        return [
            (self._studies_tab_act, getattr(self, "_studies_dock", None)),
            (self._analysis_act, getattr(self, "_analysis_panel", None)),
            (self._corotree_act, getattr(self, "_corotree_win", None)),
            (self._casepres_act, getattr(self, "_casepres_win", None)),
        ]

    def _sync_tab_menu(self) -> None:
        """表示 ▸ the tab names: ✓ on the shown ones (a tab behind another
        tab counts as shown)."""
        for act, d in self._tab_menu_docks():
            try:
                on = d is not None and not d.isHidden()
            except RuntimeError:                         # (deleted)
                on = False
            act.setChecked(on)

    def _info_tabs_unfold(self, front=None) -> None:
        """Bring back what 「情報タブを隠す」 tucked away (when any is), so a
        tab opened from a menu never sits alone with Studies missing."""
        pending = self._info_tabs_pending()
        if pending:
            self._info_tabs_restore(pending, front=front)
            self._update_info_btn_text()

    def _bring_dock_on_screen(self, d, w: int, h: int) -> None:
        """A floating dock off the screen (or shrunk) → the middle."""
        if not d.isFloating():
            return
        scr = self.screen().availableGeometry() if self.screen() else None
        off = scr is not None and not scr.intersects(d.frameGeometry())
        if off or d.width() < 120 or d.height() < 120:
            d.resize(w, h)
            c = self.geometry().center()
            d.move(max(0, c.x() - w // 2), max(0, c.y() - h // 2))

    def _open_studies_tab(self):
        """表示 ▸ Studies — show the Studies tab and bring it to the front."""
        d = getattr(self, "_studies_dock", None)
        if d is None:
            return None
        self._info_tabs_unfold(front=d)
        d.show()
        self._bring_dock_on_screen(d, 380, 600)
        d.raise_()
        self._update_info_btn_text()
        return d

    def _show_all_tabs(self) -> None:
        """表示 ▸ すべてのタブを再表示 — Studies, LV/Coronary/Territory, and the
        Coronary Tree / Case Presentation tabs opened before in this session;
        Studies ends in front."""
        self._info_tabs_unfold()
        self._open_analysis_tab()
        if getattr(self, "_corotree_win", None) is not None:
            self._open_coronary_tree()
        if getattr(self, "_casepres_win", None) is not None:
            self._open_case_presentation()
        self._open_studies_tab()
        self._sync_tab_menu()

    def _open_analysis_tab(self):
        """表示 ▸ LV/Coronary/Territory — show that dock again (after its
        tab's 「×」) and bring it to the front; a floating one off the screen
        comes back."""
        ap = getattr(self, "_analysis_panel", None)
        if ap is None:
            return None
        self._info_tabs_unfold(front=ap)
        ap.show()
        if ap.isFloating():
            scr = self.screen().availableGeometry() if self.screen() else None
            if scr is not None and not scr.intersects(ap.frameGeometry()):
                c = self.geometry().center()
                ap.move(max(0, c.x() - 150), max(0, c.y() - 250))
        ap.raise_()
        return ap

    def _open_coronary_tree(self):
        """Tools ▸ Coronary Tree — a dockable branch-tree list of the coronary
        centrelines for a CT Territory analysis. One instance is kept. Docks +
        tabs with Studies in the LEFT area by default; drag the tab out (or
        double-click its title bar) to float it."""
        from multi_dicomviewer.ui.coronary_tree_window import CoronaryTreeWindow
        w = getattr(self, "_corotree_win", None)
        if w is None:
            w = CoronaryTreeWindow(self)
            self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, w)
            if getattr(self, "_studies_dock", None) is not None:
                # after LV/Coronary/Territory (the group's last tab)
                self.tabifyDockWidget(
                    getattr(self, "_analysis_panel", None)
                    or self._studies_dock, w)
            self._corotree_win = w
            w.resize(360, 520)
            w.treeChanged.connect(self.refresh_ct_mode_bars)
            self.analysis_panel_refresh()        # its Territory part → the tab
        self._info_tabs_unfold(front=w)
        if not w.isVisible():
            w.show()
        if w.isFloating():
            too_small = w.width() < 220 or w.height() < 160
            scr = self.screen().availableGeometry() if self.screen() else None
            off = scr is not None and not scr.intersects(w.frameGeometry())
            if too_small or off:
                w.resize(360, 520)
                c = self.geometry().center()
                w.move(max(0, c.x() - 180), max(0, c.y() - 260))
        w.show()
        w.raise_()
        w.activateWindow()
        return w

    def coronary_series_meta(self, uid: str) -> dict:
        """Live metadata (patient / study date / series number) of a LOADED CT
        series, looked up by UID (base-UID match tolerating a '#…' suffix), for
        the Coronary Tree's CT-group label. Empty dict if the CT isn't loaded."""
        if not uid:
            return {}
        se = self._series_by_uid.get(uid)
        if se is None:
            base = uid.split("#", 1)[0]
            for k, s in self._series_by_uid.items():
                if k == uid or k.split("#", 1)[0] == base:
                    se = s
                    break
        import os
        hdr = getattr(se, "header", None) if se is not None else None
        src = ""
        if se is not None:
            try:
                files = list(getattr(se, "files", []) or [])
                if files:
                    src = os.path.dirname(os.path.abspath(files[0]))
            except Exception:                            # noqa: BLE001
                src = ""
        # Fallback: the UID lookup can miss (the saved corotree UID isn't an
        # exact/base match of any loaded series' SeriesInstanceUID) OR the found
        # LoadedSeries may carry no retained header — yet the CT is right there on
        # screen. Read the header straight off the pane DISPLAYING this tree's CT
        # (the live viewer header that DICOM Info shows), so a re-save embeds the
        # 症例/検査日/Se# instead of leaving the row a bare UID.
        if hdr is None:
            hdr2, src2 = self._coronary_displayed_header(uid)
            if hdr2 is not None:
                hdr = hdr2
                src = src or src2
        if hdr is None:
            return {}
        pn = str(getattr(hdr, "PatientName", "") or "")
        return {
            "patient": pn.split("^")[0].strip() or pn.strip(),
            "date": str(getattr(hdr, "StudyDate", "")
                        or getattr(hdr, "AcquisitionDate", "") or ""),
            "series_number": str(getattr(hdr, "SeriesNumber", "") or ""),
            "src_dir": src,
        }

    def _coronary_displayed_header(self, uid: str):
        """(header, src_dir) read from the CT viewer of a pane currently DISPLAYING
        this tree's CT: a pane whose shown SeriesUID base-matches *uid*, else the
        active pane (the user is looking at the tree's CT when they save). The live
        viewer header is authoritative (it's what DICOM Info renders); returns
        (None, '') if no CT viewer is up."""
        base = (uid or "").split("#", 1)[0]
        try:
            shown = self._shown_panes()
        except Exception:                                # noqa: BLE001
            shown = []
        ordered = []
        for p in shown:                                  # UID-matching panes first
            try:
                su = p.shown_series_uid() or ""
            except Exception:                            # noqa: BLE001
                su = ""
            if su and (su == uid or su.split("#", 1)[0] == base):
                ordered.append(p)
        if self._active is not None and self._active not in ordered:
            ordered.append(self._active)                 # safety net: active pane
        for p in ordered:
            v = p.current_viewer() if p is not None else None
            h = getattr(v, "_header", None)
            if h is None:
                continue
            src = ""
            try:
                if hasattr(v, "_lv_series_dir"):
                    src = v._lv_series_dir() or ""
            except Exception:                            # noqa: BLE001
                src = ""
            return h, src
        return None, ""

    def coronary_register_cpr(self, data, name=None, path=None) -> bool:
        """A CT viewer's 登録 button: register an in-memory CPR into the Coronary
        Tree panel (opening it if needed), routed to its source CT by series UID,
        then refresh the overlay. *path* = the .cpr.json it was saved to (kept for
        in-place overwrite). Returns True if it was added."""
        w = self._open_coronary_tree()          # ensure the panel exists + visible
        if w is None or not hasattr(w, "register_cpr"):
            return False
        try:
            ok = bool(w.register_cpr(data, name, path))
        except Exception:                        # noqa: BLE001
            import traceback
            traceback.print_exc()
            return False
        if ok:
            self.coronary_overlay_refresh()
            # ツリー登録 → CoronaryTreeモード on the CT that registered it.
            v = (self._active.current_viewer()
                 if getattr(self, "_active", None) is not None else None)
            if v is not None and hasattr(v, "_ct_mode_auto"):
                try:
                    v._ct_mode_auto("coronary")
                except Exception:                        # noqa: BLE001
                    pass
        return ok

    def coronary_show_ct(self, series_uid: str, src_dir: str = "",
                         cpr_dir: str = "", prompt: bool = True) -> str:
        """Ensure the 3-D CT a coronary CPR was built on is loaded and shown, so
        the Coronary Tree can draw its overlay on that volume. Order of
        preference:
          1. the series is already loaded (by UID) → focus / show it;
          2. a valid saved source folder (src_dir from the .cpr.json) → scan it;
          3. (only when *prompt*) the folder holding the .cpr.json/.corotree.json
             (cpr_dir) → scan it recursively (the CT usually lives here / below),
             so the source CT is auto-identified without asking;
          4. (only when *prompt*) ask the user to pick the folder.
        After a scan it POLLS until the series is indexed, then shows it and
        refreshes the overlay again once the volume has decoded — so the CPR
        lines appear on the first go (no need to press 画像表示 twice).
        *prompt* is False for the automatic CPR-load path so a plain drag&drop of
        .cpr.json never scans or pops a dialog. Returns a short status string."""
        import os
        from PyQt6.QtCore import QTimer
        from PyQt6.QtWidgets import QFileDialog

        # Per-source "already located" latch. A deliberate find can start SEVERAL
        # concurrent poll chains (corotree drop + overlay show both call this), and
        # each would time out and re-pop the folder dialog. Once the user has
        # picked a folder for this source we stop asking again until the CT
        # actually loads (cleared on success) — so after one good pick the image
        # just appears, no second "OK".
        located = getattr(self, "_coro_ct_located", None)
        if located is None:
            located = self._coro_ct_located = set()
        latch_key = series_uid or cpr_dir or src_dir

        def _remember():
            # where this CT really is on this PC → found directly next time,
            # whichever JSON (territory / corotree / FullLv / cpr) asks for it
            # (user 2026-12-06: found by hand, then "not found" again)
            try:
                live = (self.coronary_series_meta(series_uid) or {}).get(
                    "src_dir", "") or ""
                if live and os.path.isdir(live):
                    from multi_dicomviewer.core import settings as _st
                    _st.save_ct_location(series_uid, live)
            except Exception:                            # noqa: BLE001
                pass

        def _poll_show(attempt=0, on_fail=None):
            # Wait for the (async) folder scan to index the series, then show it
            # and draw the overlay; refresh again after the volume decodes.
            if series_uid and self._coronary_display_uid(series_uid):
                _remember()
                # … and again once its files are indexed (user 2026-12-19:
                # shown at once, the folder was not known yet — not kept)
                QTimer.singleShot(1600, _remember)
                located.discard(latch_key)      # resolved → allow a future re-find
                self._coro_drop_cancel_forget(series_uid)
                for ms in (0, 700, 1600):
                    QTimer.singleShot(ms, self.coronary_overlay_refresh)
                return
            if attempt < 15:                    # ~4.5 s to index the scanned folder
                QTimer.singleShot(300, lambda: _poll_show(attempt + 1, on_fail))
                return
            # a folder scan still running (a big CT takes longer than 4.5 s):
            # wait for it — asking now popped 「元の3DCTデータが見つかりません」
            # although the CT came up a moment later (user 2026-11-30)
            if getattr(self, "_scans", None) and attempt < 400:   # ≤ ~2 min
                QTimer.singleShot(300, lambda: _poll_show(attempt + 1, on_fail))
                return
            # Still not found. Do NOT broad-search (a huge parent scan was the
            # "元3DCT探し迷子"). Hand off to the user to LOCATE the folder.
            if on_fail is not None:
                on_fail()

        def _ask_ct_folder():
            # The source 3-D CT wasn't found where it was expected → let the USER
            # pick its folder (no automatic broad search). Guard against re-entry
            # so a second drop/poll can't stack dialogs, AND against re-asking once
            # the user has already picked a folder for this source (a slower poll
            # chain must not pop the dialog again).
            if getattr(self, "_coro_ct_prompting", False):
                return
            if latch_key in located:
                return
            # the CT is there after all (indexed / on screen): no question
            if series_uid and self._coronary_display_uid(series_uid):
                located.discard(latch_key)
                for ms in (0, 700, 1600):
                    QTimer.singleShot(ms, self.coronary_overlay_refresh)
                return
            self._coro_ct_prompting = True
            folder = ""
            try:
                # said first, then the choice (user 2026-12-02): search for
                # the CT by hand, or cancel loading the analysis data
                if self._coro_ct_missing_ask():
                    start = ""
                    for cand in (cpr_dir, src_dir):
                        if cand and os.path.isdir(cand):
                            start = cand
                            break
                    folder = QFileDialog.getExistingDirectory(
                        self, t("元の3DCTデータのフォルダを選択してください"),
                        start)
            finally:
                self._coro_ct_prompting = False
            if folder:
                located.add(latch_key)          # don't ask again for this source
                self.case_open_folders([folder], dicom_only=True,
                                       series_uid=series_uid)
                QTimer.singleShot(300, lambda: _poll_show(0, None))  # no re-prompt
            else:
                self._coro_drop_cancel_run(series_uid)

        if series_uid and self.case_series_loaded(series_uid):
            _remember()                         # opened by hand → remembered
            located.discard(latch_key)          # loaded → clear any stale latch
            self._coro_drop_cancel_forget(series_uid)
            ok = self._coronary_display_uid(series_uid)
            for ms in (0, 700, 1600):
                QTimer.singleShot(ms, self.coronary_overlay_refresh)
            return t("表示中") if ok else ""
        # Where this CT was last opened on this PC (found by hand / moved) —
        # before the saved folder, which may exist but not hold it any more
        if series_uid:
            from multi_dicomviewer.core import settings as _st
            from multi_dicomviewer.core.dicom_io import folder_has_series
            known = _st.load_ct_location(series_uid)
            if known and os.path.isdir(known) \
                    and folder_has_series(known, series_uid):
                try:
                    from multi_dicomviewer.core import perf_trace
                    perf_trace.info("source-CT folder: remembered on this PC")
                except Exception:                        # noqa: BLE001
                    pass
                self.case_open_folders([known], dicom_only=True,
                                       series_uid=series_uid)
                QTimer.singleShot(300, lambda: _poll_show(
                    0, _ask_ct_folder if prompt else None))
                return t("3DCTを読込中…")
        # The CT is known by UID → only ITS files are read (user 2026-12-05:
        # the whole folder, 7015 files, took 36 s on Windows).
        if src_dir and os.path.isdir(src_dir):
            try:
                from multi_dicomviewer.core import perf_trace
                perf_trace.info("source-CT folder: the saved path")
            except Exception:                            # noqa: BLE001
                pass
            self.case_open_folders([src_dir], dicom_only=True,
                                   series_uid=series_uid)
            QTimer.singleShot(300, lambda: _poll_show(0, _ask_ct_folder if prompt
                                                      else None))
            return t("3DCTを読込中…")
        if not prompt:
            return t("元3DCT未読込")           # auto path: never scan / prompt
        # The saved CT folder is gone (another PC / moved): its folder of the
        # SAME NAME below the JSON's folder → read only that one (user
        # 2026-12-05: 3 phase folders of one series UID, 343 of 1029 needed)
        if src_dir and cpr_dir and os.path.isdir(cpr_dir):
            from multi_dicomviewer.core.dicom_io import find_moved_folder
            moved = find_moved_folder(src_dir, cpr_dir)
            if moved:
                try:
                    from multi_dicomviewer.core import perf_trace
                    perf_trace.info("source-CT folder: saved path gone → "
                                    "same-named folder found below the JSON")
                except Exception:                        # noqa: BLE001
                    pass
                self.case_open_folders([moved], dicom_only=True,
                                       series_uid=series_uid)
                QTimer.singleShot(300, lambda: _poll_show(0, _ask_ct_folder))
                return t("3DCTを読込中…")
        # Deliberate action (画像表示 / ツリー読込 / .corotree.json drop): scan the
        # JSON's OWN folder recursively (the source CT usually lives here or in a
        # SUBFOLDER), and if it's NOT found there, ASK the user to pick the folder —
        # NEVER an automatic broad search of a (possibly huge) parent.
        if cpr_dir and os.path.isdir(cpr_dir):
            self.case_open_folders([cpr_dir], dicom_only=True,
                                   series_uid=series_uid)
            QTimer.singleShot(300, lambda: _poll_show(0, _ask_ct_folder))
            return t("3DCTを読込中…")
        # No folder context at all → ask straight away.
        _ask_ct_folder()
        return t("3DCTを読込中…")

    def _coro_ct_missing_ask(self) -> bool:
        """The source CT of a corotree / FullLv was not found: say so, and
        let the user search for it by hand (True) or cancel loading the
        analysis data (False)."""
        box = QMessageBox(self)
        box.setWindowTitle(t("Coronary Tree"))
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(t("元3DCTデータが見当たりません。手動で3DCTデータを探すか"
                      "解析データのロードをキャンセルしてください"))
        b_find = box.addButton(t("3DCTデータを探す"),
                               QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(b_find)
        box.exec()
        return box.clickedButton() is b_find

    def _coro_drop_cancel_add(self, series_uid: str, fn) -> None:
        """What cancels a dropped corotree / FullLv of *series_uid* when its
        CT can't be found (_coro_ct_missing_ask → キャンセル)."""
        base = (series_uid or "").split("#", 1)[0]
        if not base:
            return
        d = getattr(self, "_coro_drop_cancel", None)
        if d is None:
            d = self._coro_drop_cancel = {}
        d.setdefault(base, []).append(fn)

    def _coro_drop_cancel_forget(self, series_uid: str) -> None:
        d = getattr(self, "_coro_drop_cancel", None)
        if d:
            d.pop((series_uid or "").split("#", 1)[0], None)

    def _coro_drop_cancel_run(self, series_uid: str) -> None:
        """キャンセル (or no folder chosen): the dropped data of this CT is
        taken out of the panel again; nothing else dropped → just a note."""
        d = getattr(self, "_coro_drop_cancel", None) or {}
        fns = d.pop((series_uid or "").split("#", 1)[0], None) or []
        for fn in reversed(fns):
            try:
                fn()
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
        try:
            self.coronary_overlay_refresh()
            self.refresh_ct_mode_bars()
        except Exception:                                # noqa: BLE001
            pass
        try:
            self.statusBar().showMessage(
                t("解析データのロードをキャンセルしました。") if fns
                else t("元の3DCTデータを表示できませんでした。"), 8000)
        except Exception:                                # noqa: BLE001
            pass

    def _coro_drop_snapshot(self, w) -> dict:
        """Before a drop loads a corotree / FullLv: the panel's CTs and the
        active one (to take the drop back on キャンセル)."""
        return {"keys": set(getattr(w, "_by_uid", {}) or {}),
                "active": getattr(w, "_active_uid", "") or ""}

    def _coro_drop_register(self, w, snap: dict, uid: str, kind: str) -> None:
        """After the drop loaded *kind* ("tree" / "full") for *uid*: what
        キャンセル does if its CT is not found."""
        if not uid or not hasattr(w, "discard_load"):
            return
        base = uid.split("#", 1)[0]
        created = not any(k and k.split("#", 1)[0] == base
                          for k in snap.get("keys", ()))
        prev = snap.get("active", "")
        self._coro_drop_cancel_add(
            uid, lambda: w.discard_load(uid, kind, created, prev))

    def _coronary_display_uid(self, series_uid: str) -> bool:
        """Show the series with this UID (base-vs-'#' tolerant) in a pane —
        focusing it in place if already visible, else opening it in the active
        pane. Used by coronary_show_ct after a (possibly deferred) folder scan."""
        if not series_uid:
            return False
        base = series_uid.split("#", 1)[0]
        # the same CT in two panes (different modes side by side, user
        # 2026-12-15): the ACTIVE one stays the one worked on
        shown_now = self._shown_panes()
        order = ([self._active] if self._active in shown_now else []) + [
            p for p in shown_now if p is not self._active]
        for p in order:
            try:
                su = p.shown_series_uid() or ""
                if su == series_uid or su.split("#", 1)[0] == base:
                    self._set_active_pane(p)
                    return True
            except Exception:                            # noqa: BLE001
                pass
        se = self._series_by_uid.get(series_uid)
        if se is None:
            for k, s in self._series_by_uid.items():
                if k.split("#", 1)[0] == base:
                    se = s
                    break
        if se is None:
            return False
        shown = self._shown_panes()
        pane = self._active if self._active in shown \
            else (shown[0] if shown else self._active)
        self._set_active_pane(pane)
        self._open_series(se, pane)
        return True

    def coronary_overlay_batch(self):
        """A context: coronary_overlay_refresh calls inside it are merged
        into ONE at the end (it always pushes the CURRENT tree state, so
        only the last one shows). A CPR confirm refreshed 7 times (user
        2026-12-03: 中心点補正 came slowly)."""
        import contextlib

        @contextlib.contextmanager
        def _cm():
            self._coro_ovl_hold = getattr(self, "_coro_ovl_hold", 0) + 1
            try:
                yield
            finally:
                self._coro_ovl_hold = max(
                    0, getattr(self, "_coro_ovl_hold", 1) - 1)
                if self._coro_ovl_hold == 0 and getattr(
                        self, "_coro_ovl_pending", False):
                    self._coro_ovl_pending = False
                    self.coronary_overlay_refresh()
        return _cm()

    def coronary_overlay_refresh(self) -> None:
        """Fan the Coronary Tree's current overlay spec out to every CT viewer
        so the vessel centrelines redraw. Called by the panel on any tree /
        selection / visibility change, and after the source CT is shown.
        Inside coronary_overlay_batch: done once at its end."""
        if getattr(self, "_coro_ovl_hold", 0) > 0:
            self._coro_ovl_pending = True
            return
        w = getattr(self, "_corotree_win", None)
        # 案A: each loaded CT owns its own vessel tree. Push every pane the overlay
        # of the CT IT is showing (match its SeriesUID to a tree bundle), so a 2nd
        # CT's coronaries never bleed onto the 1st. Falls back to the active tree
        # when the panel can't map series→bundle (older single-CT path).
        has_map = w is not None and hasattr(w, "uid_for_series")
        # The CoronaryTree tab closed (×): its tree is not loaded → nothing of
        # it is drawn on any CT (user 2026-11-17; the dock-closed rule).
        dock_closed = self._corotree_dock_hidden()
        for p in self._panes:
            try:
                v = p.current_viewer()
            except Exception:                            # noqa: BLE001
                v = None
            if v is None or not hasattr(v, "set_coronary_overlay"):
                continue
            try:
                su = p.shown_series_uid() or ""
            except Exception:                            # noqa: BLE001
                su = ""
            pane_uid = w.uid_for_series(su) if has_map else ""
            match = bool(pane_uid) and not dock_closed
            this_spec = None
            if w is not None and hasattr(w, "overlay_spec"):
                try:
                    this_spec = w.overlay_spec(uid=pane_uid or None) if match \
                        else None
                except Exception:                        # noqa: BLE001
                    this_spec = None
            # While this viewer is editing a tree vessel (右クリック ▸ 編集), drop
            # that vessel's reference line from its own 2-D overlay — the live
            # editable CPR trace already shows it, so without this the user sees a
            # duplicate (the old grey line next to the one being edited). VR tubes
            # are left intact.
            ev = getattr(v, "_coro_edit_vid", "") or ""
            if ev and getattr(v, "_cpr", None) is not None and this_spec:
                this_spec = [e for e in this_spec if e.get("vid") != ev]
            # トレース再開 of that vessel (user 2026-12-05): its saved line
            # (with the edit points deleted since) stays hidden while the
            # resumed trace is shown
            rv = ""
            if hasattr(v, "_coro_resume_hidden_vid"):
                try:
                    rv = v._coro_resume_hidden_vid() or ""
                except Exception:                        # noqa: BLE001
                    rv = ""
            if rv and this_spec:
                # its saved line (stale: points deleted since) → the resumed
                # line as it is now, so the CPR line stays on every pane
                # (user 2026-12-16); without 3-D points: left out as before
                live = None
                if hasattr(v, "_coro_resume_live_pts"):
                    try:
                        live = v._coro_resume_live_pts()
                    except Exception:                    # noqa: BLE001
                        live = None
                if live:
                    this_spec = [dict(e, points=live)
                                 if e.get("vid") == rv else e
                                 for e in this_spec]
                else:
                    this_spec = [e for e in this_spec if e.get("vid") != rv]
            try:
                v.set_coronary_overlay(this_spec)
            except Exception:                            # noqa: BLE001
                pass
            # VR coronary tubes: pushed regardless of the 2-D ツリー表示 toggle so
            # LAD/LCX/RCA stay colour-coded on the VR from the start.
            if hasattr(v, "set_vr_coronary"):
                vr_spec = None
                if match and w is not None and hasattr(w, "overlay_spec"):
                    try:
                        vr_spec = w.overlay_spec(force=True, uid=pane_uid or None)
                    except Exception:                    # noqa: BLE001
                        vr_spec = None
                try:
                    v.set_vr_coronary(vr_spec)
                except Exception:                        # noqa: BLE001
                    pass
            # Let the VR pane's right-click / drag on a target marker reach the panel.
            if hasattr(v, "set_coronary_target_action_cb"):
                try:
                    v.set_coronary_target_action_cb(self.coronary_target_action)
                except Exception:                        # noqa: BLE001
                    pass
            if hasattr(v, "set_coronary_target_move_cb"):
                try:
                    v.set_coronary_target_move_cb(self.coronary_target_move)
                except Exception:                        # noqa: BLE001
                    pass
            if hasattr(v, "set_coronary_target_pick_cb"):
                try:
                    v.set_coronary_target_pick_cb(self.coronary_target_pick)
                except Exception:                        # noqa: BLE001
                    pass
            if hasattr(v, "set_coronary_vessel_hide_cb"):
                try:
                    v.set_coronary_vessel_hide_cb(self.coronary_vessel_hide)
                except Exception:                        # noqa: BLE001
                    pass
            # A click on a CPR line selects that vessel's row in the panel.
            if hasattr(v, "set_coronary_select_cb"):
                try:
                    v.set_coronary_select_cb(self.coronary_select_vessel)
                except Exception:                        # noqa: BLE001
                    pass
            if hasattr(v, "set_coronary_resume_cb"):
                try:
                    v.set_coronary_resume_cb(self.coronary_resume_edit)
                except Exception:                        # noqa: BLE001
                    pass
            if hasattr(v, "set_coronary_overwrite_cb"):
                try:
                    v.set_coronary_overwrite_cb(self.coronary_overwrite_edit)
                except Exception:                        # noqa: BLE001
                    pass
            if hasattr(v, "set_coronary_tree_sync_cb"):
                try:
                    v.set_coronary_tree_sync_cb(self.coronary_sync_edited_vessel)
                except Exception:                        # noqa: BLE001
                    pass
            # Territory Target markers (same source-CT gate as the vessels).
            if hasattr(v, "set_coronary_targets"):
                tspec = []
                if match and w is not None and hasattr(w, "target_specs"):
                    try:
                        tspec = w.target_specs(uid=pane_uid or None)
                    except Exception:                    # noqa: BLE001
                        tspec = []
                try:
                    v.set_coronary_targets(tspec)
                except Exception:                        # noqa: BLE001
                    pass
        # Re-push the perfusion-territory colour map too: the panel may have pushed
        # it before the source CT was shown (gated out then), so it never reached
        # the VR. This runs after the CT is up, so the VR territory surfaces build.
        if w is not None and hasattr(w, "_push_territory"):
            try:
                w._push_territory()
            except Exception:                            # noqa: BLE001
                pass
        # Now that CTs are shown, refresh the CT-group labels from their live
        # metadata (name / date / Se#), replacing any UID-only placeholder.
        if w is not None and hasattr(w, "refresh_ct_labels"):
            try:
                w.refresh_ct_labels()
            except Exception:                            # noqa: BLE001
                pass

    def coronary_targets_only_refresh(self) -> None:
        """Push ONLY the Target markers to each CT viewer (not the vessel tubes / the
        territory colour). Used while DRAGGING a Target so the marker follows the cursor
        cheaply — the full coronary_overlay_refresh rebuilds every tube and the VR
        volume mask, which made the drag lag."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "target_specs"):
            return
        has_map = hasattr(w, "uid_for_series")
        for p in self._panes:
            try:
                v = p.current_viewer()
            except Exception:                            # noqa: BLE001
                v = None
            if v is None or not hasattr(v, "set_coronary_targets"):
                continue
            try:
                su = p.shown_series_uid() or ""
            except Exception:                            # noqa: BLE001
                su = ""
            pane_uid = w.uid_for_series(su) if has_map else ""
            tspec = []
            if pane_uid:
                try:
                    tspec = w.target_specs(uid=pane_uid or None)
                except Exception:                        # noqa: BLE001
                    tspec = []
            try:
                v.set_coronary_targets(tspec)
            except Exception:                            # noqa: BLE001
                pass

    def coronary_target_mode(self, on: bool) -> None:
        """Coronary Tree ▸ ターゲット設定 toggle: put every CT viewer into (or out
        of) the territory-target pick mode (left-click a vessel line → a Target)."""
        for p in self._panes:
            try:
                v = p.current_viewer()
            except Exception:                            # noqa: BLE001
                v = None
            if v is not None and hasattr(v, "set_coronary_target_mode"):
                try:
                    v.set_coronary_target_mode(bool(on), self.coronary_target_pick)
                except Exception:                        # noqa: BLE001
                    pass

    def coronary_target_pick(self, vid: str, idx: int) -> None:
        """A CT viewer reported a target click on vessel (vid, sample idx) → add it
        as a Target in the Coronary Tree panel."""
        w = getattr(self, "_corotree_win", None)
        if w is not None and hasattr(w, "add_target"):
            try:
                w.add_target(vid, int(idx))
            except Exception:                            # noqa: BLE001
                pass

    def coronary_territory_refresh(self, mask=None, colors=None) -> None:
        """Overlay the perfusion territory colour map on the CT pane showing the
        tree's source volume. *mask* is a full-volume int-label [z,y,x]
        (1=LAD,2=LCX,3=RCA,4=Target) with *colors* the matching RGBA list, or a
        legacy 0/1 mask (colors=None → single pale red), or None to clear."""
        w = getattr(self, "_corotree_win", None)
        ct_uid = getattr(w, "_ct_uid", "") if w is not None else ""
        base = ct_uid.split("#", 1)[0] if ct_uid else ""
        for p in self._panes:
            try:
                v = p.current_viewer()
            except Exception:                            # noqa: BLE001
                v = None
            if v is None or not hasattr(v, "set_territory_mask"):
                continue
            m = mask
            if base:
                try:
                    su = p.shown_series_uid() or ""
                except Exception:                        # noqa: BLE001
                    su = ""
                if not (su == ct_uid or su.split("#", 1)[0] == base):
                    m = None
                elif not self._ct_split_terr_ok(v, ct_uid):
                    m = None             # the same CT in another mode here
            try:
                v.set_territory_mask(m, colors)
            except TypeError:                            # older viewer (no colors)
                try:
                    v.set_territory_mask(m)
                except Exception:                        # noqa: BLE001
                    pass
            except Exception:                            # noqa: BLE001
                pass

    def coronary_lv_borders(self, on: bool) -> None:
        """Coronary Tree ▸ LV ▸ 境界線 toggle: show/hide the Epi/Endo boundary
        traces on the CT pane that shows the tree's source volume. Pure display
        switch — the loaded FullLv data is untouched. Same source-CT gate as the
        territory tint, and guarded so it no-ops on a viewer without the LV border
        control (e.g. the pygfx CT viewer until its LV port lands)."""
        w = getattr(self, "_corotree_win", None)
        ct_uid = getattr(w, "_ct_uid", "") if w is not None else ""
        base = ct_uid.split("#", 1)[0] if ct_uid else ""
        for p in self._panes:
            try:
                v = p.current_viewer()
            except Exception:                            # noqa: BLE001
                v = None
            if v is None or not hasattr(v, "set_lv_border_visible"):
                continue
            if base:
                try:
                    su = p.shown_series_uid() or ""
                except Exception:                        # noqa: BLE001
                    su = ""
                if not (su == ct_uid or su.split("#", 1)[0] == base):
                    continue
                if not self._ct_split_terr_ok(v, ct_uid):
                    continue             # the same CT in another mode here
            try:
                v.set_lv_border_visible(bool(on))
            except Exception:                            # noqa: BLE001
                pass

    # ===================== LV editable open / save (reused by Territory) =====
    @staticmethod
    def _full_lv_to_files(full_data) -> dict:
        """Decompose a FullLv bundle (epi + bld) into the 5-component ``files`` dict
        (valve_mitral / valve_aortic / apex / epi / blood) the EDITABLE LV loader
        ``apply_lv_analysis`` consumes — the same mapping the 5-file drag&drop
        produces. Empty dict when the bundle carries no LV data."""
        data = full_data or {}
        bld = data.get("bld") or {}
        epi = data.get("epi") or {}
        files: dict = {}
        if isinstance(bld.get("mitral"), dict):
            files["valve_mitral"] = bld["mitral"]
        # MV-AoV method (the MV carries "mvaov"): the bundle's "aortic" is only
        # the MV stand-in kept for older readers — don't load it as an AoV plane.
        mv = bld.get("mitral")
        if isinstance(bld.get("aortic"), dict) and not (
                isinstance(mv, dict) and isinstance(mv.get("mvaov"), dict)):
            files["valve_aortic"] = bld["aortic"]
        if bld.get("apex") is not None:
            files["apex"] = {"apex": bld["apex"]}
        if isinstance(epi, dict) and epi:
            files["epi"] = epi
        if isinstance(bld, dict) and bld:
            files["blood"] = bld
        return files

    # ---- Tools ▸ MultiPhase-LV (user 2026-12-09) ---------------------------
    def _open_multiphase_lv(self) -> None:
        """Open (or bring back) the single MultiPhase-LV window. While a phase
        is being edited in the LV mode this is the way back (= 戻る)."""
        if getattr(self, "_mp_edit", None):
            self.mp_lv_return()
            return
        w = getattr(self, "_mp_win", None)
        if w is None:
            from multi_dicomviewer.ui.multiphase_lv_window import (
                MultiPhaseLVWindow)
            w = MultiPhaseLVWindow(self, _ct_viewer)   # factory (an instance per call)
            self._as_taskbar_window(w)
            self._mp_win = w
        w.show()
        w.raise_()
        w.activateWindow()

    def _mp_return_button(self):
        b = getattr(self, "_mp_return_btn", None)
        if b is None:
            b = QPushButton("◀ " + t("MultiPhase-LVへ戻る"))
            b.setStyleSheet("QPushButton{background:#ffb347;color:#101010;"
                            "font-weight:bold;padding:2px 10px;}")
            b.setToolTip(t("LV結果修正を終えて MultiPhase-LV へ戻ります"
                           "（全 FullLv.json を読み直します）"))
            b.clicked.connect(self.mp_lv_return)
            self.statusBar().addPermanentWidget(b)
            b.setVisible(False)
            self._mp_return_btn = b
        return b

    def mp_lv_begin_edit(self, win, path: str) -> None:
        """「LV結果修正」 (confirmed): open that phase's FullLv in the normal LV
        mode — the same path as dropping it — and remember it, so its save
        defaults to this file (補強a) and 戻る can check / re-read (b, c)."""
        import json
        import os
        import time
        from multi_dicomviewer.core import full_lv
        try:
            with open(path, encoding="utf-8") as f:
                uid = full_lv.series_uid(json.load(f))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, t("MultiPhase-LV"),
                                t("FullLv.json を開けません: {e}", e=str(exc)))
            return
        self._mp_edit = {"path": os.path.abspath(path), "uid": uid,
                         "t0": time.time()}
        if win is not None:
            win.hide()
            if getattr(win, "_table", None) is not None:
                win._table.hide()
        self._mp_return_button().setVisible(True)
        self.show()
        self.raise_()
        self.activateWindow()
        self._open_full_lv_files([path], drop=True)

    def _mp_edit_viewers(self) -> list:
        """The CT viewers showing the series being edited."""
        ed = getattr(self, "_mp_edit", None) or {}
        base = (ed.get("uid") or "").split("#", 1)[0]
        out = []
        for p in self._panes:
            try:
                v = p.current_viewer()
            except Exception:                            # noqa: BLE001
                v = None
            if v is None or not hasattr(v, "_lv_series_meta"):
                continue
            try:
                su = str((v._lv_series_meta() or {}).get("series_uid") or "")
            except Exception:                            # noqa: BLE001
                su = ""
            if base and su.split("#", 1)[0] == base:
                out.append(v)
        return out

    def mp_lv_save_default(self, viewer):
        """The FullLv save default for *viewer*: the MultiPhase-LV phase file
        while that phase is being edited (補強a), else None."""
        ed = getattr(self, "_mp_edit", None)
        if not ed:
            return None
        return ed["path"] if viewer in self._mp_edit_viewers() else None

    def mp_lv_unsaved(self, v) -> bool:
        """True when *v* holds LV edits not written to the phase's file: a
        change since the last load / save, or a save that went elsewhere."""
        import os
        ed = getattr(self, "_mp_edit", None) or {}
        try:
            if hasattr(v, "_full_lv_modified") and v._full_lv_modified():
                return True
        except Exception:                                # noqa: BLE001
            pass
        sp = getattr(v, "_full_lv_saved_path", None) or ""
        if sp and os.path.normcase(os.path.abspath(sp)) != \
                os.path.normcase(ed.get("path", "")):
            try:
                return os.path.getmtime(sp) >= ed.get("t0", 0)
            except OSError:
                return False
        return False

    def mp_lv_return(self) -> bool:
        """「MultiPhase-LVへ戻る」: offer unsaved LV edits for overwrite (補強b),
        then re-read EVERY FullLv from disk (c) and show the edited phase.
        False when the user cancelled."""
        ed = getattr(self, "_mp_edit", None)
        if not ed:
            self._open_multiphase_lv()
            return True
        unsaved = [v for v in self._mp_edit_viewers() if self.mp_lv_unsaved(v)]
        if unsaved:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(t("MultiPhase-LV"))
            box.setText(t("修正が FullLv.json に保存されていません。上書きしますか？"))
            import os
            box.setInformativeText(os.path.basename(ed["path"]))
            b_save = box.addButton(t("上書き"),
                                   QMessageBox.ButtonRole.AcceptRole)
            b_skip = box.addButton(t("上書きせずに戻る"),
                                   QMessageBox.ButtonRole.DestructiveRole)
            b_cancel = box.addButton(t("キャンセル"),
                                     QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(b_save)
            box.exec()
            hit = box.clickedButton()
            if hit is b_cancel or hit is None:
                return False
            if hit is b_save:
                v = unsaved[0]
                try:
                    v._full_lv_save(path=ed["path"], quiet=True)
                except Exception as exc:                 # noqa: BLE001
                    QMessageBox.warning(self, t("MultiPhase-LV"),
                                        t("保存に失敗しました: {e}", e=str(exc)))
                    return False
                if v._full_lv_modified():                # the save didn't land
                    return False
            del b_skip
        self._mp_edit = None
        self._mp_return_button().setVisible(False)
        w = getattr(self, "_mp_win", None)
        if w is None:
            return True
        w.show()
        w.reload_all()
        w.select_path(ed["path"])
        w.raise_()
        w.activateWindow()
        return True

    def lv_open_full_for_edit(self, full_data, src_dir: str = "") -> bool:
        """Open the source 3-D CT for a FullLv and load it into the viewer's
        EDITABLE LV state (MV/AoV/Apex/Epi/Blood-Endo), so the user can edit it in
        the in-viewer LV bar. Called by the LV Analysis tab's 「元CTで編集」.

        Decomposes the FullLv bundle into the 5-component ``files`` dict and feeds
        the proven editable loader (``apply_lv_analysis``). The CT is found by UID,
        else the saved src_dir is scanned, else the user is asked."""
        import os
        from multi_dicomviewer.core import full_lv
        data = full_data or {}
        files = self._full_lv_to_files(data)
        if not files:
            return False
        uid = full_lv.series_uid(data)
        sd = src_dir or full_lv.src_dir(data)
        if uid and self.case_series_loaded(uid):
            self._poll_lv_apply(uid, files, 0)           # CT already up → apply now
            return True
        scan = sd if (sd and os.path.isdir(sd)) else ""
        if scan:
            self.case_open_folders([scan], dicom_only=True)
            self._poll_lv_apply(uid, files, 0)
            return True
        from PyQt6.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(
            self, t("この LV データの元となった3DCTフォルダを選択してください"))
        if folder:
            self.case_open_folders([folder], dicom_only=True)
            self._poll_lv_apply(uid, files, 0)
            return True
        return False

    def lv_save_active_full(self):
        """Save the ACTIVE CT viewer's current editable LV state to a FullLv.json
        AND the component files (MVAoV / Apex / Epi / Blood-Endo; + AoV for an
        old MV-plane analysis). Returns the
        saved FullLv dict on success, False if there's nothing to save. Called by
        the LV Analysis tab's 「保存」."""
        import json
        import numpy as np
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        from multi_dicomviewer.core import full_lv
        v = self._active.current_viewer() if self._active is not None else None
        if v is None or not hasattr(v, "_lvv_build_dict"):
            return False
        valves = getattr(v, "_lv_valves", {}) or {}
        apex = getattr(v, "_lv_apex", None)
        # MV-AoV point method: no AoV plane — MV-AoV + Apex are the set. Only an
        # old MV-plane analysis also needs the AoV plane.
        mvaov = bool(getattr(v, "_lv_mvaov_on", lambda: False)()) \
            or valves.get("mitral") is None
        if valves.get("mitral") is None or apex is None \
                or (not mvaov and valves.get("aortic") is None):
            QMessageBox.information(
                self, t("LV Analysis"),
                t("MV-AoV・Apex が揃っていません。先に「元CTで編集」で LV データを "
                  "読み込んでから保存してください。") if mvaov else
                t("MV・AoV・Apex が揃っていません。先に「元CTで編集」で LV データを "
                  "読み込んでから保存してください。"))
            return False
        try:
            bld = v._lvv_build_dict(warn=False)
            epi = v._full_lv_epi_dict()
        except Exception as exc:                         # noqa: BLE001
            QMessageBox.warning(self, t("LV Analysis"),
                                t("保存用データの作成に失敗しました: {e}", e=str(exc)))
            return False
        if bld is None or epi is None:
            QMessageBox.information(
                self, t("LV Analysis"),
                t("Epi または Blood/Endo が未完成です（Endo 境界・Epi 領域が必要）。"))
            return False
        full, err = full_lv.build(epi, bld)
        if full is None:
            QMessageBox.information(
                self, t("LV Analysis"),
                t("FullLv を作成できません: {e}", e=err or ""))
            return False
        # One path pick for the whole set; the 5 component files + the FullLv are
        # written next to it under the same stem.
        d = v._lv_series_dir() if hasattr(v, "_lv_series_dir") else ""
        stem_name = (v._lv_default_stem() if hasattr(v, "_lv_default_stem")
                     else "LV")
        import os
        default = os.path.join(d, stem_name + ".FullLv.json") if d \
            else stem_name + ".FullLv.json"
        # MultiPhase-LV 「LV結果修正」: the phase's own file (overwrite)
        if hasattr(self, "mp_lv_save_default"):
            default = self.mp_lv_save_default(v) or default
        path, _ = QFileDialog.getSaveFileName(
            self, t("LV データを保存 (FullLv ＋ 個別ファイル)"), default,
            "Full LV (*.FullLv.json);;JSON (*.json)")
        if not path:
            return False
        if path.endswith(".FullLv.json"):
            stem = path[:-len(".FullLv.json")]
        elif path.endswith(".json"):
            stem = path[:-len(".json")]
        else:
            stem = path
        sm = v._lv_series_meta() if hasattr(v, "_lv_series_meta") else {}
        sd = v._lv_series_dir() if hasattr(v, "_lv_series_dir") else ""

        def _dump(obj, p):
            if hasattr(v, "_unlink_case_variant"):
                try:
                    v._unlink_case_variant(p)
                except Exception:                        # noqa: BLE001
                    pass
            with open(p, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False)

        try:
            # MV (+ the MV-AoV point) → .MVAoVLv.json; an .AoVLv.json only when
            # a real AoV plane is set (old MV-plane analyses).
            for which, suf in (("mitral", ".MVAoVLv.json"),
                               ("aortic", ".AoVLv.json")):
                if valves.get(which) is None:
                    continue
                if which == "mitral" and hasattr(v, "_lv_mv_payload"):
                    _dump(v._lv_mv_payload(), stem + suf)
                    continue
                c, n, r = valves[which]
                _dump({"type": "valve", "valve": which, "series": sm,
                       "src_dir": sd,
                       "c": list(map(float, c)), "n": list(map(float, n)),
                       "r": float(r)}, stem + suf)
            _dump({"type": "apex", "series": sm, "src_dir": sd,
                   "apex": list(map(float, np.asarray(apex, float)))},
                  stem + ".ApxLv.json")
            _dump(epi, stem + ".EpiLv.json")
            _dump(bld, stem + ".BldLv.json")
            _dump(full, stem + ".FullLv.json")
        except OSError as exc:
            QMessageBox.warning(self, t("LV Analysis"),
                                t("保存に失敗しました: {e}", e=str(exc)))
            return False
        return full

    def coronary_territory_summary(self, text: str) -> None:
        """Overlay the per-system territory summary (myocardium + LM/LAD/LCX/RCA)
        on the source CT's VR pane (bottom-right)."""
        for v in self._coronary_source_viewers(territory=True):
            if hasattr(v, "set_territory_summary"):
                try:
                    v.set_territory_summary(text or "")
                except Exception:                        # noqa: BLE001
                    pass

    def coronary_target_summary(self, text: str) -> None:
        """Overlay the per-target list (Target-1, Target-2, …) on the source CT's
        VR pane (bottom-left)."""
        for v in self._coronary_source_viewers(territory=True):
            if hasattr(v, "set_target_summary"):
                try:
                    v.set_target_summary(text or "")
                except Exception:                        # noqa: BLE001
                    pass

    def coronary_target_action(self, n: int, action: str) -> None:
        """A CT/VR viewer reported a right-click on target #n (1-based): 'toggle'
        its territory show/hide, or 'delete' it — applied in the Coronary Tree."""
        w = getattr(self, "_corotree_win", None)
        if w is None:
            return
        try:
            if action == "delete" and hasattr(w, "delete_target_n"):
                w.delete_target_n(int(n))
            elif action == "toggle" and hasattr(w, "toggle_target_n"):
                w.toggle_target_n(int(n))
            elif action.startswith("color:") and hasattr(w, "set_target_color"):
                w.set_target_color(action[len("color:"):], int(n))
            elif action == "manage" and hasattr(w, "open_target_manager"):
                w.open_target_manager()          # Territory Manage window
        except Exception:                                # noqa: BLE001
            pass

    def coronary_vessel_hide(self, vid: str) -> None:
        """A VR right-click asked to hide coronary vessel *vid* → uncheck it in the
        Coronary Tree (its centreline / tube disappears)."""
        w = getattr(self, "_corotree_win", None)
        if w is not None and hasattr(w, "hide_vessel"):
            try:
                w.hide_vessel(vid)
            except Exception:                            # noqa: BLE001
                pass

    def coronary_select_vessel(self, vid: str) -> None:
        """A viewer reported a CLICK on coronary vessel *vid*'s CPR line (Coronary
        Tree / Territory mode) → select + highlight that vessel's row in the
        Coronary Tree panel."""
        w = getattr(self, "_corotree_win", None)
        if w is not None and hasattr(w, "select_vessel"):
            try:
                w.select_vessel(vid)
            except Exception:                            # noqa: BLE001
                pass

    def coronary_target_move(self, n: int, vid: str, idx: int,
                             phase: str = "end") -> None:
        """A VR-pane drag of target #n reported a new (vid, idx) → move it in the
        Coronary Tree. *phase* 'preview' during the drag (reposition only); 'end' on
        release (ask whether to recompute the territory here)."""
        w = getattr(self, "_corotree_win", None)
        if w is not None and hasattr(w, "move_target_n"):
            try:
                w.move_target_n(int(n), vid, int(idx), str(phase))
            except Exception:                            # noqa: BLE001
                pass

    def _viewer_for_series(self, uid: str):
        """The CT viewer currently showing series *uid* (base-UID match), or None.
        The same CT in two panes (user 2026-12-15): the active pane's, else
        one NOT in the Territory review (the lines are edited on the MPR),
        else the first."""
        pv = self._ct_viewers_of(uid)
        if not pv:
            return None
        for p, v in pv:
            if p is self._active:
                return v
        for _p, v in pv:
            if not getattr(v, "_territory_display", False):
                return v
        return pv[0][1]

    # ---- the same CT in two panes, each its own mode (user 2026-12-15) -------
    def _ct_viewers_of(self, uid: str) -> list:
        """[(pane, viewer)] of every pane showing the CT *uid* (base-UID
        match), in pane order."""
        if not uid:
            return []
        base = uid.split("#", 1)[0]
        out = []
        for p in self._panes:
            try:
                su = p.shown_series_uid() or ""
            except Exception:                            # noqa: BLE001
                su = ""
            if su and (su == uid or su.split("#", 1)[0] == base):
                try:
                    v = p.current_viewer()
                except Exception:                        # noqa: BLE001
                    v = None
                if v is not None:
                    out.append((p, v))
        return out

    def _ct_split_terr_ok(self, viewer, uid: str) -> bool:
        """Territory / VR / 領域色 pushes for *viewer* (showing *uid*): with
        the CT in ONE pane always; in two or more only the panes in the
        Territory review — the others keep their own mode (CoronaryTree /
        LV / 標準) untouched."""
        pv = self._ct_viewers_of(uid)
        if len(pv) < 2:
            return True
        return bool(getattr(viewer, "_territory_display", False))

    def _ct_other_in_territory(self, viewer, uid: str) -> bool:
        """Another pane shows the same CT in the Territory review."""
        return any(v is not viewer and getattr(v, "_territory_display", False)
                   for _p, v in self._ct_viewers_of(uid))

    def coronary_resume_edit(self, vid: str, state=None) -> None:
        """Right-click a saved CPR overlay line ▸ 編集(Resume): rebuild that vessel's
        short-axis from its control points on the CT it belongs to, so the user can
        Add / Delete / adjust points, then 上書き保存. Remembers the vid being edited.
        *state* = a short axis' _cpr_state_dict (SaveEdit: reopened where it
        was — rotation / position / FOV)."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "cpr_resume_data"):
            return
        data = w.cpr_resume_data(vid)
        if not data:
            return
        v = self._viewer_for_series(data["uid"])
        if v is None or not hasattr(v, "apply_cpr_data"):
            return
        try:
            # keep_view: don't re-fit the cameras — the user adjusted the image to
            # pick this CPR and the angle must not jump/revert on 編集.
            _ad = {"ctrl": data["ctrl"], **(data.get("meta") or {})}
            if isinstance(state, dict) and state.get("state"):
                _ad["state"] = state["state"]
                if state.get("ref_up") is not None:
                    _ad["ref_up"] = state["ref_up"]
            # the long axis as shown now: kept on the screen after the CPR
            # rows resize the pane (user 2026-12-21)
            _keep = (v._map_keep_snap("B")
                     if hasattr(v, "_map_keep_snap") else None)
            if v.apply_cpr_data(_ad, keep_view=True):
                self._coro_editing_vid = vid
                # the line edited is the one selected in the list (user
                # 2026-11-30: a line picked on the image shows there)
                if hasattr(w, "select_row"):
                    try:
                        w.select_row(vid)
                    except Exception:                    # noqa: BLE001
                        pass
                try:
                    _sm = v._cpr_source_measure()
                    if _sm is not None and _sm.get("pts3d"):
                        _sm["_cpr_orig_ctrl"] = [list(map(float, q))
                                                 for q in _sm["pts3d"]]
                except Exception:                        # noqa: BLE001
                    pass
                try:
                    # Tell the viewer which tree vessel it is editing so (a) its
                    # reference overlay line is suppressed while the live editable
                    # trace is shown (no duplicate grey line) and (b) Save defaults
                    # to the VESSEL NAME (e.g. D9aL.cpr.json), not a stale/generic
                    # name. Both are cleared when the viewer leaves CPR.
                    v._coro_edit_vid = vid
                    v._cpr_suggested_name = data.get("name") or ""
                except Exception:                        # noqa: BLE001
                    pass
                # Point Overwrite at the vessel's own .cpr.json (if known) so the
                # right-click ▸ 上書き保存 writes the same file.
                if data.get("path"):
                    try:
                        v._cpr_last_path = data["path"]
                    except Exception:                    # noqa: BLE001
                        pass
                    # An earlier session copy of this file (e.g. the line kept
                    # after Save&Exit) would stay on screen with the PRE-edit
                    # shape next to the line being edited — hide it.
                    if hasattr(v, "_cpr_retire_stale_copies"):
                        try:
                            v._cpr_retire_stale_copies(
                                data["path"], keep=v._cpr_source_measure())
                        except Exception:                # noqa: BLE001
                            pass
                self.coronary_overlay_refresh()
                # 編集 shows the CPR rows (panes resized): drawn now, before
                # the next click (user 2026-12-02: clicks landed off)
                if hasattr(v, "_settle_after_layout"):
                    v._settle_after_layout()
                if _keep is not None:
                    try:
                        v._map_keep_restore(_keep)
                    except Exception:                    # noqa: BLE001
                        import traceback
                        traceback.print_exc()
                # 編集: the image NOT moved (user 2026-12-21: the jump to the
                # point was unwanted — position / angle / content kept); the
                # selected point (green) = the line's first or last edit
                # point, whichever is nearer the long-axis pane's centre now
                # (was the most proximal, centred). A SaveEdit reopen
                # (*state*) stays where it was.
                if not (isinstance(state, dict) and state.get("state")) \
                        and hasattr(v, "_cpr_pick_end_near_view"):
                    try:
                        v._cpr_pick_end_near_view()
                    except Exception:                    # noqa: BLE001
                        import traceback
                        traceback.print_exc()
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()

    def coronary_overwrite_edit(self, vid: str) -> None:
        """Right-click a saved CPR overlay line ▸ 上書き保存: write the (edited)
        short-axis back to the vessel IN PLACE (tree) and, when its .cpr.json path is
        known, overwrite that file too."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "cpr_resume_data"):
            return
        data = w.cpr_resume_data(vid)
        if not data:
            return
        v = self._viewer_for_series(data["uid"])
        if v is None or not hasattr(v, "get_current_cpr"):
            return
        try:
            cur = v.get_current_cpr()              # (ctrl, points) of the live CPR
        except Exception:                                # noqa: BLE001
            cur = None
        if not cur or not cur[0]:
            self.statusBar().showMessage(
                t("編集中の短軸がありません（先に『編集』してください）。"))
            return
        ctrl = cur[0]
        path = data.get("path") or getattr(v, "_cpr_last_path", "") or ""
        # Overwrite the .cpr.json file too, when we know it.
        if path and hasattr(v, "_cpr_build_data") and hasattr(v, "_cpr_write"):
            try:
                payload = v._cpr_build_data()
                if payload is not None:
                    v._cpr_write(path, payload)
            except Exception:                            # noqa: BLE001
                pass
        if hasattr(w, "update_vessel_cpr"):
            try:
                w.update_vessel_cpr(vid, ctrl, path)
            except Exception:                            # noqa: BLE001
                pass
        self.coronary_overlay_refresh()

    def _coronary_source_viewers(self, territory: bool = False):
        """The CT viewer(s) showing the Coronary Tree's SOURCE volume (the ones
        the VR / overlays belong to). Falls back to every CT viewer when the source
        UID is unknown (older files). *territory*: for the VR / Territory
        pushes — the same CT in two panes → only the ones in the review
        (user 2026-12-15)."""
        w = getattr(self, "_corotree_win", None)
        ct_uid = getattr(w, "_ct_uid", "") if w is not None else ""
        base = ct_uid.split("#", 1)[0] if ct_uid else ""
        if territory and ct_uid:
            return [v for _p, v in self._ct_viewers_of(ct_uid)
                    if self._ct_split_terr_ok(v, ct_uid)]
        out = []
        for p in self._panes:
            try:
                v = p.current_viewer()
            except Exception:                            # noqa: BLE001
                v = None
            if v is None:
                continue
            if base:
                try:
                    su = p.shown_series_uid() or ""
                except Exception:                        # noqa: BLE001
                    su = ""
                if not (su == ct_uid or su.split("#", 1)[0] == base):
                    continue
            out.append(v)
        return out

    def coronary_clear_cpr_edit(self) -> None:
        """Tell every source CT viewer to leave any active CPR edit and drop its
        editable trace. Called by the panel when a .corotree.json is (re)loaded so
        the line the user was editing doesn't linger on the freshly-loaded tree."""
        for v in self._coronary_source_viewers():
            if hasattr(v, "coronary_clear_cpr_edit"):
                try:
                    v.coronary_clear_cpr_edit()
                except Exception:                        # noqa: BLE001
                    pass

    def coronary_sync_edited_vessel(self, vid: str, path: str = "") -> None:
        """Push an edited short-axis centreline from the live CPR back into the
        Coronary Tree vessel *vid* (and register its .cpr.json *path*), so the
        overlay redraws the EDITED line instead of the vessel's old stored one.
        Called by the viewer's CPR Save / Overwrite for a RESUMED tree vessel — no
        file IO here (the viewer already wrote the file), so no second dialog."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "update_vessel_cpr"):
            return
        try:
            data = w.cpr_resume_data(vid)
        except Exception:                                # noqa: BLE001
            data = None
        if not data:
            return
        v = self._viewer_for_series(data.get("uid", ""))
        if v is None or not hasattr(v, "get_current_cpr"):
            return
        try:
            cur = v.get_current_cpr()                    # live (edited) ctrl points
        except Exception:                                # noqa: BLE001
            cur = None
        if not cur or not cur[0]:
            return
        try:
            w.update_vessel_cpr(vid, cur[0], path or data.get("path") or "")
        except Exception:                                # noqa: BLE001
            pass

    def coronary_vr_visible(self, on: bool) -> None:
        """Coronary Tree ▸ VR ▸ 表示/非表示 — show/hide the VR on the source CT.

        Prefer set_vr_image_visible where the viewer offers it (Mac/pygfx): that
        hides ONLY the rendered volume while staying in VR mode and keeping the
        coronary tree drawn. Viewers without it (Windows/VTK) fall back to the
        full set_vr_on toggle."""
        for v in self._coronary_source_viewers(territory=True):
            try:
                if hasattr(v, "set_vr_image_visible"):
                    v.set_vr_image_visible(bool(on))
                elif hasattr(v, "set_vr_on"):
                    v.set_vr_on(bool(on))
            except Exception:                            # noqa: BLE001
                pass

    def coronary_source_viewer(self, series_uid: str):
        """Coronary Tree ▸ 一括AutoTrace: the CT viewer showing *series_uid*
        (its volume is traced), or None when that CT isn't open."""
        try:
            return self._viewer_for_series(series_uid or "")
        except Exception:                                # noqa: BLE001
            return None

    def coronary_vr_shown(self):
        """Coronary Tree ▸ Territory VR: True/False = whether its VR image is on
        screen on the source CT now; None = no source CT viewer."""
        vs = [v for v in self._coronary_source_viewers(territory=True)
              if hasattr(v, "territory_vr_shown")]
        if not vs:
            return None
        try:
            return any(bool(v.territory_vr_shown()) for v in vs)
        except Exception:                                # noqa: BLE001
            return None

    def coronary_vr_shell(self, shell: bool) -> None:
        """Coronary Tree ▸ VR ▸ 内腔VR/シェルVR — switch the VR crop mode."""
        for v in self._coronary_source_viewers(territory=True):
            if hasattr(v, "set_vr_shell"):
                try:
                    v.set_vr_shell(bool(shell))
                except Exception:                        # noqa: BLE001
                    pass

    def coronary_vr_shell_mm(self, mm: float) -> None:
        """Coronary Tree ▸ VR ▸ シェルVR範囲 — outward shell thickness (mm)."""
        for v in self._coronary_source_viewers(territory=True):
            if hasattr(v, "set_vr_shell_mm"):
                try:
                    v.set_vr_shell_mm(float(mm))
                except Exception:                        # noqa: BLE001
                    pass

    @staticmethod
    def _is_case_presentation_json(path: str) -> bool:
        """True if *path* is a Case Presentation .json (structure heuristic), so a
        drag&drop of it opens the Case Presentation panel instead of trying to
        read it as DICOM."""
        if not path.lower().endswith(".json"):
            return False
        import json
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        return (isinstance(data, dict) and isinstance(data.get("rows"), list)
                and ("reference" in data or "offsets" in data))

    def _open_case_presentation_file(self, path: str) -> None:
        """Drop a CasePresentation.json onto the shell → open the Case
        Presentation panel and load it: the related folders load in the
        background (series hidden in the tree), the panes stay blank, and each
        row's 表示 button then restores its view. Same as Tools ▸ Case
        Presentation ▸ 読込, one action."""
        w = self._open_case_presentation()
        if w is not None:
            w.load_file(path)

    @staticmethod
    def _is_coronary_tree_json(path: str) -> bool:
        """True if *path* is a Coronary Tree .corotree.json (format marker), so a
        drag&drop of it opens the Coronary Tree panel instead of reading DICOM."""
        if not path.lower().endswith(".json"):
            return False
        import json
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        return isinstance(data, dict) and data.get("format") == "MDV-CoroTree"

    @staticmethod
    def _is_full_lv_json(path: str) -> bool:
        """True if *path* is a .FullLv.json (the CT-Territory LV bundle), so a
        drag&drop of it opens Tools ▸ Territory instead of reading DICOM."""
        if not path.lower().endswith(".json"):
            return False
        import json
        from multi_dicomviewer.core import full_lv
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        return full_lv.is_full_lv(data)

    # NOTE: the .territory.json session file (a link to corotree.json + FullLv.json
    # + saved Targets) was REMOVED by design — Territory is always re-derived by
    # dropping the corotree.json + FullLv.json pair, and the VR result is shared via
    # a one-way glTF/GLB export (the Territory bar's 書き出し button) instead. So the
    # drop handler, the link resolver and the save hook are all gone.

    # ------------------------------------------------- CT work-mode switch
    # The CT viewer's row-1 mode buttons (標準 / LV / CoronaryTree / Territory, see
    # viewers/ct_mode_bar.py) ask ct_mode_state which files are loaded for THEIR CT
    # and request a switch via ct_set_mode. The Coronary Tree dock holds the data.
    def _pane_of_viewer(self, viewer):
        for p in self._panes:
            try:
                if p.current_viewer() is viewer or viewer in p.all_viewers():
                    return p
            except Exception:                            # noqa: BLE001
                pass
        return None

    def ct_mode_state(self, viewer) -> dict:
        """{"full": <.FullLv.json name>, "tree": <.corotree.json name>} for the CT
        *viewer* shows — "" for a side that isn't loaded. A side counts as loaded
        only while the Coronary Tree dock is open and holds it for THIS CT (the
        dock-closed rule: no dock → plain CT): FullLv = the bundle's FullLv data;
        corotree = a .corotree.json path AND a tree with ≥1 vessel."""
        import os
        out = {"full": "", "tree": ""}
        w = getattr(self, "_corotree_win", None)
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        if w is None or not uid or self._corotree_dock_hidden():
            return out
        try:
            if w.full_lv_for_series(uid):
                name = os.path.basename(w.full_lv_path_for_series(uid) or "")
                if name:
                    out["full"] = name
                else:
                    out["full_mem"] = True   # from the in-session LV (no file)
            if hasattr(w, "territory_for_series") and \
                    w.territory_for_series(uid):
                out["terr"] = True
                tp = (w.territory_path_for_series(uid)
                      if hasattr(w, "territory_path_for_series") else "")
                out["terr_file"] = os.path.basename(tp or "")
                if hasattr(w, "territory_changed_for_series"):
                    out["terr_changed"] = bool(
                        w.territory_changed_for_series(uid))
            path = w.corotree_path_for_series(uid) or ""
            has_tree = bool(w.tree_vessels_for_series(uid))
            if path.lower().endswith(".corotree.json") and has_tree:
                out["tree"] = os.path.basename(path)
                if hasattr(w, "corotree_dirty_for_series"):
                    out["tree_dirty"] = bool(w.corotree_dirty_for_series(uid))
            elif has_tree:
                out["tree_mem"] = True       # registered, not yet saved
            # ⊗ Unloaded (kept): the greyed name + ↻ in the readout.
            if hasattr(w, "unloaded_name_for_series"):
                for k in ("full", "tree", "terr"):
                    nm = w.unloaded_name_for_series(uid, k)
                    if nm:
                        out[k + "_off"] = nm
        except Exception:                                # noqa: BLE001
            pass
        return out

    # ---- in-place CT modes (see CTModeBarMixin._ct_switch_inplace) ---------
    def _ct_tree_dock_for(self, viewer):
        """(dock, uid) when the Coronary Tree dock holds a tree with vessels
        for the CT *viewer* shows, else (None, "")."""
        w = getattr(self, "_corotree_win", None)
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        if w is None or not uid:
            return None, ""
        try:
            if not w.tree_vessels_for_series(uid):
                return None, ""
        except Exception:                                # noqa: BLE001
            return None, ""
        return w, uid

    # ---- Territory (in place; see CTModeBarMixin._ct_territory_enter) ------
    def ct_territory_compute(self, viewer) -> bool:
        """「Territory計算」 (CoronaryTreeモード): compute the perfusion territory
        for *viewer*'s CT from its in-session LV (a FullLv built in memory — no
        save needed), else the docked .FullLv.json, plus the coronary tree, then
        enter the Territory review IN PLACE (no CT re-open). The panes are
        drawn once and the overlay pushed once at the end (user 2026-12-03:
        ~150 renders made the result slow to show)."""
        import contextlib
        with contextlib.ExitStack() as st:
            batch = getattr(viewer, "_render_batch", None)
            if callable(batch):
                st.enter_context(batch())
            ovl = getattr(self, "coronary_overlay_batch", None)
            if callable(ovl):
                st.enter_context(ovl())
            return self._ct_territory_compute_impl(viewer)

    def _ct_territory_compute_impl(self, viewer) -> bool:
        from PyQt6.QtWidgets import QMessageBox
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        w = getattr(self, "_corotree_win", None)
        if (pane is None or not uid or w is None
                or not w.tree_vessels_for_series(uid)):
            QMessageBox.information(
                self, t("Territory"),
                t("冠動脈ツリーがありません。先にツリーを登録してください。"))
            return False
        self._set_active_pane(pane)
        full, src = None, ""
        if hasattr(viewer, "_ct_full_lv_build"):
            full = viewer._ct_full_lv_build()
        if full is not None:
            if getattr(viewer, "_full_lv_saved", False):
                src = getattr(viewer, "_full_lv_saved_path", "") or ""
                if not src:
                    # a dropped .FullLv.json (user 2026-12-03): 保存済 but its
                    # path is only on the dock — keep it, else Territory Save
                    # said "先に LV を .FullLv.json に保存してください"
                    mod = getattr(viewer, "_full_lv_modified", None)
                    if not (callable(mod) and mod()):
                        src = w.full_lv_path_for_series(uid) or ""
        else:
            full = w.full_lv_for_series(uid)
            src = w.full_lv_path_for_series(uid) or ""
        if not full:
            QMessageBox.information(
                self, t("Territory"),
                t("LV の計測データがありません。LV を計測（MV・AoV・Apex・Epi・"
                  "Blood/Endo）するか .FullLv.json を読み込んでください。"))
            return False
        u = w.uid_for_series(uid) if hasattr(w, "uid_for_series") else ""
        if u and hasattr(w, "_use_uid"):
            w._use_uid(u)
        try:
            w._bundle()["terr_calc"] = True  # Calc pressed: compute ONCE (next)
        except Exception:                                # noqa: BLE001
            pass
        try:
            # the Targets stay (user 2026-11-30: Calc after a .territory.json
            # load dropped them — the saved Targets were lost)
            try:
                ok_l = w.load_full_lv(full, src_path=src, keep_targets=True)
            except TypeError:                            # an older dock
                ok_l = w.load_full_lv(full, src_path=src)
            if not ok_l:
                return False
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return False
        finally:
            try:
                w._bundle().pop("terr_calc", None)   # never left armed
            except Exception:                            # noqa: BLE001
                pass
        w._full_lv_path = src                # "" = in-session (no file)
        try:
            w._bundle()["terr_path"] = ""    # a fresh Calc: not that file any more
        except Exception:                                # noqa: BLE001
            pass
        if getattr(w, "_territory", None) is None:
            return False                     # the dock shows why (Territory: …)
        return self._ct_territory_open(viewer, full)

    def ct_territory_show(self, viewer) -> bool:
        """Territoryモード button: re-show the ALREADY computed Territory for
        *viewer*'s CT in place (no recompute)."""
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        w = getattr(self, "_corotree_win", None)
        if (w is None or not uid or not hasattr(w, "territory_for_series")
                or not w.territory_for_series(uid)):
            return False
        full = w.full_lv_for_series(uid)
        if not full:
            return False
        self._set_active_pane(pane)
        u = w.uid_for_series(uid) if hasattr(w, "uid_for_series") else ""
        if u and hasattr(w, "_use_uid"):
            w._use_uid(u)
        return self._ct_territory_open(viewer, full)

    # ---- Territory: Save / Load (.territory.json) --------------------------
    def ct_territory_save(self, viewer) -> bool:
        """Territory ▸ Save: write the CT's computed Territory to a
        XXXX.territory.json (links to its corotree.json + FullLv.json)."""
        from PyQt6.QtWidgets import QMessageBox
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        w = getattr(self, "_corotree_win", None)
        if (w is None or not uid or not hasattr(w, "territory_for_series")
                or not w.territory_for_series(uid)):
            QMessageBox.information(
                self, t("Territory"),
                t("Territory が計算されていません。先に Calc を押してください。"))
            return False
        u = w.uid_for_series(uid) if hasattr(w, "uid_for_series") else ""
        if u and hasattr(w, "_use_uid"):
            w._use_uid(u)
        return bool(w.save_territory())

    def ct_file_save(self, viewer, kind: str) -> bool:
        """The readout's 未保存 button (user 2026-11-28): save the CT's
        corotree ("tree", the Save dialog) or Territory ("terr")."""
        if kind == "terr":
            return self.ct_territory_save(viewer)
        if kind != "tree":
            return False
        w, uid = self._ct_tree_dock_for(viewer)
        if w is None:
            return False
        u = w.uid_for_series(uid) if hasattr(w, "uid_for_series") else ""
        if u and hasattr(w, "_use_uid"):
            w._use_uid(u)
        w._save_as()
        return True

    def _territory_resolve_link(self, data, link: str, base: str, which: str):
        """Resolve a .territory.json LINK to an existing file: the stored path,
        else relative to the territory.json's folder, else by name beside it. On
        a miss, alert and let the user locate it (the new path is written back
        into *data*). Returns the path, or None when cancelled."""
        import os
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        from multi_dicomviewer.core import territory_file
        for c in (link,
                  (os.path.join(base, link) if link and not os.path.isabs(link)
                   else ""),
                  (os.path.join(base, os.path.basename(link)) if link else "")):
            if c and os.path.isfile(c):
                return c
        name = "corotree.json" if which == "corotree" else "FullLv.json"
        filt = (t("CoroTree (*.corotree.json)") if which == "corotree"
                else t("Full LV (*.FullLv.json)"))
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(t("Territory"))
        box.setText(t("{n} が見当たりません。「ファイルを探す」で関連付けてください。",
                      n=name))
        locate = box.addButton(t("ファイルを探す"),
                               QMessageBox.ButtonRole.AcceptRole)
        box.addButton(t("閉じる"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is not locate:
            return None
        p, _ = QFileDialog.getOpenFileName(
            self, t("{n} を選択", n=name), base, filt)
        if not p:
            return None
        if which == "corotree":
            territory_file.set_corotree_path(data, p)
        else:
            territory_file.set_full_lv_path(data, p)
        return p

    @staticmethod
    def _territory_links_match(w, viewer, uid, coro_path, lv_path) -> bool:
        """True when Territory ▸ Load would replace the open tree / FullLv with
        THE SAME files and nothing is unsaved: the dock's corotree is
        *coro_path* and its vessels equal that file's, the dock's FullLv (if
        any) is *lv_path*, and the viewer has no unsaved LV edit. Anything
        uncertain → False (the question is asked)."""
        import json
        import os

        def same(a, b):
            try:
                return bool(a) and bool(b) and (
                    os.path.normcase(os.path.abspath(a))
                    == os.path.normcase(os.path.abspath(b)))
            except (TypeError, ValueError):
                return False
        try:
            if getattr(viewer, "_lv_dirty", False):
                return False
            cur_coro = (w.corotree_path_for_series(uid)
                        if hasattr(w, "corotree_path_for_series") else "")
            if not same(cur_coro, coro_path):
                return False
            cur_lv = (w.full_lv_path_for_series(uid)
                      if hasattr(w, "full_lv_path_for_series") else "")
            if cur_lv and not same(cur_lv, lv_path):
                return False
            if not cur_lv and (w.full_lv_for_series(uid)
                               if hasattr(w, "full_lv_for_series") else None):
                return False                     # an unsaved in-memory FullLv
            tree = getattr(w, "_tree", None)
            if tree is None:
                return False
            with open(coro_path, encoding="utf-8") as f:
                saved = (json.load(f) or {}).get("vessels") or []
            mine = json.loads(json.dumps(tree.to_json().get("vessels") or []))
            return mine == saved                 # no unsaved tree edit
        except Exception:                        # noqa: BLE001
            return False

    @staticmethod
    def _is_territory_json(path: str) -> bool:
        """True if *path* is a .territory.json (a saved Territory result)."""
        if not path.lower().endswith(".json"):
            return False
        import json
        from multi_dicomviewer.core import territory_file
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        return territory_file.is_territory(data)

    def _open_territory_file(self, path: str) -> None:
        """Drop a .territory.json → find its source 3-D CT (through the linked
        corotree.json: by UID / saved folder / prompt, as a corotree drop),
        load it, then load the Territory (tree + FullLv + Targets, recompute)
        and show it in the Territory review."""
        import json
        import os
        from PyQt6.QtWidgets import QMessageBox
        from multi_dicomviewer.core import perf_trace, territory_file
        perf_trace.begin(".territory.json drop")         # MDV_PROFILE=1 only
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, t("Territory"),
                                t("読込に失敗しました: {e}", e=str(exc)))
            return
        if not territory_file.is_territory(data):
            return
        coro_path = self._territory_resolve_link(
            data, territory_file.corotree_path(data), os.path.dirname(path),
            "corotree")
        if coro_path is None:
            return
        # The corotree knows its source CT: open it like a corotree drop (plain
        # coronary display — the Territory load below enters the review).
        # The territory's OWN record of the CT folder first (A, user
        # 2026-12-06): it is not fingerprinted, so it is kept current (B).
        self._territory_hint_ct(data, path)
        self._open_coronary_tree_file(coro_path, to_territory=False)
        perf_trace.mark("corotree opened, CT load started")
        uid = territory_file.series_uid(data) or ""
        w = getattr(self, "_corotree_win", None)
        if not uid and w is not None and hasattr(w, "active_uid"):
            uid = w.active_uid() or ""
        self._poll_territory_load(uid, path, 0)

    @staticmethod
    def _territory_hint_ct(data, path: str) -> None:
        """A (user 2026-12-06): the .territory.json's own CT folder (or the
        folder of that name below the territory's folder) — when it holds the
        CT and this PC remembers no folder for it, it is remembered, so the CT
        find (which goes through the linked corotree) looks there first."""
        import os
        from multi_dicomviewer.core import settings, territory_file
        from multi_dicomviewer.core.dicom_io import (find_moved_folder,
                                                     folder_has_series)
        try:
            uid = territory_file.series_uid(data) or ""
            if not uid:
                return
            known = settings.load_ct_location(uid)
            if known and os.path.isdir(known) and folder_has_series(known, uid):
                return                                   # this PC knows it
            rec = territory_file.src_dir(data)
            cands = []
            if rec and os.path.isdir(rec):
                cands.append(rec)
            if rec and path:
                moved = find_moved_folder(rec, os.path.dirname(
                    os.path.abspath(path)))
                if moved:
                    cands.append(moved)
            for f in cands:
                if folder_has_series(f, uid):
                    settings.save_ct_location(uid, f)
                    try:
                        from multi_dicomviewer.core import perf_trace
                        perf_trace.info("source-CT folder: from the "
                                        ".territory.json")
                    except Exception:                    # noqa: BLE001
                        pass
                    return
        except Exception:                                # noqa: BLE001
            pass

    def _territory_record_ct(self, uid: str, path: str) -> bool:
        """B (user 2026-12-06): the CT is shown — when the .territory.json's
        recorded CT folder is of no use on this PC (missing / not holding the
        CT), write the folder it really came from into that file (only
        src.src_dir; same JSON layout; atomic replace). Silent on failure
        (read-only, sync folder…). True when the file was updated."""
        import json
        import os
        from multi_dicomviewer.core import territory_file
        from multi_dicomviewer.core.dicom_io import folder_has_series
        try:
            live = (self.coronary_series_meta(uid) or {}).get(
                "src_dir", "") or ""
            if not live or not os.path.isdir(live) or not path:
                return False
            # a read-only file stays as it is (os.replace would bypass the
            # file's own permission on macOS / Linux)
            if not os.access(path, os.W_OK):
                return False
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if not territory_file.is_territory(data):
                return False
            rec = territory_file.src_dir(data)
            if rec and os.path.isdir(rec) and folder_has_series(rec, uid):
                return False                             # still good here
            if rec and os.path.normcase(os.path.abspath(rec)) == \
                    os.path.normcase(os.path.abspath(live)):
                return False
            src = data.get("src")
            if not isinstance(src, dict):
                src = data["src"] = {}
            src["src_dir"] = live
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
            try:
                from multi_dicomviewer.core import perf_trace
                perf_trace.info(".territory.json: CT folder updated")
            except Exception:                            # noqa: BLE001
                pass
            return True
        except Exception:                                # noqa: BLE001
            try:
                if path and os.path.exists(path + ".tmp"):
                    os.remove(path + ".tmp")
            except OSError:
                pass
            return False

    def _poll_territory_load(self, uid: str, path: str, attempt: int) -> None:
        """Wait for the dropped Territory's CT to be shown + decoded (a slow
        folder scan included), then run Territory ▸ Load on it."""
        from PyQt6.QtCore import QTimer
        shown = self._coronary_display_uid(uid) if uid else True
        v = self._active.current_viewer() if self._active is not None else None
        ready = (v is not None and hasattr(v, "_ct_territory_enter")
                 and (getattr(v, "_image", None) is not None
                      or getattr(v, "_vol", None) is not None))
        if shown and ready:
            from multi_dicomviewer.core import perf_trace
            perf_trace.mark(f"CT shown + decoded (poll {attempt})")
            try:
                im = getattr(v, "_image", None)
                if im is not None:
                    perf_trace.info(f"CT dims {tuple(im.GetDimensions())}")
            except Exception:                            # noqa: BLE001
                pass
            if uid:
                self._territory_record_ct(uid, path)     # B
            # After the corotree's own bottom-bar poll (300 ms steps) settles.
            QTimer.singleShot(
                700, lambda: self.ct_territory_load(v, path, confirm=False))
            return
        if attempt < 200:                                # ~60 s (folder scan)
            QTimer.singleShot(
                300, lambda: self._poll_territory_load(uid, path, attempt + 1))

    def ct_territory_load(self, viewer, path: str | None = None,
                          confirm: bool = True) -> bool:
        """Territory ▸ Load: open a .territory.json for the CT *viewer* shows —
        resolve + load its corotree.json and FullLv.json, restore the Targets,
        recompute, and show the result at once (Territoryモード). Warns when the
        file is for another CT or a linked file changed since it was saved."""
        import json
        import os
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        from multi_dicomviewer.core import perf_trace, territory_file
        perf_trace.mark("ct_territory_load (after the fixed 700 ms wait)")
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        if pane is None or not uid:
            return False
        if hasattr(viewer, "_lv_mode_active") and viewer._lv_mode_active():
            if hasattr(viewer, "_ct_lv_editing_msg"):
                viewer._ct_lv_editing_msg()
            return False
        w = self._open_coronary_tree()
        if w is None or not hasattr(w, "load_territory"):
            return False
        if path is None:
            start = ""
            for f in (getattr(w, "full_lv_path_for_series", None),
                      getattr(w, "corotree_path_for_series", None)):
                try:
                    q = f(uid) if f is not None else ""
                except Exception:                        # noqa: BLE001
                    q = ""
                if q:
                    start = os.path.dirname(q)
                    break
            path, _ = QFileDialog.getOpenFileName(
                self, t("Territory を読込"), start,
                t("Territory (*.territory.json)"))
            if not path:
                return False
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, t("Territory"),
                                t("読込に失敗しました: {e}", e=str(exc)))
            return False
        if not territory_file.is_territory(data):
            QMessageBox.information(
                self, t("Territory"),
                t("Territory (.territory.json) 形式ではありません。"))
            return False
        tu = territory_file.series_uid(data)
        if tu and tu.split("#", 1)[0] != uid.split("#", 1)[0]:
            if QMessageBox.question(
                    self, t("Territory"),
                    t("この Territory は別の CT（SeriesUID が違う）で保存されています。"
                      "読み込みますか？")) != QMessageBox.StandardButton.Yes:
                return False
        base = os.path.dirname(path)
        coro_path = self._territory_resolve_link(
            data, territory_file.corotree_path(data), base, "corotree")
        if coro_path is None:
            return False
        lv_path = self._territory_resolve_link(
            data, territory_file.full_lv_path(data), base, "full_lv")
        if lv_path is None:
            return False
        try:
            with open(coro_path, encoding="utf-8") as f:
                coro = json.load(f)
            with open(lv_path, encoding="utf-8") as f:
                full = json.load(f)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, t("Territory"),
                                t("リンク先の読込に失敗しました: {e}", e=str(exc)))
            return False
        perf_trace.mark("linked corotree / FullLv read")
        changed = territory_file.changed_sources(data, coro_path, lv_path)
        if changed:
            QMessageBox.information(
                self, t("Territory"),
                t("保存後に {f} が変更されています。結果が保存時と異なる"
                  "可能性があります。", f=" / ".join(changed)))
        u = w.uid_for_series(uid) if hasattr(w, "uid_for_series") else ""
        if u and hasattr(w, "_use_uid"):
            w._use_uid(u)
        # Loading replaces this CT's tree + FullLv in the panel with the linked
        # files — confirm when a tree is already there.
        # (*confirm* False: a .territory.json DROP just loaded that same tree.)
        # No question either when the open tree / FullLv ARE the linked files
        # and nothing is unsaved — replacing them changes nothing.
        if confirm and self._territory_links_match(
                w, viewer, uid, coro_path, lv_path):
            confirm = False
        if confirm and getattr(w, "_tree", None) is not None and w._tree.vessels:
            if QMessageBox.question(
                    self, t("Territory"),
                    t("現在の冠動脈ツリーと FullLv を、この Territory の"
                      "リンク先ファイルで置き換えます。続行しますか？")) \
                    != QMessageBox.StandardButton.Yes:
                return False
        # Every pane render of the steps below is held and each pane drawn
        # ONCE at the end: the load drew the panes ~150 times (5.4 s on the
        # main PC, user 2026-12-05) — half-built frames nobody needs to see.
        import contextlib
        batch = getattr(viewer, "_render_batch", None)
        with (batch() if callable(batch) else contextlib.nullcontext()):
            if not w.load_territory(data, coro, full, path=path,
                                    coro_path=coro_path, lv_path=lv_path):
                perf_trace.finish("load_territory failed")
                return False
            perf_trace.mark("load_territory (tree + FullLv + Targets + compute)")
            if hasattr(w, "_set_overlay") and w._tree.vessels:
                w._set_overlay(True)
            if getattr(viewer, "_territory_display", False):
                self.ct_territory_tint_off(viewer)   # re-push the new result
            perf_trace.mark("tree overlay on")
            ok = self._ct_territory_open(viewer, full)
        self.refresh_ct_mode_bars()
        perf_trace.mark("mode bars refreshed (VR shown)")
        # deferred renders / the Rotate timer still land in the profile
        perf_trace.finish_later(4000, "done +4 s" if ok else "open failed")
        return ok

    def _ct_territory_open(self, viewer, full) -> bool:
        """Tree ON, enter the review on *viewer*, 領域色 ON (it implies the VR)."""
        import os
        from multi_dicomviewer.core import perf_trace
        w = getattr(self, "_corotree_win", None)
        self.ct_tree_show(viewer, True)
        perf_trace.mark("ct_tree_show")
        try:
            ok = bool(viewer._ct_territory_enter(full))
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            ok = False
        perf_trace.mark("_ct_territory_enter (LV + axis views)")
        if not ok:
            return False
        if w is not None and hasattr(w, "set_territory_color"):
            try:
                w.set_territory_color(True)
            except Exception:                            # noqa: BLE001
                pass
            perf_trace.mark("set_territory_color (territory colour)")
        if hasattr(viewer, "set_territory_source_names"):
            try:
                viewer.set_territory_source_names(
                    os.path.basename(getattr(w, "_full_lv_path", "") or ""),
                    os.path.basename(getattr(w, "_last_path", "") or ""))
            except Exception:                            # noqa: BLE001
                pass
        return True

    def ct_territory_tint_off(self, viewer) -> None:
        """標準 / LV / CoronaryTreeモード: the 領域色 (territory tint) is hidden —
        the computed Territory itself is kept (Territoryモード shows it again)."""
        w = getattr(self, "_corotree_win", None)
        if self._ct_other_in_territory(viewer,
                                       self._viewer_series_uid(viewer)):
            # the same CT in the review in another pane (user 2026-12-15):
            # its 領域色 stays; only this pane's tint goes
            self._ct_clear_own_tint(viewer)
            return
        if w is not None and getattr(w, "_territory_on", False)                 and hasattr(w, "set_territory_color"):
            try:
                w.set_territory_color(False)
            except Exception:                            # noqa: BLE001
                pass

    def ct_territory_left(self, viewer) -> None:
        """*viewer* left the Territory review in place: the 領域色 tint off (the
        LV / CoronaryTree screens start without it) and, when the LV came from a
        FullLv only (apply_full_lv carries no apex), put the apex back so the LV
        stays editable."""
        w = getattr(self, "_corotree_win", None)
        if self._ct_other_in_territory(viewer,
                                       self._viewer_series_uid(viewer)):
            self._ct_clear_own_tint(viewer)      # the other pane keeps its
        elif w is not None and hasattr(w, "set_territory_color"):
            try:
                w.set_territory_color(False)
            except Exception:                            # noqa: BLE001
                pass
        if getattr(viewer, "_lv_apex", 1) is None and w is not None:
            pane = self._pane_of_viewer(viewer)
            uid = (pane.shown_series_uid() or "") if pane is not None else ""
            full = w.full_lv_for_series(uid) if uid else None
            apex = self._full_lv_to_files(full).get("apex") if full else None
            if apex is not None and hasattr(viewer, "_lv_apply_apex_data"):
                try:
                    viewer._lv_apply_apex_data(apex)
                except Exception:                        # noqa: BLE001
                    pass

    @staticmethod
    def _ct_clear_own_tint(viewer) -> None:
        """*viewer*'s own territory tint off (the dock's 領域色 kept)."""
        if hasattr(viewer, "set_territory_mask"):
            try:
                viewer.set_territory_mask(None)
            except Exception:                            # noqa: BLE001
                pass

    # ---- Ao 基部点 (user 2026-12-02): kept with the CT's tree --------------
    def _viewer_series_uid(self, viewer) -> str:
        pane = self._pane_of_viewer(viewer)
        return (pane.shown_series_uid() or "") if pane is not None else ""

    def coronary_ao_root(self, viewer):
        """The Ao 基部点 (world mm) of *viewer*'s CT, or None."""
        w = getattr(self, "_corotree_win", None)
        uid = self._viewer_series_uid(viewer)
        if w is None or not uid or not hasattr(w, "ao_root_for_series"):
            return None
        return w.ao_root_for_series(uid)

    def coronary_set_ao_root(self, viewer, P) -> list | None:
        """Set *viewer*'s CT's Ao 基部点 (the Coronary Tree panel opened if
        needed); the trunks follow (proximal = the end nearer it). Returns
        the vids reversed, None when it could not be kept."""
        uid = self._viewer_series_uid(viewer)
        if not uid:
            return None
        if getattr(self, "_corotree_win", None) is None:
            self._open_coronary_tree()
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "set_ao_root"):
            return None
        meta = self.coronary_series_meta(uid) or {}
        return w.set_ao_root(uid, P, ct_dir=meta.get("src_dir") or None,
                             series=meta or None)

    def coronary_note_lm_dir(self, viewer, folder: str) -> None:
        """*viewer*'s CT's point files are in *folder* (kept with its tree)."""
        w = getattr(self, "_corotree_win", None)
        uid = self._viewer_series_uid(viewer)
        if w is not None and uid and hasattr(w, "note_lm_dir"):
            w.note_lm_dir(uid, folder)

    def coronary_lm_dir(self, viewer) -> str:
        """The folder *viewer*'s CT's point files were noted in ("")."""
        w = getattr(self, "_corotree_win", None)
        uid = self._viewer_series_uid(viewer)
        if w is None or not uid or not hasattr(w, "lm_dir_for_series"):
            return ""
        return w.lm_dir_for_series(uid)

    def coronary_drop_missing(self, viewer) -> list:
        """*viewer*'s CT's tree lines whose .cpr.json was moved / deleted
        by hand are dropped (user 2026-12-19). Returns their names."""
        w = getattr(self, "_corotree_win", None)
        uid = self._viewer_series_uid(viewer)
        if w is None or not uid or not hasattr(w, "drop_missing_files"):
            return []
        return w.drop_missing_files(uid)

    # ---- LMend / Graft (user 2026-12-14; LMend 12-15): kept with the tree
    def coronary_landmarks(self, viewer):
        """{"ostia", "grafts", "no_lm"} of *viewer*'s CT, or None."""
        w = getattr(self, "_corotree_win", None)
        uid = self._viewer_series_uid(viewer)
        if w is None or not uid or not hasattr(w, "landmarks_for_series"):
            return None
        return w.landmarks_for_series(uid)

    def coronary_set_landmarks(self, viewer, ostia, grafts,
                               no_lm=None) -> bool:
        """Keep *viewer*'s CT's ostia / Graft points with its tree (the
        Coronary Tree panel opened if needed)."""
        uid = self._viewer_series_uid(viewer)
        if not uid:
            return False
        if getattr(self, "_corotree_win", None) is None:
            self._open_coronary_tree()
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "set_landmarks"):
            return False
        meta = self.coronary_series_meta(uid) or {}
        w.set_landmarks(uid, ostia, grafts,
                        ct_dir=meta.get("src_dir") or None,
                        series=meta or None, no_lm=no_lm)
        return True

    def ct_tree_overlay_on(self, viewer):
        """ツリー表示 state of the dock for *viewer*'s CT (None: no tree)."""
        w, _uid = self._ct_tree_dock_for(viewer)
        return None if w is None else bool(getattr(w, "_overlay_on", False))

    def ct_tree_show(self, viewer, on: bool, raise_tab: bool = False) -> None:
        """LVモード / CoronaryTreeモード: bring the CoronaryTree tab to the front
        and set ツリー表示 for *viewer*'s CT (no-op without a tree)."""
        w, uid = self._ct_tree_dock_for(viewer)
        if w is None:
            return
        try:
            u = w.uid_for_series(uid) if hasattr(w, "uid_for_series") else ""
            if u and hasattr(w, "_use_uid"):
                w._use_uid(u)
            if raise_tab:
                w.show()
                w.raise_()
            if bool(getattr(w, "_overlay_on", False)) != bool(on):
                w._set_overlay(bool(on))
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()

    # ---- CPR line separate / connect (user 2026-11-18) -----------------------
    def coronary_stop_lines(self, viewer) -> list:
        """The tree lines of *viewer*'s CT for its Auto-Track to stop at
        (hidden ones included; the line being edited left out)."""
        w = getattr(self, "_corotree_win", None)
        pane = self._pane_of_viewer(viewer)
        if w is None or pane is None or self._corotree_dock_hidden():
            return []
        uid = pane.shown_series_uid() or ""
        if not uid or not hasattr(w, "stop_lines_for_series"):
            return []
        return w.stop_lines_for_series(
            uid, getattr(viewer, "_coro_edit_vid", "") or "")

    def coronary_split_vessel(self, viewer, vid: str, idx: int) -> bool:
        """A tree line's 「ここで separate」 on *viewer*: cut it at sample *idx*
        (the distal part gets the next serial name, next to the original)."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "split_vessel"):
            return False
        folder = ""
        f = getattr(viewer, "_cpr_next_dir", None)
        if callable(f):
            try:
                folder = f() or ""
            except Exception:                            # noqa: BLE001
                folder = ""
        new = w.split_vessel(vid, idx, folder=folder)
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        return bool(new)

    def coronary_connect_vessels(self, viewer, a: str, ea: str,
                                 b: str, eb: str) -> bool:
        """「connect」 on *viewer*: join two tree lines at the selected ends
        (the gap bridged along the lumen of *viewer*'s CT)."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "connect_vessels"):
            return False
        paths = {}
        try:
            for x in (a, b):
                paths[x] = (w._by_uid.get(w._ct_of_vessel(x), {})
                            .get("paths", {}).get(x, "")) or ""
        except Exception:                                # noqa: BLE001
            paths = {}
        kept = w.connect_vessels(a, ea, b, eb,
                                 vol=getattr(viewer, "_vol", None),
                                 dims=getattr(viewer, "_dims", None))
        if kept and hasattr(viewer, "_cpr_retire_stale_copies"):
            # this session's copies of the merged-away line's file are stale
            gone = paths.get(b if kept == a else a, "")
            if gone:
                try:
                    viewer._cpr_retire_stale_copies(gone)
                except Exception:                        # noqa: BLE001
                    pass
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        return bool(kept)

    # ---- 自動追跡 (user 2026-11-18) -------------------------------------------
    def _viewer_next_dir(self, viewer) -> str:
        f = getattr(viewer, "_cpr_next_dir", None)
        try:
            return (f() or "") if callable(f) else ""
        except Exception:                                # noqa: BLE001
            return ""

    def coronary_auto_extend(self, viewer, vid: str):
        """A registered tree line's Auto-Track on *viewer*'s CT."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "auto_extend"):
            return None
        path = ""
        try:
            path = w._by_uid.get(w._ct_of_vessel(vid), {}).get(
                "paths", {}).get(vid, "") or ""
        except Exception:                                # noqa: BLE001
            path = ""
        from multi_dicomviewer.ui.autotrack_progress import (
            AutoTrackProgress, show_result)
        try:
            panes = getattr(viewer, "pane", None) or {}
            anchor = ([panes[k].canvas for k in ("A", "B") if k in panes]
                      or viewer)
            with AutoTrackProgress(self, anchor=anchor) as pg:
                out = w.auto_extend(vid, getattr(viewer, "_vol", None),
                                    getattr(viewer, "_dims", None),
                                    folder=self._viewer_next_dir(viewer),
                                    cancel=pg.cancelled, progress=pg.update)
        except Exception as exc:                         # noqa: BLE001
            traceback.print_exc()
            show_result(self, t("Auto-Track でエラーが発生しました: {e}",
                                e=f"{type(exc).__name__}: {exc}"), ok=False)
            return None
        if out and path and hasattr(viewer, "_cpr_retire_stale_copies"):
            try:
                viewer._cpr_retire_stale_copies(path)
            except Exception:                            # noqa: BLE001
                pass
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        if out:
            nm = ""
            try:
                nm = w._by_uid[w._ct_of_vessel(vid)]["tree"].vessels[vid].name
            except Exception:                            # noqa: BLE001
                nm = ""
            self.coronary_auto_extend_report(viewer, out, name=nm, w=w)
        return out

    # ---- 全自動抽出 (user 2026-11-28) ---------------------------------------
    def coronary_auto_tree(self, viewer):
        """「全自動抽出」 on *viewer*: set the ostia (LM, or LAD + LCX, and
        RCA) at the centreline crossing one after another, then follow the
        whole tree with the Auto-Track (core.coronary_tracktree, v3) and
        register every line."""
        from multi_dicomviewer.ui.autotree_ostia import OstiaDialog
        import numpy as np
        if getattr(viewer, "_vol", None) is None:
            return None
        old = getattr(self, "_autotree_dlg", None)
        if old is not None:
            try:
                old.close()
            except Exception:                            # noqa: BLE001
                pass

        def here():
            c = getattr(viewer, "_center", None)
            return None if c is None else np.asarray(c, float).copy()

        dlg = OstiaDialog(self, here,
                          lambda ost: self.coronary_auto_tree_run(viewer, ost))
        self._autotree_dlg = dlg
        dlg.adjustSize()
        # over the CT pane (not wherever the window manager puts it)
        try:
            c = viewer.mapToGlobal(viewer.rect().center())
            dlg.move(c.x() - dlg.width() // 2, c.y() - dlg.height() // 2)
        except Exception:                                # noqa: BLE001
            pass
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    @staticmethod
    def _autotree_save_log(folder, res, ostia):
        """autotree_log.json in the AutoTree folder: the numbers of the run
        (thresholds, counts per stage, parameters, the ostium points in mm)
        for tuning on real cases — no patient data."""
        import json
        import os
        from dataclasses import asdict
        from multi_dicomviewer.core.coronary_tracktree import TrackTreeParams
        try:
            rec = {"format": "MDV-AutoTree-log", "log": res.log,
                   "stop": res.stop,
                   "ostia": [{"role": r, "mm": [round(float(v), 2)
                                                for v in p]}
                             for r, p in ostia],
                   "lines": [{"role": v.role, "parent": v.parent,
                              "connected": v.connected,
                              "length_mm": round(float(v.length_mm), 1)}
                             for v in res.vessels],
                   "params": asdict(TrackTreeParams())}
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "autotree_log.json"), "w",
                      encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1,
                          default=lambda o: o.tolist() if hasattr(o, "tolist")
                          else str(o))
        except Exception:                                # noqa: BLE001
            traceback.print_exc()

    def _autotree_epi(self, viewer):
        """(epi bool zyx, origin mm, apex, axis_dir) of *viewer*'s CT — the
        in-session Epi, else the docked FullLv's — or None."""
        from multi_dicomviewer.core.lv_function import decode_mask
        import numpy as np
        epi_d = None
        f = getattr(viewer, "_full_lv_epi_dict", None)
        if callable(f):
            try:
                epi_d = f()
            except Exception:                            # noqa: BLE001
                epi_d = None
        if not (isinstance(epi_d, dict) and epi_d.get("region")):
            w = getattr(self, "_corotree_win", None)
            pane = self._pane_of_viewer(viewer)
            uid = (pane.shown_series_uid() or "") if pane is not None else ""
            full = None
            if w is not None and uid:
                try:
                    full = w.full_lv_for_series(uid)
                except Exception:                        # noqa: BLE001
                    full = None
            epi_d = (full or {}).get("epi") if isinstance(full, dict) else None
        comp, bb = decode_mask((epi_d or {}).get("region"))
        if comp is None:
            return None
        sx, sy, sz = (float(d) for d in viewer._dims)
        origin = (bb[4] * sx, bb[2] * sy, bb[0] * sz)
        ax = (epi_d or {}).get("axis") or {}
        apex = getattr(viewer, "_lv_apex", None)
        if apex is None and ax.get("apex"):
            apex = ax.get("apex")
        return (comp, origin,
                None if apex is None else np.asarray(apex, float),
                np.asarray(ax["dir"], float) if ax.get("dir") else None)

    def _rca_space_ostia(self, viewer):
        """(RCA ostium, [LCA ostia]) for *viewer*'s CT: the last 全自動抽出's,
        else the first points of the tree's RCA and LM / LAD / LCX root
        lines. (None, []) without an RCA."""
        import numpy as np
        ost = getattr(viewer, "_autotree_ostia", None) or []
        rca = [np.asarray(p, float) for r, p in ost if r == "RCA"]
        lca = [np.asarray(p, float) for r, p in ost if r != "RCA"]
        if rca:
            return rca[0], lca
        w = getattr(self, "_corotree_win", None)
        tree = None
        if w is not None:
            try:
                pane = self._pane_of_viewer(viewer)
                uid = (pane.shown_series_uid() or "") if pane is not None                     else ""
                u = w.uid_for_series(uid) if uid else ""
                b = (getattr(w, "_by_uid", {}) or {}).get(u) if u else None
                tree = (b or {}).get("tree")
                if tree is None and not u:
                    tree = getattr(w, "_tree", None)
            except Exception:                            # noqa: BLE001
                tree = None
        vs = list(getattr(tree, "vessels", {}).values()) if tree else []
        r_ = [v for v in vs if v.role == "RCA" and len(v.points)]
        l_ = [np.asarray(v.points[0], float) for v in vs
              if v.role in ("LM", "LAD", "LCX") and len(v.points)]
        if not r_:
            return None, l_
        return np.asarray(r_[0].points[0], float), l_

    def rca_space_for(self, viewer):
        """RCA想定空間 of *viewer*'s CT (core.rca_space) for the RCA想定空間
        button, or None (a message says why)."""
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication, QMessageBox
        from multi_dicomviewer.core.rca_space import build_rca_space
        if getattr(viewer, "_vol", None) is None:
            return None
        epi = self._autotree_epi(viewer)
        if epi is None:
            QMessageBox.information(
                self, t("RCA想定空間"),
                t("この CT には左室 Epi がありません。RCA想定空間は Epi（弁輪面・"
                  "心臓表面）から作ります。FullLv / EpiLv を読み込むか、LV モードで"
                  "Epi を設定してください。"))
            return None
        rca, lca = self._rca_space_ostia(viewer)
        if rca is None:
            QMessageBox.information(
                self, t("RCA想定空間"),
                t("RCA の起始部がわかりません。全自動抽出で起始部を設定するか、"
                  "役割 RCA の線を登録してください。"))
            return None
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return build_rca_space(viewer._vol, viewer._dims, rca, lca,
                                   epi=epi[0], epi_origin_mm=epi[1],
                                   apex=epi[2], axis_dir=epi[3])
        except Exception as exc:                         # noqa: BLE001
            traceback.print_exc()
            QMessageBox.warning(self, t("RCA想定空間"),
                                t("RCA想定空間を作れませんでした: {e}",
                                  e=f"{type(exc).__name__}: {exc}"))
            return None
        finally:
            QApplication.restoreOverrideCursor()

    def lca_space_for(self, viewer):
        """LCA想定空間 of *viewer*'s CT (coronary_tracktree.build_lca_space)
        for the LCA想定空間 button, or None (a message says why)."""
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication, QMessageBox
        from multi_dicomviewer.core.coronary_tracktree import build_lca_space
        if getattr(viewer, "_vol", None) is None:
            return None
        epi = self._autotree_epi(viewer)
        if epi is None:
            QMessageBox.information(
                self, t("LCA想定空間"),
                t("この CT には左室 Epi がありません。LCA想定空間は Epi から"
                  "作ります。FullLv / EpiLv を読み込むか、LV モードで Epi を"
                  "設定してください。"))
            return None
        _rca, lca = self._rca_space_ostia(viewer)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return build_lca_space(epi[0], epi[1], viewer._dims, lca,
                                   apex=epi[2], axis_dir=epi[3])
        except Exception as exc:                         # noqa: BLE001
            traceback.print_exc()
            QMessageBox.warning(self, t("LCA想定空間"),
                                t("LCA想定空間を作れませんでした: {e}",
                                  e=f"{type(exc).__name__}: {exc}"))
            return None
        finally:
            QApplication.restoreOverrideCursor()

    def coronary_auto_tree_run(self, viewer, ostia):
        """Run the extraction for the set *ostia* and register the lines."""
        import os
        from datetime import datetime
        from PyQt6.QtWidgets import QMessageBox
        from multi_dicomviewer.core.coronary_tracktree import (
            track_coronary_tree)
        import numpy as np
        from multi_dicomviewer.ui.autotrack_progress import (
            AutoTrackProgress, show_result)
        vol = getattr(viewer, "_vol", None)
        dims = getattr(viewer, "_dims", None)
        if vol is None or dims is None or not ostia:
            return None
        epi = self._autotree_epi(viewer)
        if epi is None:
            if QMessageBox.question(
                    self, t("全自動抽出"),
                    t("この CT には左室 Epi がありません。Epi なしで抽出しますか？"
                      "\n（Epi を設定すると、心臓の外・弁輪の上へ出た線をそこで"
                      "止められます）")) \
                    != QMessageBox.StandardButton.Yes:
                return None
        w = self._open_coronary_tree()
        if w is None:
            return None
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        series = (viewer._lv_series_meta()
                  if hasattr(viewer, "_lv_series_meta") else {}) or {}
        src_dir = (viewer._lv_series_dir()
                   if hasattr(viewer, "_lv_series_dir") else "") or ""
        u = w.uid_for_series(uid) if (uid and hasattr(w, "uid_for_series")) \
            else ""
        w._use_uid(u or series.get("series_uid", "") or uid,
                   ct_dir=src_dir, series=series)
        replace = True
        if w._tree.vessels:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle(t("全自動抽出"))
            box.setText(t("この CT にはツリー（{n} 本）があります。抽出した線で"
                          "置き換えますか？（今の .cpr.json は変更しません）",
                          n=len(w._tree.vessels)))
            rb = box.addButton(t("置き換える"), QMessageBox.ButtonRole.AcceptRole)
            ab = box.addButton(t("追加する"), QMessageBox.ButtonRole.ActionRole)
            box.addButton(t("中止"), QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is rb:
                replace = True
            elif box.clickedButton() is ab:
                replace = False
            else:
                return None
        base = self._viewer_next_dir(viewer)
        if not base and hasattr(viewer, "_cpr_next_pick_dir"):
            base = viewer._cpr_next_pick_dir()
        if not base:
            return None
        folder = os.path.join(base, "AutoTree_"
                              + datetime.now().strftime("%Y%m%d_%H%M%S"))
        def stage_text(info):
            if isinstance(info, dict):
                nm = info.get("line", "")
                return t("{name} を Auto-Track で追跡中 {a:.0f} mm（登録 {k} 本・"
                         "待ち {n} 本・{s:.0f} 秒）",
                         name=nm if nm in ("LM", "LAD", "LCX", "RCA")
                         else t("枝 {n}", n=nm.lstrip("#")),
                         a=info.get("mm", 0.0), k=info.get("done", 0),
                         n=info.get("queued", 0), s=info.get("s", 0.0))
            return t("準備中")

        try:
            panes = getattr(viewer, "pane", None) or {}
            anchor = ([panes[k].canvas for k in ("A", "B") if k in panes]
                      or viewer)
            with AutoTrackProgress(self, name=t("全自動抽出"),
                                   anchor=anchor) as pg:
                res = track_coronary_tree(
                    vol, dims, ostia,
                    epi=None if epi is None else epi[0],
                    epi_origin_mm=None if epi is None else epi[1],
                    apex=None if epi is None else epi[2],
                    axis_dir=None if epi is None else epi[3],
                    progress=lambda s: pg.update(
                        "autotree", 0, 0, name=stage_text(s)),
                    cancel=pg.cancelled)
        except Exception as exc:                         # noqa: BLE001
            traceback.print_exc()
            show_result(self, t("全自動抽出でエラーが発生しました: {e}",
                                e=f"{type(exc).__name__}: {exc}"), ok=False)
            return None
        try:                                 # RCA想定空間 follows this run
            viewer._autotree_ostia = [(r, np.asarray(p, float).tolist())
                                      for r, p in ostia]
            sp = getattr(res, "rca_space", None)
            if hasattr(viewer, "_rca_space_set"):
                viewer._rca_space_set(sp)
            lsp = getattr(res, "lca_space", None)
            if hasattr(viewer, "_lca_space_set"):
                viewer._lca_space_set(lsp)
            if (sp is not None and getattr(viewer, "_rca_space_show", False)
                    or lsp is not None
                    and getattr(viewer, "_lca_space_show", False)):
                viewer._guides_redraw()
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
        if res.stop == "cancel":
            show_result(self, t("全自動抽出を停止しました。"), ok=False)
            return None
        if res.stop == "no-seed":
            show_result(self, t("全自動抽出：起始部の近くに造影された内腔が"
                                "見つかりません。十字を起始部の内腔の中心に合わせて"
                                "やり直してください。"), ok=False)
            return None
        if not res.vessels:
            show_result(self, t("全自動抽出：冠動脈が見つかりませんでした。"),
                        ok=False)
            return None
        out = w.install_auto_tree(res.vessels, folder, series=series,
                                  src_dir=src_dir, replace=replace)
        self._autotree_save_log(folder, res, ostia)
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        if hasattr(viewer, "_ct_mode_auto"):
            try:
                viewer._ct_mode_auto("coronary")
            except Exception:                            # noqa: BLE001
                pass
        show_result(self, w.auto_tree_text(out) + "\n"
                    + t("（{s:.0f} 秒・保存先 {f}）", s=res.log.get("seconds", 0),
                        f=os.path.basename(folder)))
        return out

    def coronary_has_role(self, viewer, role: str) -> bool:
        """Is there a line with the role *role* (e.g. "LM") in the
        CoronaryTree vessel list of *viewer*'s CT? (Draw Point asks for the
        LM first, user 2026-12-12.)"""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "has_role_for_series"):
            return False
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        if not uid and hasattr(viewer, "_lv_series_meta"):
            uid = (viewer._lv_series_meta() or {}).get("series_uid", "") or ""
        return bool(uid) and bool(w.has_role_for_series(uid, role))

    def coronary_line_near(self, viewer, P, skip=None):
        """The CoronaryTree line of *viewer*'s CT nearest *P* (AutoTrack
        refuses a point on one, user 2026-12-15): (mm, name) or None.
        *skip* = the points of a line left out (端点の追加: the line being
        extended)."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "line_near_for_series"):
            return None
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        if not uid and hasattr(viewer, "_lv_series_meta"):
            uid = (viewer._lv_series_meta() or {}).get("series_uid", "") or ""
        return w.line_near_for_series(uid, P, skip=skip) if uid else None

    def coronary_connect_quiet(self, viewer) -> str:
        """The Coronary Tree's 接続 (3 mm) without a window — a ManualTrack
        line saved (user 2026-12-19). Its message ('' = no tree)."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "_connect"):
            return ""
        try:
            return w._connect(quiet=True) or ""
        finally:
            try:
                self.coronary_overlay_refresh()
            except Exception:                            # noqa: BLE001
                pass

    def coronary_lines_deleted(self, vids) -> None:
        """「元ファイルごと削除」 in the Coronary Tree of *vids* (user
        2026-12-30): the CT viewer editing one of them drops that line from
        the image at once (not left until Save…)."""
        for v in self._all_loaded_viewers():
            f = getattr(v, "_coro_lines_deleted", None)
            if callable(f):
                try:
                    f(set(vids))
                except Exception:                        # noqa: BLE001
                    traceback.print_exc()

    def coronary_reconnect_at(self, viewer, P) -> str:
        """端点の追加 at a line's first point (user 2026-12-19): the tree line
        starting at *P* lets go of its parent and is connected again (the
        Coronary Tree's 接続, 3 mm, no window). Its message."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "reconnect_line_at"):
            return ""
        try:
            return w.reconnect_line_at(P) or ""
        finally:
            try:
                self.coronary_overlay_refresh()
            except Exception:                            # noqa: BLE001
                pass

    def coronary_seed_trace(self, viewer, seeds, groups=None, series=None):
        """Draw Point (user 2026-12-11) on *viewer*: a centreline grown from
        each point both ways (core.coronary_seedtrace — in the order the
        points were set, stopping on the lines already there, at the
        aorta / a sudden widening, after two Auto-Tracks in a row add
        nothing, at the limits), the lines added to the tree unconnected
        (the user then sets the trunks and parents). The result dict, or
        None (stopped / failed: nothing registered, the points stay)."""
        import os
        from datetime import datetime

        from multi_dicomviewer.core.coronary_seedtrace import trace_from_seeds
        from multi_dicomviewer.ui.autotrack_progress import (
            AutoTrackProgress, show_result)
        vol = getattr(viewer, "_vol", None)
        dims = getattr(viewer, "_dims", None)
        if vol is None or dims is None or not seeds:
            return None
        # the folder first (it may ask): the progress window then comes at
        # once and stays moving to the end (user 2026-12-16)
        base = self._viewer_next_dir(viewer)
        if not base and hasattr(viewer, "_cpr_next_pick_dir"):
            base = viewer._cpr_next_pick_dir()
        if not base:
            return None
        folder = os.path.join(base, "DrawPoint_"
                              + datetime.now().strftime("%Y%m%d_%H%M%S"))
        n = len(seeds)
        panes = getattr(viewer, "pane", None) or {}
        anchor = ([panes[k].canvas for k in ("A", "B") if k in panes]
                  or viewer)
        try:
            with AutoTrackProgress(self, name=t("AutoTrack"),
                                   anchor=anchor, below_stop=True) as pg:
                pg.update("seed", 0, 0, name=t(
                    "AutoTrack：解析を開始しました（準備中…）"))
                prep = self._seed_trace_prep(viewer, seeds)
                if prep is None:
                    return None
                # (ser_meta = the DICOM series; *series* = the Draw Line/
                # Point series — the same name overwrote them, so no series
                # ever reached the calculation: user 2026-12-16, D9)
                w, ser_meta, src_dir, lines, line_names, ao, epi = prep

                def prog(i, _n, mm):             # (the worker thread)
                    pg.set_status(t(
                        "点 {k}/{n} から内腔中心線を延長中",
                        k=int(i) + 1, n=n) + (
                        "" if mm is None else f" {float(mm):.0f} mm"))
                from multi_dicomviewer.core.coronary_seedtrace import (
                    SeedTraceParams)
                cc = (bool(viewer._cc_on()) if hasattr(viewer, "_cc_on")
                      else True)                 # Center Correction (12-15)
                res = pg.run(lambda: trace_from_seeds(
                    vol, dims, seeds, ao_root=ao, lines=lines, epi=epi,
                    prm=SeedTraceParams(centre=cc), progress=prog,
                    cancel=pg.cancelled, groups=groups, series=series),
                    status=t("AutoTrack：内腔中心線を計算中"))
        except Exception as exc:                         # noqa: BLE001
            traceback.print_exc()
            show_result(self, t("AutoTrack でエラーが発生しました: {e}",
                                e=f"{type(exc).__name__}: {exc}"), ok=False)
            return None
        return self._seed_trace_finish(viewer, res, seeds, groups, w, ao,
                                       line_names, folder, ser_meta, src_dir,
                                       run_series=series)

    def _seed_trace_prep(self, viewer, seeds):
        """coronary_seed_trace's preparation (inside its progress window):
        (tree window, series, src_dir, lines, their names, AoRoute, epi) or
        None."""
        import numpy as np
        dims = getattr(viewer, "_dims", None)
        w = self._open_coronary_tree()
        if w is None:
            return None
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        series = (viewer._lv_series_meta()
                  if hasattr(viewer, "_lv_series_meta") else {}) or {}
        src_dir = (viewer._lv_series_dir()
                   if hasattr(viewer, "_lv_series_dir") else "") or ""
        u = w.uid_for_series(uid) if (uid and hasattr(w, "uid_for_series")) \
            else ""
        w._use_uid(u or series.get("series_uid", "") or uid,
                   ct_dir=src_dir, series=series)
        lines = [P for P, _a, _b in w._stop_lines_of(w._tree)]
        # their names, in the same order (_stop_lines_of: ≥ 2 points)
        line_names = [str(v.name or vid) for vid, v in w._tree.vessels.items()
                      if np.asarray(v.points, float).ndim == 2
                      and len(np.asarray(v.points, float)) >= 2]
        if len(line_names) != len(lines):
            line_names = [""] * len(lines)
        ao = viewer._coro_ao_root() if hasattr(viewer, "_coro_ao_root") \
            else None
        epi = None
        try:
            e = self._autotree_epi(viewer)
            if e is not None:
                epi = (e[0], e[1], e[2], e[3], dims)
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
        if hasattr(viewer, "_coro_lm_register"):
            viewer._coro_lm_register()           # LMend / Graft
        return w, series, src_dir, lines, line_names, ao, epi

    def _seed_trace_finish(self, viewer, res, seeds, groups, w, ao,
                           line_names, folder, series, src_dir,
                           run_series=None):
        """coronary_seed_trace after the calculation: the lines registered
        and the result told. No line: 「OK」, and 「Make Line」 when the
        points can make one (user 2026-12-17: a Draw Line series, or a
        group's ≥ 2 points) — the CPR line then set from the points as
        they are (core.coronary_seedtrace.forced_lines)."""
        from multi_dicomviewer.core.coronary_seedtrace import forced_sets
        from multi_dicomviewer.ui.autotrack_progress import show_result
        if res.stop == "cancel":
            show_result(self, t("AutoTrack を停止しました（線は登録していません。"
                                "点はそのまま残っています）。"), ok=False)
            return None
        rec = self._drawpoint_log_rec(res, seeds, groups, w, ao, line_names)
        if not res.lines:
            # (user 2026-12-15) logged too, and each point's reason told
            self._drawpoint_log_write(folder, rec)
            txt = t("AutoTrack：線を作れませんでした。")
            why = self._drawpoint_skip_text(res, line_names)
            if why:
                txt += "\n" + why
            if not forced_sets(len(seeds), groups, run_series):
                show_result(self, txt, ok=False)
                return None
            txt += "\n\n" + t(
                "「Make Line」：点をそのまま通る CPR 線を設定します（各点は"
                "半径 0.5 mm・スラブの奥行きの中で最も明るい所に置きます）。")
            if not show_result(self, txt, ok=False, extra=t("Make Line")):
                return None
            return self._seed_make_lines(viewer, seeds, groups, run_series,
                                         w, ao, folder, series, src_dir,
                                         rec)
        return self._seed_lines_install(viewer, res, w, folder, series,
                                        src_dir, groups, rec, line_names)

    def _seed_make_lines(self, viewer, seeds, groups, run_series, w, ao,
                         folder, series, src_dir, rec):
        """「Make Line」 (user 2026-12-17): the lines through the points as
        they are, registered as a Draw Point run's would be."""
        from multi_dicomviewer.core.coronary_seedtrace import (
            SeedTraceResult, forced_lines)
        from multi_dicomviewer.ui.autotrack_progress import show_result
        try:
            lines = forced_lines(getattr(viewer, "_vol", None),
                                 getattr(viewer, "_dims", None), seeds,
                                 groups=groups, series=run_series,
                                 ao_root=ao)
        except Exception as exc:                         # noqa: BLE001
            traceback.print_exc()
            show_result(self, t("AutoTrack でエラーが発生しました: {e}",
                                e=f"{type(exc).__name__}: {exc}"), ok=False)
            return None
        if not lines:
            show_result(self, t("Make Line：線を作れませんでした（2 点以上"
                                "必要です）。"), ok=False)
            return None
        rec = dict(rec)
        rec["forced"] = [{"seeds": [int(s) for s in ln.seeds],
                          "group": w.seed_line_group(ln, groups),
                          "pts_mm": [[round(float(c), 2) for c in q]
                                     for q in ln.ctrl]} for ln in lines]
        res = SeedTraceResult(lines=lines)
        return self._seed_lines_install(viewer, res, w, folder, series,
                                        src_dir, groups, rec, [],
                                        forced=True)

    def _seed_lines_install(self, viewer, res, w, folder, series, src_dir,
                            groups, rec, line_names, forced=False):
        """The run's lines into the tree (and 接続), the log written, the
        result told."""
        from multi_dicomviewer.ui.autotrack_progress import show_result
        lm_end = None
        try:
            if hasattr(viewer, "_coro_lm_get"):
                lm_end = viewer._coro_lm_get()["ostia"].get("LM")
        except Exception:                                # noqa: BLE001
            lm_end = None
        out = w.install_seed_lines(res.lines, folder, series=series,
                                   src_dir=src_dir, groups=groups,
                                   lm_end=lm_end)
        self._drawpoint_log_write(folder, rec)
        # … and 接続 at once (user 2026-12-16), told with the result
        txt_conn = ""
        try:
            txt_conn = w._connect(quiet=True) or ""
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
        txt_skip = self._drawpoint_skip_text(res, line_names)
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        try:
            w.show()
            w.raise_()
        except Exception:                                # noqa: BLE001
            pass
        txt = w.seed_lines_text(out, skipped=len(res.skipped))
        if forced:
            txt = t("Make Line：") + txt
        if txt_conn:
            txt += "\n" + t("接続：") + txt_conn
        if txt_skip:
            txt += "\n" + txt_skip
        if res.stop == "time":
            txt += "\n" + t("（時間の上限に達したため、残りの点は計算していません）")
        show_result(self, txt)
        return out

    @staticmethod
    def _drawpoint_log_rec(res, seeds, groups, w, ao, line_names) -> dict:
        """drawpoint_log.json's record (no patient data)."""
        import numpy as np

        def r3(p):
            return [round(float(c), 2) for c in np.asarray(p, float)]
        return {"format": "MDV-DrawPoint-log", "stop": res.stop,
                "order": res.order,
                "seeds_mm": [r3(p) for p in seeds],
                # each point after its Center Correction (12-14)
                "seeds_centred_mm": [r3(p) for p in res.centred],
                "skipped": [[int(i), r] for i, r in res.skipped],
                "groups": [g or "" for g in (groups or [])],
                # the AoRoute点 and the lines already there (12-15)
                "ao_root_mm": None if ao is None else r3(ao),
                "existing_lines": list(line_names),
                "lines": [{"seeds": [int(s) for s in ln.seeds],
                           # all its points of one group, else なし
                           "group": w.seed_line_group(ln, groups),
                           "stops": list(ln.stops),
                           "pts": int(len(ln.ctrl))} for ln in res.lines],
                "log": res.log}

    @staticmethod
    def _drawpoint_log_write(folder, rec) -> None:
        """drawpoint_log.json into *folder* (made when missing: a run
        without a line is logged too, user 2026-12-15)."""
        import json
        import os
        try:
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "drawpoint_log.json"), "w",
                      encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1,
                          default=lambda o: o.tolist() if hasattr(o, "tolist")
                          else str(o))
        except Exception:                                # noqa: BLE001
            traceback.print_exc()

    @staticmethod
    def _drawpoint_skip_text(res, line_names) -> str:
        """Each point not traced, and why (user 2026-12-15)."""
        info = {e["seed"]: e for e in res.log
                if isinstance(e, dict) and e.get("skipped")}
        out = []
        for i, why in res.skipped:
            e = info.get(i, {})
            k = int(i) + 1
            if why == "on-line":
                j = e.get("line")
                nm = (line_names[j] if isinstance(j, int)
                      and 0 <= j < len(line_names) and line_names[j]
                      else t("今回の線"))
                out.append(t("点 {k}：既存の線「{n}」から {d} mm（{lim} mm 以内の"
                             "点は既存の線の上とみなし、計算しません）",
                             k=k, n=nm, d=e.get("dist_mm", "?"),
                             lim=e.get("limit_mm", 2.5)))
            elif why == "in-line":
                j = e.get("line")
                nm = (line_names[j] if isinstance(j, int)
                      and 0 <= j < len(line_names) and line_names[j]
                      else t("今回の線"))
                out.append(t("点 {k}：既存の線「{n}」の内腔の中です（{d} mm）。"
                             "枝を描く場合は、その線の外の枝の上に点を置いて"
                             "ください", k=k, n=nm, d=e.get("dist_mm", "?")))
            elif why == "no-lumen":
                out.append(t("点 {k}：内腔が見つかりません（{hu} HU）", k=k,
                             hu=e.get("hu", "?")))
            elif why == "short":
                st = " / ".join(str(s) for s in e.get("stops") or [])
                out.append(t("点 {k}：どちらの方向にも伸びませんでした（{s}）",
                             k=k, s=st))
        return "\n".join(out)

    def coronary_lm_trace(self, viewer, lm_end):
        """The LMend set (user 2026-12-15): the LM traced from it toward the
        AoRoute点 (core.coronary_seedtrace.trace_lm — stops at the aorta,
        then on to the ostium) and registered in the tree as the role
        「LM」 (CoronaryTreeWindow.install_lm_line). The result dict, or
        None (no line: a note says to draw it with Draw Line; the LMend
        stays). Every attempt — made or not, and why — is appended to
        LM_log.json in the CPR folder (user 2026-12-18: a failed LM on Mac
        left no trace)."""
        import numpy as np

        from multi_dicomviewer.core.coronary_seedtrace import trace_lm
        from multi_dicomviewer.ui.autotrack_progress import (
            AutoTrackProgress, show_result)
        vol = getattr(viewer, "_vol", None)
        dims = getattr(viewer, "_dims", None)
        ao = viewer._coro_ao_root() if hasattr(viewer, "_coro_ao_root") \
            else None

        rec = self._lm_log_rec(lm_end, ao)

        def why(reason, code, folder=None):      # never silent (12-17, Mac)
            rec.update(result=code)
            self._lm_log_write(folder if folder is not None
                               else self._viewer_next_dir(viewer), rec)
            show_result(self, t("LM を自動で作れませんでした（{r}）。LMend は"
                                "そのままです。", r=reason), ok=False)
            return None
        if vol is None or dims is None or lm_end is None:
            return why(t("CT の画像がありません"), "no-ct")
        if ao is None:
            return why(t("AoRoute点がありません"), "no-aoroute")
        w = self._open_coronary_tree()
        if w is None:
            return why(t("Coronary Tree を開けませんでした"), "no-tree")
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        series = (viewer._lv_series_meta()
                  if hasattr(viewer, "_lv_series_meta") else {}) or {}
        src_dir = (viewer._lv_series_dir()
                   if hasattr(viewer, "_lv_series_dir") else "") or ""
        u = w.uid_for_series(uid) if (uid and hasattr(w, "uid_for_series")) \
            else ""
        w._use_uid(u or series.get("series_uid", "") or uid,
                   ct_dir=src_dir, series=series)
        base = self._viewer_next_dir(viewer)
        if not base and hasattr(viewer, "_cpr_next_pick_dir"):
            base = viewer._cpr_next_pick_dir()
        if not base:
            return why(t("CPR線の保存先フォルダが選ばれていません"),
                       "no-folder", "")
        if hasattr(viewer, "_coro_lm_register"):
            viewer._coro_lm_register()           # the LMend for the tracer
        try:
            panes = getattr(viewer, "pane", None) or {}
            anchor = ([panes[k].canvas for k in ("A", "B") if k in panes]
                      or viewer)
            from multi_dicomviewer.core.coronary_seedtrace import (
                SeedTraceParams)
            cc = (bool(viewer._cc_on()) if hasattr(viewer, "_cc_on")
                  else True)                     # Center Correction (12-16)
            rec["centre"] = cc
            with AutoTrackProgress(self, name=t("LM"), anchor=anchor) as pg:
                res = trace_lm(vol, dims, np.asarray(lm_end, float),
                               np.asarray(ao, float),
                               prm=SeedTraceParams(centre=cc),
                               cancel=pg.cancelled)
        except Exception as exc:                         # noqa: BLE001
            traceback.print_exc()
            rec.update(result="error", error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc()[-4000:])
            self._lm_log_write(base, rec)
            show_result(self, t("LM の自動作成でエラーが発生しました: {e}",
                                e=f"{type(exc).__name__}: {exc}"), ok=False)
            return None
        rec.update(stop=res.stop, trace=res.log)
        if res.ctrl is None:
            rec["result"] = "no-line"
            self._lm_log_write(base, rec)
            show_result(self, t("LM を自動で作れませんでした（LMend から大動脈"
                                "まで内腔を追えませんでした）。LM は ManualTrack で"
                                "引いてください（LMend はそのままです）。"),
                        ok=False)
            return None
        L = float(np.sum(np.linalg.norm(np.diff(res.ctrl, axis=0), axis=1)))
        rec.update(ctrl_mm=[[round(float(c), 2) for c in q]
                            for q in res.ctrl], mm=round(L, 1))
        try:
            out = w.install_lm_line(res.ctrl, base, series=series,
                                    src_dir=src_dir)
        except Exception as exc:                         # noqa: BLE001
            rec.update(result="error", error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc()[-4000:])
            self._lm_log_write(base, rec)
            raise
        rec.update(result="ok", file=os.path.basename(
            str(out.get("path") or "")), demoted=len(out.get("demoted") or []))
        self._lm_log_write(base, rec)
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        msg = t("LM を作成し、役割「LM」で登録しました（{mm:.1f} mm）。",
                mm=L)
        if out.get("demoted"):
            msg += " " + t("以前の LM 線は役割を「枝」に戻しました（不要なら"
                           "削除してください）。")
        if res.stop != "aorta":
            msg += " " + t("大動脈の手前で止まりました。LM の近位を確認して"
                           "ください。")
        try:
            viewer._cpr_autotrack_hint(msg)
        except Exception:                                # noqa: BLE001
            pass
        try:
            self.statusBar().showMessage(msg, 8000)
        except Exception:                                # noqa: BLE001
            pass
        return out

    LM_LOG_NAME = "LM_log.json"
    LM_LOG_MAX = 30                              # attempts kept

    @staticmethod
    def _lm_log_rec(lm_end, ao) -> dict:
        """One LM attempt's record (no patient data)."""
        from datetime import datetime

        from multi_dicomviewer import __version__

        def r3(p):
            if p is None:
                return None
            try:
                return [round(float(c), 2) for c in p]
            except Exception:                            # noqa: BLE001
                return None
        return {"saved": datetime.now().isoformat(timespec="seconds"),
                "app": __version__, "platform": sys.platform,
                "lm_end_mm": r3(lm_end), "ao_root_mm": r3(ao),
                "result": ""}

    @classmethod
    def _lm_log_write(cls, folder, rec) -> str:
        """*rec* appended to LM_log.json in *folder* ("" → not written;
        the last LM_LOG_MAX attempts kept). Returns its path or ""."""
        import json
        if not folder:
            return ""
        p = os.path.join(folder, cls.LM_LOG_NAME)
        try:
            os.makedirs(folder, exist_ok=True)
            d = {}
            if os.path.isfile(p):
                try:
                    with open(p, encoding="utf-8") as f:
                        d = json.load(f)
                except (OSError, ValueError):
                    d = {}
            runs = list(d.get("runs") or []) if isinstance(d, dict) else []
            runs.append(rec)
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"format": "MDV-LM-log", "version": 1,
                           "runs": runs[-cls.LM_LOG_MAX:]}, f,
                          ensure_ascii=False, indent=1,
                          default=lambda o: o.tolist()
                          if hasattr(o, "tolist") else str(o))
            return p
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
            return ""

    def coronary_batch_extend(self, viewer, mode: str = "one"):
        """「自動延長」 (mode "one", the button under the images) / 「一括自動延長」
        (mode "all", the CoronaryTree tab) on *viewer* (user 2026-12-03,
        6.1.0). "one": the line selected / being edited — saved first when
        open — traced on from its START (toward the Ao 基部点: it stops on
        another line, a sudden widening or the aorta, no question), then
        from its END; the result shown (the distal stop, the point limit
        warned) and the line opened at its end. "all": every 状況 × line in
        turn with no question / warning, each 状況 △; one summary at the
        end. The Ao 基部点 is asked for first when not set — set, it goes on
        by itself."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "batch_extend"):
            return None
        from multi_dicomviewer.ui.autotrack_progress import (
            AutoTrackProgress, show_result)
        name = t("自動延長") if mode == "one" else t("一括自動延長")
        try:
            pane = self._pane_of_viewer(viewer)
            uid = (pane.shown_series_uid() or "") if pane is not None else ""
            u = w.uid_for_series(uid) if (uid and hasattr(
                w, "uid_for_series")) else ""
            if u:
                w._use_uid(u)
        except Exception:                                # noqa: BLE001
            pass
        ev = getattr(viewer, "_coro_edit_vid", "") or ""
        if mode == "one":
            vid1 = ev or (w.selected_vid() if hasattr(w, "selected_vid")
                          else "") or ""
            if not vid1 or vid1 not in w._tree.vessels:
                show_result(self, t("自動延長：対象の CPR 線を選択してください"
                                    "（血管リストで選択、または編集中の線）。"),
                            ok=False)
                return None
            only = [vid1]
        else:
            if ev:
                show_result(self, t("一括自動延長：線の編集中です。編集を終了して"
                                    "（SaveNext / Save&Exit）から押してください。"),
                            ok=False)
                return None
            only = list(w.batch_targets_to_tree())
            if not only:
                show_result(self, t("一括自動延長：状況が × の CPR 線が"
                                    "ありません。"), ok=False)
                return None
            vid1 = ""
        # the Ao 基部点 first (user 2026-12-03): asked for, then this goes on
        if hasattr(viewer, "_coro_ao_root") and viewer._coro_ao_root() is None:
            if hasattr(viewer, "_coro_ao_require") \
                    and not viewer._coro_ao_require():
                if getattr(viewer, "_coro_ao_pick", False):
                    viewer._coro_ao_then = (
                        lambda _v=viewer, _m=mode:
                        self.coronary_batch_extend(_v, _m))
                    try:
                        self.statusBar().showMessage(t(
                            "まず AoRoute点を設定してください（センターライン"
                            "交点を大動脈基部に合わせて、赤い「AoRoute」を"
                            "押します）。設定すると{n}を続けます。", n=name),
                            60000)
                    except Exception:                    # noqa: BLE001
                        pass
                return None
        ao = viewer._coro_ao_root() if hasattr(viewer, "_coro_ao_root") \
            else None
        if mode == "one" and ev:
            # the line open: its edits saved first (its file = what is
            # extended), its short-axis closed meanwhile
            try:
                if getattr(viewer, "_cpr", None) is not None \
                        and viewer._cpr_can_save():
                    viewer._cpr_register_to_tree(rearm=False)
                if getattr(viewer, "_cpr", None) is not None:
                    viewer._exit_cpr(keep_view=True)
                if hasattr(viewer, "_coro_edit_end"):
                    viewer._coro_edit_end()
            except Exception:                            # noqa: BLE001
                traceback.print_exc()
        plans = w.batch_plans() if hasattr(w, "batch_plans") else []
        plans = [p for p in plans if p[1] in only]
        try:
            panes = getattr(viewer, "pane", None) or {}
            anchor = ([panes[k].canvas for k in ("A", "B") if k in panes]
                      or viewer)
            def _at_end(vid_, _w=w, _v=viewer):
                vs = _w._tree.vessels.get(vid_)
                if vs is not None and vs.n >= 1 \
                        and hasattr(_v, "_coro_show_point"):
                    _v._coro_show_point(vs.points[-1])   # its distal end

            with AutoTrackProgress(self, name=name, anchor=anchor) as pg:
                out = w.batch_extend(getattr(viewer, "_vol", None),
                                     getattr(viewer, "_dims", None),
                                     cancel=pg.cancelled,
                                     progress=pg.update, only=only,
                                     mode=mode, ao_root=ao,
                                     on_line=_at_end)
        except Exception as exc:                         # noqa: BLE001
            traceback.print_exc()
            show_result(self, t("Auto-Track でエラーが発生しました: {e}",
                                e=f"{type(exc).__name__}: {exc}"), ok=False)
            return None
        if hasattr(viewer, "_cpr_retire_stale_copies"):
            for path in (out.get("changed") or {}).values():
                if path:
                    try:
                        viewer._cpr_retire_stale_copies(path)
                    except Exception:                    # noqa: BLE001
                        pass
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        from multi_dicomviewer.ui.coronary_tree_window import (
            CoronaryTreeWindow)
        txt = CoronaryTreeWindow.batch_extend_text(out)
        sb = self.statusBar() if hasattr(self, "statusBar") else None
        if sb is not None:
            sb.showMessage(txt.split("\n")[0], 15000)
        done = out.get("done") or []
        show_result(self, txt, ok=bool(done) and not out.get("cancelled"))
        if plans and hasattr(viewer, "_cpr_plans_done"):
            viewer._cpr_plans_done(out)          # session lines: not pending
        if mode == "one" and not out.get("cancelled"):
            self._batch_open_at_end(viewer, w, vid1)
            try:
                w.select_row(vid1)               # it stays the one selected
            except Exception:                            # noqa: BLE001
                pass
        return out

    def _batch_open_at_end(self, viewer, w, vid) -> None:
        """After 自動延長 of one line (user 2026-12-01): that line opened
        with 編集, its short-axis at the end of the extension — to check /
        fix it before the next."""
        try:
            if vid not in w._tree.vessels:
                return
            if getattr(viewer, "_cpr", None) is not None:
                viewer._exit_cpr(keep_view=True)
            if hasattr(viewer, "_coro_edit_end"):
                viewer._coro_edit_end()
            if getattr(viewer, "_coronary_mpr_pending", False) \
                    and hasattr(viewer, "_coronary_draw"):
                viewer._coronary_draw()          # Draw off: the line is open
            self.coronary_resume_edit(vid)
            c = getattr(viewer, "_cpr", None)
            if c is not None:
                c["idx"] = int(c["cl"].n) - 1
                viewer._cpr_sync_bar()
                viewer._refresh()
        except Exception:                                # noqa: BLE001
            traceback.print_exc()

    @staticmethod
    def _cpr_open_file(viewer) -> str:
        """The .cpr.json of the line open in *viewer*'s short-axis ("")."""
        try:
            if getattr(viewer, "_cpr", None) is None:
                return ""
            m = viewer._cpr_source_measure()
            p = (m or {}).get("_cpr_saved") or (m or {}).get("_cpr_file") \
                or getattr(viewer, "_cpr_last_path", "") or ""
            return p if isinstance(p, str) else ""
        except Exception:                                # noqa: BLE001
            return ""

    def _batch_save_next(self, viewer, out, open_file: str) -> None:
        """After 自動延長: SaveNext at once (user 2026-11-30) — the line open
        in the short-axis saved + registered and Draw armed for the next.
        A line 自動延長 itself just rewrote is NOT saved over (its open copy
        is from before the extension): its short-axis is only left and Draw
        armed."""
        if viewer is None or not hasattr(viewer, "_cpr_can_save"):
            return
        try:
            if not viewer._cpr_can_save():
                return
            changed = {os.path.normcase(os.path.abspath(p))
                       for p in (out.get("changed") or {}).values() if p}
            ev = getattr(viewer, "_coro_edit_vid", "") or ""
            stale = bool(open_file and os.path.normcase(os.path.abspath(
                open_file)) in changed) or (ev and ev in (
                    out.get("changed") or {}))
            if stale:
                if getattr(viewer, "_cpr", None) is not None:
                    viewer._exit_cpr(keep_view=True)
                if hasattr(viewer, "_coro_edit_end"):
                    viewer._coro_edit_end()
                if not getattr(viewer, "_coronary_mpr_pending", False) \
                        and hasattr(viewer, "_coronary_draw"):
                    viewer._coronary_draw()
            else:
                viewer._cpr_register_to_tree()     # = the SaveNext button
        except Exception:                                # noqa: BLE001
            traceback.print_exc()

    def coronary_recentre(self, viewer):
        """「中心点補正」 on *viewer* (user 2026-11-30): every CPR line of its
        CT's tree with FinTrace × (LM / LAD / LCX / RCA and the branches)
        moved onto its lumen centre (CoronaryTreeWindow.recentre_lines);
        the result in one dialog."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "recentre_lines"):
            return None
        from multi_dicomviewer.ui.autotrack_progress import (
            AutoTrackProgress, show_result)
        try:
            pane = self._pane_of_viewer(viewer)
            uid = (pane.shown_series_uid() or "") if pane is not None else ""
            u = w.uid_for_series(uid) if (uid and hasattr(
                w, "uid_for_series")) else ""
            if u:
                w._use_uid(u)
        except Exception:                                # noqa: BLE001
            pass
        if not w.recentre_targets():
            show_result(self, t("中心点補正：状況が × の CPR 線が"
                                "ありません。"), ok=False)
            return None
        try:
            panes = getattr(viewer, "pane", None) or {}
            anchor = ([panes[k].canvas for k in ("A", "B") if k in panes]
                      or viewer)
            # each line's short-axis shown in turn with what every point
            # looks at (user 2026-11-30, as Auto-Track)
            look = bool(hasattr(viewer, "_cpr_look_begin")
                        and viewer._cpr_look_begin())
            try:
                with AutoTrackProgress(self, name=t("中心点補正"),
                                       anchor=anchor) as pg:
                    out = w.recentre_lines(
                        getattr(viewer, "_vol", None),
                        getattr(viewer, "_dims", None),
                        cancel=pg.cancelled, progress=pg.update,
                        on_look=viewer._cpr_look_show if look else None)
            finally:
                if look:
                    viewer._cpr_look_end()
        except Exception as exc:                         # noqa: BLE001
            traceback.print_exc()
            show_result(self, t("中心点補正でエラーが発生しました: {e}",
                                e=f"{type(exc).__name__}: {exc}"), ok=False)
            return None
        if hasattr(viewer, "_cpr_retire_stale_copies"):
            for path in (out.get("changed") or {}).values():
                if path:
                    try:
                        viewer._cpr_retire_stale_copies(path)
                    except Exception:                    # noqa: BLE001
                        pass
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        from multi_dicomviewer.ui.coronary_tree_window import (
            CoronaryTreeWindow)
        txt = CoronaryTreeWindow.recentre_text(out)
        sb = self.statusBar() if hasattr(self, "statusBar") else None
        if sb is not None:
            sb.showMessage(txt.split("\n")[0], 15000)
        show_result(self, txt, ok=not out.get("failed")
                    and not out.get("cancelled"))
        # 範囲 lines drawn here: the session copies no longer wait
        if hasattr(viewer, "_cpr_plans_done"):
            try:
                viewer._cpr_plans_done(out)
            except Exception:                            # noqa: BLE001
                traceback.print_exc()
        return out

    def coronary_add_auto_branches(self, viewer, path: str, segments) -> list:
        """The CPR line saved to *path* got branches from 自動追跡 → add each
        as its own tree line hung on it."""
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "add_auto_branches") or not path:
            return []
        key = os.path.normcase(os.path.abspath(path))
        vid = None
        for b in getattr(w, "_by_uid", {}).values():
            for v_, pp in (b.get("paths") or {}).items():
                if pp and os.path.normcase(os.path.abspath(pp)) == key \
                        and v_ in b["tree"].vessels:
                    vid = v_
        if vid is None:
            return []
        made = w.add_auto_branches(vid, segments,
                                   folder=self._viewer_next_dir(viewer))
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        return made

    def coronary_auto_extend_report(self, viewer, out, name: str = "",
                                    w=None) -> None:
        """Result line of 自動追跡 (Coronary Tree hint + status bar)."""
        w = w or getattr(self, "_corotree_win", None)
        # the dialog is shown even without the Coronary Tree dock open
        from multi_dicomviewer.ui.coronary_tree_window import (
            CoronaryTreeWindow)
        txt = CoronaryTreeWindow.auto_extend_text(name or t("CPR線"), out)
        if w is not None:
            try:
                w._hint.setText(txt)
            except Exception:                            # noqa: BLE001
                pass
        sb = self.statusBar() if hasattr(self, "statusBar") else None
        if sb is not None:
            sb.showMessage(txt.replace("\n", " "), 15000)
        from multi_dicomviewer.ui.autotrack_progress import show_result
        out["chosen"] = show_result(
            self, txt, ok=(not out.get("lost") and out["stop"] != "fork"
                           and bool(out["trunk_mm"] or out["branches"])),
            extra=list(out.get("extras") or []),
            # a fork: the panes stay usable (rotate to compare the numbered
            # candidates) while the choice waits
            modeless=bool(out.get("fork")))

    def _ct_leave_to_standard(self, viewer, kinds) -> None:
        """Before *kinds* stop being loaded on *viewer*: leave a mode that
        shows them (Territory always; CoronaryTree for the tree; LV for the
        FullLv) for 標準 (Simple View)."""
        try:
            cur = viewer._ct_current_mode()
        except Exception:                                # noqa: BLE001
            return
        if cur == "territory":
            viewer._ct_territory_leave()
            viewer._ct_switch_inplace("standard", auto=True)
        elif (cur == "coronary" and "tree" in kinds) or (
                cur == "lv" and "full" in kinds):
            viewer._ct_switch_inplace("standard", auto=True)

    def ct_unload_file(self, viewer, kind: str) -> bool:
        """⊗ Unload in the Loaded Files readout (user 2026-11-17): *kind* =
        "full" / "tree" / "terr". The data is KEPT but no longer counts as
        loaded and nothing of it is shown (the Territory goes with its
        corotree / FullLv); the name stays greyed with a ↻ button that loads
        it again at once (ct_reload_file). Loading another file of that kind
        replaces the data. Nothing is lost → no question."""
        if kind not in ("full", "tree", "terr"):
            return False
        self._ct_leave_to_standard(viewer, {kind})
        w = getattr(self, "_corotree_win", None)
        if w is not None and hasattr(w, "set_territory_color"):
            try:
                w.set_territory_color(False)             # the Territory goes too
            except Exception:                            # noqa: BLE001
                pass
        if kind == "full" and hasattr(viewer, "_ct_lv_unload"):
            viewer._ct_lv_unload()
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        if w is not None and uid and hasattr(w, "unload_for_series"):
            w.unload_for_series(uid, kind)
        if kind == "terr" and hasattr(viewer, "set_territory_source_names"):
            try:
                viewer.set_territory_source_names("", "")
            except Exception:                            # noqa: BLE001
                pass
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        return True

    def ct_reload_file(self, viewer, kind: str) -> bool:
        """↻ next to an Unloaded (greyed) file: load it again — the data was
        kept, so it is shown at once — and enter its mode (corotree →
        CoronaryTree, FullLv → LV, territory → Territory, which brings its
        corotree + FullLv back too)."""
        if kind not in ("full", "tree", "terr"):
            return False
        w = getattr(self, "_corotree_win", None)
        pane = self._pane_of_viewer(viewer)
        uid = (pane.shown_series_uid() or "") if pane is not None else ""
        if w is not None and uid and hasattr(w, "reload_for_series"):
            w.reload_for_series(uid, kind)
        if kind in ("full", "terr"):
            viewer._ct_lv_unloaded = False
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()
        key = {"full": "lv", "tree": "coronary", "terr": "territory"}[kind]
        try:
            if viewer._ct_current_mode() == key and key == "coronary":
                self.ct_tree_show(viewer, True, raise_tab=True)
            elif viewer._ct_current_mode() == key and key == "lv":
                viewer._ct_show_lv(True)
            else:
                viewer._ct_mode_clicked(key)
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
        self.refresh_ct_mode_bars()
        return True

    def corotree_dock_shown_changed(self) -> None:
        """The CoronaryTree tab was closed (×) or opened again. Closed: its
        tree / Territory are not loaded → leave CoronaryTree / Territory on
        every CT and draw nothing of them; opened: drawn again."""
        w0 = getattr(self, "_corotree_win", None)
        if w0 is not None and not w0.isHidden():
            # shown again by any route: a later × on it is a real close
            self._info_tabs_collapsed = False
        hidden = self._corotree_dock_hidden()
        if getattr(self, "_corotree_dock_was_hidden", None) is hidden:
            return
        self._corotree_dock_was_hidden = hidden
        if hidden:
            w = getattr(self, "_corotree_win", None)
            for p in self._panes:
                try:
                    viewers = list(p.all_viewers())
                except Exception:                        # noqa: BLE001
                    viewers = []
                for v in viewers:
                    if hasattr(v, "_ct_current_mode"):
                        try:
                            self._ct_leave_to_standard(v, {"tree", "terr"})
                        except Exception:                # noqa: BLE001
                            import traceback
                            traceback.print_exc()
            if (w is not None and getattr(w, "_territory_on", False)
                    and hasattr(w, "set_territory_color")):
                try:
                    w.set_territory_color(False)
                except Exception:                        # noqa: BLE001
                    pass
        self.coronary_overlay_refresh()
        self.refresh_ct_mode_bars()

    def refresh_ct_mode_bars(self) -> None:
        """Re-sync every CT pane's mode buttons + file readout (after a FullLv /
        corotree load, a tree edit, or a CT becoming shown)."""
        for p in self._panes:
            try:
                for v in p.all_viewers():
                    if hasattr(v, "refresh_ct_mode_bar"):
                        v.refresh_ct_mode_bar()
            except Exception:                            # noqa: BLE001
                pass
        self.analysis_panel_refresh()

    def analysis_panel_refresh(self) -> None:
        """Re-read the LV/Coronary/Territory tab (the active pane's CT)."""
        ap = getattr(self, "_analysis_panel", None)
        if ap is not None:
            try:
                ap.refresh()
            except Exception:                            # noqa: BLE001
                pass

    def ct_set_mode(self, mode: str, viewer) -> None:
        """A CT viewer's mode button was clicked. Make its pane / CT the active
        one (the switches act on the active pane + the dock's active bundle), then
        run the switch. Every switch re-opens the CT through the same path a file
        drop uses, so the result matches a fresh drop."""
        pane = self._pane_of_viewer(viewer)
        if pane is None:
            return
        self._set_active_pane(pane)
        uid = pane.shown_series_uid() or ""
        w = getattr(self, "_corotree_win", None)
        if w is not None and uid:
            u = w.uid_for_series(uid) if hasattr(w, "uid_for_series") else ""
            if u and hasattr(w, "_use_uid"):
                try:
                    w._use_uid(u)                        # this CT's bundle → active
                except Exception:                        # noqa: BLE001
                    pass
        state = self.ct_mode_state(viewer)
        if mode == "lv" and state["full"]:
            self.territory_to_lv_mode()
        elif mode == "coronary" and state["tree"]:
            self.territory_to_coronary_mode()
        elif mode == "territory" and state["full"] and state["tree"]:
            self._ct_mode_to_territory()
        elif mode == "standard":
            self._ct_mode_to_standard(pane, uid)

    def _ct_mode_to_territory(self) -> None:
        """「Territoryモード」: both files are loaded → advance to the Territory (VR)
        review exactly as dropping the pair does — re-run the corotree drop path
        (it recovers this CT's FullLv and, with both present, applies it)."""
        import os
        w = getattr(self, "_corotree_win", None)
        path = (getattr(w, "_last_path", "") or "") if w is not None else ""
        if path and os.path.isfile(path):
            self._open_coronary_tree_file(path, to_territory=True)
            return
        # The corotree file vanished from disk: apply the docked pair in place.
        uid = w.active_uid() if (w is not None and hasattr(w, "active_uid")) else ""
        full = getattr(w, "_full_lv_data", None) if w is not None else None
        if uid and full:
            if hasattr(w, "_set_overlay"):
                w._set_overlay(True)
            self._poll_full_lv_apply(uid, full, 0)

    def _ct_mode_to_standard(self, pane, uid: str) -> None:
        """「標準モード」: show the CT plain — no LV / coronary / territory overlay —
        by re-opening it FRESH (the same dispose + re-open the other switches use,
        so no VR / LV state lingers). The loaded FullLv / corotree stay docked, so
        LV / CoronaryTree / Territory remain one click away."""
        from PyQt6.QtCore import QTimer
        if not uid:
            return
        w = getattr(self, "_corotree_win", None)
        if w is not None:
            # Overlay + 領域色 OFF so the re-opened CT doesn't get them pushed back.
            for fn, arg in (("_set_overlay", False), ("set_territory_color", False)):
                if hasattr(w, fn):
                    try:
                        getattr(w, fn)(arg)
                    except Exception:                    # noqa: BLE001
                        pass
        # Same UID-independent VR-resume block as LVモード / CoronaryTreeモード, so
        # the fresh CT can't bounce back into the Territory review.
        self._territory_mode_switching = True
        QTimer.singleShot(
            20000, lambda: setattr(self, "_territory_mode_switching", False))
        try:
            self._free_pane_ct_for_reload(pane)
        except Exception:                                # noqa: BLE001
            pass
        # Defer the re-open one loop pass so the freed viewer's GL context goes
        # first (re-decoding while it lives exhausts the GPU → black pane).
        QTimer.singleShot(0, lambda u=uid: self._coronary_display_uid(u))

    def territory_to_lv_mode(self) -> None:
        """「LVモード」 (CT mode buttons): come back to the EDITABLE LV view by RE-OPENING
        the 3-D CT fresh (same 'open anew' approach as CoronaryTreeモード, user
        request) rather than an in-place VR teardown. Dispose the VR/territory CT
        viewer, then re-open the CT and apply the editable LV via the SAME path as a
        .FullLv drop (_poll_full_lv_edit) — which collapses Blood/Endo to the
        selector (the post-Exit OBSERVE state the user wants), not the expanded
        Blood/Endo editing controls."""
        import os
        from PyQt6.QtCore import QTimer
        w = getattr(self, "_corotree_win", None)
        full = getattr(w, "_full_lv_data", None) if w is not None else None
        if full and hasattr(self, "lv_open_full_for_edit"):
            from multi_dicomviewer.core import full_lv
            # HARD suppression for the whole LVモード transition: while this flag is
            # set, _maybe_resume_territory_review and the pygfx apply_full_lv REFUSE
            # to (re-)enter the VR / perfusion-territory review — UNCONDITIONALLY, not
            # keyed by series_uid. The old edit-pending guard matched the FullLv's
            # embedded UID against the reloaded CT's UID; on Mac that match could miss
            # (trailing '#'/format differences) so the fresh CT bounced straight back
            # to VR and the right pane kept its VR heart. A plain boolean can't miss.
            # Held for the WHOLE re-open window (not cleared on apply): the fresh CT
            # fires _maybe_resume_territory_review when it is first SHOWN, which can be
            # a later event-loop pass than apply_lv_analysis — clearing on apply would
            # let that late call resume VR. A single safety timer (well past the ~12 s
            # CT-ready poll) returns the app to normal resume behaviour.
            self._territory_mode_switching = True
            QTimer.singleShot(
                20000, lambda: setattr(self, "_territory_mode_switching", False))
            # Dispose the active pane's VR-laden CT viewer so the re-open gets a
            # FRESH MPR viewer (no lingering VR / territory state).
            if self._active is not None:
                try:
                    self._free_pane_ct_for_reload(self._active)
                except Exception:                        # noqa: BLE001
                    pass
            # Decouple: LVモード shows ONLY the LV — turn the coronary tree overlay
            # OFF (the FullLv file carries no coronary data; the two sides stay
            # separate). CoronaryTreeモード is the mirror (coronary only, no LV).
            if hasattr(w, "_set_overlay"):
                try:
                    w._set_overlay(False)
                except Exception:                        # noqa: BLE001
                    pass
            # CRITICAL: mark this CT edit-pending BEFORE the re-open so the fresh
            # CT load's _maybe_resume_territory_review does NOT bounce straight back
            # into the VR / perfusion-territory review (the FullLv is still docked).
            # Without this, the re-opened CT re-enters VR while _poll_lv_apply is
            # also applying the editable LV → two heavy GPU builds collide and the
            # pane comes up BLACK. Same guard the plain .FullLv drop uses.
            try:
                base = (full_lv.series_uid(full) or "").split("#", 1)[0]
                if base:
                    pend = getattr(self, "_full_lv_edit_pending", None)
                    if pend is None:
                        pend = self._full_lv_edit_pending = set()
                    pend.add(base)
            except Exception:                            # noqa: BLE001
                pass
            # DEFER the re-open (next event-loop pass) so the freed VR viewer's GL
            # context/volume is released FIRST — otherwise re-decoding the big CT
            # while the old VR viewer is still alive exhausts the GPU → black pane.
            # The CT is still registered (we were just in its territory review), so
            # re-open via _poll_full_lv_edit, exactly like a .FullLv drop: it applies
            # the editable LV THEN collapses Blood/Endo to the selector (post-Exit
            # OBSERVE). Fall back to lv_open_full_for_edit only if we can't build the
            # component files or the series is somehow no longer loaded.
            from PyQt6.QtCore import QTimer
            uid = full_lv.series_uid(full)
            files = self._full_lv_to_files(full)
            fname = os.path.basename(getattr(w, "_full_lv_path", "") or "")
            if files and uid and self.case_series_loaded(uid):
                QTimer.singleShot(
                    0, lambda u=uid, f=files, n=fname:
                    self._poll_full_lv_edit(u, f, n, 0))
            else:
                sd = full_lv.src_dir(full)
                QTimer.singleShot(
                    0, lambda d=full, s=sd: self.lv_open_full_for_edit(d, s))
            return
        # Fallback — no FullLv on the panel: best-effort in-place review exit.
        v = self._active.current_viewer() if self._active is not None else None
        if v is not None and hasattr(v, "exit_territory_review"):
            try:
                v.exit_territory_review()
            except Exception:                            # noqa: BLE001
                pass

    def territory_to_coronary_mode(self) -> None:
        """「CoronaryTreeモード」 (CT mode buttons): come back to the plain Coronary-Tree
        view by RE-OPENING the 3-D CT + its .corotree.json FRESH — not an in-place
        VR teardown. The in-place switch (exit VR → rebuild MPR) was unreliable (it
        left the right pane black / mixed state); the user asked for a clean 'open
        the 3DCT and corotree.json anew' instead. So: dispose the VR/territory CT
        viewer, then run the same path as a .corotree.json drop (load_file clears
        the bundle's FullLv so the CT can't auto-resume the territory review, and
        _set_overlay re-opens the CT with the coronary overlay on a clean MPR)."""
        import os
        from PyQt6.QtCore import QTimer
        w = getattr(self, "_corotree_win", None)
        corotree_path = (getattr(w, "_last_path", "") or "") if w is not None else ""
        if w is not None and corotree_path and os.path.isfile(corotree_path):
            # Same UID-independent VR-resume block as LVモード (see territory_to_lv_mode):
            # keep the fresh CT from bouncing back into the VR heart while this switch
            # to the coronary-only view re-opens it. Boolean, not series_uid-keyed, so
            # it can't miss on Mac. Cleared by a safety timer past the CT-ready poll.
            self._territory_mode_switching = True
            QTimer.singleShot(
                20000, lambda: setattr(self, "_territory_mode_switching", False))
            # Dispose the active pane's VR-laden CT viewer so the re-open gets a
            # FRESH MPR viewer (no lingering VR / territory state, no black pane).
            if self._active is not None:
                try:
                    self._free_pane_ct_for_reload(self._active)
                except Exception:                        # noqa: BLE001
                    pass
            # DEFER the re-open (next event-loop pass): the freed viewer's GL
            # context is finalised synchronously but the widget deletes on
            # deleteLater — re-decoding a big CT while that old VR viewer is still
            # alive exhausts the GPU and the new CT comes up BLACK. One loop pass
            # lets it go first. Re-open exactly like a fresh .corotree.json drop,
            # but to_territory=False so this is a MODE SWITCH (show coronary only) —
            # it must NOT recover the docked FullLv and bounce back into the VR
            # territory review (that re-entry while the fresh CT is still loading is
            # what blacked the pane).
            QTimer.singleShot(
                0, lambda p=corotree_path:
                self._open_coronary_tree_file(p, to_territory=False))
            return
        # Fallback — the tree was never saved (no corotree.json path): best-effort
        # in-place switch (exit the review + show only the coronary overlay).
        v = self._active.current_viewer() if self._active is not None else None
        if v is not None:
            if hasattr(v, "exit_territory_review"):
                try:
                    v.exit_territory_review()
                except Exception:                        # noqa: BLE001
                    pass
            if hasattr(v, "enter_coronary_only"):
                try:
                    v.enter_coronary_only()
                except Exception:                        # noqa: BLE001
                    pass
        if w is not None and hasattr(w, "show_coronary_only"):
            try:
                w.show_coronary_only()
            except Exception:                            # noqa: BLE001
                pass

    def _open_coronary_tree_file(self, path: str,
                                 to_territory: bool = True,
                                 drop: bool = False) -> None:
        """Drop a .corotree.json onto the shell → open the Coronary Tree panel,
        load the tree, and reproduce it: the source 3-D CT is re-opened (by UID /
        saved folder / prompt) and the vessel overlay is drawn on it.

        When this CT ALSO has a FullLv docked (the user dropped the corotree onto a
        pane already showing a FullLv, or both together) → advance to the Territory
        (VR) review. Otherwise it is a plain coronary-tree display: drive the bottom
        bar into Coronary mode (hide the LV row, colour CPR + show the filename).

        *drop* (a .corotree.json drag & drop, user 2026-11-30): ONLY the tree
        and its CT — the CT's FullLv is not brought back and the Territory is
        not entered (a .territory.json drop loads them all)."""
        import os
        w = self._open_coronary_tree()
        if w is None or not hasattr(w, "load_file"):
            return
        # Snapshot EVERY bundle's FullLv by base-UID BEFORE load_file — it CLEARS the
        # loaded bundle's FullLv (so a plain corotree drop can't auto-resume the
        # review). This lets us recover the corotree's OWN CT's FullLv afterward even
        # when a DIFFERENT case was the active bundle at drop time (the multi-pane /
        # multi-case case, e.g. dropping case-2's corotree onto case-2's LV while
        # case-1 was active) → the pair still advances to Territory.
        pre_full = {}
        pre_full_path = {}           # …and its .FullLv.json path (for the readout)
        try:
            for _u, _b in getattr(w, "_by_uid", {}).items():
                _fl0 = _b.get("full_lv")
                if _fl0 is not None:
                    pre_full[str(_u).split("#", 1)[0]] = _fl0
                    pre_full_path[str(_u).split("#", 1)[0]] =                         _b.get("full_lv_path", "") or ""
        except Exception:                                # noqa: BLE001
            pass
        snap = self._coro_drop_snapshot(w) if drop else None
        if not w.load_file(path):
            return
        uid = w.active_uid() if hasattr(w, "active_uid") else ""
        if drop:
            self._coro_drop_register(w, snap, uid, "tree")
        # MODE SWITCH (Territory → CoronaryTreeモード, to_territory=False): the fresh
        # CT must NOT bounce back into the VR territory review while it re-opens. That
        # is now handled by the UID-independent self._territory_mode_switching flag set
        # in territory_to_coronary_mode (checked in _maybe_resume_territory_review). We
        # deliberately DON'T add to _full_lv_edit_pending here any more: that mark was
        # only ever cleared by the LV-edit poller (which never runs for this coronary-
        # only switch), so it lingered forever and then blocked the user's next
        # explicit Territory entry (dropping FullLv.json in CoronaryTreeモード → stayed
        # on LV instead of advancing to Territory).
        if hasattr(w, "_set_overlay"):
            w._set_overlay(True)         # overlay ON + open the source CT
        full = w.full_lv_for_series(uid) if (
            uid and hasattr(w, "full_lv_for_series")) else None
        if full is None and uid and hasattr(w, "load_full_lv") and not drop:
            recovered = pre_full.get(uid.split("#", 1)[0])
            if recovered is not None:
                try:
                    w.load_full_lv(                      # re-install (load_file cleared it)
                        recovered,
                        src_path=pre_full_path.get(uid.split("#", 1)[0], ""))
                    full = recovered
                except Exception:                        # noqa: BLE001
                    pass
        # A real drop of the corotree onto a CT that ALSO has a FullLv → advance to
        # the Territory (VR) review. A MODE SWITCH (to_territory=False) keeps the
        # FullLv on the bundle but stays on the plain coronary screen.
        if full and to_territory and not drop:
            self._poll_full_lv_apply(uid, full, 0)       # BOTH present → Territory
            return
        # CoronaryTreeモード (and a plain corotree display): start with the 領域色
        # (perfusion tint) OFF — this is the coronary-only screen (user: it was
        # coming up with the territory colour still shown).
        if (not to_territory or drop) and hasattr(w, "set_territory_color"):
            try:
                w.set_territory_color(False)
            except Exception:                            # noqa: BLE001
                pass
        self._poll_set_bottom_ctx(uid, "coronary", os.path.basename(path), 0)

    # ------------------------------------------------- LV analysis drop
    @staticmethod
    def _lv_analysis_kind(data) -> str | None:
        """Map a parsed LV-analysis JSON to a kind key, else None. Types come from
        the LV save methods: valve → MV/AoV, lvvol → Blood/Endo, apex → ApxLv,
        kind 'mdv-lvef' → EpiLv."""
        if not isinstance(data, dict):
            return None
        typ = data.get("type")
        if typ == "valve":
            return "valve_mitral" if data.get("valve") == "mitral" \
                else "valve_aortic"
        if typ == "lvvol":
            return "blood"
        if typ == "apex":
            return "apex"
        if data.get("kind") == "mdv-lvef":
            return "epi"
        return None

    @classmethod
    def _is_lv_analysis_json(cls, path: str) -> bool:
        """True if *path* is one of the 5 LV-analysis JSONs (MV/AoV/Apex/Epi/Bld),
        so a drag&drop opens the source CT with the overlays instead of DICOM."""
        if not path.lower().endswith(".json"):
            return False
        import json
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        return cls._lv_analysis_kind(data) is not None

    def _open_lv_analysis_files(self, paths: list, pane=None) -> None:
        """Drop the LV-analysis JSONs (MV / AoV / Apex / Epi / Bld) onto the shell
        → open the source 3-D CT and overlay every analysis result on it. A pane
        (or another pane) already showing that CT applies at once. An empty pane
        → the CT is found by UID, else the dropped folder is scanned, else the
        user picks it. A pane showing anything else is never replaced silently:
        the user names the CT's folder or cancels. *pane*: where it was dropped
        (None = outside the panes → the active pane)."""
        import os
        import json
        files: dict = {}
        uid, src_dir, drop_dir = "", "", ""
        for p in paths:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                continue
            kind = self._lv_analysis_kind(data)
            if kind is None:
                continue
            files[kind] = data
            if not uid:
                uid = (data.get("series") or {}).get("series_uid", "")
            if not src_dir:                          # the CT's OWN folder (if saved)
                src_dir = data.get("src_dir", "") or ""
            if not drop_dir:
                drop_dir = os.path.dirname(p)
        if not files:
            return
        from multi_dicomviewer.core import full_lv
        meta = next((d["series"] for d in files.values() if d.get("series")), {})
        # Prefer the CT's OWN folder (src_dir) so ONLY the CT is scanned — not the
        # whole case folder (which would also index XA / IVUS / OT / SR). Fall back
        # to the dropped folder for older files that have no src_dir, then a prompt.
        cands = [d for d in dict.fromkeys((src_dir, drop_dir))
                 if d and os.path.isdir(d)]
        label = full_lv.format_label(meta)
        if self._lv_shown_pane(uid) is not None:         # on screen → no question
            self._poll_lv_apply(uid, files, 0)
            return
        target = pane if pane is not None else self._active
        if target is None or self._lv_pane_empty(target):
            self._lv_find_ct(uid, files, cands, label, drop_dir, meta=meta)
            return
        # Start the dialog at the saved CT folder: confirmed, but barely any hunting.
        if self._lv_ask_ct_folder(uid, target, label):
            self._lv_pick_ct_folder(uid, files, label, cands[0] if cands else "",
                                    target, meta)
        else:
            self.statusBar().showMessage(t("LV データの適用を中止しました。"))

    def _lv_shown_pane(self, uid: str):
        """The on-screen pane showing series *uid* (base-vs-'#' tolerant), or None."""
        if not uid:
            return None
        base = uid.split("#", 1)[0]
        for p in self._shown_panes():
            if (p.shown_series_uid() or "").split("#", 1)[0] == base:
                return p
        return None

    def _lv_pane_empty(self, pane) -> bool:
        """Nothing shown in *pane* and nothing on its way there."""
        return not pane.shown_series_uid() and pane not in self._loads

    def _lv_ask_ct_folder(self, uid: str, target, label: str) -> bool:
        """The dropped-on pane holds some other image: ask for the source CT's
        folder rather than replacing it. True = the user wants to pick the folder."""
        shown = target.shown_series_uid() or ""
        se = self._series_by_uid.get(shown)
        if se is not None and se.modality != Modality.CT:
            head = t("このペインの画像は、このファイルの元の3DCTではありません（{c}）。", c=label)
        elif not uid or shown.split("#", 1)[0] == "NO_SERIES":
            head = t("このペインのCTが元の3DCTか確認できません（{c}）。", c=label)
        else:
            head = t("このペインのCTは、このファイルの元の3DCTではありません（{c}）。", c=label)
        box = QMessageBox(self)
        box.setWindowTitle(t("LV"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(head + t("元の3DCTのフォルダを指定するか、キャンセルしてください。"))
        folder_btn = box.addButton(t("フォルダ表示"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        return box.clickedButton() is folder_btn

    def _lv_pick_ct_folder(self, uid: str, files: dict, label: str, start: str,
                           target, meta: dict) -> None:
        """The user names the source CT's folder, asked again until the CT is there
        or they cancel. It opens beside what is on screen: in an empty pane if there
        is one, else it replaces the *target* pane."""
        from PyQt6.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(
            self, t("元の3DCTフォルダを選択してください（{c}）", c=label), start)
        if not folder:
            self.statusBar().showMessage(t("LV データの適用を中止しました。"))
            return

        def _scanned():
            if uid:
                chosen = uid if self.case_series_loaded(uid) else ""
            else:
                chosen = self._lv_choose_ct_series(folder, meta)
            if chosen is None:                           # cancelled
                self.statusBar().showMessage(t("LV データの適用を中止しました。"))
                return
            if not chosen:
                QMessageBox.information(
                    self, t("LV"),
                    t("選んだフォルダに元の3DCTが見つかりませんでした（{c}）。", c=label))
                self._lv_pick_ct_folder(uid, files, label, folder, target, meta)
                return
            if self._lv_shown_pane(chosen) is None:
                self._set_active_pane(next(
                    (p for p in self._shown_panes() if self._lv_pane_empty(p)), target))
            self._poll_lv_apply(chosen, files, 0)

        self._lv_scan_then(folder, _scanned)

    def _lv_find_ct(self, uid: str, files: dict, cands: list, label: str,
                    start: str = "", picked: bool = False, meta=None) -> None:
        """Locate the source CT of the dropped LV files and apply them: already
        loaded → the *cands* folders in turn → the USER picks a folder, asked again
        until the CT is found or they cancel. A file with no series UID can't
        identify its CT, so the user chooses the series. *picked*: the last scan
        was a folder the user chose."""
        from PyQt6.QtWidgets import QFileDialog
        if uid and self.case_series_loaded(uid):
            self._poll_lv_apply(uid, files, 0)
            return

        def _again(was_picked=False):
            self._lv_find_ct(uid, files, cands, label, start, was_picked, meta)

        if cands:
            self._lv_scan_then(cands.pop(0), _again)
            return
        if not uid:
            chosen = self._lv_choose_ct_series(meta=meta)
            if chosen is None:                           # cancelled
                self.statusBar().showMessage(t("LV データの適用を中止しました。"))
                return
            if chosen:
                self._poll_lv_apply(chosen, files, 0)
                return
        elif picked:
            QMessageBox.information(
                self, t("LV"),
                t("選んだフォルダに元の3DCTが見つかりませんでした（{c}）。", c=label))
        folder = QFileDialog.getExistingDirectory(
            self,
            t("元の3DCTが見つかりません（{c}）。元の3DCTフォルダを選択してください",
              c=label), start)
        if not folder:
            self.statusBar().showMessage(t("LV データの適用を中止しました。"))
            return
        self._lv_scan_then(folder, lambda: _again(True))

    def _lv_scan_then(self, folder: str, then) -> None:
        """Scan *folder* for DICOM, then call *then* once the scan has finished.
        An empty folder is not reported here — the caller moves on or asks."""
        from PyQt6.QtCore import QTimer
        self._lv_quiet_no_dicom = True
        self.case_open_folders([folder], dicom_only=True)

        def _wait():
            if self._scans:
                QTimer.singleShot(200, _wait)
                return
            self._lv_quiet_no_dicom = False
            then()

        QTimer.singleShot(200, _wait)

    def _lv_choose_ct_series(self, folder: str = "", meta=None):
        """Ask which CT series a UID-less LV file belongs to: any loaded CT, or
        with *folder* only those from it (a single one needs no asking). Returns
        its UID, "" to look in another folder instead (or none there), or None if
        cancelled. A UID-less pair can't be proven: the date / name / series number
        the file recorded are compared, and a difference must be confirmed."""
        from PyQt6.QtWidgets import QInputDialog
        root = [os.path.normcase(os.path.abspath(folder)).rstrip(os.sep)] if folder else []
        rows = [(f"{st.date}  Se{se.number}  {se.description}  "
                 f"({se.image_count})", se.series_uid, p, st, se)
                for p in self._patients.values()
                for st in p.studies.values()
                for se in st.series.values() if se.modality == Modality.CT
                and (not folder or self._series_root(se, root) is not None)]
        if not rows:
            return ""
        if folder and len(rows) == 1:
            row = rows[0]
        else:
            other = t("別のフォルダから探す…")
            names = [r[0] for r in rows] + ([] if folder else [other])
            name, ok = QInputDialog.getItem(
                self, t("元の3DCTを選択"),
                t("このファイルには元の3DCTの情報がありません。適用するCTを選んでください"
                  "（別のCTに適用すると位置が合いません）。"), names, 0, False)
            if not ok:
                return None
            if name == other:
                return ""
            row = rows[names.index(name)]
        diff = self._lv_meta_diff(meta or {}, row[2], row[3], row[4])
        if diff and QMessageBox.question(
                self, t("LV"),
                t("ファイルの記録と選んだCTが一致しません（{d}）。"
                  "別のCTに適用すると位置が合いません。適用しますか？",
                  d=" / ".join(diff)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return None
        return row[1]

    @staticmethod
    def _lv_meta_diff(meta: dict, patient, study, series) -> list:
        """What the LV file recorded about its CT that *series* contradicts. A
        field missing on either side can't contradict."""
        def _name(s):
            s = str(s or "").split("^")[0]
            return "".join(s.split())
        out = []
        date = str(meta.get("date") or "")
        if date and study.date and date != study.date:
            out.append(t("日付 {a} ≠ {b}", a=date, b=study.date))
        name, cur = _name(meta.get("patient")), _name(patient.name)
        if name and cur and name not in cur and cur not in name:
            out.append(t("症例名 {a} ≠ {b}", a=meta.get("patient"), b=patient.name))
        sn = str(meta.get("series_number") or "")
        if sn and series.number is not None and sn != str(series.number):
            out.append(t("Se {a} ≠ {b}", a=sn, b=series.number))
        return out

    def _poll_lv_apply(self, uid: str, files: dict, attempt: int = 0) -> None:
        """Wait for the CT to be shown + decoded, then apply the LV overlays."""
        from PyQt6.QtCore import QTimer
        shown = self._coronary_display_uid(uid)
        # The CT may sit in a frozen still (over the live cap): wake it up, once.
        if attempt == 0 and shown and self._active is not None \
                and self._active.is_still():
            self._promote_pane(self._active)
        v = self._active.current_viewer() if self._active is not None else None
        # Volume decoded? VTK exposes _image, pygfx exposes _vol.
        ready = v is not None and (getattr(v, "_image", None) is not None
                                   or getattr(v, "_vol", None) is not None)
        # …and it is THIS CT, not the one the pane showed before this one decoded.
        if ready and hasattr(v, "_lv_series_meta"):
            cur_meta = v._lv_series_meta()
            if cur_meta:
                cur = str(cur_meta.get("series_uid") or "NO_SERIES")
                ready = cur.split("#", 1)[0] == uid.split("#", 1)[0]
        if shown and ready and hasattr(v, "apply_lv_analysis"):
            try:
                v.apply_lv_analysis(files)
            except Exception as exc:                     # noqa: BLE001
                QMessageBox.warning(
                    self, t("LV"),
                    t("LV データの適用に失敗しました: {e}", e=str(exc)))
            # (user 2026-12-15) the LV files dropped (MV-AoV / Apex / Epi /
            # Bld) open on LVモード's view (the Epi trace's first image) at
            # once, as a dropped FullLv does; again after the deferred re-fit.
            # A BldLv among them opened Blood/Endo editing: back to the
            # selector first (overlays kept), as the FullLv drop does
            if files.get("blood") is not None \
                    and getattr(v, "_lvv", None) is not None \
                    and hasattr(v, "_lvv_observe_exit"):
                try:
                    v._lvv_observe_exit()
                except Exception:                        # noqa: BLE001
                    pass
            if hasattr(v, "_ct_lv_home"):
                try:
                    v._ct_lv_home()
                except Exception:                        # noqa: BLE001
                    pass
                QTimer.singleShot(0, v._ct_lv_home)
            # Backstop: clear any FullLv edit-pending mark for this CT (a drop whose
            # CT was already loaded never fires _maybe_resume_territory_review).
            pend = getattr(self, "_full_lv_edit_pending", None)
            if pend:
                pend.discard((uid or "").split("#", 1)[0])
            return
        if attempt < 400:                                # ~2 min (a large CT)
            QTimer.singleShot(
                300, lambda: self._poll_lv_apply(uid, files, attempt + 1))
            return
        QMessageBox.warning(
            self, t("LV"),
            t("3DCT の表示を待ちましたが準備できず、LV データを適用できませんでした。"
              "CT を表示してから、もう一度ドロップしてください。"))

    def _poll_set_bottom_ctx(self, uid: str, ctx: str, name: str,
                             attempt: int = 0) -> None:
        """Wait for the CT viewer to be shown, then set its bottom-bar file context
        ("coronary" = corotree only → hide the LV row, colour CPR + its filename;
        "lv" = FullLv only → hide Coronary:CPR, show the LV selector row, colour
        FullLV + its filename). A territory review (both files) overrides this. No-op
        on viewers without the setter (e.g. a not-yet-ported pygfx build)."""
        from PyQt6.QtCore import QTimer
        shown = self._coronary_display_uid(uid) if uid else True
        v = self._active.current_viewer() if self._active is not None else None
        # Require the volume DECODED too (not just shown) so this runs AFTER a
        # paired _poll_lv_apply on the same CT — apply_lv_analysis resets
        # _full_lv_saved, and the "lv" context sets it True, so order matters.
        ready = v is not None and (getattr(v, "_image", None) is not None
                                   or getattr(v, "_vol", None) is not None)
        if shown and ready and hasattr(v, "set_bottom_file_context"):
            try:
                v.set_bottom_file_context(ctx, name)
            except Exception:                            # noqa: BLE001
                pass
            return
        if attempt < 40:                                 # ~12 s
            QTimer.singleShot(
                300,
                lambda: self._poll_set_bottom_ctx(uid, ctx, name, attempt + 1))

    # ------------------------------------------------- FullLv (.FullLv.json) drop
    def _open_full_lv_files(self, paths: list, drop: bool = False,
                            tree_dropped: bool = False) -> None:
        """Drop a .FullLv.json → open the source CT and restore its LV analysis as
        an EDITABLE LV state (MV / AoV / Apex / Epi / Blood-Endo) — stopping at the
        finished LV screen, NOT advancing to the VR / perfusion-territory review.
        The bundle already holds the five LV results, so it reloads them directly
        (no need to re-create them); territory is reached only on an explicit
        compute. The coronary overlay still draws when a tree is docked for this CT
        (the LV and coronary sides are decoupled).

        *drop* without *tree_dropped* (a .FullLv.json dragged & dropped alone,
        user 2026-11-30): ONLY the FullLv and its CT — a corotree already
        loaded for this CT is Unloaded (kept: ↻ shows it again), no Territory.
        Dropped together with its corotree: both → Territory as before."""
        import json
        import os
        w = self._open_coronary_tree()
        if w is None:
            return
        data = None
        uid = src_dir = drop_dir = ""
        snap = self._coro_drop_snapshot(w) if drop else None
        for p in paths:
            try:
                with open(p, encoding="utf-8") as f:
                    d = json.load(f)
            except (OSError, ValueError):                # noqa: PERF203
                continue
            if hasattr(w, "load_full_lv") and w.load_full_lv(d, src_path=p):
                from multi_dicomviewer.core import full_lv
                data = d
                uid = full_lv.series_uid(d)
                # src_dir = the CT's OWN folder as SAVED (may be a Windows path
                # that doesn't resolve on this Mac); drop_dir = the folder the
                # FullLv was actually dropped from (always a valid local path).
                # Keep them SEPARATE so coronary_show_ct can scan the local drop
                # folder even when the saved src_dir is from another OS.
                src_dir = (d.get("src") or {}).get("src_dir", "") or ""
                drop_dir = os.path.dirname(p)
                break                                    # one FullLv per case
        if data is None:
            return
        if drop:
            self._coro_drop_register(w, snap, uid, "full")
        # Bring up the source CT (by UID / folder / prompt), turning the coronary
        # overlay ON when a tree is present, then apply the LV overlays.
        try:
            self.coronary_show_ct(uid, src_dir, cpr_dir=drop_dir, prompt=True)
        except Exception:                                # noqa: BLE001
            pass
        # Record the dropped path on the bundle (for the bottom-bar filename) and
        # note whether this CT ALSO has a coronary tree with vessels.
        try:
            w._full_lv_path = (paths[0] if paths else "") or ""
        except Exception:                                # noqa: BLE001
            pass
        self.refresh_ct_mode_bars()
        fname = os.path.basename(paths[0]) if paths else ""
        # load_full_lv switched the active bundle to this FullLv's CT, so w._tree is
        # that CT's tree. BOTH present (tree with vessels + this FullLv) → Territory.
        tree = getattr(w, "_tree", None)
        has_tree = bool(tree is not None and getattr(tree, "vessels", None))
        if drop and not tree_dropped:
            # (load_full_lv made this FullLv's CT the active bundle)
            _u = uid or (w.active_uid() if hasattr(w, "active_uid") else "")
            if has_tree and _u and hasattr(w, "unload_for_series"):
                try:
                    w.unload_for_series(_u, "tree")    # kept, not shown
                except Exception:                        # noqa: BLE001
                    pass
                self.refresh_ct_mode_bars()
            has_tree = False                     # the FullLv alone
        if has_tree and hasattr(w, "_set_overlay"):
            w._set_overlay(True)
        # TERRITORY when this CT has BOTH a corotree AND a FullLv (the user dropped
        # the second of the pair, or both together) → run the full VR review via
        # apply_full_lv. Otherwise stop at the EDITABLE LV screen (MV/AoV/Apex/Epi/
        # Blood-Endo) — the bundle already holds the five results, so reload them
        # directly; territory is reached only once both files are present.
        if has_tree:
            self._poll_full_lv_apply(uid, data, 0)       # → VR / Territory
            return
        files = self._full_lv_to_files(data)
        if not files:
            return
        # Mark this UID edit-pending so the CT-load's _maybe_resume_territory_review
        # skips the VR resume (this drop wants the editable LV screen, not VR).
        base = (uid or "").split("#", 1)[0]
        pend = getattr(self, "_full_lv_edit_pending", None)
        if pend is None:
            pend = self._full_lv_edit_pending = set()
        if base:
            pend.add(base)
        # ONE poller applies the LV overlays then sets the bottom-bar LV context in
        # the SAME call — the context (collapse Blood/Endo + green FullLV + filename)
        # MUST run AFTER apply_lv_analysis (which resets _full_lv_saved and enters
        # Blood/Endo). Two separate pollers raced here: apply_lv_analysis pumps the
        # event loop (a modal mask-progress dialog), so the context poll fired mid-
        # apply → the collapse/green were undone when apply finished.
        self._poll_full_lv_edit(uid, files, fname, 0)

    def _poll_full_lv_edit(self, uid: str, files: dict, fname: str,
                           attempt: int = 0) -> None:
        """Wait for the CT to be shown + decoded, then apply the LV overlays EDITABLY
        and immediately set the LVモード bottom-bar context (collapse Blood/Endo to
        the selector, FullLV green 保存済, show <name>.FullLv.json) — both in one
        call so the context lands AFTER the apply."""
        from PyQt6.QtCore import QTimer
        shown = self._coronary_display_uid(uid) if uid else True
        v = self._active.current_viewer() if self._active is not None else None
        ready = v is not None and (getattr(v, "_image", None) is not None
                                   or getattr(v, "_vol", None) is not None)
        if shown and ready and hasattr(v, "apply_lv_analysis"):
            try:
                v.apply_lv_analysis(files)
            except Exception:                            # noqa: BLE001
                pass
            if hasattr(v, "set_bottom_file_context"):
                try:
                    v.set_bottom_file_context("lv", fname)
                except Exception:                        # noqa: BLE001
                    pass
            if hasattr(v, "_full_lv_mark_clean"):
                v._full_lv_mark_clean()          # 変更あり baseline = the dropped file
            # (user 2026-12-15) a dropped FullLv opens on LVモード's view (the
            # Epi trace's first image), as clicking LVモード does; again after
            # the deferred Blood/Endo re-fit
            if hasattr(v, "_ct_lv_home"):
                try:
                    v._ct_lv_home()
                except Exception:                        # noqa: BLE001
                    pass
                QTimer.singleShot(0, v._ct_lv_home)
            pend = getattr(self, "_full_lv_edit_pending", None)
            if pend:
                pend.discard((uid or "").split("#", 1)[0])
            return
        if attempt < 40:                                 # ~12 s
            QTimer.singleShot(
                300,
                lambda: self._poll_full_lv_edit(uid, files, fname, attempt + 1))
        else:
            # Gave up waiting for the CT — release the edit-pending mark so a future
            # legitimate territory resume for this CT isn't blocked forever (the mark
            # is otherwise only cleared when the LV edit applies, above).
            pend = getattr(self, "_full_lv_edit_pending", None)
            if pend:
                pend.discard((uid or "").split("#", 1)[0])

    def _poll_full_lv_apply(self, uid: str, data: dict, attempt: int = 0) -> None:
        """Wait for the CT to be shown + decoded, then draw the LV overlays from a
        FullLv (display-only observe). Mirrors _poll_lv_apply.

        Coalesced per source CT (base UID): the FullLv-JSON-drop path and the
        dock-resume path (_maybe_resume_territory_review) can both start a poll for
        the same CT, and this guard makes sure the heavy apply_full_lv runs ONCE."""
        from PyQt6.QtCore import QTimer
        base = (uid or "").split("#", 1)[0]
        inflight = getattr(self, "_full_lv_inflight", None)
        if inflight is None:
            inflight = self._full_lv_inflight = set()
        if attempt == 0:
            if base in inflight:
                return                                   # an apply is already running
            inflight.add(base)
        shown = self._coronary_display_uid(uid) if uid else True
        v = self._active.current_viewer() if self._active is not None else None
        ready = v is not None and (getattr(v, "_image", None) is not None
                                   or getattr(v, "_vol", None) is not None)
        if shown and ready and hasattr(v, "apply_full_lv"):
            try:
                # Through the in-place Territory entry: the FullLv is loaded
                # EDITABLY first, so LVモード after the review continues the LV
                # without recomputing (user 2026-11-17); display-only fallback.
                if hasattr(v, "_ct_territory_enter"):
                    v._ct_territory_enter(data)
                else:
                    v.apply_full_lv(data)
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
            finally:
                inflight.discard(base)
            # Territory always ENTERS with the 領域色 (perfusion tint) ON — whichever
            # order the pair was dropped (user: corotree→FullLv came up with it off).
            w = getattr(self, "_corotree_win", None)
            if w is not None and hasattr(w, "set_territory_color"):
                try:
                    w.set_territory_color(True)
                except Exception:                        # noqa: BLE001
                    pass
            # Name the two source files on the line under the Territory bar.
            if hasattr(v, "set_territory_source_names"):
                import os
                full_name = os.path.basename(
                    getattr(w, "_full_lv_path", "") or "") if w else ""
                tree_name = os.path.basename(
                    getattr(w, "_last_path", "") or "") if w else ""
                try:
                    v.set_territory_source_names(full_name, tree_name)
                except Exception:                        # noqa: BLE001
                    pass
            return
        if attempt < 40:                                 # ~12 s
            QTimer.singleShot(
                300, lambda: self._poll_full_lv_apply(uid, data, attempt + 1))
        else:
            inflight.discard(base)                       # gave up; allow a retry

    def _corotree_dock_hidden(self) -> bool:
        """True when the Coronary Tree dock is closed (hidden), so a CT load must
        NOT re-push its vessel lines / territory colours / VR. A dock merely
        tabbed behind Studies is still open (not hidden) and counts as present.
        Any error → treat as hidden (fail safe to a plain CT)."""
        w = getattr(self, "_corotree_win", None)
        if w is None:
            return True
        try:
            if (w.isHidden() and getattr(self, "_info_tabs_collapsed", False)
                    and w in (getattr(self, "_chrome_left_hidden", None)
                              or [])):
                return False        # 「Hide Info Tabs」: tucked away, not closed
            return bool(w.isHidden())
        except Exception:                                # noqa: BLE001
            return True

    def _maybe_resume_territory_review(self, series, pane) -> None:
        """A CT just became shown (full load path). If the Coronary Tree dock STILL
        holds a FullLv (CT-Territory) bundle for THIS CT, re-enter the perfusion-
        territory review (VR) on it — so re-dropping a CT whose analysis is still
        docked restores its VR review. When the dock holds NO FullLv for it (e.g.
        the series was deleted and the panel no longer has it), nothing re-applies
        and the CT comes up as a plain, editable new volume.

        Only runs from _finish_open_series (the full load path), never the fast-
        path resume (that keeps a live viewer's own state), and no-ops on a viewer
        already in a review or one without the LV port (e.g. pygfx)."""
        if getattr(series, "modality", None) != Modality.CT:
            return
        # A CT mode button (LV / CoronaryTree / 標準) is switching THIS app to a
        # single-side view (dispose + re-open the CT). Refuse EVERY VR resume until
        # that finishes — a plain boolean, so it can't miss the way the
        # series_uid-keyed edit-pending mark did on Mac (which let the fresh CT bounce
        # back to the VR heart).
        if getattr(self, "_territory_mode_switching", False):
            return
        v = pane.current_viewer() if pane is not None else None
        if v is None or not hasattr(v, "apply_full_lv"):
            return
        if getattr(v, "_territory_display", False):
            return                                       # already in a review
        # the same CT already in another pane (user 2026-12-15: two panes,
        # each its own mode — both went to the VR): this one opens plain
        if any(p is not pane for p, _v in self._ct_viewers_of(
                getattr(series, "series_uid", "") or "")):
            return
        # A .FullLv DROP / mode-switch that is in flight for this CT wants the
        # EDITABLE LV screen, NOT the VR review — its own _poll_full_lv_edit handles
        # the overlays. Skip the VR resume here. Do NOT consume the mark: on Mac the
        # mode-switch re-open fired _maybe_resume_territory_review MORE THAN ONCE, and
        # consuming it on the 1st call let a later call bounce straight back to VR
        # (the right pane kept its VR heart after LVモード). The mark is released when
        # the LV edit actually applies (_poll_full_lv_edit) or it gives up.
        base = (getattr(series, "series_uid", "") or "").split("#", 1)[0]
        pend = getattr(self, "_full_lv_edit_pending", None)
        if pend and base in pend:
            return
        w = getattr(self, "_corotree_win", None)
        if w is None or not hasattr(w, "full_lv_for_series"):
            return
        # Gate on the Coronary Tree panel actually being PRESENT in the dock (the
        # user's rule: "data shown in the dock → VR OK; not shown → plain new CT").
        if self._corotree_dock_hidden():
            return
        data = w.full_lv_for_series(series.series_uid)
        if not data:
            return                                       # dock has no LV for this CT
        # Territory VR needs BOTH a FullLv AND a Coronary Tree with vessels — the
        # tree supplies the perfusion regions. With a FullLv but NO corotree there
        # is nothing to review in VR, so DO NOT progress to the VR model; the CT
        # comes up at the plain / editable LV screen instead. (A FullLv dropped on
        # its own was wrongly resuming into VR here — this runs during the CT open
        # BEFORE the drop's own has-tree gate / edit-pending mark is set.)
        if (not hasattr(w, "tree_vessels_for_series")
                or not w.tree_vessels_for_series(series.series_uid)):
            return
        self._poll_full_lv_apply(series.series_uid, data, 0)

    # ------------------------------------------------- CPR (.cpr.json) drop
    @staticmethod
    def _is_cpr_json(path: str) -> bool:
        """True if *path* is a short-axis .cpr.json (MDV-CPR), so a drag&drop
        opens the source CT and draws the centreline instead of reading DICOM."""
        if not path.lower().endswith(".json"):
            return False
        import json
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        return isinstance(data, dict) and (
            data.get("format") == "MDV-CPR" or data.get("type") == "cpr")

    def _open_landmark_files(self, paths: list, show_ct: bool = True) -> int:
        """AoRoute / LMend / NoLM / Graft point files (user 2026-12-14) →
        each point back on the CT of its series UID (kept with its tree;
        a CT shown now draws them at once). *show_ct* (user 2026-12-19: a
        dropped AoRoute.json / LMend.json or their folder opens the 3DCT
        too): the CT is opened and shown — by its series UID where it was
        last opened on this PC, the file's ``src_dir``, below the files'
        folder, else the folder is asked. The number of points read."""
        from multi_dicomviewer.core import coronary_landmark_files as lmf
        recs = []
        for p in paths:
            r = lmf.read_file(p)
            if r:
                r["_path"] = p                   # (its folder noted below)
                recs.append(r)
        if not recs:
            return 0
        w = self._open_coronary_tree()
        if w is None:
            return 0
        by_uid = {}
        for r in recs:
            uid = str((r.get("series") or {}).get("series_uid", "") or "")
            by_uid.setdefault(uid, []).append(r)
        n = 0
        for uid, rs in by_uid.items():
            if not uid:
                continue
            meta = self.coronary_series_meta(uid) or {}
            cur = (w.landmarks_for_series(uid)
                   if hasattr(w, "landmarks_for_series") else None) or {}
            ao, ostia, grafts = lmf.merge(rs, cur.get("ostia"),
                                          cur.get("grafts"))
            no_lm = lmf.no_lm_of(rs, cur.get("no_lm", False))
            kw = dict(ct_dir=meta.get("src_dir") or None,
                      series=meta or None)
            if ao is not None and hasattr(w, "set_ao_root"):
                w.set_ao_root(uid, ao, **kw)
            if hasattr(w, "set_landmarks"):
                w.set_landmarks(uid, ostia, grafts, no_lm=no_lm, **kw)
            if hasattr(w, "note_lm_dir"):        # (checked on a re-open)
                src = str(rs[0].get("_path") or "")
                if src:
                    w.note_lm_dir(uid, os.path.dirname(src))
            n += len(rs)
            if show_ct:
                ct_dir = meta.get("src_dir") or next(
                    (str(r.get("src_dir") or "") for r in rs
                     if r.get("src_dir")), "")
                src = str(rs[0].get("_path") or "")
                try:
                    self.coronary_show_ct(
                        uid, src_dir=ct_dir,
                        cpr_dir=os.path.dirname(src) if src else "",
                        prompt=True)
                except Exception:                        # noqa: BLE001
                    traceback.print_exc()
        for p in self._panes:                    # the CT shown: drawn now
            try:
                for v in p.all_viewers():
                    for fn in ("_coro_lm_register", "_coro_lm_sync_btn",
                               "_coro_ao_sync_btn", "_refresh"):
                        if hasattr(v, fn):
                            getattr(v, fn)()
            except Exception:                            # noqa: BLE001
                pass
        try:
            self.coronary_overlay_refresh()
            self.refresh_ct_mode_bars()
        except Exception:                                # noqa: BLE001
            pass
        try:
            self.statusBar().showMessage(t(
                "{n} 個の点（AoRoute / LMend / Graft）を読み込みました。",
                n=n), 6000)
        except Exception:                                # noqa: BLE001
            pass
        return n

    @staticmethod
    def _folder_cpr_files(folder: str) -> list:
        """Every .cpr.json found under *folder* (recursively), sorted — so a
        dropped vessel-collection folder loads into the Coronary Tree."""
        import os
        out = []
        try:
            for root, _dirs, names in os.walk(folder):
                # 「元ファイルごと削除」 moved those there — not loaded again
                _dirs[:] = [d_ for d_ in _dirs if d_.lower() != "_deleted"]
                for nm in names:
                    if nm.lower().endswith(".cpr.json"):
                        out.append(os.path.join(root, nm))
            from multi_dicomviewer.ui.coronary_tree_window import in_deleted_dir
            out = [p for p in out if not in_deleted_dir(p)]
        except OSError:
            pass
        return sorted(out)

    @staticmethod
    def _folder_holds_dicom(folder: str) -> bool:
        """True if *folder* or any folder below it directly holds a DICOM file
        (stops at the first hit; a few files are probed per folder)."""
        import os
        try:
            for root, _dirs, _names in os.walk(folder):
                if dicom_io.folder_has_dicom(root, limit=20):
                    return True
        except OSError:
            pass
        return False

    def _folder_lv_analysis_files(self, folder: str) -> list:
        """Every LV-analysis JSON (MV / AoV / Apex / Epi / Bld) found under
        *folder* (recursively), sorted — so dropping the FOLDER that holds the
        saved MV / AoV / Apex files applies them exactly like dropping the files
        themselves (open the source CT by UID — an already-loaded CT applies at
        once — and overlay)."""
        import os
        out = []
        try:
            for root, _dirs, names in os.walk(folder):
                for nm in names:
                    if (nm.lower().endswith(".json")
                            and self._is_lv_analysis_json(os.path.join(root, nm))):
                        out.append(os.path.join(root, nm))
        except OSError:
            pass
        return sorted(out)

    def _open_cpr_files(self, paths: list) -> None:
        """Drop a .cpr.json onto the shell → open the source 3-D CT and show the
        short-axis centreline on it. Only ONE short-axis shows at a time, so a
        SINGLE dropped file is applied as a short-axis. MULTIPLE files are instead
        loaded into the Coronary Tree panel as reference centreline OVERLAYS (all
        shown at once on the MPR — e.g. to trace a new CPR beside existing ones),
        de-duplicated by name. The CT is found by UID → the CT's saved folder
        (src_dir) → else the user is ASKED to point at it."""
        import os
        import json
        # Files in a _deleted folder (「元ファイルごと削除」) are never opened.
        from multi_dicomviewer.ui.coronary_tree_window import in_deleted_dir
        paths = [p for p in (paths or []) if not in_deleted_dir(p)]
        if not paths:
            return
        # Multiple .cpr.json → reference overlays via the Coronary Tree panel.
        cprs = [p for p in paths if self._is_cpr_json(p)]
        if len(cprs) >= 2:
            w = self._open_coronary_tree()
            if w is not None and hasattr(w, "_load_cpr_paths"):
                w._load_cpr_paths(cprs)
                if hasattr(w, "_set_overlay"):
                    w._set_overlay(True)     # draw all centrelines on the CT
            return
        data = None
        uid, src_dir, drop_dir, cpr_path = "", "", "", ""
        for p in paths:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
            except (OSError, ValueError):
                continue
            if not (isinstance(d, dict) and (d.get("format") == "MDV-CPR"
                                             or d.get("type") == "cpr")):
                continue
            data = d
            uid = (d.get("series") or {}).get("series_uid", "")
            src_dir = d.get("src_dir", "") or ""
            drop_dir = os.path.dirname(p)
            cpr_path = p
            break
        if data is None or not uid:
            return
        # the dropped file goes into the Coronary Tree (its tab beside
        # Studies, user 2026-11-30: a CPR line on screen = both tabs) and
        # is opened for 編集 there once the CT is up
        if cpr_path and self._is_cpr_json(cpr_path):
            data = dict(data)
            data["_drop_path"] = cpr_path
        if self.case_series_loaded(uid):
            self._poll_cpr_apply(uid, data, 0)
            return
        if src_dir and os.path.isdir(src_dir):
            self.case_open_folders([src_dir], dicom_only=True)
            self._poll_cpr_apply(uid, data, 0)
            return
        self._prompt_cpr_ct(uid, data, drop_dir)

    def _cpr_drop_edit(self, v, path: str) -> None:
        """The dropped line, now open on *v*, is that tree vessel being
        edited (as after its double-click 編集): its overlay line is not
        drawn twice, Save writes the same file under its name."""
        vid = self._cpr_drop_to_tree(path)
        if not vid:
            return
        try:
            w = self._corotree_win
            self._coro_editing_vid = vid
            v._coro_edit_vid = vid
            v._cpr_suggested_name = w._tree.vessels[vid].name
            v._cpr_last_path = path
            if hasattr(v, "_ct_mode_auto"):
                v._ct_mode_auto("coronary")
            self.coronary_overlay_refresh()
            self.refresh_ct_mode_bars()
        except Exception:                                # noqa: BLE001
            traceback.print_exc()

    def _cpr_drop_to_tree(self, path: str) -> str:
        """A single dropped .cpr.json: loaded into the Coronary Tree panel
        (opened, tabbed with Studies) — or found there when it is in the
        tree already (same file, or the same name). Returns its vid, "" when
        it could not be put there."""
        import json
        import os
        try:
            w = self._open_coronary_tree()
            if w is None or not hasattr(w, "_load_cpr_paths"):
                return ""
            key = os.path.normcase(os.path.abspath(path))

            def find():
                b = w._bundle()
                for vid, pp in (b.get("paths") or {}).items():
                    if pp and vid in w._tree.vessels and os.path.normcase(
                            os.path.abspath(pp)) == key:
                        return vid
                return ""
            with open(path, "r", encoding="utf-8") as f:
                ser = (json.load(f).get("series") or {})
            uid = ser.get("series_uid", "") or ""
            if uid and hasattr(w, "uid_for_series"):
                u = w.uid_for_series(uid)
                if u:
                    w._use_uid(u)
            vid = find()
            if not vid:
                w._load_cpr_paths([path])
                vid = find()
            if not vid:                       # skipped: the name is there
                nm = os.path.splitext(
                    os.path.splitext(os.path.basename(path))[0])[0]
                vid = next((k for k, v in w._tree.vessels.items()
                            if v.name == nm), "")
            if vid and hasattr(w, "_set_overlay"):
                w._set_overlay(True)          # the other lines on the CT
            return vid
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
            return ""

    def _prompt_cpr_ct(self, uid: str, data: dict, start_dir: str = "") -> None:
        """Ask the user for the source-CT folder (the 3-D CT the short-axis was
        built on), scan it, then draw the short-axis. Shown when the CT isn't
        loaded and no valid saved folder is known."""
        import os
        from PyQt6.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(
            self, t("この短軸(CPR)の元となった3DCTフォルダを選択してください"),
            start_dir if (start_dir and os.path.isdir(start_dir)) else "")
        if folder:
            self.case_open_folders([folder], dicom_only=True)
            self._poll_cpr_apply(uid, data, 0)

    def _poll_cpr_apply(self, uid: str, data: dict, attempt: int = 0) -> None:
        """Wait for the CT to be shown + decoded, then draw the short-axis. If it
        never appears (wrong folder / no such series), fall back to the folder
        prompt instead of failing silently."""
        from PyQt6.QtCore import QTimer
        shown = self._coronary_display_uid(uid)
        v = self._active.current_viewer() if self._active is not None else None
        ready = v is not None and (getattr(v, "_image", None) is not None
                                   or getattr(v, "_vol", None) is not None)
        if shown and ready and hasattr(v, "apply_cpr_data"):
            dp = data.get("_drop_path") if isinstance(data, dict) else None
            if dp:
                data = {k: x for k, x in data.items() if k != "_drop_path"}
            try:
                ok = v.apply_cpr_data(data)
            except Exception:                            # noqa: BLE001
                ok = False
            if dp and ok:
                self._cpr_drop_edit(v, dp)
            return
        if attempt < 40:                                 # ~12 s
            QTimer.singleShot(
                300, lambda: self._poll_cpr_apply(uid, data, attempt + 1))
        elif not self.case_series_loaded(uid):
            self._prompt_cpr_ct(uid, data, "")           # CT never showed → ask

    @staticmethod
    def _case_extract_dt(hdr) -> tuple:
        """(date 'YYYYMMDD', time 'HHMMSS[.ffffff]') from a DICOM header, trying
        Acquisition → Content → Series → Study. '' for anything missing."""
        def g(*names):
            for n in names:
                v = getattr(hdr, n, None)
                if v:
                    return str(v)
            return ""
        adt = g("AcquisitionDateTime")
        if len(adt) >= 8:
            return adt[0:8], (adt[8:] if len(adt) > 8 else "")
        date = g("AcquisitionDate", "ContentDate", "SeriesDate", "StudyDate")
        tm = g("AcquisitionTime", "ContentTime", "SeriesTime", "StudyTime")
        return date, tm

    def _case_capture_one(self, pane) -> dict | None:
        """Snapshot one pane's shown series into a Case-Presentation row, or
        None if the pane holds no resolvable series."""
        uid = pane.shown_series_uid()
        if not uid:
            return None
        se = self._series_by_uid.get(uid)
        v = pane.current_viewer()
        if se is None or v is None:
            return None
        date, tm = "", ""
        try:
            hdr = v.current_header() if hasattr(v, "current_header") else None
            if hdr is not None:
                date, tm = self._case_extract_dt(hdr)
        except Exception:                                # noqa: BLE001
            pass
        state = {}
        try:
            if hasattr(v, "capture_view_state"):
                state = v.capture_view_state()
        except Exception:                                # noqa: BLE001
            state = {}
        try:
            label = self._pane_bar(se)
        except Exception:                                # noqa: BLE001
            label = getattr(se, "label", "")
        # Folders the series' files live in, so a saved presentation can be
        # re-opened on another day by re-scanning them (see case_open_folders).
        src_dirs = []
        try:
            for f in (se.files or []):
                d = os.path.dirname(f)
                if d and d not in src_dirs:
                    src_dirs.append(d)
        except Exception:                                # noqa: BLE001
            pass
        return {
            "series_uid": uid,
            "modality": (getattr(se, "kind", "") or "").upper(),
            "number": se.number,
            "frames": int(getattr(se, "n_images", 0) or 0),
            "size_mb": self._series_size_mb(se),
            "pane_index": pane.index,
            "date": date,
            "time": tm,
            "comment": "",
            "view_state": state,
            "label": label,
            "src_dirs": src_dirs,
        }

    @staticmethod
    def _series_size_mb(se) -> float | None:
        """Total on-disk size of a series' DICOM files, in MB. None if the files
        can't be sized (not resolvable). Persisted on the row so it still shows
        when the series isn't currently loaded."""
        try:
            total = 0
            for f in (getattr(se, "files", None) or []):
                try:
                    total += os.path.getsize(f)
                except OSError:
                    pass
            if total <= 0:
                return None
            return round(total / (1024 * 1024), 2)
        except Exception:                                # noqa: BLE001
            return None

    def case_series_loaded(self, uid: str) -> bool:
        """True if the series UID currently resolves to a loaded series — either
        indexed in _series_by_uid, or actually shown in a pane right now (some
        series, e.g. multi-file IVUS, can be indexed under a split '#'-suffixed
        UID while the pane reports the base UID, which would otherwise grey a
        perfectly displayable 表示 button)."""
        if not uid:
            return False
        if uid in self._series_by_uid:
            return True
        for p in self._shown_panes():
            try:
                if p.shown_series_uid() == uid:
                    return True
            except Exception:                            # noqa: BLE001
                pass
        # Base-vs-split '#' tolerance (a series can be indexed under UID#n while
        # the row stored the base UID, or vice versa).
        base = uid.split("#", 1)[0]
        if base:
            for k in self._series_by_uid:
                if k == uid or k.split("#", 1)[0] == base:
                    return True
        return False

    def case_open_folders(self, folders: list, dicom_only=False,
                          series_uid: str = "") -> int:
        """Re-scan the given folders so a saved presentation's series get
        (re)indexed. Async — series bind when the user next clicks 表示.
        *dicom_only* indexes only DICOM (no .cpr.json sweep) — see _load_paths.
        *series_uid*: only that series' files are read (see index_paths).
        Returns how many folders were actually queued."""
        dirs = []
        for f in (folders or []):
            if f and os.path.isdir(f) and f not in dirs:
                dirs.append(f)
        if dirs:
            self._load_paths(dirs, dicom_only=dicom_only,
                             series_uid=series_uid)
        return len(dirs)

    def _case_resolve_uids(self, uid: str) -> list:
        """Index key(s) matching a Case Presentation row's series UID: an exact
        match preferred, else a UNIQUE base-vs-'#'-split match. Ambiguous → []
        (never guess which series to move for a destructive erase)."""
        if not uid:
            return []
        if uid in self._series_by_uid:
            return [uid]
        base = uid.split("#", 1)[0]
        matches = [k for k in self._series_by_uid
                   if k.split("#", 1)[0] == base]
        return matches if len(matches) == 1 else []

    def case_erase_series(self, uid: str) -> dict:
        """削除 from Case Presentation: MOVE this series' OWN files (only) to a
        'CasePresentation-Erase' folder beside each file's image folder — a
        reversible trash, not a delete — then drop the series from the list.
        Returns {no_files, moved, errors, moves, keys, dirs}: *moves* is the list
        of [original_path, trash_path] pairs actually moved (so an Undo can move
        them straight back — see case_restore_erased), *keys* the index keys
        dropped, *dirs* the source folders. Files that can't be resolved (series
        not loaded / ambiguous) → {no_files: True} so the caller keeps the row."""
        import shutil
        keys = self._case_resolve_uids(uid)
        files: list[str] = []
        for k in keys:
            se = self._series_by_uid.get(k)
            for f in (getattr(se, "files", None) or []):
                if f and f not in files:
                    files.append(f)
        if not files:
            return {"no_files": True, "moved": 0, "errors": [],
                    "moves": [], "keys": [], "dirs": []}
        base_uid = uid.split("#", 1)[0]
        # Clear any pane showing this series first, so its files aren't locked.
        for p in self._panes:
            try:
                su = p.shown_series_uid()
            except Exception:                            # noqa: BLE001
                su = None
            if su and (su in keys or su.split("#", 1)[0] == base_uid):
                try:
                    p.reset()
                except Exception:                        # noqa: BLE001
                    pass
        moved, errors, moves, dirs = 0, [], [], []
        for f in files:
            try:
                if not os.path.isfile(f):
                    continue
                d = os.path.dirname(f)
                if d and d not in dirs:
                    dirs.append(d)
                trash = os.path.join(os.path.dirname(d),
                                     "CasePresentation-Erase")
                os.makedirs(trash, exist_ok=True)
                dst = os.path.join(trash, os.path.basename(f))
                if os.path.exists(dst):                  # name clash → suffix
                    stem, ext = os.path.splitext(os.path.basename(f))
                    n = 1
                    while os.path.exists(dst):
                        dst = os.path.join(trash, f"{stem}_{n}{ext}")
                        n += 1
                shutil.move(f, dst)
                moves.append([f, dst])                   # [original, trash]
                moved += 1
            except Exception as exc:                     # noqa: BLE001
                errors.append(f"{os.path.basename(f)}: {exc}")
        # Drop the (now-moved) series node from the tree/index + blank its panes.
        for k in keys:
            try:
                dicom_io.remove_node(self._patients, "series", k)
            except Exception:                            # noqa: BLE001
                pass
        self._reindex_series_maps()
        try:
            self.browser.populate(self._patients)
        except Exception:                                # noqa: BLE001
            pass
        return {"no_files": False, "moved": moved, "errors": errors,
                "moves": moves, "keys": list(keys), "dirs": dirs}

    def case_restore_erased(self, fm: dict) -> int:
        """Undo of 削除: move each file back from the CasePresentation-Erase
        trash to its original location, then re-index the restored files so the
        series is loadable again. *fm* is the payload returned via case_erase_series
        (moves/keys/dirs). Returns the number of files restored."""
        import shutil
        restored_srcs = []
        for pair in (fm.get("moves") or []):
            try:
                src, dst = pair[0], pair[1]
                if os.path.exists(src):          # already back — nothing to do
                    if os.path.isfile(src):
                        restored_srcs.append(src)
                    continue
                if not os.path.isfile(dst):
                    continue
                os.makedirs(os.path.dirname(src), exist_ok=True)
                shutil.move(dst, src)
                restored_srcs.append(src)
            except Exception:                            # noqa: BLE001
                pass
        # Re-index exactly the restored files (async) so the series binds again
        # under its original UID; 表示 works once loading finishes.
        if restored_srcs:
            self._load_paths(restored_srcs)
        return len(restored_srcs)

    def case_reerase(self, fm: dict) -> int:
        """Redo of 削除: move the files back OUT to the trash again and drop the
        series node, mirroring the original erase. Returns files moved."""
        import shutil
        moved = 0
        for pair in (fm.get("moves") or []):
            try:
                src, dst = pair[0], pair[1]
                if not os.path.isfile(src):
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                target = dst
                if os.path.exists(target):
                    stem, ext = os.path.splitext(os.path.basename(dst))
                    n = 1
                    while os.path.exists(target):
                        target = os.path.join(os.path.dirname(dst),
                                               f"{stem}_{n}{ext}")
                        n += 1
                shutil.move(src, target)
                moved += 1
            except Exception:                            # noqa: BLE001
                pass
        for k in (fm.get("keys") or []):
            try:
                dicom_io.remove_node(self._patients, "series", k)
            except Exception:                            # noqa: BLE001
                pass
        self._reindex_series_maps()
        try:
            self.browser.populate(self._patients)
        except Exception:                                # noqa: BLE001
            pass
        return moved

    def _export_source_dir(self, widget=None) -> str:
        """The folder the source files of the image *widget* shows live in:
        the pane holding *widget* (its shown series' first file / its viewer's
        data folder), else the active pane's (case_image_dir). "" unknown."""
        pane = None
        w = widget
        try:
            while w is not None:
                if isinstance(w, ViewerPane):
                    pane = w
                    break
                w = w.parentWidget()
        except Exception:                                # noqa: BLE001
            pane = None
        if pane is not None:
            uid = pane.shown_series_uid() or ""
            se = self._series_by_uid.get(uid) if uid else None
            if se is None and uid:
                base = uid.split("#", 1)[0]
                se = next((s for k, s in self._series_by_uid.items()
                           if k.split("#", 1)[0] == base), None)
            f0 = (se.files[0] if se is not None and se.files else "")
            if f0:
                return os.path.dirname(os.path.abspath(f0))
            v = pane.current_viewer()
            d = getattr(v, "_src_dir", "") if v is not None else ""
            if d and os.path.isdir(d):
                return d
        try:
            return self.case_image_dir() or ""
        except Exception:                                # noqa: BLE001
            return ""

    def case_image_dir(self) -> str:
        """The folder the currently active/shown pane's image data lives in, or ""
        if nothing is displayed. Case Presentation's file dialogs open ITS PARENT.
        Tries the viewer's recorded _src_dir first, then the shown series' first
        file's folder (robust to viewers that don't record _src_dir)."""
        panes = []
        if self._active is not None:
            panes.append(self._active)
        panes.extend(p for p in self._shown_panes() if p is not self._active)
        for p in panes:
            if p is None:
                continue
            v = p.current_viewer() if hasattr(p, "current_viewer") else None
            d = getattr(v, "_src_dir", "") if v is not None else ""
            if d and os.path.isdir(d):
                return d
            # Fallback: the shown series' own files → their folder.
            try:
                uid = (p.shown_series_uid()
                       if hasattr(p, "shown_series_uid") else "")
                se = self._series_by_uid.get(uid) if uid else None
                for f in (getattr(se, "files", None) or []):
                    dd = os.path.dirname(os.path.abspath(f))
                    if dd and os.path.isdir(dd):
                        return dd
            except Exception:                        # noqa: BLE001
                pass
        return ""

    # ---------------------------------------------- Export DICOM (Screen)
    def _pane_snapshot(self, pane):
        """A QPixmap of one pane's on-screen content — v.snapshot() for GL
        viewers (VTK/wgpu don't render into QWidget.grab()), else a widget grab
        (still panes / plain-Qt canvases paint into Qt, so grab() works)."""
        try:
            if pane.is_still():
                return pane.grab()
        except Exception:                            # noqa: BLE001
            pass
        v = pane.current_viewer() if hasattr(pane, "current_viewer") else None
        if v is not None and hasattr(v, "snapshot"):
            try:
                pm = v.snapshot()
                if pm is not None and not pm.isNull():
                    return pm
            except Exception:                        # noqa: BLE001
                pass
        if v is not None and hasattr(v, "grab"):
            try:
                return v.grab()
            except Exception:                        # noqa: BLE001
                pass
        return pane.grab()

    def _active_source_header(self):
        """DICOM header of the active (else first shown) pane's series, for
        copying Patient/Study identity into the Secondary-Capture object."""
        p = self._active
        if p is None or not (p in self._shown_panes()):
            shown = self._shown_panes()
            p = shown[0] if shown else None
        if p is None:
            return None
        v = p.current_viewer() if hasattr(p, "current_viewer") else None
        try:
            if v is not None and hasattr(v, "current_header"):
                h = v.current_header()
                if h is not None:
                    return h
        except Exception:                            # noqa: BLE001
            pass
        try:
            se = self._series_by_uid.get(p.shown_series_uid())
            return getattr(se, "header", None)
        except Exception:                            # noqa: BLE001
            return None

    def _screen_export_stem(self) -> str:
        """Filename stem for the screen DICOM = '<name>;<date>;Se<NNN>' taken
        from the SELECTED pane's series header. If nothing is selected (should
        not happen), fall back to the TOP-LEFT shown pane (_shown_panes is in
        reading order, so [0] is top-left). Sanitised; 'screen' if no header."""
        import re
        p = self._active
        shown = self._shown_panes()
        if p is None or p not in shown:
            p = shown[0] if shown else None
        hdr = None
        if p is not None:
            v = p.current_viewer() if hasattr(p, "current_viewer") else None
            try:
                if v is not None and hasattr(v, "current_header"):
                    hdr = v.current_header()
            except Exception:                            # noqa: BLE001
                hdr = None
            if hdr is None:
                try:
                    se = self._series_by_uid.get(p.shown_series_uid())
                    hdr = getattr(se, "header", None)
                except Exception:                        # noqa: BLE001
                    hdr = None
        if hdr is None:
            return "screen"
        pn = str(getattr(hdr, "PatientName", "") or "")
        name = pn.split("^")[0].strip() or pn.strip()
        date = str(getattr(hdr, "StudyDate", "")
                   or getattr(hdr, "AcquisitionDate", "") or "")
        sn = str(getattr(hdr, "SeriesNumber", "") or "")
        seno = ""
        if sn:
            try:
                seno = "Se%03d" % int(sn)
            except (TypeError, ValueError):
                seno = "Se" + sn
        stem = ";".join(part for part in (name, date, seno) if part)
        stem = re.sub(r'[\\/:*?"<>|]', "_", stem).strip()
        return stem or "screen"

    def export_screen_dicom(self) -> None:
        """Right-click ▸ Export DICOM (Screen): capture the WHOLE displayed pane
        area (all shown panes + overlays, composited to match the layout) and
        write it as one RGB Secondary-Capture DICOM image, keeping the source's
        Patient/Study identity. Default save folder = the parent of the image
        folder."""
        import numpy as np
        from PyQt6.QtCore import QPoint, QRect
        from PyQt6.QtGui import QColor, QImage, QPainter
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        panes = self._shown_panes()
        if not panes:
            return
        container = None
        if getattr(self, "_grid", None) is not None:
            container = self._grid.parentWidget()
        if container is None:
            container = panes[0].parentWidget()
        # Temporarily hide the on-image DICOM-tag overlay (patient info) so it is
        # NOT burned into the screenshot — the analysis results/borders stay. The
        # identity still travels in the DICOM tags of the SC file. Restore after.
        from PyQt6.QtWidgets import QApplication
        was_hidden = getattr(self, "_overlay_hidden", False)
        items = []
        # (a pane's own DICOM情報 shown — ペイン別の表示 — is hidden too)
        self._disp_force_hidden = True
        try:
            self._disp_push_info_all()
            if not was_hidden and hasattr(self, "_apply_overlay_hidden"):
                self._apply_overlay_hidden(True)
            QApplication.processEvents()
            for p in panes:
                pm = self._pane_snapshot(p)
                if pm is None or pm.isNull():
                    continue
                tl = p.mapTo(container, QPoint(0, 0))
                items.append((tl, p.size(), pm))
        finally:
            self._disp_force_hidden = False
            if not was_hidden and hasattr(self, "_apply_overlay_hidden"):
                self._apply_overlay_hidden(False)
            else:
                self._disp_push_info_all()
        if not items:
            QMessageBox.information(self, t("Export DICOM (Screen)"),
                                    t("表示中の画像がありません。"))
            return
        minx = min(tl.x() for tl, _s, _pm in items)
        miny = min(tl.y() for tl, _s, _pm in items)
        maxx = max(tl.x() + s.width() for tl, s, _pm in items)
        maxy = max(tl.y() + s.height() for tl, s, _pm in items)
        w, h = max(1, maxx - minx), max(1, maxy - miny)
        canvas = QImage(w, h, QImage.Format.Format_RGB888)
        canvas.fill(QColor(0, 0, 0))
        painter = QPainter(canvas)
        for tl, s, pm in items:
            painter.drawPixmap(QRect(tl.x() - minx, tl.y() - miny,
                                     s.width(), s.height()), pm)
        painter.end()
        img = canvas.convertToFormat(QImage.Format.Format_RGB888)
        iw, ih, bpl = img.width(), img.height(), img.bytesPerLine()
        ptr = img.constBits()
        ptr.setsize(ih * bpl)
        arr = np.frombuffer(ptr, np.uint8).reshape(ih, bpl)[:, :iw * 3] \
            .reshape(ih, iw, 3).copy()
        ddir = ""
        try:
            idir = self.case_image_dir()
            if idir:
                ddir = os.path.dirname(os.path.normpath(idir))
        except Exception:                            # noqa: BLE001
            pass
        fname = self._screen_export_stem() + ".Lv.dcm"
        default = os.path.join(ddir, fname) if ddir else fname
        path, _ = QFileDialog.getSaveFileName(
            self, t("Export DICOM (Screen)"), default, "DICOM (*.dcm)")
        if not path:
            return
        if not path.lower().endswith(".dcm"):
            path += ".dcm"
        try:
            self._write_sc_dicom(arr, self._active_source_header(), path)
        except Exception as exc:                     # noqa: BLE001
            QMessageBox.warning(self, t("Export DICOM (Screen)"),
                                t("保存に失敗しました: {e}", e=str(exc)))
            return
        self.statusBar().showMessage(
            t("Saved screen DICOM: {p}", p=os.path.basename(path)))

    @staticmethod
    def _write_sc_dicom(rgb, hdr, path) -> None:
        """Write an RGB numpy image as a Secondary-Capture DICOM, copying the
        source header's Patient/Study identity (new Series/SOP UIDs)."""
        import datetime
        import numpy as np
        from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
        from pydicom.uid import (ExplicitVRLittleEndian, generate_uid,
                                 SecondaryCaptureImageStorage)
        rgb = np.ascontiguousarray(rgb, np.uint8)
        ih, iw = rgb.shape[:2]
        ds = Dataset()
        # Copy SpecificCharacterSet FIRST so Japanese PatientName/StudyDescription
        # encode with the source's charset (else pydicom falls back to ASCII →
        # mojibake). Default to UTF-8 when the source didn't specify one.
        scs = getattr(hdr, "SpecificCharacterSet", None) if hdr is not None else None
        ds.SpecificCharacterSet = scs if scs not in (None, "") else "ISO_IR 192"
        for tag in ("PatientName", "PatientID", "PatientBirthDate",
                    "PatientSex", "StudyInstanceUID", "StudyID", "StudyDate",
                    "StudyTime", "AccessionNumber", "StudyDescription",
                    "ReferringPhysicianName"):
            val = getattr(hdr, tag, None) if hdr is not None else None
            if val not in (None, ""):
                setattr(ds, tag, val)
        if not getattr(ds, "StudyInstanceUID", ""):
            ds.StudyInstanceUID = generate_uid()
        now = datetime.datetime.now()
        ds.SeriesInstanceUID = generate_uid()
        ds.SOPInstanceUID = generate_uid()
        ds.SOPClassUID = SecondaryCaptureImageStorage
        ds.Modality = "OT"
        ds.ConversionType = "WSD"                     # workstation
        ds.SeriesNumber = "9001"
        ds.InstanceNumber = "1"
        ds.SeriesDescription = "Multi-DicomViewer Screen"
        ds.BurnedInAnnotation = "YES"
        ds.ContentDate = now.strftime("%Y%m%d")
        ds.ContentTime = now.strftime("%H%M%S")
        ds.Rows, ds.Columns = int(ih), int(iw)
        ds.SamplesPerPixel = 3
        ds.PhotometricInterpretation = "RGB"
        ds.PlanarConfiguration = 0
        ds.BitsAllocated = 8
        ds.BitsStored = 8
        ds.HighBit = 7
        ds.PixelRepresentation = 0
        ds.PixelData = rgb.tobytes()
        fm = FileMetaDataset()
        fm.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        fm.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        fds = FileDataset(path, ds, file_meta=fm, preamble=b"\x00" * 128)
        fds.is_little_endian = True
        fds.is_implicit_VR = False
        fds.save_as(path)

    def case_capture_active(self) -> dict | None:
        """A row for the active pane's series (falls back to the first shown
        pane that has data). None if nothing is displayed."""
        row = self._case_capture_one(self._active)
        if row is None:
            for p in self._shown_panes():
                row = self._case_capture_one(p)
                if row is not None:
                    break
        return row

    def case_capture_all(self) -> list:
        """One row per currently-shown pane that holds a series."""
        out, seen = [], set()
        for p in self._shown_panes():
            r = self._case_capture_one(p)
            if r is None:
                continue
            key = (r["pane_index"], r["series_uid"])
            if key not in seen:
                seen.add(key)
                out.append(r)
        return out

    def case_capture_all_series(self) -> list:
        """One row per series of the ACTIVE image's STUDY (the active pane's
        series' study, else the first shown pane's). 種別 / Ser / 時間 are filled
        automatically; view_state is empty so 表示 shows the auto default frame.
        Series in OTHER studies / other panes are NOT included."""
        uid = self._active.shown_series_uid() if self._active is not None else ""
        if not uid:
            for p in self._shown_panes():
                uid = p.shown_series_uid()
                if uid:
                    break
        if not uid:
            return []
        # Series has no study back-reference → find the containing Study via the
        # patient/study/series tree, then enumerate only THAT study's series so
        # other studies / other panes' images are NOT swept in.
        target_study = None
        for pat in self._patients.values():
            for st in pat.studies.values():
                if uid in st.series:
                    target_study = st
                    break
            if target_study is not None:
                break
        if target_study is None:
            return []
        out = []
        for se in target_study.series.values():
            at = getattr(se, "acq_time", "") or ""
            date, tm = (at[:8], at[8:]) if len(at) >= 8 else ("", "")
            src_dirs = []
            try:
                for f in (se.files or []):
                    d = os.path.dirname(f)
                    if d and d not in src_dirs:
                        src_dirs.append(d)
            except Exception:                            # noqa: BLE001
                pass
            out.append({
                "series_uid": se.series_uid,
                "modality": (getattr(se, "kind", "") or "").upper(),
                "number": se.number,
                "frames": int(getattr(se, "n_images", 0) or 0),
                "size_mb": self._series_size_mb(se),
                "pane_index": 0,
                "date": date,
                "time": tm,
                "comment": "",
                "view_state": {},        # empty → the series' auto default frame
                "label": se.label,
                "src_dirs": src_dirs,
            })
        out.sort(key=lambda r: (r["number"] if r["number"] is not None
                                else 1 << 30, r["time"]))
        return out

    def case_current_view_state(self, series_uid: str):
        """The LIVE view state (frame/zoom/W-L/camera) of a series that is
        currently shown in some pane, or None if it isn't on screen. Case
        Presentation uses this to keep a row's key image in sync with what the
        doctor is looking at while writing findings."""
        if not series_uid:
            return None
        for p in self._shown_panes():
            try:
                if p.shown_series_uid() != series_uid:
                    continue
                v = p.current_viewer()
                if v is not None and hasattr(v, "capture_view_state"):
                    return v.capture_view_state()
            except Exception:                            # noqa: BLE001
                pass
        return None

    def case_redisplay(self, row: dict) -> bool:
        """Bring a captured row's series back into view and restore its state.
        False if that series is no longer loaded."""
        uid = row.get("series_uid")
        se = self._series_by_uid.get(uid) if uid else None
        if se is None and uid:
            # Base-vs-split '#' tolerance: resolve to an indexed series that
            # shares this UID's base (matches case_series_loaded's leniency, so
            # a non-greyed 表示 button always has something to display).
            base = uid.split("#", 1)[0]
            for k, s in self._series_by_uid.items():
                if k.split("#", 1)[0] == base:
                    se = s
                    break
        if se is None:
            # UID not indexed (e.g. base-vs-split '#' mismatch) but a pane may
            # already be showing it — restore that pane's state in place.
            if uid:
                for p in self._shown_panes():
                    try:
                        if p.shown_series_uid() != uid:
                            continue
                        self._set_active_pane(p)
                        v = p.current_viewer()
                        st = row.get("view_state")
                        if (st and v is not None
                                and hasattr(v, "restore_view_state")):
                            v.restore_view_state(st)
                        return True
                    except Exception:                    # noqa: BLE001
                        pass
            return False
        # Shown in the SELECTED (active) pane; the pane the row was captured
        # from only when no shown pane is selected.
        shown = self._shown_panes()
        idx = row.get("pane_index", 0)
        if self._active in shown:
            pane = self._active
        elif isinstance(idx, int) and 0 <= idx < len(self._panes) \
                and self._panes[idx] in shown:
            pane = self._panes[idx]
        else:
            pane = shown[0] if shown else self._active
        self._set_active_pane(pane)
        already = pane.is_loaded(se.modality, se.series_uid)
        self._open_series(se, pane)
        v = pane.current_viewer()
        st = row.get("view_state")
        if st and v is not None and hasattr(v, "restore_view_state"):
            if already:
                v.restore_view_state(st)
            else:
                # Not yet loaded: _open_series decodes off-thread; defer the
                # state restore until the pixels are in.
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(
                    450, lambda vv=v, s=st: vv.restore_view_state(s))
        return True

    def _open_dicom_manager(self) -> None:
        """Launch the DicomManager tool (DicomCheck + DicomFolder combined: delete
        non-DICOM files AND organize the DICOM files into sub-folders)."""
        from multi_dicomviewer.ui.dicom_manager_window import DicomManagerWindow
        self._dicommanager_win = DicomManagerWindow(
            start_dir=self._last_open_dir())
        self._as_taskbar_window(self._dicommanager_win)
        self._dicommanager_win.show()
        self._dicommanager_win.raise_()

    def _open_json_anonymizer(self) -> None:
        """Tools ▸ JSON Anonymizer: the drop window (ui.json_anonymizer_window)."""
        from multi_dicomviewer.ui.json_anonymizer_window import (
            JsonAnonymizerWindow)
        self._jsonanon_win = JsonAnonymizerWindow(
            start_dir=self._last_open_dir())
        self._as_taskbar_window(self._jsonanon_win)
        self._jsonanon_win.show()
        self._jsonanon_win.raise_()

    def _open_bintag_export(self) -> None:
        """Launch the binary-tag export dialog (hex / Base64 / Latin-1). The
        source file is chosen from a currently-open pane (4×3 grid)."""
        from multi_dicomviewer.ui.binary_tag_export import BinaryTagExportDialog
        entries = []
        for i, pane in enumerate(self._order):       # on-screen grid-slot order
            uid = pane.shown_series_uid()
            se = self._series_by_uid.get(uid) if uid else None
            path = se.files[0] if (se and se.files) else None
            entries.append({"slot": i + 1,
                            "label": (se.label if se else ""),
                            "path": path})
        BinaryTagExportDialog(entries, self).exec()

    def _last_open_dir(self):
        """Best-effort starting folder for the file tools — the last folder
        the user opened, or None."""
        d = getattr(self, "_last_dir", None)
        return d if isinstance(d, str) and d else None

    def _active_display_image(self):
        """QImage of the frame currently shown in the active pane's
        XA/IVUS viewer (the windowed canvas image), or None."""
        v = (self._active.current_viewer()
             if self._active is not None else None)
        if v is None:
            return None
        canvas = getattr(v, "canvas", None)
        qimg = getattr(canvas, "_qimg", None) if canvas is not None else None
        if qimg is not None and not qimg.isNull():
            return qimg
        return None

    @staticmethod
    def _launch_browser_maximized(uri: str) -> None:
        """Open *uri* maximised. Prefer Chrome/Edge with --new-window
        + an explicit window-position/window-size at the primary
        screen's available geometry (–-start-maximized alone is often
        ignored when the user already has a Chrome session running).
        Falls back to the OS default browser if neither is found."""
        import shutil
        import subprocess
        import webbrowser
        # Primary-screen geometry so the new window covers the full
        # work area regardless of the existing browser session's
        # state. availableGeometry excludes the taskbar, so the
        # result is effectively a maximised window.
        from PyQt6.QtGui import QGuiApplication
        scr = QGuiApplication.primaryScreen()
        geom = scr.availableGeometry() if scr is not None else None
        if geom is not None:
            pos_arg = f"--window-position={geom.x()},{geom.y()}"
            size_arg = f"--window-size={geom.width()},{geom.height()}"
        else:
            pos_arg = None
            size_arg = None
        for exe in ("msedge", "chrome"):
            p = shutil.which(exe)
            if p is None:
                # Common Windows install paths as a second chance.
                for guess in (
                    fr"C:\Program Files (x86)\Microsoft\Edge\Application\{exe}.exe",
                    fr"C:\Program Files\Microsoft\Edge\Application\{exe}.exe",
                    fr"C:\Program Files\Google\Chrome\Application\{exe}.exe",
                    fr"C:\Program Files (x86)\Google\Chrome\Application\{exe}.exe",
                ):
                    if os.path.exists(guess):
                        p = guess
                        break
            if p:
                cmd = [p, "--new-window", "--start-maximized"]
                if pos_arg and size_arg:
                    cmd.extend([pos_arg, size_arg])
                cmd.append(uri)
                try:
                    subprocess.Popen(cmd)
                    return
                except OSError:
                    pass
        webbrowser.open(uri)

    #: Rupture-Predictor hand-off encoding params. 2× upscale + JPEG
    #: q92 keeps picks at ~100 px/mm (still well above the user's
    #: clipboard-screenshot reference of 88 px/mm) while shrinking the
    #: per-frame payload roughly 5–10× vs the previous 3×-PNG, so the
    #: encoding loop and the browser parse of the inline data URLs are
    #: both noticeably faster.
    _RP_HANDOFF_UPSCALE = 2
    _RP_HANDOFF_JPEG_QUALITY = 92

    @staticmethod
    def _qimage_to_data_url(qimg, fmt: str = "PNG",
                             quality: int = -1) -> str:
        """QImage -> 'data:image/...;base64,...' for HTML hand-off.

        Pass ``fmt='JPEG'`` and a quality 0–100 for compact lossy
        encodings (used by the Rupture-Predictor hand-off); the default
        PNG path is kept for any caller that needs lossless."""
        from PyQt6.QtCore import QBuffer, QByteArray
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QBuffer.OpenModeFlag.WriteOnly)
        qimg.save(buf, fmt, quality)
        buf.close()
        mime = ("image/jpeg" if fmt.upper() in ("JPG", "JPEG")
                else "image/png")
        return (f"data:{mime};base64,"
                + bytes(ba.toBase64()).decode("ascii"))

    @classmethod
    def _rp_upscaled_data_url(cls, qimg) -> str:
        """SmoothTransformation upscale (factor = _RP_HANDOFF_UPSCALE)
        + JPEG (quality = _RP_HANDOFF_JPEG_QUALITY) base64. The single
        encoding helper for both the IVUS frame burst and the XA
        single-image fallback so any future tweak (factor / format /
        quality) lands in one place."""
        s = cls._RP_HANDOFF_UPSCALE
        if s != 1:
            qimg = qimg.scaled(
                qimg.width() * s, qimg.height() * s,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        return cls._qimage_to_data_url(
            qimg, "JPEG", cls._RP_HANDOFF_JPEG_QUALITY,
        )

    def _ivus_frame_burst(self, viewer, progress=None):
        """For an IVUS viewer, render a burst of frames around the
        currently displayed one as upscaled JPEG data URLs (see
        :data:`_RP_HANDOFF_UPSCALE` / :data:`_RP_HANDOFF_JPEG_QUALITY`).

        Returns ``(frames, current_index)`` — ``frames`` is a list of
        ``data:image/jpeg;base64,...`` strings, ``current_index`` is
        the position in that list corresponding to the frame the user
        was looking at. Returns ``(None, None)`` if the burst can't be
        built (no plane / no frames).

        *progress* — optional ``(done, total, message)`` callback fired
        each frame so the shell can update a QProgressDialog (encoding
        101 frames at 3× upscale takes a few seconds)."""
        from multi_dicomviewer.viewers.image_canvas import to_qimage
        planes = getattr(viewer, "_planes", []) or []
        if not planes:
            return None, None
        plane = planes[getattr(viewer, "_active", 0)]
        total = getattr(plane, "total_frames", 0)
        if total <= 0:
            return None, None
        cur = max(0, min(int(getattr(viewer, "_frame", 0)), total - 1))
        # ± _RP_FRAME_HALF_BURST frames around cur, clamped. 50 each
        # side → 101 frames @ 30fps ≈ ±1.7 s, enough to span at least
        # one full cardiac cycle for boundary verification. Payload at
        # 2×-upscaled JPEG q92 (see _rp_upscaled_data_url) runs only
        # a few MB embedded inline so the browser parse is fast.
        _RP_FRAME_HALF_BURST = 50
        start = max(0, cur - _RP_FRAME_HALF_BURST)
        end = min(total - 1, cur + _RP_FRAME_HALF_BURST)
        burst_total = end - start + 1
        frames = []
        for k, idx in enumerate(range(start, end + 1)):
            if progress is not None:
                progress(
                    k, burst_total,
                    t("Encoding IVUS frame {k} / {total}…",
                      k=k + 1, total=burst_total)
                )
                if getattr(progress, "cancelled", False):
                    return None, None
            try:
                arr = plane.frame(idx)
            except Exception:
                continue
            qimg = to_qimage(arr)
            if qimg.isNull():
                continue
            frames.append(self._rp_upscaled_data_url(qimg))
        if progress is not None:
            progress(burst_total, burst_total, t("Frames ready."))
        if not frames:
            return None, None
        return frames, cur - start

    @staticmethod
    def _read_positioner_angles(ds):
        """Extract (primary, secondary) angle from a DICOM dataset, with
        NaN / missing collapsed to None so downstream code can branch on
        'we have angles or we don't' with a single test."""
        try:
            b = float(getattr(ds, "PositionerPrimaryAngle", float("nan")))
            if math.isnan(b):
                b = None
        except (TypeError, ValueError):
            b = None
        try:
            a = float(getattr(ds, "PositionerSecondaryAngle", float("nan")))
            if math.isnan(a):
                a = None
        except (TypeError, ValueError):
            a = None
        return b, a

    def _ortho_panels_from_xa_viewer(self, v, pane_label: str = "",
                                     pane_name: str = "") -> list:
        """Build OrthogonalView panel specs for an XA viewer's currently-
        shown plane(s). A pane on "Bi" exports both planes (Front+Lateral);
        a pane on Lt/Rt exports just that single active plane — regardless
        of the grid layout, since Bi/Lt/Rt is now per-pane."""
        planes = getattr(v, "_planes", []) or []
        if not planes:
            return []
        # Mirror the viewer's own canvas usage: both planes only when the
        # second canvas is actually shown (this pane is on "Bi").
        is_dual = (
            len(planes) >= 2
            and getattr(v, "canvas2", None) is not None
            and not getattr(v, "canvas2").isHidden()
        )
        canvases = [getattr(v, "canvas", None)]
        plane_idxs = [getattr(v, "_active", 0)]
        if is_dual:
            canvases.append(getattr(v, "canvas2", None))
            plane_idxs = [0, 1]

        out = []
        for canvas, pi in zip(canvases, plane_idxs):
            if canvas is None or pi >= len(planes):
                continue
            qimg = getattr(canvas, "_qimg", None)
            if qimg is None or qimg.isNull():
                continue
            beta, alpha = self._read_positioner_angles(planes[pi]._ds)
            # Subtitle: in 1×1-biplane keep the plane name (Front /
            # Lateral); in multi-pane layouts label by source pane.
            if is_dual:
                subtitle = planes[pi].name
                if pane_name:               # 「ペイン名」 (user 2027-01-02)
                    subtitle = f"{pane_name}{_PANE_SEP}{subtitle}"
            elif pane_label:
                subtitle = pane_label
            else:
                subtitle = ""
            out.append({
                "qimg": qimg,
                "spacing": getattr(canvas, "spacing_mm", None),
                "beta": beta,
                "alpha": alpha,
                "subtitle": subtitle,
                "pickable": beta is not None and alpha is not None,
            })
        return out

    def _ortho_panel_view_only(self, v, pane_label: str) -> list:
        """Clone a non-XA / no-angle pane's current frame as a view-only
        panel (image shown so the user can refer to it, but clicks are
        inert). Falls back to a widget-grab when the viewer doesn't
        expose a canvas QImage."""
        qimg = None
        spacing = None
        canvas = getattr(v, "canvas", None)
        if canvas is not None:
            qimg = getattr(canvas, "_qimg", None)
            spacing = getattr(canvas, "spacing_mm", None)
        if qimg is None or qimg.isNull():
            return []  # nothing safe to show
        return [{
            "qimg": qimg,
            "spacing": spacing,
            "beta": None,
            "alpha": None,
            "subtitle": pane_label,
            "pickable": False,
        }]

    def _open_orthogonal_view(self) -> None:
        """Tools ▸ Orthogonal-View — clone every currently visible pane
        into the Orthogonal-View tool.

        * Panes with an XA series whose header carries the C-arm
          positioner angles are PICKABLE: clicking two points on the
          image returns the two orthogonal C-arm angles.
        * Panes without angles (CT, IVUS, XA missing the tags, etc.)
          are shown VIEW-ONLY for reference but cannot be clicked.

        The gate is enforced by _sync_layout_gate: the menu item is
        only enabled when at least one visible pane has angles. The
        checks below are guard-rails for the manual entry points
        (keyboard shortcut, script-triggered)."""
        from multi_dicomviewer.ui.orthogonal_view import OrthogonalViewWindow

        # Enumerate visible panes in display order.
        visible_panes = [p for p in self._shown_panes() if p.isVisible()]

        panels = []
        for pane in visible_panes:
            v = pane.current_viewer()
            if v is None:
                continue
            pane_label = t("Pane {n}", n=self._panes.index(pane) + 1)
            se = self._pane_series(pane)
            pane_name = (settings.load_pane_name(se.series_uid)
                         if se is not None else "")
            if pane_name:                   # 「ペイン名」 (user 2027-01-02)
                pane_label = f"{pane_label}{_PANE_SEP}{pane_name}"
            if _is_xa(v):
                panels.extend(self._ortho_panels_from_xa_viewer(
                    v, pane_label, pane_name
                ))
            else:
                panels.extend(self._ortho_panel_view_only(v, pane_label))

        # Need at least one pickable panel — otherwise the tool is
        # pointless. The layout-bar gate normally already prevents this.
        if not any(p["pickable"] for p in panels):
            QMessageBox.information(
                self, t("Orthogonal-View"),
                t("No visible pane shows an XA series with C-arm "
                  "positioner angles."),
            )
            return

        # Title from the active pane's series if available.
        title = "—"
        if self._active is not None:
            uid = self._active.shown_series_uid()
            se = self._series_by_uid.get(uid) if uid else None
            if se is not None:
                title = se.label
        self._ortho_win = OrthogonalViewWindow(panels, title)
        self._as_taskbar_window(self._ortho_win)
        self._ortho_win.showMaximized()
        self._ortho_win.raise_()

    def _coaxial_lines_from_xa_viewer(self, v) -> list:
        """Collect vessel-labelled Line measures from an XA viewer's
        canvases, one entry per labelled line ready for
        core.coaxial.compute_coaxial_angles.

        Each line carries the C-arm angles STAMPED on it when it was drawn
        (canvas.view_angles → m['beta']/m['alpha'] in _commit_draft). This
        is correct for biplane shown single-plane too, where one canvas
        displays different planes — and hence different angles — over time,
        so the live plane angle can no longer be trusted at collection time.
        Both canvas and canvas2 are always scanned; the hidden one is simply
        empty. Older lines without a stamp fall back to the canvas's current
        view angle."""
        lines = []
        for canvas in (getattr(v, "canvas", None), getattr(v, "canvas2", None)):
            if canvas is None:
                continue
            spacing = getattr(canvas, "spacing_mm", None) or (1.0, 1.0)
            live = getattr(canvas, "view_angles", None)
            for m in getattr(canvas, "measures", []):
                if m.get("type") != "line" or not m.get("vessel"):
                    continue
                pts = m.get("pts", [])
                if len(pts) < 2:
                    continue
                beta = m.get("beta")
                alpha = m.get("alpha")
                if beta is None or alpha is None:
                    if live is None:
                        continue
                    beta, alpha = live
                lines.append({
                    "label": m["vessel"],
                    "beta": beta,
                    "alpha": alpha,
                    "line_2d": (tuple(pts[0]), tuple(pts[1])),
                    "spacing": spacing,
                })
        return lines

    def _open_coaxial_eval(self) -> None:
        """Tools ▸ Coaxial Eval — gather every vessel-labelled Line drawn on
        the visible XA panes, reconstruct each vessel's 3-D direction from
        its 2+ views and report the GC-to-vessel angles."""
        from multi_dicomviewer.core import coaxial
        from multi_dicomviewer.ui.coaxial_dialog import CoaxialResultDialog

        # Scan EVERY pane currently on screen (in reading order). Using
        # _shown_panes() — not self._order[:count] — is essential: the shown
        # panes are the selected layout rectangle (e.g. a 2×1 shows cells 0 & 3,
        # not 0 & 1), so the old slice missed the lower pane and only the top
        # biplane's two images were collected. Each biplane pane contributes
        # both its canvases (frontal + lateral).
        visible_panes = self._shown_panes()

        all_lines = []
        for pane in visible_panes:
            v = pane.current_viewer()
            if v is None or not _is_xa(v):
                continue
            all_lines.extend(self._coaxial_lines_from_xa_viewer(v))

        if not all_lines:
            QMessageBox.information(
                self, t("Coaxial Eval"),
                t("No vessel-labelled lines found.\n\n"
                  "Draw a Line on the same vessel in 2+ angio views, then "
                  "right-click each line ▸ Vessel type ▸ pick GC / proxLAD / "
                  "etc. before running Coaxial Eval."),
            )
            return

        view_counts: dict[str, int] = {}
        for ln in all_lines:
            view_counts[ln["label"]] = view_counts.get(ln["label"], 0) + 1

        result = coaxial.compute_coaxial_angles(all_lines)
        dlg = CoaxialResultDialog(result, view_counts, parent=self)
        dlg.exec()

    @staticmethod
    def _bundled_resource(rel: str) -> str:
        """Resolve a file shipped under ``multi_dicomviewer/resources``
        in both modes:

        * dev (``python -m multi_dicomviewer``): the file sits next to
          this source tree, so we resolve via ``__file__``.
        * PyInstaller one-dir (the .exe / .app build): the spec copies
          the resources into the bundle preserving the layout
          ``multi_dicomviewer/resources/<file>`` next to the binary's
          internal modules, so the SAME relative resolution works.

        Returns an absolute filesystem path."""
        import pathlib as _pl
        here = _pl.Path(__file__).resolve().parent  # …/multi_dicomviewer/ui
        return str(here.parent / "resources" / rel)

    def _open_rupture_predictor(self) -> None:
        """Open the NATIVE Rupture-Predictor on the active pane's
        displayed image + its DICOM pixel calibration (so the tool can
        skip the manual CH/CV calibration entirely).

        Replaces the old browser hand-off so the app is self-contained.
        Set ``MDV_RUPTURE_BROWSER=1`` to fall back to the legacy HTML in
        an external browser — kept for A/B numeric comparison until the
        native port is signed off (see :meth:`_open_rupture_predictor_browser`).
        """
        if os.environ.get("MDV_RUPTURE_BROWSER"):
            self._open_rupture_predictor_browser()
            return
        from multi_dicomviewer.ui.rupture_predictor_window import (
            RupturePredictorWindow,
        )
        se = (self._series_by_uid.get(self._active.shown_series_uid())
              if self._active is not None else None)
        spacing = dicom_io.series_spacing_mm(se) if se is not None else None
        calib = None
        if spacing is not None:
            row_mm, col_mm = spacing
            if row_mm and row_mm > 0 and col_mm and col_mm > 0:
                # px/mm = 1 / (mm/px); PixelSpacing is (row, col). No 2×
                # upscale here — that was only a JPEG data-URL granularity
                # hack; the native canvas reaches sub-pixel picks via zoom.
                calib = (1.0 / col_mm, 1.0 / row_mm)   # (hpxmm, vpxmm)
        v = (self._active.current_viewer()
             if self._active is not None else None)
        is_ivus = (v is not None
                   and getattr(v, "handles_modality", "") == "IVUS")
        plane = None
        frame_index = 0
        if is_ivus:
            planes = getattr(v, "_planes", []) or []
            if planes:
                plane = planes[getattr(v, "_active", 0)]
                frame_index = int(getattr(v, "_frame", 0))
        # Hand over the plane + current frame for IVUS (the stepper decodes
        # frames lazily across the whole pull-back) or the single displayed
        # QImage for XA. Keep a reference so the window isn't GC'd.
        if plane is None:
            qimg = self._active_display_image()
            if qimg is None:
                QMessageBox.warning(
                    self, t("Rupture-Predictor"),
                    t("The active pane has no image displayed."))
                return
            self._rupture_win = RupturePredictorWindow(
                qimage=qimg, calib=calib)
        else:
            self._rupture_win = RupturePredictorWindow(
                plane=plane, frame_index=frame_index, calib=calib)
        self._as_taskbar_window(self._rupture_win)
        self._rupture_win.showMaximized()
        self._rupture_win.raise_()
        parts = [t("IVUS frame stepper") if plane is not None
                 else t("displayed image")]
        if calib is not None:
            parts.append(t("DICOM calibration (CH/CV step skipped)"))
        self.statusBar().showMessage(
            t("Rupture-Predictor opened with {parts}.",
              parts=" + ".join(parts)))

    def _open_rupture_predictor_browser(self) -> None:
        """Legacy browser Rupture-Predictor (HTML hand-off). Retained as a
        fallback behind ``MDV_RUPTURE_BROWSER`` for A/B comparison against
        the native port; slated for removal once parity is confirmed.

        The hand-off rides in a generated, self-contained session HTML
        (window.MDV_HANDOFF) — a data URL is too big for a query string
        and a file:// page can't fetch a sibling image."""
        import json
        import pathlib
        import tempfile
        # The DICOM-aware variant of Rupture-Predictor is bundled with
        # Multi-DicomViewer (multi_dicomviewer/resources/). The original
        # standalone HTML at C:\CC_Product\Rupture-Predictor\ stays put
        # as the MP4 / clipboard variant — outside this app's purview.
        src = self._bundled_resource("Rupture-Predictor.html")
        if not os.path.exists(src):
            QMessageBox.warning(
                self, t("Rupture-Predictor"), t("Not found:\n{src}", src=src),
            )
            return
        handoff: dict = {}
        se = (self._series_by_uid.get(self._active.shown_series_uid())
              if self._active is not None else None)
        spacing = dicom_io.series_spacing_mm(se) if se is not None else None
        if spacing is not None:
            row_mm, col_mm = spacing
            if row_mm and row_mm > 0 and col_mm and col_mm > 0:
                # px/mm = 1 / (mm/px); PixelSpacing is (row, col).
                handoff["hpxmm"] = round(1.0 / col_mm, 5)
                handoff["vpxmm"] = round(1.0 / row_mm, 5)
        # Scale the DICOM-derived calibration to match the upscaled
        # image that goes into the data URL — see _rp_upscaled_data_url
        # for why we upscale at all (finer pick granularity than the
        # native 512² DICOM gives).
        if "hpxmm" in handoff:
            handoff["hpxmm"] = round(
                handoff["hpxmm"] * self._RP_HANDOFF_UPSCALE, 5
            )
        if "vpxmm" in handoff:
            handoff["vpxmm"] = round(
                handoff["vpxmm"] * self._RP_HANDOFF_UPSCALE, 5
            )

        # IVUS gets the full FRAME BURST around the current frame so
        # the user can step ±50 frames in Rupture-Predictor to verify
        # the rupture / adventitia boundary. Picks lock to the frame
        # of the first point so the four picks always reference the
        # same anatomy. Non-IVUS (XA snapshot) still hands over a
        # single image since stepping doesn't apply.
        v = (self._active.current_viewer()
             if self._active is not None else None)
        is_ivus = (v is not None
                   and getattr(v, "handles_modality", "") == "IVUS")
        if is_ivus:
            # Encoding ~101 frames at 3× upscale takes a couple of
            # seconds — show a progress dialog so the user knows we
            # didn't just freeze the app.
            prog = QProgressDialog(
                t("Preparing IVUS frames for Rupture-Predictor…"),
                t("Cancel"), 0, 1, self,
            )
            prog.setWindowModality(Qt.WindowModality.ApplicationModal)
            prog.setMinimumDuration(0)
            prog.setAutoClose(False)
            prog.setAutoReset(False)
            prog.setValue(0)
            prog.show()
            QApplication.processEvents()

            def _cb(done, total, msg):
                if prog.wasCanceled():
                    _cb.cancelled = True
                    return
                if total and prog.maximum() != total:
                    prog.setMaximum(total)
                prog.setValue(done)
                if msg:
                    prog.setLabelText(msg)
                QApplication.processEvents()
            _cb.cancelled = False

            frames, cur_idx = self._ivus_frame_burst(v, progress=_cb)
            if _cb.cancelled:
                prog.close()
                return
            prog.setLabelText(t("Writing Rupture-Predictor session HTML…"))
            QApplication.processEvents()
            # We hold prog open until after the HTML write below.
            self._rupture_progress = prog
            if frames:
                handoff["frames"] = frames
                handoff["currentFrame"] = cur_idx
        if "frames" not in handoff:
            img = self._active_display_image()
            if img is not None:
                # Same upscale + JPEG path the IVUS burst uses, so
                # XA snapshots and IVUS frames behave identically.
                handoff["image"] = self._rp_upscaled_data_url(img)
        if not handoff:
            self._launch_browser_maximized(pathlib.Path(src).as_uri())
            return
        try:
            html = open(src, encoding="utf-8").read()
            inject = ("<script>window.MDV_HANDOFF="
                      + json.dumps(handoff) + ";</script>\n")
            if "</head>" in html:
                html = html.replace("</head>", inject + "</head>", 1)
            else:
                html = inject + html
            tmp = os.path.join(
                tempfile.gettempdir(),
                "Rupture-Predictor_mdv_session.html",
            )
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(html)
        except OSError as exc:
            prog = getattr(self, "_rupture_progress", None)
            if prog is not None:
                prog.close()
                self._rupture_progress = None
            QMessageBox.warning(self, t("Rupture-Predictor"), str(exc))
            self._launch_browser_maximized(pathlib.Path(src).as_uri())
            return
        self._launch_browser_maximized(pathlib.Path(tmp).as_uri())
        # Tear down the encoding-progress dialog (if we showed one).
        prog = getattr(self, "_rupture_progress", None)
        if prog is not None:
            prog.close()
            self._rupture_progress = None
        parts = []
        if "frames" in handoff:
            parts.append(t("IVUS frame burst ({n} frames)",
                           n=len(handoff['frames'])))
        elif "image" in handoff:
            parts.append(t("displayed image"))
        if "hpxmm" in handoff:
            parts.append(t("DICOM calibration (CH/CV step skipped)"))
        self.statusBar().showMessage(
            t("Rupture-Predictor opened with {parts}.",
              parts=" + ".join(parts))
        )

    # --------------------------------------------------------- screen layout
    def _build_layout_bar(self) -> QWidget:
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(6, 3, 6, 3)

        self._info_btn = FitButton(t("◀ Hide Info Tabs"))
        self._info_btn.setHelpToolTip(
            t("Show/hide the left Studies tree AND every shown Tools panel "
              "(Coronary Tree / Case Presentation) together")
        )
        self._info_btn.clicked.connect(self._toggle_info)
        row.addWidget(self._info_btn)
        row.addSpacing(12)

        # Visual layout picker (Office "insert table" style): a "Layout ▾"
        # button opens a popup grid you hover/drag to choose ROWS×COLS — no more
        # mixing up 1×2 vs 2×1.
        self._layout_btn = _LayoutButton(self._layout_btn_text())
        self._layout_btn.setToolTip(t(
            "Hover to open the grid, then click/drag to show any block of panes. "
            "Double-click to auto-fit the panes that hold images."))
        # This menu-button renders square on macOS; give it the same light-grey
        # rounded border as the pane buttons so the top bar matches.
        self._layout_btn.setStyleSheet(
            "QPushButton {"
            " border:1px solid #c8c8c8; border-radius:6px;"
            " padding:3px 10px 3px 8px; background:#ededed; color:#101010; }")
        self._layout_menu = QMenu(self._layout_btn)
        self._layout_picker = LayoutGridPicker(_GRID_MAX_ROWS, _GRID_MAX_COLS)
        self._layout_picker.picked.connect(self._on_layout_picked)
        _wa = QWidgetAction(self._layout_menu)
        _wa.setDefaultWidget(self._layout_picker)
        self._layout_menu.addAction(_wa)
        # Hover opens the picker; single click is inert; double-click auto-fits.
        self._layout_btn.hover_requested.connect(self._open_layout_menu_hover)
        self._layout_btn.auto_fit_requested.connect(self._layout_auto_fit)
        self._layout_btn.attach_menu(self._layout_menu)
        self._layout_menu.aboutToShow.connect(self._refresh_layout_picker)
        row.addWidget(self._layout_btn)

        # "Pane →": flip the fullscreen 1×1 view to the next loaded pane, in
        # reading order (left→right, then the next row's left), wrapping from the
        # last back to the first — a keyboard-free way to page through the
        # loaded images one at a time. Only meaningful in 1×1, so it is greyed
        # out in every multi-pane layout (see _apply_layout).
        self._pane_step_btn = FitButton(t("Pane →"))
        self._pane_step_btn.setHelpToolTip(
            t("Flip the fullscreen (1×1) view to the next loaded pane; wraps "
              "around from the last back to the first. Available only in the "
              "1×1 layout.")
        )
        self._pane_step_btn.clicked.connect(self._cycle_active_pane)
        self._pane_step_btn.setEnabled(getattr(self, "_layout_key", "1x1")
                                       == "1x1")
        # Removed from the top row (user 2026-11-22); still built (hidden) so
        # the layout code that greys it out keeps working.
        self._pane_step_btn.setParent(bar)
        self._pane_step_btn.hide()

        # "Clear All": empty every pane at once (same as each pane's ✕). The
        # layout is kept; the studies list is untouched. The leading ✕ matches
        # the per-pane close glyph and, because FitButton elides from the right,
        # stays visible (Clear's intent still readable) when the bar is narrow.
        self._clear_all_btn = FitButton(t("✕ Clear All Images"))
        self._clear_all_btn.setHelpToolTip(
            t("Clear the image from every pane (same as each pane's ✕). "
              "The layout and the studies list are kept.")
        )
        self._clear_all_btn.clicked.connect(self._clear_all)
        row.addSpacing(8)
        row.addWidget(self._clear_all_btn)

        row.addSpacing(12)
        # "Max Image" toggle (user 2026-11-22: one button instead of the old
        # Hide Buttons / Show Buttons pair). Like the Info-tabs button its text
        # says what a click does: 「ペイン内ボタンを隠す」 while shown,
        # 「ペイン内ボタンを表示」 while hidden. Applies to ALL panes at once.
        self._hide_btns_btn = FitButton(t("Hide Pane Buttons"))
        self._hide_btns_btn.setHelpToolTip(t("Hide / show every pane's toolbars and title (hidden = the image is maximised, for presentation). Applies to all panes."))
        self._hide_btns_btn.clicked.connect(
            lambda: self._set_chrome_hidden(
                not getattr(self, "_chrome_hidden", False)))
        row.addWidget(self._hide_btns_btn)
        self._sync_chrome_buttons()

        # "Anonymous" (moved here from the Studies frame, user 2026-11-22):
        # left-click masks the case info on every display, right-click picks
        # which tags are anonymized.
        row.addSpacing(12)
        # framed while NOT anonymized (user 2026-11-28); checked = as before
        self._anon_btn = OutlineWhenOffButton(t("Anonymous"))
        self._anon_btn.setCheckable(True)
        self._anon_btn.setChecked(bool(getattr(self, "_anon", False)))
        self._anon_btn.setHelpToolTip(t('Left-click: mask patient/case info on all on-screen displays (files unchanged).\nRight-click: choose which tags to anonymize (also used by Export (Anon DICOM)).'))
        self._anon_btn.toggled.connect(self._set_anonymized)
        self._anon_btn.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self._anon_btn.customContextMenuRequested.connect(
            lambda _p: self._open_anon_settings())
        row.addWidget(self._anon_btn)

        row.addSpacing(12)
        # Global DICOM-overlay controls (apply to every pane), so they live in
        # the shell's top row instead of stacked in each viewer's toolbar.
        # "DICOM Info" unifies the old tree "DICOM Info" + image "DICOM Tags":
        #   left-click  → show/hide the on-image DICOM text;
        #   right-click → choose which tags to overlay (active pane's modality).
        # The tag-size slider sits to its right.
        self._tags_btn = FitButton(t("DICOM Info"))
        self._tags_btn.setCheckable(True)
        self._tags_btn.setChecked(not self._overlay_hidden)
        self._tags_btn.setHelpToolTip(
            t("Left-click: show/hide DICOM info on the image\n"
              "Right-click: choose which tag data to show")
        )
        # Connect AFTER setChecked so the initial state doesn't fire the toggle.
        # (the chosen panes only while some are chosen — ペイン別の表示)
        self._tags_btn.toggled.connect(self._disp_tags_btn_toggled)
        self._tags_btn.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self._tags_btn.customContextMenuRequested.connect(
            lambda _p: self._open_tag_dialog_active()
        )
        row.addWidget(self._tags_btn)
        self._tagsz_lbl = QLabel(t("Tag size:"))
        self._tagsz_lbl.setMinimumWidth(0)   # may clip when the bar is squeezed
        row.addWidget(self._tagsz_lbl)
        self._tag_font_slider = QSlider(Qt.Orientation.Horizontal)
        self._tag_font_slider.setRange(TAG_FONT_PT_MIN, TAG_FONT_PT_MAX)
        self._tag_font_slider.setValue(int(self._tag_font_pt))
        # Prefer ~110 px but allow shrinking, so the top bar can get narrow
        # enough (e.g. at 1920×1080 / 150% scaling) to free the Studies dock.
        self._tag_font_slider.setMinimumWidth(40)
        self._tag_font_slider.setMaximumWidth(110)
        self._tag_font_slider.setToolTip(t("DICOM tag text size (all panes)"))
        self._tag_font_slider.valueChanged.connect(self._disp_tag_slider_moved)
        row.addWidget(self._tag_font_slider)
        # 文字サイズ (user 2026-12-11): every OTHER on-image text (results,
        # WW/WL, angles, labels, hints, legends) in every viewer — the same
        # value as the CT panes' 結果文字サイズ slider (ui.text_scale).
        from multi_dicomviewer.ui import text_scale as _ts
        self._textsz_lbl = QLabel(t("Text size:"))
        self._textsz_lbl.setMinimumWidth(0)
        row.addWidget(self._textsz_lbl)
        self._text_size_slider = QSlider(Qt.Orientation.Horizontal)
        self._text_size_slider.setRange(_ts.PCT_MIN, _ts.PCT_MAX)
        self._text_size_slider.setSingleStep(5)
        self._text_size_slider.setPageStep(10)
        self._text_size_slider.setValue(_ts.pct())
        self._text_size_slider.setMinimumWidth(40)
        self._text_size_slider.setMaximumWidth(110)
        self._text_size_slider.setToolTip(t(
            "On-image text size except the DICOM tags (results, WW/WL, "
            "angles, labels …), all panes"))
        self._text_size_slider.valueChanged.connect(
            self._disp_text_slider_moved)
        row.addWidget(self._text_size_slider)
        # 画像の不透明度 (user 2026-12-11): the image itself (CT / XA / IVUS …)
        # faded toward black in every pane, the lines / texts on it kept —
        # Draw Point's lines seen clearly without touching WW/WL. Not saved.
        from multi_dicomviewer.ui import image_opacity as _io
        self._imgop_lbl = QLabel(t("Image opacity:"))
        self._imgop_lbl.setMinimumWidth(0)
        row.addWidget(self._imgop_lbl)
        self._img_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._img_opacity_slider.setRange(_io.PCT_MIN, _io.PCT_MAX)
        self._img_opacity_slider.setSingleStep(5)
        self._img_opacity_slider.setPageStep(10)
        self._img_opacity_slider.setValue(_io.pct())
        self._img_opacity_slider.setMinimumWidth(40)
        self._img_opacity_slider.setMaximumWidth(110)
        self._img_opacity_slider.setToolTip(t(
            "Image opacity (all panes): fades the images, not the lines and "
            "texts on them (100 % = as usual)"))
        self._img_opacity_slider.valueChanged.connect(
            self._disp_op_slider_moved)
        row.addWidget(self._img_opacity_slider)
        # ペイン別の表示 (user 2027-01-02): the four controls act on the panes
        # chosen by Shift+click on their title bars; 「表示リセット」 puts every
        # pane back to the initial display.
        _sel_tip = "\n" + t("ペインのタイトル帯を Shift+クリックで選ぶと、"
                            "選んだペインだけに効きます")
        for _w in (self._tags_btn, self._tag_font_slider,
                   self._text_size_slider, self._img_opacity_slider):
            if hasattr(_w, "setHelpToolTip"):
                _w.setHelpToolTip((getattr(_w, "_help_tip", None)
                                   or _w.toolTip()) + _sel_tip)
            else:
                _w.setToolTip(_w.toolTip() + _sel_tip)
        self._disp_reset_btn = FitButton(t("表示リセット"))
        self._disp_reset_btn.setHelpToolTip(t(
            "全てのペインの表示を初期設定に戻します：DICOM情報（起動時の設定）・"
            "タグサイズ・文字サイズ・画像の不透明度 100 %。タイトル帯の Shift+"
            "クリックで選んだペインの個別の設定と選択も解除します"))
        self._disp_reset_btn.clicked.connect(
            lambda _c=False: self._disp_reset())
        row.addWidget(self._disp_reset_btn)

        # "Settings" — a popup gathering the app-wide display preferences:
        # display count (memory cap), angio image quality (S-Cine/S-Zoom/
        # Denoise) and the CT HU colour map.
        self._settings_btn = FitButton(t("Settings"))
        self._settings_btn.setToolTip(
            t("Display count, angio image quality, CT colour map"))
        # Deep-red background (darker than the CT active-pane frame red) with
        # white text, so this settings entry clearly stands out in the top bar.
        self._settings_btn.setStyleSheet(
            "QPushButton { background:#b3121b; color:#ffffff; font-weight:bold;"
            " border:1px solid #7d0d13; border-radius:6px; padding:3px 8px; }"
            "QPushButton:hover { background:#c8202a; }")
        self._settings_btn.clicked.connect(self._open_settings)
        row.addWidget(self._settings_btn)

        # Bi/Lt/Rt lives inside each viewer's own "Plane:" bar now (per-pane),
        # so there is no global plane switch in this top bar anymore.
        # (FitButton itself is now shrinkable — Preferred policy + an icon/first-
        # char minimumSizeHint — so this bar no longer forces a large minimum
        # width on the central area, which had blocked the Studies dock from
        # widening at small logical resolutions e.g. 1920×1080 at 150% scaling.)
        row.addStretch(1)
        return bar

    def _set_chrome_hidden(self, hidden: bool) -> None:
        """Apply "Max Image" (hide toolbars) to every pane, and remember it so
        new/swapped viewers and layout changes keep the same state."""
        self._chrome_hidden = hidden
        for pane in self._panes:
            pane.set_chrome_visible(not hidden)
        self._sync_chrome_buttons()

    def _sync_chrome_buttons(self) -> None:
        """Show what the pane-buttons toggle will do next (hide / show)."""
        hidden = getattr(self, "_chrome_hidden", False)
        if hasattr(self, "_hide_btns_btn"):
            self._hide_btns_btn.setText(
                t("Show Pane Buttons") if hidden else t("Hide Pane Buttons"))

    def _chrome_left_docks(self) -> list:
        """Every dock widget currently in the LEFT Studies/Tools frame — the
        Studies tree plus any Tools panel DOCKED there (Coronary Tree, Case
        Presentation, and any future tool docked into the left area). FLOATING
        panels are excluded, so the Studies&Tools button leaves them alone. Works
        by area, not a hardcoded list, so new left-docked tools are covered."""
        from PyQt6.QtWidgets import QDockWidget
        out = []
        for d in self.findChildren(QDockWidget):
            try:
                if not d.isFloating() and self.dockWidgetArea(d) == \
                        Qt.DockWidgetArea.LeftDockWidgetArea:
                    out.append(d)
            except Exception:                        # noqa: BLE001
                pass
        return out

    def _info_tabs_pending(self) -> list:
        """The docks 「◀ 情報タブを隠す」 tucked away that are still hidden."""
        out = []
        for d in (getattr(self, "_chrome_left_hidden", None) or []):
            try:
                if d.isHidden():
                    out.append(d)
            except RuntimeError:                     # (deleted)
                pass
        return out

    def _update_info_btn_text(self) -> None:
        vis = (not self._info_tabs_pending()
               and any(d.isVisible() for d in self._chrome_left_docks()))
        self._info_btn.setText(
            t("◀ Hide Info Tabs") if vis else t("Show Info Tabs ▶"))

    def _toggle_info(self, *_a) -> None:
        """Hide / show everything in the LEFT Studies/Tools frame together — the
        Studies tree and every Tools panel docked there. Hiding remembers which
        were shown so showing restores exactly those (a panel the user had closed
        stays closed). Floating panels are untouched.

        While tucked away, a panel shown again by the app (e.g. LVモード brings
        the Coronary Tree tab forward) brings the rest back with it
        (_on_left_dock_vis); and a click with any tucked-away panel still
        hidden always RESTORES — it used to take the one shown panel for the
        「shown」 set, hide it, and from then on bring back only it: Studies
        was gone for good (user 2027-01-02, SyncCT + 情報タブ 非表示・表示)."""
        docks = self._chrome_left_docks()
        pending = self._info_tabs_pending()
        if not pending and any(d.isVisible() for d in docks):   # → hide
            self._chrome_left_hidden = [d for d in docks if d.isVisible()]
            # Only tucked away, not closed: the Coronary Tree tab keeps its
            # tree / Territory on the CT (_corotree_dock_hidden) — the VR
            # review used to vanish here (user 2026-12-13).
            self._info_tabs_collapsed = True
            self._info_toggling = True
            try:
                for d in self._chrome_left_hidden:
                    self._hook_left_dock_vis(d)
                    d.setVisible(False)
            finally:
                self._info_toggling = False
        else:                                        # → restore what was hidden
            self._info_tabs_restore(pending or docks)
        self._update_info_btn_text()

    def _info_tabs_restore(self, docks, front=None) -> None:
        """Show *docks* again (the tucked-away set), *front* kept in front."""
        self._info_tabs_collapsed = False
        self._chrome_left_hidden = []
        self._info_toggling = True
        try:
            for d in docks:
                try:
                    d.setVisible(True)
                except Exception:                    # noqa: BLE001
                    pass
            if front is not None:
                try:
                    front.raise_()
                except Exception:                    # noqa: BLE001
                    pass
        finally:
            self._info_toggling = False

    def _hook_left_dock_vis(self, d) -> None:
        """Watch *d* being shown while the info tabs are tucked away (once).
        By its Show event: the Coronary Tree dock's own visibilityChanged is
        a different signal (a vessel shown / hidden)."""
        if getattr(d, "_info_show_watch", None) is not None:
            return
        d._info_show_watch = _DockShowWatch(
            d, lambda d=d: self._on_left_dock_vis(d, True))
        d.installEventFilter(d._info_show_watch)

    def _on_left_dock_vis(self, d, vis: bool) -> None:
        """A tucked-away panel was shown by the app: bring the rest of the
        tucked-away set back with it (after this event — it stays in front),
        so it never sits alone with Studies missing."""
        if not vis or getattr(self, "_info_toggling", False):
            return
        if d not in (getattr(self, "_chrome_left_hidden", None) or []):
            return

        def _restore():
            pending = self._info_tabs_pending()
            if pending:
                self._info_tabs_restore(pending, front=d)
            else:
                self._info_tabs_collapsed = False
                self._chrome_left_hidden = []
            self._update_info_btn_text()
        QTimer.singleShot(0, _restore)

    #: Non-modal tool windows opened as their OWN owner-less taskbar window.
    #: Attribute names on self; closed together with the main window below.
    _TOOL_WINDOW_ATTRS = (
        "_coreg_win", "_multisync", "_ortho_win", "_rupture_win",
        "_dicommanager_win", "_casepres_win", "_mp_win",
    )

    def _as_taskbar_window(self, win):
        """Mark a freshly-created non-modal tool window as an independent
        top-level window. It is built owner-less (no ``parent=self``) so Windows
        gives it its OWN taskbar button + hover thumbnail — an *owned* window is
        hidden from the taskbar, so only the main window would show. The process
        AppUserModelID (set in app.main) groups them all under one app button.
        Closing the main window also closes it (see closeEvent)."""
        icon = self.windowIcon()
        if not icon.isNull():
            win.setWindowIcon(icon)
        return win

    # -------------------------------------------- maximized wider than screen
    # User 2026-12-11: sometimes the right edge of the image is cut off until
    # the window is un-maximized and maximized again. A transiently long label
    # (a file name, a progress message …) raises the layout's minimum width
    # past the screen, Qt widens the maximized window to it, and the window
    # stays that wide after the label shrinks. After a resize or a layout
    # change (the label shrinking sends no resize) settles, a maximized window wider / taller than its screen's available area is
    # maximized again (what the user did by hand) — only when its content
    # fits now, and not again within 2 s (no loop).
    _FIT_DELAY_MS = 300

    def resizeEvent(self, e):  # noqa: N802 (Qt override)
        super().resizeEvent(e)
        self._fit_schedule()

    def event(self, e):  # noqa: N802 (Qt override)
        if e.type() == QEvent.Type.LayoutRequest:
            self._fit_schedule()
        return super().event(e)

    def _fit_schedule(self) -> None:
        if not getattr(self, "_fit_pending", False):
            self._fit_pending = True
            QTimer.singleShot(self._FIT_DELAY_MS, self._fit_maximized_to_screen)

    def _fit_maximized_to_screen(self) -> bool:
        """Re-maximize when the maximized window overflows its screen.
        Returns True when it did."""
        import time
        self._fit_pending = False
        if not self.isMaximized() or self.isFullScreen() or not self.isVisible():
            return False
        scr = self.screen()
        if scr is None:
            return False
        avail = scr.availableGeometry()
        g = self.geometry()
        if g.width() <= avail.width() + 2 and g.height() <= avail.height() + 2:
            return False
        hint = self.minimumSizeHint()
        if hint.width() > avail.width() or hint.height() > avail.height():
            return False                     # the content can't fit yet
        now = time.monotonic()
        if now - getattr(self, "_fit_last", -1e9) < 2.0:
            return False
        self._fit_last = now
        self.showNormal()
        self.showMaximized()
        return True

    def closeEvent(self, e):  # noqa: N802 (Qt override)
        # SyncCT runs inside this window: the title bar's × there means "leave
        # SyncCT", not "quit the app" (user 2026-12-11) — ask, then back to
        # the normal screen; No keeps SyncCT. (File ▸ Exit — not spontaneous —
        # still quits.)
        if (e.spontaneous()
                and getattr(self, "_syncview_link", None) is not None):
            e.ignore()
            if QMessageBox.question(
                    self, t("SyncCT"),
                    t("SyncCTを終了して元のアプリ画面に戻りますが、"
                      "よろしいですか？"),
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
            ) == QMessageBox.StandardButton.Yes:
                self._stop_syncview()
            return
        # Finish any background series loads first: a QThread destroyed while
        # still running aborts the process, so stop + wait each one (the decode
        # can't be interrupted, but a load in flight at quit is rare).
        for pane in list(self._loads):
            self._cleanup_load(pane)
        # Owner-less tool windows (CoSync etc.) don't close automatically with
        # us — close them explicitly so the app actually quits (else the last
        # open one keeps the process alive) and nothing is orphaned.
        for attr in self._TOOL_WINDOW_ATTRS:
            win = getattr(self, attr, None)
            if win is not None:
                try:
                    win.close()
                except RuntimeError:
                    pass          # already destroyed by Qt — fine
        # Finalize each VTK CT render window while its native window is still
        # valid, so VTK releases its GL context cleanly instead of flooding the
        # terminal with "wglMakeCurrent failed ... invalid handle (code 6)" when
        # Qt destroys the HWNDs first during teardown. Duck-typed: only the VTK
        # CT viewer defines finalize_gl (pygfx / QPainter viewers have none).
        for pane in self._panes:
            for viewer in pane.all_viewers():
                fin = getattr(viewer, "finalize_gl", None)
                if callable(fin):
                    fin()
        super().closeEvent(e)

    def _shown_panes(self) -> list:
        """Panes currently on screen, in display (reading) order. 1×1 shows the
        active pane; every other layout shows the selected master-grid rectangle
        (``self._layout_cells``), so each pane keeps its on-screen position no
        matter which layout you switch from."""
        if self._layout_key == "1x1":
            a = self._active if self._active is not None else self._order[0]
            return [a]
        return [self._order[i] for i in self._layout_cells]

    def _current_layout_rect(self):
        """The applied layout as a 0-based inclusive master-grid rectangle. For
        1×1 it is the active pane's cell; otherwise the bounding rect of the
        shown cells."""
        if self._layout_key == "1x1":
            if self._active in self._order:
                r, c = divmod(self._order.index(self._active), _MAX_GRID_COLS)
            else:
                r = c = 0
            return (r, c, r, c)
        rc = [divmod(i, _MAX_GRID_COLS) for i in self._layout_cells]
        rows = [x[0] for x in rc]
        cols = [x[1] for x in rc]
        return (min(rows), min(cols), max(rows), max(cols))

    def _refresh_layout_picker(self) -> None:
        """Before the picker pops up: highlight the current layout rectangle and
        shade each cell by whether its pane holds data."""
        self._layout_picker.set_occupancy(self._pane_occupancy())
        self._layout_picker.set_current_rect(*self._current_layout_rect())

    def _layout_btn_text(self) -> str:
        # The picker is now hover-driven (no setMenu → no native arrow), so add
        # a ▾ to the caption to keep the dropdown affordance: "Layout  2×3 ▾".
        return f"{t('Layout')}  {self._layout_key.replace('x', '×')} ▾"

    def _open_layout_menu_hover(self) -> None:
        """Hovering the Layout button pops the grid picker just below it, with
        the loaded-pane shading already applied (refresh BEFORE showing so the
        first paint isn't the unshaded grid)."""
        if self._layout_menu.isVisible():
            return
        self._refresh_layout_picker()
        pos = self._layout_btn.mapToGlobal(
            QPoint(0, self._layout_btn.height()))
        self._layout_menu.popup(pos)
        # Force an immediate repaint with the fresh occupancy — the menu's
        # deferred first paint could otherwise show the grid before the shading.
        self._layout_picker.repaint()

    def _layout_auto_fit(self) -> None:
        """Double-click the Layout button → show the SMALLEST master-grid
        rectangle that contains every pane currently holding an image (a single
        image → 1×1). Reuses the picker's commit path so off-origin blocks and
        the 1×1 case work exactly as a manual drag would."""
        self._layout_menu.hide()
        occ = self._pane_occupancy()
        if not occ:
            return                       # nothing loaded → leave the layout as-is
        rows = [r for r, _c in occ]
        cols = [c for _r, c in occ]
        self._on_layout_picked(min(rows), min(cols), max(rows), max(cols))

    def _on_layout_picked(self, r0: int, c0: int, r1: int, c1: int) -> None:
        """A rectangle was dragged in the visual grid picker → show exactly that
        (possibly non-top-left) block of master cells. A single cell → 1×1 of
        that pane."""
        self._layout_menu.hide()
        rows, cols = r1 - r0 + 1, c1 - c0 + 1
        if rows == 1 and cols == 1:
            cell = r0 * _MAX_GRID_COLS + c0
            if 0 <= cell < len(self._order):
                self._set_active_pane(self._order[cell])
            self._apply_layout("1x1")
            return
        cells = [rr * _MAX_GRID_COLS + cc
                 for rr in range(r0, r1 + 1) for cc in range(c0, c1 + 1)]
        self._apply_layout(f"{rows}x{cols}", cells)

    def _maximize_pane(self, pane: ViewerPane) -> None:
        """1×1 button / double-click on a pane → show only that pane (1×1).
        Make it the active pane first so _apply_layout('1x1') shows it."""
        self._set_active_pane(pane)
        self._apply_layout("1x1")

    def _pane_occupancy(self) -> set:
        """0-based (row, col) master-grid cells whose backing pane holds data —
        fed to the layout picker so loaded panes shade bright, empty ones dark.
        Cell (r, c) maps to the same canonical pane _apply_layout places there
        (self._order[r * _MAX_GRID_COLS + c])."""
        occ = set()
        for idx, pane in enumerate(self._order):
            if pane.has_data():
                occ.add(divmod(idx, _MAX_GRID_COLS))
        return occ

    def _clear_pane_splitters(self) -> None:
        """Reparent every pane out of its row splitter (so deleting the splitters
        can't destroy the panes), drop the splitters, and clear any direct 1×1
        placement — leaving a clean grid for _apply_layout to rebuild."""
        for pane in self._panes:
            pane.setParent(self._grid_host)          # rescue from any splitter
        for sp in getattr(self, "_pane_splitters", []):
            self._grid.removeWidget(sp)
            sp.setParent(None)
            sp.deleteLater()
        self._pane_splitters = []
        for pane in self._panes:
            self._grid.removeWidget(pane)            # any 1×1 direct placement

    def _apply_layout(self, key: str, cells=None) -> None:
        # A SyncCT link binds two SHOWN CT panes; a re-layout can hide or
        # rearrange them, so drop the link (the user re-enables it once the two
        # CTs are side by side again).
        if getattr(self, "_syncview_link", None) is not None:
            self._stop_syncview()
        self._layout_key = key
        _oplog(f"layout {key}")
        rows, cols, count = _LAYOUTS[key]
        # Which master cells to show: the passed rectangle, or the top-left
        # R×C block (default / backward-compatible).
        self._layout_cells = list(cells) if cells is not None \
            else list(_LAYOUT_CELLS[key])
        if hasattr(self, "_layout_btn"):
            self._layout_btn.setText(self._layout_btn_text())

        # Detach every pane + drop the old row splitters, then rebuild.
        self._clear_pane_splitters()
        for pane in self._panes:
            pane.setVisible(False)
        full = key == "1x1"
        self._grid.setSpacing(0 if full else 2)
        if full:
            # 1×1 shows the active pane WITHOUT disturbing self._order, so
            # returning to a grid restores the canonical arrangement.
            shown = self._active if self._active is not None else self._order[0]
            self._grid.addWidget(shown, 0, 0)
            shown.setVisible(True)
            shown.set_full_bleed(True)
        else:
            # One horizontal QSplitter per row (spanning all columns): its column
            # dividers are draggable and INDEPENDENT of the other rows. The grid
            # still gives every row equal height (row stretch below).
            for r in range(rows):
                sp = QSplitter(Qt.Orientation.Horizontal)
                sp.setChildrenCollapsible(False)   # keep the ≥50% image floor
                sp.setHandleWidth(6)
                for c in range(cols):
                    pane = self._order[self._layout_cells[r * cols + c]]
                    sp.addWidget(pane)
                    sp.setStretchFactor(c, 1)
                    pane.setVisible(True)
                    pane.set_full_bleed(False)
                saved = self._split_sizes.get((key, r))
                if saved and len(saved) == cols:
                    sp.setSizes(saved)             # restore the dragged widths
                else:
                    sp.setSizes([1000] * cols)     # equal by default
                sp.splitterMoved.connect(
                    lambda _p, _i, k=key, rr=r, s=sp:
                    self._split_sizes.__setitem__((k, rr), s.sizes()))
                self._grid.addWidget(sp, r, 0, 1, cols)
                self._pane_splitters.append(sp)
        # Reset stretch on ALL grid lines (up to the largest layout, 2×3): a
        # leftover stretch on a now-empty row/col from a bigger layout would
        # otherwise still reserve space, shrinking the panes on the way back.
        for r in range(_GRID_MAX_ROWS):
            self._grid.setRowStretch(r, 1 if r < rows else 0)
        for c in range(_GRID_MAX_COLS):
            self._grid.setColumnStretch(c, 1 if c < cols else 0)

        if full:
            # 1×1: the shown pane is the only one visible — keep it active.
            shown = self._active if self._active is not None else self._order[0]
            self._set_active_pane(shown)
        else:
            shown = self._shown_panes()
            if self._active not in shown:
                self._set_active_pane(shown[0])
            else:
                self._set_active_pane(self._active)
        # Compact transport (half-height) on every multi-row layout so the
        # Play/seek strip doesn't eat the smaller panes; re-apply the shared
        # Max-Image state too (panes were detached/re-shown above).
        compact = rows >= 2
        for pane in self._panes:
            pane.set_compact(compact)
            pane.set_chrome_visible(not self._chrome_hidden)
        # IVUS long-axis is only usable (and only safe) in 1x1 — in a small
        # multi-pane cell the strip is uselessly tiny and its rebuild is the
        # heaviest op / main freeze source. Disable it everywhere but 1x1
        # (force-hides any open strip).
        self._sync_long_axis_gate()
        # "Pane →" flips the fullscreen 1×1 view to the next loaded pane, so it
        # only makes sense in 1×1 — grey it out in every multi-pane layout.
        if hasattr(self, "_pane_step_btn"):
            self._pane_step_btn.setEnabled(self._layout_key == "1x1")
        # Bi/Lt/Rt is per-pane (each viewer's own "Plane:" bar), so a grid
        # change never overrides any pane's plane choice — a pane left on
        # "Bi" keeps showing both planes here too (just smaller).
        self._sync_layout_gate()      # MultiSync menu = only in multi-pane
        # A layout change re-shows each pane → every visible CT viewer re-runs
        # its oblique-MPR reslice on the UI thread via showEvent (deferred one
        # event-loop turn). With 2 live CT that is up to 4 reslices of ~0.7 GB
        # volumes back-to-back, so the window looks frozen for a beat. Show a
        # busy cursor that SPANS those deferred reslices — the restore is queued
        # AFTER each showEvent's singleShot refresh (FIFO), so it clears once
        # they finish — so the pause reads as "working", not hung.
        if any(_is_ct(p.current_viewer()) for p in self._shown_panes()):
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            QTimer.singleShot(0, QApplication.restoreOverrideCursor)

    def _sync_long_axis_gate(self) -> None:
        """Allow the IVUS long-axis only in the 1x1 layout; disable it in every
        multi-pane layout on every IVUS viewer in every pane."""
        allowed = self._layout_key == "1x1"
        for pane in self._panes:
            for v in pane.all_viewers():
                if hasattr(v, "set_long_axis_allowed"):
                    v.set_long_axis_allowed(allowed)

    def _swap_panes(self, src_index: int, dest_index: int) -> None:
        """Swap two panes' grid slots (drag a pane title onto another)."""
        if src_index == dest_index:
            return
        src = self._panes[src_index]
        dest = self._panes[dest_index]
        i, j = self._order.index(src), self._order.index(dest)
        self._order[i], self._order[j] = self._order[j], self._order[i]
        self._apply_layout(self._layout_key, self._layout_cells)

    def _cycle_active_pane(self) -> None:
        """"Pane →" button: advance to the next pane, wrapping the last back to
        the first (endless loop).

        In a multi-pane grid it moves the active-pane highlight through the
        on-screen cells in reading order (left→right, then the next row's left),
        cycling over _shown_panes() (already in reading order).

        In the single-pane 1×1 layout there is only one cell, so instead it
        flips the FULLSCREEN view to the next pane that holds an image (a
        "next image" flipper) — otherwise the button would do nothing there."""
        if self._layout_key == "1x1":
            loaded = [p for p in self._order if p.has_data()]
            if len(loaded) <= 1:
                return
            try:
                i = loaded.index(self._active)
            except ValueError:
                i = -1
            self._set_active_pane(loaded[(i + 1) % len(loaded)])
            self._apply_layout("1x1")     # re-render so the new pane fills 1×1
            return
        shown = self._shown_panes()
        if len(shown) <= 1:
            return
        try:
            i = shown.index(self._active)
        except ValueError:
            i = -1
        self._set_active_pane(shown[(i + 1) % len(shown)])

    def _set_active_pane(self, pane: ViewerPane) -> None:
        self._active = pane
        self._touch_pane(pane)
        self._refresh_active_pane_border()
        self._sync_xa_shortcuts()
        self._follow_active_pane()
        # Catch-all for dock-side changes with no signal (dock closed / reopened,
        # tree saved, FullLv loaded from the panel): re-sync on pane activation.
        self.refresh_ct_mode_bars()

    def _refresh_active_pane_border(self) -> None:
        """Highlight the active pane — EXCEPT in SyncCT, where operations drive
        both panes so there is no single 'active' pane (the border is dropped)."""
        sync = getattr(self, "_syncview_active", False)
        for p in self._panes:
            p.set_active((not sync) and p is self._active and p.isVisible())

    # ------------------------------------------------- memory cap (LRU sleep)
    def _load_live_caps(self) -> dict:
        """Per-modality 'live at once' caps as {Modality: n}, from user settings.
        Beyond a cap the least-recently-used pane of that modality is frozen to
        a still and its memory freed — so opening many large CTs / angios can't
        exhaust RAM (the cause of the hard crash when 3 CT + 11 XA were open)."""
        caps = settings.load_live_caps()
        # Historically CT was HARD-CAPPED to 1 live here: a 2nd/3rd live CT pane
        # can exhaust the GL context/GPU (earlier CT panes go BLACK) or the RAM
        # (force-quit). LVEF needs two phases (ED/ES) side by side, so the cap is
        # now the user's own "Display count → CT panes" setting (default 1),
        # gated behind an explicit warning in the Settings dialog when they raise
        # it to ≥2. Over-cap panes still fall back to a memory-light still, and
        # _free_live_for_incoming + the memory budget still protect against huge
        # volumes piling up. Angio / IVUS (plain-Qt canvas, no GL) have no
        # count cap any more (2026-12-09) — the memory budget alone limits them.
        return {Modality.CT: caps["CT"]}

    @staticmethod
    def _pane_mem(p) -> int:
        """Estimated RAM (bytes) of *p*'s live series (core.mem_budget)."""
        return int(getattr(p, "_volume_bytes", 0) or 0)

    def _live_panes(self, exclude=None) -> list:
        """Live panes (any modality, not loading), least-recently-used first."""
        out = [p for p in self._panes
               if p is not exclude and self._pane_live_modality(p) is not None
               and p not in self._loads]
        out.sort(key=lambda p: self._pane_touch.get(p, 0))
        return out

    def _fit_mem_budget(self, incoming: int = 0, exclude=None,
                        keep=None) -> bool:
        """Demote the least-recently-used live angio / IVUS panes (never
        *keep* / *exclude*) until the live total plus *incoming* bytes fits
        the memory budget. A 3DCT is never demoted by the budget (user
        2026-12-21: with 4 live 3DCT panes set, the Mac's budget left only 2
        live — the 3DCT count of Settings alone decides; _enforce_live_caps)
        but its memory still counts in the total. False when it still does
        not fit — the status bar says so."""
        budget = int(getattr(self, "_mem_budget", 0) or 0)
        if budget <= 0:
            return True
        live = self._live_panes(exclude=exclude)
        total = int(incoming) + sum(self._pane_mem(p) for p in live)
        for p in list(live):
            if total <= budget:
                break
            if p is keep or self._pane_lv_busy(p):
                continue
            if self._pane_live_modality(p) == Modality.CT:
                continue                  # 3DCT: the count cap only
            mem = self._pane_mem(p)
            if p.demote_to_still(getattr(p, "_series_ref", None)):
                total -= mem
        if total > budget:
            msg = t("表示中の画像がメモリ予算（{b:.1f} GB）を超えています（推定 "
                    "{u:.1f} GB）。3DCT はメモリ予算では静止画にしません（同時に"
                    "表示する数は Settings の3DCT 同時操作画面数で決まります）。",
                    b=budget / 1024 ** 3, u=total / 1024 ** 3)

            def _show():
                try:
                    self.statusBar().showMessage(msg, 15000)
                except Exception:                        # noqa: BLE001
                    pass
            _show()
            # …and again once the load in progress has posted its own
            # "Loaded …" line, so the warning is what stays on screen.
            QTimer.singleShot(0, _show)
            return False
        return True

    def _touch_pane(self, pane: ViewerPane) -> None:
        """Stamp *pane* as most-recently-used on the LRU clock."""
        self._use_seq += 1
        self._pane_touch[pane] = self._use_seq

    def _pane_live_modality(self, pane: ViewerPane):
        """The modality whose data *pane* currently holds live (not a still),
        or None if the pane is empty / frozen / still loading."""
        if pane.is_still() or pane.current_viewer() is None:
            return None
        s = getattr(pane, "_series_ref", None)
        return s.modality if s is not None else None

    def _pane_lv_busy(self, p) -> bool:
        """True if the pane's live viewer is in an active LV analysis session.
        Such a pane must NOT be auto-demoted to a still: the LV state (mode,
        long axis, traced borders, computed volume) isn't captured by the
        snapshot, so demoting garbles the frozen image and loses the whole
        session (reported when a 3rd CT pushed an LV pane over the live cap)."""
        v = getattr(p, "_cur_viewer", None)
        try:
            return bool(v is not None and hasattr(v, "lv_active")
                        and v.lv_active())
        except Exception:
            return False

    def _enforce_live_caps(self, keep: ViewerPane) -> None:
        """Demote least-recently-used live panes to frozen stills until each
        modality is within its _LIVE_CAP. *keep* (the just-loaded/active pane)
        is never demoted, nor is a pane mid-LV-analysis. A pane with a load in
        flight is left alone."""
        for mod, cap in self._live_cap.items():
            if not cap:
                continue
            live = [p for p in self._panes
                    if self._pane_live_modality(p) == mod
                    and p not in self._loads]
            if len(live) <= cap:
                continue
            # Oldest first; never touch the pane we want to keep. Iterate a copy
            # so removing from `live` mid-loop doesn't skip the next candidate.
            live.sort(key=lambda p: self._pane_touch.get(p, 0))
            for p in list(live):
                if len(live) <= cap:
                    break
                if p is keep or self._pane_lv_busy(p):
                    continue                      # protect the active LV session
                if p.demote_to_still(getattr(p, "_series_ref", None)):
                    live.remove(p)
        self._fit_mem_budget(keep=keep)           # …and the memory budget

    def _free_live_for_incoming(self, incoming_pane: ViewerPane,
                                modality, incoming_bytes: int = 0) -> None:
        """Demote the least-recently-used OTHER live panes of *modality* to
        stills — freeing their volume + GPU memory — BEFORE the incoming pane
        builds its own (possibly large) volume.

        Without this, loading a 2nd big CT builds its ~0.7 GB VTK volume while
        the outgoing CT is still live, so the peak holds BOTH and the GPU/RAM
        exhausts → the new pane renders black and the only recovery was an app
        restart (which loses the whole session). Freeing first means the build
        has the memory it needs.

        Two limits are enforced (oldest demoted first):
          * the COUNT cap — keep at most cap-1 others (the incoming makes cap);
          * the MEMORY budget — angio / IVUS panes are freed, oldest first,
            until the live total (incl. the incoming one) fits; a 3DCT is not
            freed by the budget (user 2026-12-21), only by the count cap.
        The post-build _enforce_live_caps still runs for the general case."""
        others = [p for p in self._panes
                  if p is not incoming_pane
                  and self._pane_live_modality(p) == modality
                  and p not in self._loads
                  and not self._pane_lv_busy(p)]    # never demote an LV session
        others.sort(key=lambda p: self._pane_touch.get(p, 0))   # oldest first

        def _demote_oldest() -> bool:
            if not others:
                return False
            p = others.pop(0)
            p.demote_to_still(getattr(p, "_series_ref", None))
            return True

        cap = self._live_cap.get(modality)
        if cap:                                  # count cap: leave room for one
            while len(others) > cap - 1 and _demote_oldest():
                pass
        # The memory budget is shared by every live pane (any modality):
        # *incoming_bytes* is the incoming series' estimated RAM.
        self._fit_mem_budget(incoming=int(incoming_bytes),
                             exclude=incoming_pane)

    def _free_pane_ct_for_reload(self, pane: ViewerPane) -> None:
        """DISPOSE *pane*'s cached CT viewer before it loads a new CT in the same
        pane, so the load gets a FRESH viewer — exactly like a never-used pane,
        which is the only case that worked. Reusing a CT viewer that was cleared
        (by the ✕ / reset, or a previous load) left its GL/GPU render surface in a
        state that rendered the next CT BLACK; rebuilding sidesteps that AND frees
        the old ~0.7 GB volume. Scoped to CT (XA/IVUS render via QPainter, no GL
        surface, so they stay cached). No-op if the pane has no CT viewer yet
        (a genuinely first load already gets a fresh one)."""
        try:
            v = pane._viewers.pop(Modality.CT, None)
        except Exception:                                # noqa: BLE001
            v = None
        if v is None:
            return
        _oplog(f"CT viewer freed (pane {getattr(pane, 'index', -1) + 1})")
        try:
            v.clear()                    # free the volume/GPU before teardown
        except Exception:                # noqa: BLE001
            pass
        # Release each VTK render window's GL context NOW, while the widget is
        # still parented and its native HWND is valid. Otherwise the deleteLater()
        # below tears the render windows down AFTER setParent(None) has
        # invalidated the handle, and VTK floods the terminal with
        # 'wglMakeCurrent failed in MakeCurrent()/Clean() ... (code 6)' — the flood
        # the user saw on opening a 2nd 3-D CT. Duck-typed: only the VTK CT viewer
        # defines finalize_gl (pygfx / QPainter viewers have no GL surface).
        fin = getattr(v, "finalize_gl", None)
        if callable(fin):
            try:
                fin()
            except Exception:            # noqa: BLE001
                pass
        if pane._cur_viewer is v:
            pane._cur_viewer = None
        try:
            pane._stack.removeWidget(v)
            v.setParent(None)
            v.deleteLater()
        except Exception:                # noqa: BLE001
            pass
        # CRITICAL: forget which series this pane was showing. The CT viewer is
        # GONE, but the pane's _shown_uid still named the old series — so the
        # re-display logic (_coronary_display_uid / coronary_show_ct's "already
        # shown" shortcut) believed the CT was still on screen and NEVER re-opened
        # it, leaving an empty BLACK pane (the LVモード / CoronaryTreeモード black
        # screen). Clearing it forces a genuine re-open. _finish_open_series — the
        # other caller — re-sets the shown series right after, so this is safe.
        try:
            pane.set_shown_series(None)
        except Exception:                # noqa: BLE001
            pass

    def _warn_ct_over_cap_with_lv(self, incoming_pane: ViewerPane,
                                  modality) -> None:
        """When a new 3DCT would push the live-CT count past the cap AND the
        other live CT panes hold LV analysis data (so they can't be demoted to
        free memory), warn that the new CT may fail (e.g. black) and that
        Exiting an earlier CT's analysis frees things up. Shown once per such
        over-cap situation to avoid nagging."""
        if modality != Modality.CT:
            return
        cap = self._live_cap.get(Modality.CT) or 1
        protected = [p for p in self._panes
                     if p is not incoming_pane
                     and self._pane_live_modality(p) == Modality.CT
                     and p not in self._loads
                     and self._pane_lv_busy(p)]
        # The incoming CT makes len(protected)+1 live CTs; over the cap means the
        # protected (LV-data) panes blocked freeing → memory may be tight.
        if len(protected) + 1 <= cap:
            self._ct_over_cap_warned = False
            return
        if getattr(self, "_ct_over_cap_warned", False):
            return
        self._ct_over_cap_warned = True
        QMessageBox.information(
            self, t("3DCT"),
            t("表示中の3DCTが解析データ（弁 / Epi / Blood-Endo）を保持しているため、"
              "新しい3DCTの表示で問題（黒表示など）が発生する場合があります。\n\n"
              "問題が発生した場合は、先に表示していた3DCTの解析を Exit で終了して"
              "からお試しください。"))

    def _promote_pane(self, pane: ViewerPane) -> None:
        """A frozen still pane was interacted with → reload its series (its
        view rebuilds; the LRU cap then frees whatever is now oldest). The
        still state is cleared by show_series only once the reload SUCCEEDS, so
        a failed load leaves the frozen image in place and the user can retry."""
        if not pane.is_still() or pane in self._loads:
            return
        series = pane._still_series
        if series is None:
            return
        self._set_active_pane(pane)
        self._open_series(series, pane)

    def _follow_active_pane(self) -> None:
        """Make the browser reflect whatever the ACTIVE pane shows: highlight
        its series in the tree + thumbnail grid, or blank the browser when the
        pane is empty. Silent (no series_chosen) so the pane is never reloaded.

        Called whenever the target pane changes OR its contents change (load /
        ✕ clear), so the Studies dock always mirrors the targeted pane."""
        uid = self._active.shown_series_uid()
        se = self._series_by_uid.get(uid) if uid else None
        if se is not None:
            self.browser.sync_to_series(se)
        else:
            # Empty pane targeted → blank the browser (don't leave the
            # previously-targeted pane's thumbnail showing).
            self.browser.show_empty()

    def _on_pane_cleared(self, pane: ViewerPane) -> None:
        """A pane's ✕ emptied it (layout kept). Re-sync the features that
        depend on pane contents: the cine shortcuts and the MultiSync gate."""
        self._sync_xa_shortcuts()
        self._sync_layout_gate()
        # ✕ emits `activated` (so the cleared pane becomes active) BEFORE it
        # resets, so the browser was last followed while the old series still
        # showed. Now that the active pane is empty, blank the browser.
        if pane is self._active:
            self._follow_active_pane()

    # --------------------------------------------------- series navigation
    def _build_shortcuts(self) -> None:
        # Cine (XA/IVUS) keys. They are app-wide QShortcuts, so they
        # would otherwise swallow S / T / R / D / W / V before a focused
        # CT pane sees them — keep them enabled only while the active
        # pane is showing a cine viewer (see _sync_xa_shortcuts).
        # Series-navigation keys work on BOTH cine and CT panes (gated
        # separately in _sync_xa_shortcuts; _nav_active routes to the
        # active pane's kind). F and A are free on CT (its tool keys are
        # Z/V/R/S/G/T/W + C).
        self._nav_shortcuts = []
        self._nav_shift_scs = []        # Shift+F/Shift+A — disabled while the Case
        #                                 Presentation panel is open (it reuses them)
        for key, fn in (
            ("F", lambda: self._nav_active("next")),
            ("A", lambda: self._nav_active("prev")),
            # Shift = jump to the END / START of the series list, so F/A step one
            # and Shift+F/Shift+A go to last/first. Everything is on the F/A
            # family (no Home/End) per user request. While Case Presentation is
            # open these two are DISABLED so the panel's Shift+F/A (次/前シリーズ)
            # take over without a Qt ambiguity (see _sync_casepres_nav).
            ("Shift+F", lambda: self._nav_active("last")),
            ("Shift+A", lambda: self._nav_active("first")),
        ):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(fn)
            self._nav_shortcuts.append(sc)
            if key.startswith("Shift+"):
                self._nav_shift_scs.append(sc)
        self._xa_shortcuts = []
        for key, fn in (
            # Cine transport layout (user spec):
            #   T, R = step +1 frame   (R duplicates T for two-handed use)
            #   E    = step -1 frame
            #   D    = play / 2× toggle (cycles 1×→2×→1× on the second
            #          press, starts at 1× when stopped)
            #   S    = stop
            #   W    = Window/Level (open the W/L popup)
            #   V    = ECG show/hide on XA · IVUS long-axis show/hide on IVUS
            #          (context-split by the active pane's modality — the two
            #          never collide, and long-axis exists only on IVUS)
            ("T", lambda: self._xa_step(+1)),
            ("R", lambda: self._xa_step(+1)),
            ("E", lambda: self._xa_step(-1)),
            ("D", lambda: self._xa_play_speed_toggle()),
            ("S", lambda: self._xa_stop()),
            ("W", lambda: self._xa_wl()),
            ("V", lambda: self._xa_v_key()),
            ("Z", lambda: self._xa_zoom(True)),
            ("Shift+Z", lambda: self._xa_zoom(False)),
        ):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(fn)
            self._xa_shortcuts.append(sc)
        # SyncCT tool keys: the shared toolbar's tools need keyboard access too.
        # App-wide QShortcuts ENABLED ONLY while SyncCT is active (both panes
        # are CT then, so the cine keys are disabled → no clash), routed to
        # _sv_tool so BOTH CTs switch and the shared bar updates. Disabled
        # otherwise, so each CT viewer's own keyPressEvent keeps handling
        # Z/V/R/S/G/T/W when not in SyncCT.
        self._sv_tool_shortcuts = []
        for key, tool in (("Z", "ZOOM"), ("V", "MOVE"), ("R", "ROTATE"),
                          ("S", "SPIN"), ("G", "PAGING"), ("T", "THICK"),
                          ("W", "WL")):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(lambda _=False, n=tool: self._sv_tool(n))
            sc.setEnabled(False)
            self._sv_tool_shortcuts.append(sc)
        # CT tool keys (user 2026-12-01: R etc. sometimes did nothing — a
        # key reached the CT only while its image had the focus; after a
        # click in the vessel list / a button / the W/L combo it went
        # there). Window-wide, ENABLED ONLY while the active pane shows a CT
        # (not SyncCT: its own keys above) — the cine keys are off then, so
        # no clash; routed to the active CT. A text box (FixName, a name
        # being edited, a number field) still takes the letters it types.
        self._ct_key_shortcuts = []
        for key in ("Z", "V", "R", "S", "G", "T", "W", "C", "D"):
            sc = QShortcut(QKeySequence(key), self)
            # the main window only: MultiReg's own window keeps its Z / W
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(lambda _=False, k=key: self._ct_tool_key(k))
            sc.setEnabled(False)
            self._ct_key_shortcuts.append(sc)
        self._sync_xa_shortcuts()

    def _ct_tool_key(self, ch: str) -> None:
        """A CT tool key → the active pane's CT viewer (tool_key)."""
        v = self._active.current_viewer() if self._active is not None \
            else None
        if _is_ct(v) and hasattr(v, "tool_key"):
            try:
                v.tool_key(ch)
            except Exception:                            # noqa: BLE001
                traceback.print_exc()

    def _sv_set_tool_shortcuts(self, on: bool) -> None:
        """Enable the SyncCT tool keys (Z/V/R/S/G/T/W → _sv_tool) only while
        SyncCT is active."""
        for sc in getattr(self, "_sv_tool_shortcuts", []):
            sc.setEnabled(bool(on))

    def _sync_xa_shortcuts(self) -> None:
        v = self._active.current_viewer()
        # While SyncCT is active the cine keys must stay OFF even if a cine pane
        # is somehow active, so they can't collide with the SyncCT tool keys
        # (two enabled ApplicationShortcuts on one key = neither fires).
        on = _is_cine(v) and not getattr(self, "_syncview_active", False)
        for sc in getattr(self, "_xa_shortcuts", []):
            sc.setEnabled(on)
        # F/A and Shift+F/Shift+A also navigate CT panes (CT never sees these
        # letters for tools, so enabling them app-wide is safe there too).
        # Shift+F / Shift+A stay OFF while Case Presentation is open (user
        # 2026-12-23: its 次/前 Shift+F / A did nothing — a change of the
        # active pane turned these back on, two app-wide shortcuts on one
        # key, and Qt fires neither)
        cp_open = self._casepres_open()
        shift = set(getattr(self, "_nav_shift_scs", []))
        for sc in getattr(self, "_nav_shortcuts", []):
            sc.setEnabled((on or _is_ct(v))
                          and not (cp_open and sc in shift))
        ct_on = (_is_ct(v) and hasattr(v, "tool_key")
                 and not getattr(self, "_syncview_active", False))
        for sc in getattr(self, "_ct_key_shortcuts", []):
            sc.setEnabled(ct_on)
        # Orthogonal-View depends on the active viewer being XA — refresh
        # its gate whenever the active pane / viewer changes.
        self._sync_layout_gate()

    def _xa_pane(self) -> ViewerPane | None:
        """Pane currently showing a cine (XA or IVUS) — the active one if
        it is, else the first that is."""
        if _is_cine(self._active.current_viewer()):
            return self._active
        for p in self._panes:
            if p.isVisible() and _is_cine(p.current_viewer()):
                return p
        return None

    def _ct_pane(self) -> ViewerPane | None:
        """Pane currently showing a CT — the active one if it is, else the
        first visible one that is (mirrors _xa_pane)."""
        if _is_ct(self._active.current_viewer()):
            return self._active
        for p in self._panes:
            if p.isVisible() and _is_ct(p.current_viewer()):
                return p
        return None

    def _xa(self) -> XAViewer | None:
        p = self._xa_pane()
        v = p.current_viewer() if p else None
        return v if _is_cine(v) else None

    def _xa_play(self, on: bool) -> None:
        v = self._xa()
        if v is not None:
            (v.play if on else v.stop)()

    def _xa_play_toggle(self) -> None:
        v = self._xa()
        if v is None:
            return
        # The play_btn is checkable; flipping it triggers _toggle_play.
        v.play_btn.setChecked(not v.play_btn.isChecked())

    def _xa_step(self, delta: int) -> None:
        """T / R = step one frame forward / back. Also stops playback so
        the user can scrub past the end of a cine without it wrapping."""
        v = self._xa()
        if v is None:
            return
        v.step_frame(int(delta))

    def _xa_play_speed_toggle(self) -> None:
        """D = play / 2× toggle. Stopped → start at 1×. Playing 1× →
        switch to 2×. Playing 2× → switch back to 1× (stays playing).
        Use S to stop."""
        v = self._xa()
        if v is None:
            return
        v.toggle_play_speed()

    def _xa_stop(self) -> None:
        """S = stop. (Pure stop — restart with D.)"""
        v = self._xa()
        if v is None:
            return
        v.stop()
        v.play_btn.setChecked(False)

    def _xa_wl(self) -> None:
        """W = open the Window/Level popup for the active cine pane (same
        popup as the image right-click ▸ Change W/L)."""
        v = self._xa()
        if v is not None and hasattr(v, "show_wl_dialog"):
            v.show_wl_dialog()

    def _xa_v_key(self) -> None:
        """V = ECG strip on an XA pane, IVUS long-axis on an IVUS pane.

        The two features never overlap — long-axis exists only in the IVUS
        viewer and ECG is an XA feature — so one key can serve both, split by
        the active cine pane's modality (handles_modality). This keeps V a
        left-hand key for both and frees us from a right-hand key."""
        v = self._xa()
        if v is None:
            return
        if getattr(v, "handles_modality", "") == "IVUS":
            self._ivus_toggle_long_axis()
        else:
            self._xa_toggle_ecg()

    def _xa_toggle_ecg(self) -> None:
        """V (on an XA pane) = toggle the ECG waveform strip. The strip is built
        per series from the DICOM WaveformSequence when present; on a
        series without ECG the button just stays hidden with a status
        message."""
        v = self._xa()
        if v is None:
            return
        v.toggle_ecg()

    def _ivus_toggle_long_axis(self) -> None:
        """V (on an IVUS pane) = toggle the IVUS long-axis (longitudinal)
        view. No-op on XA — the long-axis only makes sense for an IVUS
        pull-back (V does ECG there instead, via _xa_v_key)."""
        v = self._xa()
        if v is None or getattr(v, "handles_modality", "") != "IVUS":
            self.statusBar().showMessage(
                t("Long-axis view is IVUS-only.")
            )
            return
        if not getattr(v, "_la_allowed", True):
            self.statusBar().showMessage(
                t("Long-axis view is available only in single-pane (1x1) layout.")
            )
            return
        v.toggle_long_axis()

    def _xa_zoom(self, zoom_in: bool) -> None:
        v = self._xa()
        if v is None:
            return
        (v.zoom_in if zoom_in else v.zoom_out)()

    def _nav_active(self, where: str) -> None:
        """F/A/Home/End: navigate by the ACTIVE pane's kind — a CT pane
        steps through the study's CT series, otherwise the cine list.

        Exception: while a CT pane is LV-tracing, A/F (prev/next) step the
        long-axis plane instead of the series list — the viewer's lv_nav_key
        claims the key and we stop here."""
        v = self._active.current_viewer()
        if _is_ct(v):
            # In CPR mode, A/F step the edit points and Shift+A/F jump to first/last
            # (not the series) — the viewer claims the key.
            if hasattr(v, "cpr_key_nav") and v.cpr_key_nav(where):
                return
            if hasattr(v, "lv_nav_key") and v.lv_nav_key(where):
                return
            self._nav_ct(where)
        else:
            self._nav_xa(where)

    def _nav_xa(self, where: str) -> None:
        self._nav_pane_series(self._xa_pane(), where)

    def _nav_ct(self, where: str) -> None:
        self._nav_pane_series(self._ct_pane(), where)

    def _nav_pane_series(self, xp, where: str) -> None:
        _oplog(f"series step {where} (pane "
               f"{getattr(xp, 'index', -1) + 1})")
        # Step within the SAME modality as the pane (XA among XA, IVUS
        # among IVUS, CT among CT, NM among NM, …), inside that pane.
        # The navigation key comes from the SERIES currently shown (its raw
        # kind) — not the viewer's handles_modality — so kinds that SHARE a
        # viewer still step through their own kind only: OCT/OFDI use the IVUS
        # viewer (handles_modality="IVUS") yet navigate among OCT / OFDI
        # respectively, and NM/… on the XA fallback stay within their kind.
        if xp is None:
            return
        cur_series = self._series_by_uid.get(xp.shown_series_uid())
        if cur_series is not None:
            mod = cur_series.kind
        else:
            mod = getattr(xp.current_viewer(), "handles_modality", "")
        lst = self.browser.ordered_series(mod)
        if not lst:
            return
        # Keep navigation within the CURRENT study so First/Prev/Next/Last
        # never crosses into another patient's or another date's study —
        # the user has to click that study's row in the tree to switch.
        cur_study = self._study_by_series_uid.get(
            cur_series.series_uid if cur_series is not None else ""
        )
        if cur_study:
            scoped = [
                s for s in lst
                if self._study_by_series_uid.get(s.series_uid) == cur_study
            ]
            if scoped:
                lst = scoped
        # Navigate relative to the series ACTUALLY shown in the (active) cine
        # pane. Using the app-wide "last opened of this modality" instead made
        # First/Prev/Next/Last jump to an unrelated image in multi-pane layouts
        # (another pane's series could be the more-recent open). Fall back to
        # the last-opened only when this pane has no series of the kind.
        cur = (cur_series or self._last_by_modality.get(mod))
        try:
            idx = lst.index(cur)
        except ValueError:
            idx = -1
        # Skip hidden series: First/Last land on the nearest VISIBLE series;
        # Prev/Next step to the nearest visible one in that direction.
        visible = [s for s in lst if not getattr(s, "hidden", False)]
        if not visible:
            return                                   # nothing visible to show
        if where == "first":
            tgt = visible[0]
        elif where == "last":
            tgt = visible[-1]
        elif where == "next":
            tgt = visible[-1]
            for i in range(idx + 1, len(lst)):
                if not getattr(lst[i], "hidden", False):
                    tgt = lst[i]
                    break
        else:  # prev
            tgt = visible[0]
            for i in range(idx - 1, -1, -1):
                if not getattr(lst[i], "hidden", False):
                    tgt = lst[i]
                    break
        self._set_active_pane(xp)
        self.browser.select_series(tgt)

    def _cine_series_scope(self, pane) -> tuple:
        """(visible_series_list, current_series) for the same-modality,
        same-study cine list that First/Prev/Next/Last steps through in
        *pane* — the basis for the series-position counter. Mirrors the
        scoping used by _nav_xa."""
        cur_series = self._series_by_uid.get(pane.shown_series_uid())
        if cur_series is not None:
            mod = cur_series.kind
        else:
            mod = getattr(pane.current_viewer(), "handles_modality", "")
        lst = self.browser.ordered_series(mod)
        cur_study = self._study_by_series_uid.get(
            cur_series.series_uid if cur_series is not None else ""
        )
        if cur_study:
            scoped = [
                s for s in lst
                if self._study_by_series_uid.get(s.series_uid) == cur_study
            ]
            if scoped:
                lst = scoped
        visible = [s for s in lst if not getattr(s, "hidden", False)]
        return visible, cur_series

    def _update_cine_series_pos(self, pane) -> None:
        """Push '<pos>/<count>' of the series shown in *pane* (within its
        study's same-modality cine list) into the viewer's series counter.
        No-op for non-cine viewers (which lack set_series_position)."""
        v = pane.current_viewer()
        if v is None or not hasattr(v, "set_series_position"):
            return
        visible, cur = self._cine_series_scope(pane)
        try:
            idx = visible.index(cur)
        except ValueError:
            idx = -1
        v.set_series_position(idx, len(visible))

    # ------------------------------------------------------------- data load
    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, t("Open DICOM folder"))
        if folder:
            self._load_folder(folder)

    def _choose_files(self) -> None:
        # "All files" is the default filter because DICOM files very often have
        # no extension (e.g. "STUDY.1"); the .dcm convenience filter is second.
        paths, _ = QFileDialog.getOpenFileNames(
            self, t("Open DICOM file(s)"), getattr(self, "_last_dir", "") or "",
            "All files (*);;DICOM files (*.dcm *.DCM *.ima *.IMA *.dicom)",
        )
        paths = [p for p in paths if p]
        if paths:
            self._last_dir = os.path.dirname(paths[0])
            self._load_files(paths)

    # ---------------------------------------------------- drag & drop a folder
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        # A FOLDER drop loads the whole folder; a FILE drop loads ONLY the
        # dropped file(s) — not the rest of their containing folder. Dropping
        # SEVERAL folders imports all of them.
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        paths = [p for p in paths if p]
        if not paths:
            return
        event.acceptProposedAction()
        self._load_paths(paths)

    def _load_folder(self, folder: str, open_in_pane=None) -> None:
        self._last_dir = folder              # seeds the DicomCheck/Folder tools
        self._load_index(
            t("Scanning {folder} …", folder=folder),
            lambda prog: dicom_io.scan_folder(folder, prog),
            open_in_pane=open_in_pane,
        )

    def _load_files(self, paths: list[str], open_in_pane=None) -> None:
        n = len(paths)
        self._load_index(
            t("Loading {n} file(s) …", n=n),
            lambda prog: dicom_io.index_files(paths, prog),
            open_in_pane=open_in_pane,
        )

    def _load_paths(self, paths: list[str], open_in_pane=None,
                    dicom_only=False, series_uid: str = "") -> None:
        """Import a drop of ANY mix of folders and files — several folders at
        once included. Folders expand recursively; plain files do not.

        *dicom_only* (used by the programmatic source-CT re-scan) indexes ONLY
        DICOM and does NOT sweep the folders for .cpr.json / analysis files — a
        cross-OS source-CT scan over a case folder must not vacuum stray CPRs
        from sibling analysis folders into the Coronary Tree (phantom vessels)."""
        paths = [p for p in (paths or []) if p]
        # Peel off any Case Presentation .json drops → open them in the Case
        # Presentation panel (loads the related folders in the background), not
        # as DICOM. Works dropped on the Studies tree OR an image pane.
        cp_files = [p for p in paths
                    if os.path.isfile(p) and self._is_case_presentation_json(p)]
        for p in cp_files:
            self._open_case_presentation_file(p)
        paths = [p for p in paths if p not in cp_files]
        # Peel off .territory.json drops → find + load the source 3-D CT (via the
        # linked corotree), then load the Territory and show the review.
        terr_files = [p for p in paths
                      if os.path.isfile(p) and self._is_territory_json(p)]
        for p in terr_files[:1]:                 # one review at a time
            self._open_territory_file(p)
        paths = [p for p in paths if p not in terr_files]
        # Peel off Coronary Tree .corotree.json drops → open the panel, load the
        # tree and re-open its source 3-D CT with the overlay.
        ct_files = [p for p in paths
                    if os.path.isfile(p) and self._is_coronary_tree_json(p)]
        for p in ct_files:
            # (user 2026-11-30) a dropped corotree shows itself + its CT only:
            # no FullLv brought back, no Territory (a .territory.json does)
            self._open_coronary_tree_file(p, drop=True)
        paths = [p for p in paths if p not in ct_files]
        # Peel off .FullLv.json drops → the CT Territory analysis is integrated in
        # the Coronary Tree panel now: open it, feed the FullLv (LV masks) so the
        # territory report shows, and bring up the source CT with BOTH the coronary
        # overlay and the LV overlays (Epi/Endo/Blood) drawn on it.
        full_files = [p for p in paths
                      if os.path.isfile(p) and self._is_full_lv_json(p)]
        if full_files:
            # a FullLv dropped alone: itself + its CT only; dropped TOGETHER
            # with its corotree: both → Territory as before
            self._open_full_lv_files(full_files, drop=True,
                                     tree_dropped=bool(ct_files))
        paths = [p for p in paths if p not in full_files]
        # Peel off LV-analysis JSON drops (MV / AoV / Apex / Epi / Bld) → open the
        # source CT and overlay all analysis results. Handle them together so a
        # multi-file drop applies as ONE analysis on ONE CT.
        lv_files = [p for p in paths
                    if os.path.isfile(p) and self._is_lv_analysis_json(p)]
        if lv_files:
            self._open_lv_analysis_files(lv_files, open_in_pane)
        paths = [p for p in paths if p not in lv_files]
        # Peel off a short-axis .cpr.json drop → open its source CT + draw the
        # centreline (only one short-axis shows at a time).
        cpr_files = [p for p in paths
                     if os.path.isfile(p) and self._is_cpr_json(p)]
        if cpr_files:
            self._open_cpr_files(cpr_files)
        paths = [p for p in paths if p not in cpr_files]
        # LM_log.json (the LMend auto-trace log): never read (user
        # 2026-12-19) — dropped with the point files, it is left out
        from multi_dicomviewer.core.coronary_landmark_files import is_lm_log
        paths = [p for p in paths if not (os.path.isfile(p) and is_lm_log(p))]
        # Peel off AoRoute / LMend / Graft point files (user
        # 2026-12-14) → the points back on their CT (by series UID).
        from multi_dicomviewer.core.coronary_landmark_files import (
            is_landmark_json)
        lm_files = [p for p in paths
                    if os.path.isfile(p) and is_landmark_json(p)]
        if lm_files:
            self._open_landmark_files(lm_files)
        paths = [p for p in paths if p not in lm_files]
        # Peel off .multireg.json / .ivangle.json / .CalMeas.json drops → find
        # their source images (loaded, the saved files, or the JSON's folder
        # and below) and show the result (user 2026-12-10).
        for test_name, open_name in (
                ("_is_multireg_json", "_open_multireg_file"),
                ("_is_ivangle_json", "_open_ivangle_file"),
                ("_is_calmeas_json", "_open_calmeas_file")):
            test = getattr(self, test_name, None)
            if test is None:
                continue
            hits = [p for p in paths if os.path.isfile(p) and test(p)]
            for p in hits[:1]:
                getattr(self, open_name)(p)
            paths = [p for p in paths if p not in hits]
        dirs = [p for p in paths if os.path.isdir(p)]
        files = [p for p in paths if os.path.isfile(p)]
        # A folder that holds DICOM is loaded as DICOM ONLY — wherever it was
        # dropped (Studies tree / window / an image pane): the analysis JSONs
        # saved beside the CT (.cpr.json / corotree / FullLv / MV・AoV・Apex・Epi・
        # Blood) are NOT read. LV / Territory / CPR data is loaded only when the
        # user asks for it (drops the FILE or loads it) — sweeping it in with the
        # CT wasted time on data the user wasn't using. The folder sweeps below
        # are for JSON-only analysis folders (dropped on purpose).
        plain_dicom = set()
        if not dicom_only:
            plain_dicom = {d for d in dirs if self._folder_holds_dicom(d)}
        # A dropped FOLDER that holds .cpr.json files (a vessel collection) →
        # load them into the Coronary Tree, and DON'T DICOM-scan that folder
        # (a cpr-only folder has no DICOM, which otherwise dead-ends in the
        # "no DICOM files" warning).
        cpr_dirs = []
        loaded_cpr = False
        w = None
        lm_dirs, lm_folder_files = [], []
        if not dicom_only:
            from multi_dicomviewer.core.coronary_landmark_files import (
                folder_files as _lm_folder_files)
            for d in list(dirs):
                if d in plain_dicom:
                    continue
                lms = _lm_folder_files(d)        # (a Landmarks folder too)
                if lms:
                    lm_dirs.append(d)
                    lm_folder_files.extend(lms)
        if not dicom_only:
            for d in list(dirs):
                if d in plain_dicom:
                    continue
                cprs = self._folder_cpr_files(d)
                if cprs:
                    cpr_dirs.append(d)
                    w = self._open_coronary_tree()
                    if w is not None and hasattr(w, "_load_cpr_paths"):
                        w._load_cpr_paths(cprs)
                        loaded_cpr = True
            # A dropped CPR folder should also bring up its source 3-D CT (like a
            # .corotree.json / multi-.cpr.json drop): turn the overlay ON, which
            # (re)opens the source CT by UID / saved folder and draws the lines.
            if loaded_cpr and w is not None and hasattr(w, "_set_overlay"):
                w._set_overlay(True)
        if lm_folder_files:                      # after its lines (12-14)
            self._open_landmark_files(lm_folder_files)
        dirs = [d for d in dirs if d not in cpr_dirs]
        # a folder of point files only: not DICOM-scanned
        dirs = [d for d in dirs if d not in lm_dirs
                or self._folder_lv_analysis_files(d)]
        # A dropped FOLDER that holds LV-analysis JSONs (MV / AoV / Apex / Epi /
        # Bld) → apply them like dropping the files (open the source CT by UID, an
        # already-loaded CT applies at once) and DON'T DICOM-scan that folder (a
        # JSON-only analysis folder has no DICOM → it would dead-end in the "no
        # DICOM files" warning). Mirrors the CPR-folder handling above.
        if not dicom_only and dirs:
            lv_dirs, lv_folder_files = [], []
            for d in list(dirs):
                if d in plain_dicom:
                    continue
                lvs = self._folder_lv_analysis_files(d)
                if lvs:
                    lv_dirs.append(d)
                    lv_folder_files.extend(lvs)
            if lv_folder_files:
                self._open_lv_analysis_files(lv_folder_files, open_in_pane)
            dirs = [d for d in dirs if d not in lv_dirs]
        if not dirs and not files:
            return
        if dirs:
            # Seeds the DicomCheck/Folder tools; the first dropped folder is
            # the best guess at "where the user is working".
            self._last_dir = dirs[0]
        if dirs and not files:
            msg = (t("Scanning {folder} …", folder=dirs[0]) if len(dirs) == 1
                   else t("Scanning {n} folders …", n=len(dirs)))
        elif files and not dirs:
            msg = t("Loading {n} file(s) …", n=len(files))
        else:
            msg = t("Scanning {n} folders …", n=len(dirs))
        self._load_index(
            msg,
            lambda prog: dicom_io.index_paths(dirs + files, prog,
                                              series_uid=series_uid),
            open_in_pane=open_in_pane,
            spread_roots=dirs if len(dirs) > 1 else None,
        )

    # ------------------------------------------- JSON → its source images
    @staticmethod
    def _json_format(path: str) -> str:
        import json
        if not path.lower().endswith(".json"):
            return ""
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return ""
        return str(data.get("format", "")) if isinstance(data, dict) else ""

    @classmethod
    def _is_multireg_json(cls, path: str) -> bool:
        return cls._json_format(path) in ("MDV-MultiReg", "MDV-CoSync",
                                          "MDV-CoReg")

    @classmethod
    def _is_ivangle_json(cls, path: str) -> bool:
        return cls._json_format(path) == "MDV-IVUS-Angles"

    @classmethod
    def _is_calmeas_json(cls, path: str) -> bool:
        return cls._json_format(path) == "MDV-CalMeas"

    def _series_lookup_uid(self, uid: str, plane=None):
        """The loaded Series for *uid* (a '#'-split variant too), or None."""
        if not uid:
            return None
        se = self._series_by_uid.get(uid)
        if se is not None:
            return se
        base = uid.split("#", 1)[0]
        for k, s in self._series_by_uid.items():
            if k.split("#", 1)[0] == base:
                return s
        return None

    def _find_series_for_json(self, needs, json_path: str, done,
                              dirs=None) -> None:
        """Make every series in *needs* [(uid, files)] loaded in the tree, then
        call *done()*: already loaded → at once; else its saved files when they
        still exist, else *dirs* (a CT's own folder: its files first, the tree
        below only if needed), else the JSON's folder and everything below it
        (searched for that UID only)."""
        import os
        missing = [(u, fs) for u, fs in needs
                   if self._series_lookup_uid(u) is None]
        if not missing:
            done()
            return
        folder = os.path.dirname(os.path.abspath(json_path))

        # the folder's files minus the JSON / text / media ones: those can
        # hold the very UID searched for (the dropped JSON does) and would
        # pass the quick UID check in place of the DICOM
        skip = (".json", ".txt", ".csv", ".mp4", ".avi", ".png", ".jpg",
                ".jpeg", ".tif", ".tiff", ".pdf", ".xlsx", ".docx", ".pptx")

        known = [d for d in (dirs or []) if d and os.path.isdir(d)]

        def scan(prog):
            files = []
            pool = None
            trees = []
            for uid, fs in missing:
                have = [f for f in fs or [] if os.path.isfile(f)]
                if have:
                    files += have
                    continue
                base = uid.split("#", 1)[0]
                if known:
                    pats = dicom_io.index_paths(known, prog, series_uid=base)
                    if any(se.series_uid.split("#", 1)[0] == base
                           for pt in pats.values()
                           for st in pt.studies.values()
                           for se in st.series.values()):
                        trees.append(pats)           # read once, kept as is
                        continue
                if pool is None:
                    pool = [os.path.join(dp, fn)
                            for dp, _d, fns in os.walk(folder) for fn in fns
                            if not fn.lower().endswith(skip)]
                if not pool:
                    continue
                base = uid.split("#", 1)[0]
                pats = dicom_io.index_paths(pool, None, series_uid=base)
                for pt in pats.values():
                    for st in pt.studies.values():
                        for se in st.series.values():
                            if se.series_uid.split("#", 1)[0] == base:
                                files += list(se.files)
            if trees and not files and len(trees) == 1:
                return trees[0]
            for pats in trees:
                for pt in pats.values():
                    for st in pt.studies.values():
                        for se in st.series.values():
                            files += list(se.files)
            return dicom_io.index_files(files, prog) if files else {}

        self._lv_quiet_no_dicom = True
        token = self._load_index(t("元データを探しています…"), scan)

        def poll(n=0):
            if token in self._scans and n < 6000:          # ≤ ~20 min
                QTimer.singleShot(200, lambda: poll(n + 1))
                return
            self._lv_quiet_no_dicom = False
            done()
        QTimer.singleShot(200, poll)

    def _show_series_then(self, uid: str, then) -> None:
        """Show series *uid* (already loaded in the tree) in a pane — the one
        already showing it, else an empty pane, else the active one — and call
        *then(pane, viewer)* once it is up."""
        se = self._series_lookup_uid(uid)
        if se is None:
            return
        pane = next((p for p in self._shown_panes()
                     if (p.shown_series_uid() or "").split("#", 1)[0]
                     == uid.split("#", 1)[0]), None)
        if pane is None:
            pane = next((p for p in self._shown_panes()
                         if self._lv_pane_empty(p)), None) or self._active
            if pane is None:
                return
            self._open_series(se, pane)

        def poll(n=0):
            v = pane.current_viewer()
            if (pane in self._loads or v is None
                    or not getattr(v, "_planes", None)) and n < 300:
                QTimer.singleShot(100, lambda: poll(n + 1))
                return
            if v is not None:
                self._set_active_pane(pane)
                then(pane, v)
        QTimer.singleShot(0, poll)

    def _open_multireg_file(self, path: str) -> None:
        """A dropped .multireg.json → find its IVUS / XA (by UID), open the
        MultiReg window as it was saved (arrangement, 逆順, rotation, zoom,
        W/L; the CT short / long axis from the image kept in the file) and
        apply the MultiReg points / guides."""
        import json
        from multi_dicomviewer.ui.coreg_window import CoregWindow
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, t("MultiReg"), str(exc))
            return
        if not CoregWindow.has_sources(data):
            QMessageBox.information(
                self, t("MultiReg"),
                t("この MultiReg ファイルは元画像の情報を含まない古い形式のため、"
                  "ドロップだけでは開けません。元画像を表示して MultiReg を開き、"
                  "「MultiRegを読込…」で読み込んでから保存し直すと、次からは"
                  "ドロップだけで開けます。"))
            return
        needs = CoregWindow.saved_series_needs(data)

        def go():
            def lookup(uid, plane):
                return self._series_lookup_uid(uid)
            specs, cells, idx, missing = CoregWindow.specs_from_saved(
                data, lookup)
            if not specs:
                QMessageBox.information(
                    self, t("MultiReg"),
                    t("元画像が見つかりませんでした: {list}",
                      list=", ".join(missing)))
                return
            self._coreg_win = CoregWindow(specs, grid_cells=cells)
            self._as_taskbar_window(self._coreg_win)
            self._coreg_win.showMaximized()
            self._coreg_win.raise_()
            self._coreg_win.restore_saved(data, idx)
            if missing:
                QMessageBox.information(
                    self, t("MultiReg"),
                    t("見つからなかった元画像があります（それ以外で表示）: {list}",
                      list=", ".join(missing)))
            # the sources back in the main window too (user 2026-12-10):
            # the IVUS / XA in their panes, the 3-D CT with its CPR line on
            # (editable) — MultiReg is usable meanwhile
            QTimer.singleShot(0, lambda: self._restore_multireg_screen(
                data, path))
        self._find_series_for_json([(u, fs) for u, _p, fs, _l in needs],
                                   path, go)

    def _restore_multireg_screen(self, data: dict, json_path: str) -> None:
        """After a .multireg.json drop: the main window as it was when that
        MultiReg opened — its layout, each IVUS / XA series in its pane, and
        each CT short axis's 3-D CT (found by UID: loaded → its saved folder →
        the JSON's folder) in its pane with the CPR line applied, open for
        editing. A file without the screen record: the sources go to the
        empty panes."""
        import os

        def base(u):
            return str(u or "").split("#", 1)[0]
        ms = data.get("main_screen") if isinstance(
            data.get("main_screen"), dict) else {}
        ct_src: dict = {}
        for pd in data.get("panes") or []:
            cs = pd.get("ct_source")
            if (pd.get("kind") == "ct_short" and isinstance(cs, dict)
                    and cs.get("series_uid") and isinstance(cs.get("cpr"),
                                                            dict)):
                ct_src.setdefault(base(cs["series_uid"]), cs)
        items = [it for it in ms.get("items") or [] if isinstance(it, dict)
                 and it.get("uid") and it.get("kind") in ("series", "ct")]
        if not items:
            seen = set()
            for pd in data.get("panes") or []:
                u = base(pd.get("series_uid"))
                if pd.get("kind") == "series" and u and u not in seen:
                    seen.add(u)
                    items.append({"kind": "series", "uid": u, "cell": None})
            items += [{"kind": "ct", "uid": u, "cell": None} for u in ct_src]
        items = [it for it in items
                 if it["kind"] == "series" or base(it["uid"]) in ct_src]
        if not items:
            return
        # the last thing on screen is MultiReg (user 2026-12-11): the main
        # window's loads / CPR apply / tree come up behind it, then it is
        # brought back to the front once they are all done
        win = getattr(self, "_coreg_win", None)
        pending = {"ct": True}

        def front(n=0):
            busy = (pending["ct"] or bool(self._loads)
                    or bool(getattr(self, "_scans", None)))
            if busy and n < 3000:                         # ≤ ~10 min
                QTimer.singleShot(200, lambda: front(n + 1))
                return
            if win is None or getattr(self, "_coreg_win", None) is not win:
                return
            try:
                if not win.isVisible():
                    return
                win.raise_()
                win.activateWindow()
            except RuntimeError:                          # closed meanwhile
                return
            if n >= 0:                  # once more, after late repaints
                QTimer.singleShot(400, lambda: front(-10**6))
        QTimer.singleShot(200, front)
        key = ms.get("layout")
        try:
            if key == "1x1":
                a = ms.get("active")
                if isinstance(a, int) and 0 <= a < len(self._order):
                    self._set_active_pane(self._order[a])
                self._apply_layout("1x1")
            elif key in _LAYOUTS:
                cells = ms.get("cells")
                ok = (isinstance(cells, list)
                      and len(cells) == _LAYOUTS[key][2]
                      and all(isinstance(c, int)
                              and 0 <= c < len(self._order) for c in cells))
                self._apply_layout(key, cells if ok else None)
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
        used: list = []

        def shown_with(uid):
            return next((p for p in self._order
                         if base(p.shown_series_uid()) == base(uid)), None)

        def pane_for(it):
            c = it.get("cell")
            if isinstance(c, int) and 0 <= c < len(self._order):
                p = self._order[c]
            else:                 # an empty pane: on screen first, then any
                p = next((q for q in self._shown_panes()
                          if self._lv_pane_empty(q) and q not in used),
                         None) or next((q for q in self._order
                                        if self._lv_pane_empty(q)
                                        and q not in used), None)
            if p is not None:
                used.append(p)
            return p
        plan = []
        for it in items:
            if it["kind"] == "series" and (
                    self._series_lookup_uid(it["uid"]) is None
                    or shown_with(it["uid"]) is not None):
                continue
            if it["kind"] == "ct" and shown_with(it["uid"]) is not None:
                plan.append((it, shown_with(it["uid"])))
                continue
            plan.append((it, pane_for(it)))
        # no screen record and a pane off screen → the smallest layout
        # showing every loaded pane and the ones just picked
        shown_now = self._shown_panes()
        if not ms and any(p is not None and p not in shown_now
                          for _it, p in plan):
            idx = {self._order.index(p) for _it, p in plan if p is not None}
            idx |= {i for i, q in enumerate(self._order) if q.has_data()}
            rc = [divmod(i, _MAX_GRID_COLS) for i in idx]
            try:
                self._on_layout_picked(min(r for r, _c in rc),
                                       min(c for _r, c in rc),
                                       max(r for r, _c in rc),
                                       max(c for _r, c in rc))
            except Exception:                            # noqa: BLE001
                traceback.print_exc()
        for it, p in plan:
            if it["kind"] != "series" or p is None:
                continue
            try:
                self._open_series(self._series_lookup_uid(it["uid"]), p)
            except Exception:                            # noqa: BLE001
                traceback.print_exc()
        cts = [(it, p) for it, p in plan if it["kind"] == "ct"]

        def next_ct(k=0):
            if k < len(cts):
                it, p = cts[k]
                self._restore_ct_source(ct_src[base(it["uid"])], p, json_path,
                                        lambda: next_ct(k + 1))
            else:
                pending["ct"] = False
        next_ct()

    def _restore_ct_source(self, cs: dict, pane, json_path: str,
                           then=None) -> None:
        """Find the 3-D CT of *cs* (a .multireg.json "ct_source"), show it in
        *pane* and apply its CPR line — as after a .cpr.json drop: open for
        editing in the Coronary Tree when its .cpr.json still exists."""
        import os
        uid = str(cs.get("series_uid") or "")
        src = str(cs.get("src_dir") or "")
        dirs = []
        if src and os.path.isdir(src):
            dirs.append(src)
        elif src:
            moved = dicom_io.find_moved_folder(
                src, os.path.dirname(os.path.abspath(json_path)))
            if moved:
                dirs.append(moved)
        data = dict(cs.get("cpr") or {})
        cp = str(cs.get("cpr_path") or "")
        if cp and os.path.isfile(cp) and self._is_cpr_json(cp):
            data["_drop_path"] = cp

        def finish():
            if then is not None:
                then()

        def found():
            se = self._series_lookup_uid(uid)
            if se is None:
                QMessageBox.information(
                    self, t("MultiReg"),
                    t("元画像が見つかりませんでした: {list}", list="CT"))
                finish()
                return
            p = next((q for q in self._order
                      if (q.shown_series_uid() or "").split("#", 1)[0]
                      == uid.split("#", 1)[0]), None)
            if p is None:
                p = pane or next((q for q in self._shown_panes()
                                  if self._lv_pane_empty(q)), None) \
                    or self._active
                if p is None:
                    finish()
                    return
                self._open_series(se, p)
            self._set_active_pane(p)

            def ready(n=0):
                v = p.current_viewer()
                up = (p not in self._loads and v is not None
                      and (getattr(v, "_image", None) is not None
                           or getattr(v, "_vol", None) is not None))
                if not up and n < 2000:                  # ≤ ~10 min
                    QTimer.singleShot(300, lambda: ready(n + 1))
                    return
                if up:
                    self._set_active_pane(p)
                    self._poll_cpr_apply(uid, data, 0)
                finish()
            QTimer.singleShot(0, ready)
        self._find_series_for_json([(uid, [])], json_path, found, dirs=dirs)

    def _open_ivangle_file(self, path: str) -> None:
        """A dropped .ivangle.json → find + show its IVUS, apply the angle
        keyframes."""
        import json
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        uid = str(data.get("series_uid", "") or "")
        if not uid:
            return

        def go():
            if self._series_lookup_uid(uid) is None:
                QMessageBox.information(
                    self, t("Import Angle Set"),
                    t("元画像が見つかりませんでした: {list}", list=uid))
                return
            self._show_series_then(
                uid, lambda _p, v: (v.apply_angle_set(data)
                                    if hasattr(v, "apply_angle_set") else None))
        self._find_series_for_json([(uid, [])], path, go)

    def _open_calmeas_file(self, path: str) -> None:
        """A dropped .CalMeas.json → find + show its image, open Calibration
        with the saved calibration / measurements."""
        import json
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        uid = str((data.get("series") or {}).get("series_uid", "") or "")
        files = [str(pl.get("path", "")) for pl in data.get("planes") or []
                 if pl.get("path")]
        if not uid:
            return

        def opened(_pane, _v):
            self._open_calmeas()
            wins = getattr(self, "_calmeas_wins", None) or []
            if wins:
                wins[-1].load(path)

        def go():
            if self._series_lookup_uid(uid) is None:
                QMessageBox.information(
                    self, t("Calibration"),
                    t("元画像が見つかりませんでした: {list}", list=uid))
                return
            self._show_series_then(uid, opened)
        self._find_series_for_json([(uid, files)], path, go)

    def _on_paths_dropped(self, paths) -> None:
        """Folder/file dropped ONTO the tree → import into the tree only; no
        pane is opened (drag a series onto a pane to display it)."""
        self._load_paths(paths)

    def _load_index(self, status_msg: str, scan_fn, open_in_pane=None,
                    spread_roots=None) -> None:
        """Run *scan_fn(progress)* under a modal progress dialog, then merge
        the resulting patients into the tree. *open_in_pane* opens the freshly
        imported series into that pane (folder/file dropped ON a pane); when
        None the import just populates the tree — nothing is loaded into a
        pane (File▸Open, window/tree drops). Shared by folder drops
        (scan_folder) and file drops (index_files)."""
        self.statusBar().showMessage(status_msg)
        # Bring the app to the front (drop often comes from Explorer).
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

        # NON-modal + off the GUI thread: a big CT study's per-file metadata
        # scan used to run here on the GUI thread behind an app-modal dialog,
        # freezing the whole window (you couldn't even open the folder picker).
        # Now a worker does the scan while the shell stays live; the post-scan
        # merge/auto-open runs in _on_scan_done on the GUI thread.
        dlg = QProgressDialog(t("Loading DICOM…"), None, 0, 0, self)
        dlg.setWindowTitle(t("Scanning"))
        dlg.setWindowModality(Qt.WindowModality.NonModal)
        dlg.setMinimumDuration(300)   # don't flash for tiny folders
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setValue(0)

        thread = QThread(self)
        worker = _FolderScanWorker(scan_fn)
        worker.moveToThread(thread)
        # keyed by the worker's token (never sender()); the worker is deleted
        # IN its own thread as that thread finishes (the standard Qt pattern)
        self._scans[worker.token] = (thread, dlg, open_in_pane, spread_roots,
                                     worker)
        thread.finished.connect(worker.deleteLater)
        worker.progress.connect(self._on_scan_progress)
        worker.done.connect(self._on_scan_done)
        worker.failed.connect(self._on_scan_failed)
        thread.started.connect(worker.run)
        thread.start()
        return worker.token

    def _cleanup_scan(self, token) -> None:
        entry = self._scans.pop(token, None)
        if entry is None:
            return
        thread, dlg = entry[0], entry[1]
        dlg.reset()
        dlg.close()
        thread.quit()
        thread.wait()          # the worker is deleted as its thread finishes
        thread.deleteLater()

    def _on_scan_progress(self, token: int, done: int, total: int) -> None:
        entry = self._scans.get(token)
        if entry is None:                 # already cleaned up — ignore
            return
        dlg = entry[1]
        # at most ~8 repaints a second: each setValue repaints the dialog
        # (201 updates = 1.7 s of a Territory drop on Windows, 2026-12-05)
        import time as _time
        now = _time.monotonic()
        last = getattr(dlg, "_mdv_last_prog", None)
        if (last is not None and done != total and done != 0
                and dlg.maximum() == total and now - last < 0.12):
            return
        dlg._mdv_last_prog = now
        if total and dlg.maximum() != total:
            dlg.setMaximum(total)
        dlg.setValue(done)

    def _on_scan_failed(self, token: int, msg: str) -> None:
        entry = self._scans.get(token)
        if entry is None:
            return
        self._cleanup_scan(token)
        QMessageBox.critical(self, t("Scan failed"), msg)

    def _on_scan_done(self, token: int, new_patients) -> None:
        entry = self._scans.get(token)
        if entry is None:
            return
        open_in_pane, spread_roots = entry[2], entry[3]
        self._cleanup_scan(token)
        # Series UIDs contributed by THIS folder — used to auto-open the
        # newly dropped study (not whatever sorts first overall).
        new_uids = {
            se.series_uid
            for p in new_patients.values()
            for st in p.studies.values()
            for se in st.series.values()
        }
        # Nothing displayable was dropped (empty folder, or no DICOM files):
        # say so plainly and stop — don't leave a spinner up or re-open some
        # unrelated already-loaded series.
        if not new_uids:
            self.statusBar().showMessage(
                t("No displayable DICOM files were found."))
            if not getattr(self, "_lv_quiet_no_dicom", False):
                QMessageBox.information(
                    self, t("No DICOM files"),
                    t("The dropped folder/file(s) contained no displayable DICOM."),
                )
            return
        # Accumulate: a new folder adds its studies; previously loaded
        # ones stay in the info panel.
        dicom_io.merge_patients(self._patients, new_patients)

        self.browser.populate(self._patients)
        n_ser = self._reindex_series_maps()
        n_pat = len(self._patients)
        self.statusBar().showMessage(
            t("{n_pat} patient(s), {n_ser} series (total). "
              "⚹ marks patients with both CT and XA. "
              "Drag & drop a series onto a pane to display.",
              n_pat=n_pat, n_ser=n_ser)
        )
        # Auto-open a series from the just-loaded folder into the active pane.
        # When the folder has CT, prefer the "main" CT series (see
        # _initial_ct_target); otherwise fall back to the first series in the
        # browser's display order.
        # Only open into a pane when the drop landed ON a pane; otherwise the
        # import just populates the tree (drag a series onto a pane to show).
        ordered = self.browser.ordered_series()
        new_series = [se for se in ordered if se.series_uid in new_uids]
        if open_in_pane is None:
            # dropped on the info tab (no image shown): highlight the new
            # study's name (user 2026-12-01); a pane drop highlights the
            # image file shown instead (_finish_open_series follows it)
            if new_series:
                self.browser.tree.highlight_study_of(new_series[0])
            return
        # SEVERAL folders dropped on a pane → one folder per pane, laid out
        # from the dropped pane on (the drop itself says "show these side by
        # side"). A single folder keeps the classic one-pane behaviour.
        if spread_roots and len(spread_roots) > 1:
            self._spread_folders(spread_roots, new_series, open_in_pane)
            return
        target = self._initial_ct_target(new_series)
        if target is None:
            target = (self._initial_noncT_target(new_series)
                      or (ordered[0] if ordered else None))
        if target is not None:
            self._open_series(target, open_in_pane)

    # ------------------------------------------- multi-folder drop onto a pane
    @staticmethod
    def _series_root(series, roots_norm: list[str]) -> "int | None":
        """Index of the dropped root *series* came from — the LONGEST matching
        path prefix, so dropping a parent AND its child assigns each series to
        the most specific one. None when it belongs to no dropped root."""
        files = getattr(series, "files", None) or []
        if not files:
            return None
        f = os.path.normcase(os.path.abspath(files[0]))
        best = None
        for i, root in enumerate(roots_norm):
            if f == root or f.startswith(root + os.sep):
                if best is None or len(root) > len(roots_norm[best]):
                    best = i
        return best

    def _fit_panes(self, n: int, drop_pane) -> list:
        """*n* panes to fill, starting at *drop_pane* in reading order, growing
        the layout when the current one is too small.

        Preference order:
          1. the layout as-is, when it already has n panes at/after the drop;
          2. the smallest master block that CONTAINS the dropped pane and still
             has n cells at/after it (squarer beats longer: 4 → 2×2, not 4×1);
          3. the smallest block that fits n at all, filled from the top-left —
             the fallback when the drop landed too late in the grid (e.g. the
             bottom-right pane) to fit n folders after it.
        """
        shown = self._shown_panes()
        try:
            start = shown.index(drop_pane)
        except ValueError:
            start = 0
        if len(shown) - start >= n:
            return shown[start:start + n]

        # Squarest-then-widest layout that fits, smallest first.
        keys = sorted(_LAYOUTS, key=lambda k: (_LAYOUTS[k][2],
                                               abs(_LAYOUTS[k][0] - _LAYOUTS[k][1]),
                                               _LAYOUTS[k][0]))
        drop_cell = (self._order.index(drop_pane)
                     if drop_pane in self._order else 0)
        for key in keys:
            cells = _LAYOUT_CELLS[key]
            if drop_cell not in cells:
                continue
            i = cells.index(drop_cell)
            if len(cells) - i < n:
                continue
            self._apply_layout(key, list(cells))
            return [self._order[c] for c in cells[i:i + n]]
        for key in keys:
            cells = _LAYOUT_CELLS[key]
            if len(cells) >= n:
                self._apply_layout(key, list(cells))
                return [self._order[c] for c in cells[:n]]
        return shown[start:start + n]

    def _spread_folders(self, roots: list[str], new_series: list,
                        drop_pane) -> None:
        """Open ONE series per dropped folder, into consecutive panes from
        *drop_pane*. Folders keep their drop order; every folder is in the tree
        regardless, so any that don't fit on screen are still one drag away."""
        roots_norm = [os.path.normcase(os.path.abspath(r)) for r in roots]
        by_root: dict[int, list] = {}
        for se in new_series:                      # already in display order
            i = self._series_root(se, roots_norm)
            if i is not None:
                by_root.setdefault(i, []).append(se)

        targets = []
        for i in range(len(roots)):
            cand = by_root.get(i) or []
            tgt = (self._initial_ct_target(cand)
                   or self._initial_noncT_target(cand))
            if tgt is not None:
                targets.append(tgt)
        if not targets:
            return

        dropped = len(targets)
        targets = targets[:len(self._order)]       # never exceed the master grid
        panes = self._fit_panes(len(targets), drop_pane)
        for series, pane in zip(targets, panes):
            self._open_series(series, pane)
        if panes:
            self._set_active_pane(panes[0])

        shown_n = min(len(targets), len(panes))
        if dropped > shown_n:
            self.statusBar().showMessage(
                t("Showing {shown} of {total} folders — the rest are in the "
                  "list on the left; drag one onto a pane to display it.",
                  shown=shown_n, total=dropped)
            )

    @staticmethod
    def _initial_noncT_target(candidates: list) -> "Series | None":
        """Which non-CT series to auto-open from *candidates* (display order).

        Prefer a real, playable acquisition over a static Secondary Capture
        report/snapshot. An XA study often carries an SC summary page (a
        multi-panel still) that sorts FIRST, so "just open the first series"
        made a folder drop show that still instead of the angio cine. Order:
          1) first multi-frame cine that is NOT a Secondary Capture
          2) first series that is NOT a Secondary Capture
          3) first candidate (all SC, or nothing else to choose)
        Returns None only when *candidates* is empty."""
        if not candidates:
            return None
        def _is_sc(se):
            return dicom_io._series_is_secondary_capture(se)
        cine = next(
            (se for se in candidates if se.image_count > 1 and not _is_sc(se)),
            None,
        )
        if cine is not None:
            return cine
        primary = next((se for se in candidates if not _is_sc(se)), None)
        return primary if primary is not None else candidates[0]

    @staticmethod
    def _initial_ct_target(candidates: list) -> "Series | None":
        """Which CT series to auto-open from *candidates*.

        Among CT series with ≥ 200 images (a full recon, not a scout/preview),
        pick the LARGEST series number. If none reach 200 images, pick the
        SMALLEST series number instead. Returns None when there are no CT
        series, so the caller keeps its non-CT default."""
        ct = [se for se in candidates if se.modality == Modality.CT]
        if not ct:
            return None
        big = [se for se in ct if se.image_count >= 200]
        if big:
            return max(big, key=lambda se: (se.number
                                            if se.number is not None else -1))
        return min(ct, key=lambda se: (se.number
                                       if se.number is not None else 1 << 30))

    def _reindex_series_maps(self) -> int:
        """Rebuild the uid lookup tables from the current patient tree.
        Returns the total series count. Call after any add/remove."""
        all_series = [
            se
            for p in self._patients.values()
            for st in p.studies.values()
            for se in st.series.values()
        ]
        self._series_by_uid = {se.series_uid: se for se in all_series}
        # SeriesInstanceUID -> StudyInstanceUID, so a completed measurement
        # can be filed under the right study's history.
        self._study_by_series_uid = {
            se.series_uid: st.study_uid
            for p in self._patients.values()
            for st in p.studies.values()
            for se in st.series.values()
        }
        return len(all_series)

    @staticmethod
    def _first_cine_fps_of(series) -> float | None:
        """Best-guess cine rate for a series, read from the first file's
        CineRate / RecommendedDisplayFrameRate / FrameTime. None when the
        series has none of those — caller falls back to a 15 fps default."""
        try:
            import pydicom
            ds = pydicom.dcmread(
                series.files[0], stop_before_pixels=True, force=True
            )
        except Exception:
            return None
        return dicom_io._cine_fps(ds)

    @staticmethod
    def _series_modality_key(series) -> str:
        """Bucket *series* into one of settings.TAG_MODALITIES so the
        per-modality tag/export-field memory keys consistently."""
        mod = getattr(series, "modality", None)
        val = getattr(mod, "value", None) or str(mod or "")
        return settings.tag_bucket(val, getattr(series, "dicom_modality", ""))

    @staticmethod
    def _label_dicom_tags(series, identifiers: list) -> list:
        """Resolve ``[(identifier, label)]`` for the Export dialog.

        Reads the first file's header so private tags can show their
        DICOM element name (e.g. "(0019,1099) Private Field") instead
        of just the hex literal."""
        if not identifiers:
            return []
        try:
            import pydicom
            ds = pydicom.dcmread(
                series.files[0], stop_before_pixels=True, force=True
            )
        except Exception:
            ds = None
        from multi_dicomviewer.core.dicom_tags import _lookup
        out = []
        for ident in identifiers:
            elem = _lookup(ds, ident) if ds is not None else None
            if elem is not None:
                label = f"{ident}  ({elem.name})" if elem.name else ident
            else:
                label = ident
            out.append((ident, label))
        return out

    def _on_plane_export(self, fmt: str, uid: str, plane_path: str) -> None:
        """Image right-click ▸ Export DICOM / MP4 / CSV → run the same export
        as the Studies-list right-click, but scoped to the RIGHT-CLICKED
        image. *plane_path* (when non-empty) is the clicked biplane plane's
        own .dcm file: we build a single-file synthetic Series so the export
        targets just that plane (lossless DICOM copy, that plane's cine /
        tags). Empty *plane_path* exports the whole series (single-plane XA,
        IVUS, CT)."""
        series = self._series_by_uid.get(uid) if uid else None
        if series is None:
            self.statusBar().showMessage(
                t("Export: could not identify the displayed series.")
            )
            return
        if plane_path:
            import dataclasses
            target = dataclasses.replace(series, files=[plane_path])
        else:
            target = series
        # Image right-click: an MP4 should match what's on screen.
        self._on_export_requested(fmt, [target], use_display_transform=True)

    def _display_transform_for_uid(self, uid: str):
        """On-screen state of the viewer currently showing *uid*, as
        {"flip", "rot90", "free_rot", "window", "level"} — so an image
        right-click MP4 export bakes in what's shown (orientation, free rotation
        and current W/L). None when the series isn't shown or the viewer has no
        image canvas (e.g. the CT viewer), so those fall back to the original."""
        if not uid:
            return None
        for pane in self._shown_panes():
            if pane.shown_series_uid() != uid:
                continue
            v = pane.current_viewer()
            cv = getattr(v, "canvas", None)
            if cv is None or not hasattr(cv, "orient_state"):
                return None
            flip, rot90 = cv.orient_state()
            fr = (float(cv.free_rotation())
                  if hasattr(cv, "free_rotation") else 0.0)
            win = getattr(v, "_window", None)
            lvl = getattr(v, "_level", None)
            # Colour (RGB) series have no meaningful W/L — don't force one.
            if getattr(v, "_is_color", False):
                win = lvl = None
            return {"flip": flip, "rot90": rot90, "free_rot": fr,
                    "window": win, "level": lvl}
        return None

    def _on_angle_export(self, uid: str, payload: object) -> None:
        """IVUS "Export" of angle keyframes: reuse the export filename-tag
        picker (same dialog + per-modality memory as image export) to name the
        file, then write *payload* (a small JSON dict) to a user-chosen path."""
        import json
        import pydicom
        from multi_dicomviewer.core import export as exporter
        from multi_dicomviewer.ui.export_dialog import (
            DEFAULT_FIELDS,
            ExportDialog,
        )
        series = self._series_by_uid.get(uid) if uid else None
        if series is None:
            self.statusBar().showMessage(
                t("Export: could not identify the displayed series."))
            return
        export_mod = self._series_modality_key(series)
        tag_idents = list(self._tag_keywords_by_modality.get(export_mod, []))
        dicom_tags = self._label_dicom_tags(series, tag_idents)
        initial = list(
            self._export_fields_by_modality.get(export_mod) or []
        ) or list(DEFAULT_FIELDS)
        dlg = ExportDialog(
            "csv", 1, dicom_tags=dicom_tags, initial_fields=initial,
            title_override=t("Export Angle Set"), parent=self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        cfg = dlg.result_settings()
        self._export_fields_by_modality[export_mod] = list(cfg.fields)
        try:
            settings.save_export_fields_by_modality(
                self._export_fields_by_modality)
        except Exception:
            pass
        # Default filename from the picked tags (same builder as image export).
        base = "angle"
        try:
            ds = pydicom.dcmread(series.files[0], stop_before_pixels=True,
                                 force=True)
            base = exporter.build_filename(cfg.fields, series, ds) or base
        except Exception:
            pass
        from multi_dicomviewer.core.image_export import parent_of_source
        adir = parent_of_source(os.path.dirname(os.path.abspath(
            series.files[0]))) if series.files else ""
        path, _ = QFileDialog.getSaveFileName(
            self, t("Export Angle Set"),
            os.path.join(adir, f"{base}.ivangle.json") if adir
            else f"{base}.ivangle.json",
            t("IVUS Angle Set (*.ivangle.json)"))
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".ivangle.json"
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=1)
        except OSError as exc:
            self.statusBar().showMessage(str(exc))
            return
        self.statusBar().showMessage(t("Angle Set exported."))

    def _on_export_requested(self, fmt: str, series_list: list,
                             use_display_transform: bool = False) -> None:
        """Right-click ▸ Export (DICOM)/(MP4)/(CSV): show the filename-
        fields dialog, ask for an output folder, run the export with a
        live progress bar. Runs on the UI thread (simpler; MP4 of a few
        hundred frames is still seconds, not minutes). CSV writes one
        file per series listing the displayed DICOM-tag-overlay tags.

        *use_display_transform* is True only for the IMAGE right-click path:
        an MP4 then bakes in what the viewer shows (orientation + free rotation
        + current W/L). The Studies-list export leaves it False, so it always
        writes the ORIGINAL image regardless of on-screen state. DICOM (verbatim
        copy) and CSV (tag data) ignore it either way."""
        # 検査ごとの書き出し (Studies list ▸ study node): *series_list* holds
        # [{kind, series}] per study — one output folder per study, inside
        # it exactly what the per-series export writes
        groups = None
        if isinstance(fmt, str) and fmt.startswith("study-"):
            fmt = fmt[len("study-"):]
            groups = [g for g in (series_list or [])
                      if isinstance(g, dict) and g.get("series")]
            series_list = [s for g in groups for s in g["series"]]
        if not series_list or fmt not in (
            "dicom", "mp4", "csv", "anon-dicom"
        ):
            return
        from multi_dicomviewer.core import export as exporter
        from multi_dicomviewer.ui.export_dialog import (
            DEFAULT_FIELDS,
            ExportDialog,
        )

        # FPS default for MP4 = the source cine rate of the FIRST series
        # that has one; falls back to None (the dialog uses 15 fps).
        default_fps = None
        if fmt == "mp4":
            for s in series_list:
                fps = self._first_cine_fps_of(s)
                if fps:
                    default_fps = fps
                    break

        # Modality of the first picked series drives both:
        #   - the DICOM-tag list we offer in the filename-fields box
        #     (the same list the user has chosen in DICOM-Tag overlay)
        #   - per-modality memory of which fields were ticked last time
        export_mod = self._series_modality_key(series_list[0])
        tag_idents = list(
            self._tag_keywords_by_modality.get(export_mod, [])
        )
        dicom_tags = self._label_dicom_tags(series_list[0], tag_idents)
        initial = list(
            self._export_fields_by_modality.get(export_mod) or []
        ) or list(DEFAULT_FIELDS)

        dlg = ExportDialog(
            fmt, len(series_list), default_fps=default_fps,
            dicom_tags=dicom_tags, initial_fields=initial,
            parent=self,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        cfg = dlg.result_settings()
        # Persist this modality's selection for next time (best-effort).
        self._export_fields_by_modality[export_mod] = list(cfg.fields)
        try:
            settings.save_export_fields_by_modality(
                self._export_fields_by_modality
            )
        except Exception:
            pass
        # CSV content is the displayed tags regardless of filename fields, so
        # an empty selection only means a fallback ("export") filename — never
        # a reason to cancel. DICOM/MP4 still need at least one field.
        if not cfg.fields and fmt != "csv":
            self.statusBar().showMessage(
                t("Export cancelled — no filename fields were ticked.")
            )
            return

        # Default the picker to the PARENT of the folder the source file(s) live
        # in (one level ABOVE the data folder), per user preference.
        from multi_dicomviewer.core.image_export import parent_of_source
        start_dir = ""
        try:
            f0 = series_list[0].files[0] if series_list[0].files else ""
            if f0:
                start_dir = parent_of_source(
                    os.path.dirname(os.path.abspath(f0)))
        except Exception:                                 # noqa: BLE001
            start_dir = ""
        out_dir = QFileDialog.getExistingDirectory(
            self, t("Choose output folder for export"), start_dir
        )
        if not out_dir:
            return

        title = {
            "dicom": t("Exporting DICOM…"),
            "mp4": t("Exporting MP4…"),
            "csv": t("Exporting CSV…"),
            "anon-dicom": t("Exporting Anon DICOM…"),
        }[fmt]
        prog = QProgressDialog(title, t("Cancel"), 0, 1, self)
        prog.setWindowModality(Qt.WindowModality.ApplicationModal)
        prog.setMinimumDuration(0)
        prog.setAutoClose(False)
        prog.setAutoReset(False)
        prog.setValue(0)
        prog.show()
        QApplication.processEvents()

        cancelled = {"yes": False}

        def _cb(done: int, total: int, msg: str) -> None:
            if prog.wasCanceled():
                cancelled["yes"] = True
                raise RuntimeError("cancelled")
            if total and prog.maximum() != total:
                prog.setMaximum(total)
            prog.setValue(done)
            # Defensive: never let a long message (e.g. an error echoing a
            # huge filename) blow the dialog's width up — Qt sizes it to the
            # label and a megabyte-long line crashes the backing store.
            if msg:
                msg = msg if len(msg) <= 200 else msg[:200] + "…"
                if prog.labelText() != msg:
                    prog.setLabelText(msg)
            QApplication.processEvents()

        try:
            if groups is not None:
                written = []
                for g in groups:
                    sub = exporter.study_folder(out_dir, g["series"],
                                                g.get("kind", ""),
                                                anon=(fmt == "anon-dicom"))
                    written += self._export_run(
                        fmt, g["series"], sub, cfg, _cb,
                        use_display_transform)
            else:
                written = self._export_run(fmt, series_list, out_dir, cfg,
                                           _cb, use_display_transform)
        except RuntimeError as e:
            if cancelled["yes"]:
                self.statusBar().showMessage(t("Export cancelled."))
                prog.close()
                return
            prog.close()
            QMessageBox.critical(self, t("Export failed"), str(e))
            return
        except Exception as e:
            prog.close()
            QMessageBox.critical(self, t("Export failed"), str(e))
            return
        prog.close()
        n = len(written)
        if groups is not None:
            msg = t("Exported {n} study folder(s) to {dir}", n=len(groups),
                    dir=out_dir)
        elif fmt in ("dicom", "anon-dicom"):
            msg = t("Exported {n} folder(s) to {dir}", n=n, dir=out_dir)
        else:
            msg = t("Exported {n} file(s) to {dir}", n=n, dir=out_dir)
        self.statusBar().showMessage(msg)

    def _export_run(self, fmt, series_list, out_dir, cfg, _cb,
                    use_display_transform) -> list:
        """One export call (DICOM / Anon DICOM / CSV / MP4) of *series_list*
        into *out_dir*; returns what was written."""
        from multi_dicomviewer.core import export as exporter
        if fmt == "dicom":
            written = exporter.export_dicom(
                series_list, out_dir, cfg.fields, progress=_cb
            )
        elif fmt == "anon-dicom":
            # De-identified copy using the active anonymization profile
            # (same tags the Anonymize toggle blanks on screen).
            written = exporter.export_anon_dicom(
                series_list, out_dir, cfg.fields, progress=_cb
            )
        elif fmt == "csv":
            # Each series' CSV lists the overlay tags chosen for ITS own
            # modality (the selection differs per modality), matching the
            # tags actually shown on that series.
            per_series_idents = [
                list(self._tag_keywords_by_modality.get(
                    self._series_modality_key(s), []))
                for s in series_list
            ]
            written = exporter.export_csv(
                series_list, out_dir, cfg.fields, per_series_idents,
                anonymized=self._anon, progress=_cb,
            )
        else:
            # Per-series Play range (from the seek-bar markers), aligned
            # with series_list; None = export every frame.
            frame_ranges = [
                self._mp4_ranges.get(s.series_uid) for s in series_list
            ]
            # Image right-click → bake each series' on-screen state
            # (orientation + free rotation + W/L) so it exports as shown.
            # Studies-list export leaves this None → original image.
            transforms = (
                [self._display_transform_for_uid(s.series_uid)
                 for s in series_list]
                if use_display_transform else None
            )
            written = exporter.export_mp4(
                series_list, out_dir, cfg.fields,
                bitrate_mbps=cfg.bitrate_mbps,
                fps_override=cfg.fps,
                crf=cfg.crf,
                frame_ranges=frame_ranges,
                transforms=transforms,
                progress=_cb,
            )
        return written

    def _delete_node(self, kind: str, key: str, label: str) -> None:
        """Right-click ▸ delete: drop a patient/study/series from the list
        (and blank any pane showing it). Files are not touched.

        No confirmation dialog — the menu item itself already says
        "remove from the list", the action is non-destructive (files are
        untouched; reloading the folder restores it), and the dialog only
        repeated that same wording."""
        removed = dicom_io.remove_node(self._patients, kind, key)
        if not removed:
            return
        self._reindex_series_maps()
        for pane in self._panes:
            if pane.shown_series_uid() in removed:
                pane.reset()
        if self._cur_xa is not None and self._cur_xa.series_uid in removed:
            self._cur_xa = None
        self.browser.populate(self._patients)  # keeps expand state
        self.statusBar().showMessage(
            t("Deleted ({n} series removed from the list)", n=len(removed))
        )

    def _delete_all_nodes(self) -> None:
        """"Delete All" button → remove EVERY study/series from the list (and
        empty every pane). Files on disk are untouched — reloading the folder
        restores them — but it clears everything, so confirm first."""
        if not self._patients:
            self.statusBar().showMessage(
                t("Nothing to delete — the list is empty."))
            return
        n_series = sum(
            len(st.series)
            for p in self._patients.values()
            for st in p.studies.values()
        )
        reply = QMessageBox.question(
            self, t("Delete All"),
            t("Remove all {n} series from the list?\n\n"
              "The image files on disk are NOT deleted (reloading the folder "
              "restores them).", n=n_series),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        for pane in self._panes:
            pane.reset()
        self._patients.clear()
        self._cur_xa = None
        self._cur_study_uid = None
        self._last_by_study.clear()
        self._last_by_modality.clear()
        self._reindex_series_maps()
        self.browser.populate(self._patients)
        self.browser.show_empty()          # blank the tree highlight + thumbs
        self._sync_xa_shortcuts()
        self._sync_layout_gate()
        self.statusBar().showMessage(
            t("Deleted all ({n} series removed from the list)", n=n_series)
        )

    def _on_series_chosen(self, series: Series) -> None:
        """Click / keyboard nav in the browser → load into the active pane."""
        self._open_series(series, self._active)

    def _on_study_clicked(self, study_uid: str, kind: str) -> None:
        """Row click on a Study header in the browser tree: resume the
        last-viewed series of THAT study node (so XA/IVUS don't reset to
        series #1 after the user moves to another study and back).

        Scoped to (study_uid, kind): a study_uid shared by two nodes (XA +
        OT on the same date) resolves to the clicked node's own kind, never
        the sibling's — otherwise clicking the XA node jumped to OT."""
        tgt = self._study_target_series(study_uid, kind)
        if tgt is not None:
            self.browser.select_series(tgt)

    def _study_target_series(self, study_uid: str, kind: str) -> "Series | None":
        """The series a click / drop on Study node (study_uid, kind) should
        open: the last-viewed series of that node if still present & visible,
        else its first VISIBLE series in display order. None if it has none."""
        last = self._last_by_study.get((study_uid, kind))
        if (last is not None and last.series_uid in self._series_by_uid
                and not getattr(last, "hidden", False)):
            return last
        for se in self.browser.ordered_series():
            if (self._study_by_series_uid.get(se.series_uid) == study_uid
                    and se.kind == kind
                    and not getattr(se, "hidden", False)):
                return se
        return None

    def _on_study_dropped(self, pane: ViewerPane, study_uid: str,
                          kind: str) -> None:
        """A Study node was dragged onto *pane* → open that study's resume /
        first series directly into it (the drag made *pane* active first)."""
        tgt = self._study_target_series(study_uid, kind)
        if tgt is not None:
            self._open_series(tgt, pane)

    def _on_series_dropped(self, pane: ViewerPane, uid: str) -> None:
        series = self._series_by_uid.get(uid)
        if series is not None:
            self._open_series(series, pane)

    @staticmethod
    def _fmt_date(raw: str) -> str:
        """Normalise a DICOM date to the raw "YYYYMMDD" 8-digit form (kept as-is,
        no separators). Returns "" for an empty/unrecognised value."""
        raw = (raw or "").strip()
        return raw[:8] if len(raw) >= 8 and raw[:8].isdigit() else ""

    @staticmethod
    def _clean_name(raw) -> str:
        """DICOM PersonName → a short alphabetic display name.

        A PersonName can carry up to three "=" separated representations
        (Alphabetic=Ideographic=Phonetic, i.e. romaji=漢字=カナ). Keep ONLY the
        first (alphabetic) one so the pane title stays short, then turn the
        "Family^Given^…" component carets into spaces and collapse whitespace.
        """
        alpha = str(raw or "").split("=", 1)[0]
        return " ".join(alpha.replace("^", " ").split())

    def _series_patient_study(self, series: Series):
        """The (Patient, Study) *series* belongs to, or (None, None)."""
        study_uid = self._study_by_series_uid.get(series.series_uid, "")
        for p in self._patients.values():
            st = p.studies.get(study_uid)
            if st is not None:
                return p, st
        return None, None

    def _pane_bar(self, series: Series) -> str:
        """Pane top-band body: "Name - YYYYMMDD - SeriesNo/InstanceNo".
        Missing fields are dropped; a missing series/instance number shows "?".
        (The pane prefixes "● Pane N - " itself.)

        A series given a 「ペイン名」 (band right-click, user 2027-01-02)
        shows that name ALONE — the user writes a name / date into it when
        wanted; it is the user's own text, so Anonymize does not mask it.

        When Anonymize is ON the real patient name and date are MASKED — the
        literal placeholders "Name" and "Date" are shown instead (the
        series/instance numbers are not PHI and stay)."""
        pname = settings.load_pane_name(getattr(series, "series_uid", ""))
        if pname:
            return pname
        if self._anon:
            name, date = t("Name"), t("Date")
        else:
            patient, study = self._series_patient_study(series)
            name = self._clean_name(patient.name) if patient is not None else ""
            date = self._fmt_date(study.date) if (study and study.date) \
                else self._fmt_date((getattr(series, "acq_time", "") or "")[:8])
        sn = series.number if series.number is not None else "?"
        inst = series.instance_number if series.instance_number is not None \
            else "?"
        parts = [p for p in (name, date, f"{sn}/{inst}") if p]
        return _PANE_SEP.join(parts)

    def _open_series(self, series: Series, pane: ViewerPane) -> None:
        # Mac build cannot render CT (VTK's OpenGL→Metal path hangs). Tell
        # the user explicitly and abort the load before any disk read /
        # viewer construction touches VTK.
        if BLOCK_CT and series.modality == Modality.CT:
            QMessageBox.information(self, t("Unsupported data"), BLOCK_CT_MESSAGE)
            self.statusBar().showMessage(
                t("CT data cannot be loaded in this build.")
            )
            return
        # Fast-path: this exact series is already loaded in this pane's
        # cached viewer (XAViewer / IVUSViewer / CTViewer track
        # _loaded_uid). Skip the whole disk read + decode + viewer
        # rebuild pipeline — and therefore skip the CT progress dialog
        # too — so returning to a series is instant and its frame /
        # camera / W-L / measurements all stay put.
        if pane.is_loaded(series.modality, series.series_uid):
            pane.switch_to_loaded(series.modality, self._pane_bar(series))
            pane.set_shown_series(series.series_uid)
            pane._series_ref = series
            self._touch_pane(pane)
            self._cur_study_uid = self._study_by_series_uid.get(
                series.series_uid
            )
            v = pane.current_viewer()
            if v is not None and hasattr(v, "set_tag_keywords"):
                v.set_anonymized(self._anon)
                self._migrate_tag_idents(v)
                v.set_tag_keywords(self._effective_kw(v))
                self._push_overlay_hidden(v)
            # files moved / deleted since: their lines / points go (12-19)
            if v is not None and hasattr(v, "_cpr_sync_files"):
                try:
                    v._cpr_sync_files()
                except Exception:                        # noqa: BLE001
                    traceback.print_exc()
            if series.modality == Modality.XA:
                self._cur_xa = series
            # Resumed viewer keeps the Plane (Bi/Lt/Rt) side it was left on
            # (stored in the viewer's own "Plane:" bar) — nothing to do here.
            # Key by raw DICOM Modality (series.kind) so NM/OCT/etc.
            # in the OTHER bucket each get their own resume slot.
            self._last_by_modality[series.kind] = series
            study_uid = self._study_by_series_uid.get(series.series_uid, "")
            if study_uid:
                self._last_by_study[(study_uid, series.kind)] = series
            self._sync_xa_shortcuts()
            self._update_cine_series_pos(pane)
            if pane is self._active:
                self._follow_active_pane()
            self._enforce_live_caps(keep=pane)
            self.statusBar().showMessage(t("Resumed {label}", label=series.label))
            return
        # A load already running for this pane? Ignore the repeat request so
        # the same series isn't decoded twice into one pane (loading a
        # DIFFERENT pane meanwhile is fine — it gets its own worker).
        if pane in self._loads:
            self.statusBar().showMessage(
                t("Still loading {label} …", label=series.label))
            return
        self.statusBar().showMessage(t("Loading {label} …", label=series.label))
        # Cut the OUTGOING series's background prefetch BEFORE reading
        # any new files so disk / CPU bandwidth is freed for the new
        # load instead of contending with the old decode. Only on the
        # slow path (the fast-path above didn't reload anything, so its
        # prefetch should keep warming for the same series).
        cur_v = pane.current_viewer()
        if cur_v is not None and hasattr(cur_v, "_stop_prefetch"):
            cur_v._stop_prefetch()
        # CT load (read every slice + build the HU volume) is the multi-second
        # wait the user saw after the scan bar hit 100%. It now runs on a
        # WORKER THREAD so the rest of the app stays usable while it reads;
        # a NON-modal phased progress dialog tracks it (was app-modal, which
        # froze everything). XA/IVUS goes the same route — a 100-300 MB cine
        # clip can also take seconds to read + decode frame 0. Only the final
        # GPU/VTK build runs back on the GUI thread (see _finish_open_series).
        is_ct = series.modality == Modality.CT
        title = (t("Loading CT") if is_ct
                 else t("Loading {kind}", kind=series.kind or 'DICOM'))
        initial_msg = (t("Reading CT slices…") if is_ct
                       else t("Reading DICOM file…"))
        dlg = QProgressDialog(initial_msg, None, 0, 0, self)
        dlg.setWindowTitle(title)
        dlg.setWindowModality(Qt.WindowModality.NonModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setValue(0)
        dlg.show()

        thread = QThread(self)
        worker = _SeriesLoadWorker(series)
        worker.moveToThread(thread)
        self._loads[pane] = (thread, worker, dlg, series)
        thread.finished.connect(worker.deleteLater)   # deleted in its thread

        # Connect to BOUND METHODS of self (not lambdas): self lives on the GUI
        # thread, so Qt auto-uses a queued connection and the slot runs on the
        # GUI thread — safe to touch the dialog / build the view. A lambda has
        # no QObject affinity and would run in the WORKER thread instead. The
        # pane/series context is recovered from the registry by the worker's
        # token (never sender(): a dangling pointer once the worker is gone).
        worker.progress.connect(self._on_load_progress)
        worker.done.connect(self._on_load_done)
        worker.failed.connect(self._on_load_failed)
        thread.started.connect(worker.run)
        thread.start()

    def _load_entry_for_token(self, token):
        """(pane, entry) for the load worker with *token*, or (None, None) if
        it's already been cleaned up."""
        for pane, entry in self._loads.items():
            if getattr(entry[1], "token", None) == token:
                return pane, entry
        return None, None

    def _on_load_progress(self, token: int, phase: str, done: int,
                          total: int) -> None:
        _pane, entry = self._load_entry_for_token(token)
        if entry is None:
            return
        dlg = entry[2]
        if dlg.labelText() != phase:
            dlg.setLabelText(phase)
        if total and dlg.maximum() != total:
            dlg.setMaximum(total)
        dlg.setValue(done)

    def _on_load_done(self, token: int, loaded) -> None:
        pane, entry = self._load_entry_for_token(token)
        if pane is None:
            return
        self._finish_open_series(pane, entry[3], loaded)

    def _on_load_failed(self, token: int, msg: str) -> None:
        pane, entry = self._load_entry_for_token(token)
        if pane is None:
            return
        self._fail_open_series(pane, entry[3], msg)

    def _cleanup_load(self, pane) -> None:
        """Tear down a finished background load: stop its thread and drop the
        registry entry (also closes the progress dialog)."""
        entry = self._loads.pop(pane, None)
        if entry is None:
            return
        thread, worker, dlg = entry[0], entry[1], entry[2]
        dlg.close()
        thread.quit()
        thread.wait()          # the worker is deleted as its thread finishes
        thread.deleteLater()

    def _fail_open_series(self, pane, series, msg: str) -> None:
        """Background load raised — surface it exactly as the old inline path."""
        self._cleanup_load(pane)
        QMessageBox.critical(
            self, t("Load failed"), f"{series.label}\n\n{msg}")
        self.statusBar().showMessage(t("Load failed."))

    def _finish_open_series(self, pane, series, loaded) -> None:
        """Runs on the GUI thread once the worker has the decoded series.
        Builds the GPU/VTK view (Qt objects must live here) and does all the
        post-load bookkeeping the old synchronous path did."""
        entry = self._loads.get(pane)
        dlg = entry[2] if entry else None
        if dlg is not None:
            # The VTK pipeline build has no fine-grained progress, so show
            # an indeterminate "constructing" bar for that last phase.
            dlg.setLabelText(t("Constructing 3D view…"))
            dlg.setMaximum(0)            # 0,0 -> busy/indeterminate bar
            dlg.setValue(0)
            QApplication.processEvents()

        self._cur_study_uid = self._study_by_series_uid.get(series.series_uid)
        # Free the least-recently-used live panes of THIS modality BEFORE
        # building the (possibly large) new volume, so the build never
        # transiently holds both its and the outgoing volume's GPU/RAM — the
        # exhaustion that showed a black CT recoverable only by an app restart.
        from multi_dicomviewer.core import mem_budget as _mb
        incoming_bytes = _mb.footprint_bytes(
            int(getattr(getattr(loaded, "volume", None), "nbytes", 0) or 0),
            loaded.modality)                 # estimated RAM (raw × copies)
        self._free_live_for_incoming(pane, loaded.modality, incoming_bytes)
        # Same-pane CT reload rendered BLACK (only a fresh pane worked): reusing a
        # CT viewer that was cleared by the ✕/reset or a prior load left its GL
        # render surface unable to show the next CT. Dispose this pane's cached CT
        # viewer so the load builds a FRESH one (like a never-used pane) — which
        # also frees the old volume. Fresh / non-CT loads are unaffected.
        if loaded.modality == Modality.CT:
            self._free_pane_ct_for_reload(pane)
        self._warn_ct_over_cap_with_lv(pane, loaded.modality)
        try:
            pane.show_series(loaded, series.label, self._pane_bar(series))
        except Exception as exc:                          # noqa: BLE001
            # Safety net: if the GPU/VTK build still fails (e.g. a single
            # volume larger than available graphics memory), surface it instead
            # of leaving a silently-black pane that forces a restart.
            traceback.print_exc()
            self._cleanup_load(pane)
            pane.reset()
            QMessageBox.critical(
                self, t("Load failed"),
                t("Could not display {label}.\nGraphics/RAM may be exhausted "
                  "by several large CT series open at once — close another CT "
                  "pane and try again.", label=series.label))
            self.statusBar().showMessage(t("Load failed."))
            return
        pane._series_ref = series          # remembered for LRU demote / promote
        pane._volume_bytes = incoming_bytes    # est. RAM, for the memory budget
        self._touch_pane(pane)             # freshly loaded = most-recently-used
        self._cleanup_load(pane)
        # Carry the current anonymize + tag-overlay choices onto the
        # (possibly newly built) viewer.
        v = pane.current_viewer()
        pane.set_shown_series(series.series_uid if v is not None else None)
        if v is not None and hasattr(v, "set_tag_keywords"):
            v.set_anonymized(self._anon)
            self._migrate_tag_idents(v)
            v.set_tag_keywords(self._effective_kw(v))
            self._push_overlay_hidden(v)
        # A CT opened again: an AoRoute / LMend kept with its tree whose file
        # was deleted from the CPR folder meanwhile goes too (user 2026-12-19)
        # — and so do its CPR lines whose .cpr.json was moved / deleted (the
        # CPR folder moved into 「OLD」: never read back on its own)
        if v is not None and hasattr(v, "_cpr_sync_files"):
            try:
                v._cpr_sync_files()
            except Exception:                            # noqa: BLE001
                traceback.print_exc()
        if loaded.modality == Modality.XA:
            self._cur_xa = series
        # The viewer itself defaults a freshly loaded biplane/dual series to
        # "Bi" (both planes) in its own "Plane:" bar; the user switches THIS
        # pane to Lt/Rt independently afterwards.
        # Remember the last series per modality and per study so the
        # cine viewers' First/Prev/Next/Last nav and the Study-row
        # click both resume from here after the user moves away and
        # comes back. Key by raw DICOM Modality (series.kind) so every kind
        # keeps its own resume — including the ones that share one viewer
        # (IVUS/OCT/OFDI all use the IVUS viewer) or the OTHER bucket (NM/…).
        self._last_by_modality[series.kind] = series
        study_uid_log = self._study_by_series_uid.get(series.series_uid, "")
        if study_uid_log:
            self._last_by_study[(study_uid_log, series.kind)] = series
        self._sync_xa_shortcuts()  # XA keys only when active pane is XA
        self._update_cine_series_pos(pane)
        # A drop / folder-load makes the pane active BEFORE the series is in
        # it, so the browser was blanked on the way in — re-follow now that
        # the active pane has content (also keeps tree+thumb in step for any
        # load path).
        if pane is self._active:
            self._follow_active_pane()
        # Keep an open history window pointed at the now-current study.
        if self._hist_dialog is not None and self._hist_dialog.isVisible():
            self._refresh_history_dialog()
        # Now that this pane is fully live, sleep the least-recently-used panes
        # of the same modality if we're over the memory cap — freeing their
        # volume/clip while keeping their last image on screen.
        self._enforce_live_caps(keep=pane)
        # A CT the Coronary Tree is waiting on may have JUST finished decoding
        # here (shown_series_uid is only set now, after the async load); push the
        # overlay so the CPR lines appear on this first display without the user
        # pressing 画像表示 again. Cheap no-op when no tree panel is open.
        #
        # BUT gate it on the Coronary Tree dock actually being OPEN (not hidden):
        # the user's rule is "data shown in the dock → coronaries/VR OK; dock not
        # shown → plain new CT". A freshly (re-)loaded CT already comes up clean
        # (load_series drops any prior overlay/VR), so when the dock is closed we
        # simply do NOT re-push the vessel lines / territory colours onto it — it
        # stays a plain, editable volume. Pushing them here was why re-dropping a
        # CT after closing the Coronary Tree tab still drew the lines/領域色.
        w = getattr(self, "_corotree_win", None)
        if w is not None and not self._corotree_dock_hidden():
            self.coronary_overlay_refresh()
            # Re-enter the perfusion-territory review (VR) ONLY when the dock still
            # holds this CT's FullLv — so a re-drop after deleting the series (dock
            # now empty) comes up as a plain editable CT, not a resurrected VR.
            self._maybe_resume_territory_review(series, pane)
        self.refresh_ct_mode_bars()      # shown_series_uid is set only now
        self.statusBar().showMessage(t("Loaded {label}", label=series.label))

    def _clear_all(self) -> None:
        for pane in self._panes:
            pane.reset()
        # The active pane is now empty → blank the browser highlight/thumbnail
        # and re-sync the cine shortcuts / layout gate (panes reset directly,
        # bypassing _set_active_pane).
        self._follow_active_pane()
        self._sync_xa_shortcuts()
        self._sync_layout_gate()
        self.statusBar().showMessage(t("Viewers cleared."))

    # ------------------------------------- per-viewer signal/option wiring
    def _open_as_intravascular(self, viewer, on: bool) -> None:
        """Right-click ▸ "Open as Intravascular Image" (*on*) / "Open as
        Original Image": re-open the pane's series in the IVUS viewer (rotation,
        long axis, …) or back in the original one. Remembered per series in the
        settings (kept across restarts); the DICOM files are not touched."""
        pane = self._pane_of_viewer(viewer)
        if pane is None:
            return
        se = self._series_by_uid.get(pane.shown_series_uid())
        if se is None:
            return
        if on and se.modality is not Modality.OTHER:
            return
        if not on and not getattr(se, "iv_forced", False):
            return
        se.modality = Modality.IVUS if on else Modality.OTHER
        se.iv_forced = bool(on)
        settings.save_intravascular_series(se.series_uid, on)
        # Free the outgoing viewer's copy so the series is decoded afresh in
        # the new viewer (and a later switch back reloads cleanly).
        try:
            viewer.clear()
            viewer._loaded_uid = ""
        except Exception:                                # noqa: BLE001
            pass
        self._open_series(se, pane)

    def _wire_viewer(self, viewer) -> None:
        """Connect a freshly built viewer's signals and push current
        display options onto it."""
        # the CT letter tool keys are the shell's app-wide ones now (a
        # viewer's own on the same keys would make both ambiguous)
        if hasattr(viewer, "set_tool_keys_local"):
            viewer.set_tool_keys_local(False)
        # First/Prev/Next/Last cross-series nav: cine viewers step the cine
        # list, the CT viewer steps the study's CT series.
        if hasattr(viewer, "series_nav"):
            viewer.series_nav.connect(
                self._nav_xa if _is_cine(viewer) else self._nav_ct)
        # Measuring / history are modality-agnostic (XA and IVUS both).
        if hasattr(viewer, "measurement_added"):
            viewer.measurement_added.connect(self._record_measurement)
        if hasattr(viewer, "measurement_removed"):
            viewer.measurement_removed.connect(self._remove_measurement)
        if hasattr(viewer, "measurement_updated"):
            viewer.measurement_updated.connect(self._update_measurement)
        if hasattr(viewer, "history_requested"):
            viewer.history_requested.connect(self._show_history)
        # CT HU colour map is global: when it's edited in one CT pane, mirror it
        # onto every other CT pane (persistence is done in the viewer).
        if hasattr(viewer, "colormap_changed"):
            viewer.colormap_changed.connect(
                lambda bands, op, smooth, src=viewer:
                self._propagate_ct_colormap(src, bands, op, smooth))
        if hasattr(viewer, "tags_requested"):
            viewer.tags_requested.connect(
                lambda vv=viewer: self._open_tag_dialog(vv)
            )
        # Right-click ▸ Export DICOM/MP4/CSV on the image → reuse the same
        # series export the Studies-list right-click uses, scoped to the
        # clicked plane.
        if hasattr(viewer, "plane_export_requested"):
            viewer.plane_export_requested.connect(self._on_plane_export)
        if hasattr(viewer, "intravascular_requested"):
            viewer.intravascular_requested.connect(
                lambda on, vv=viewer: self._open_as_intravascular(vv, on))
        # Right-click ▸ Export DICOM (Screen) → whole displayed pane area as one
        # Secondary-Capture DICOM.
        if hasattr(viewer, "screen_export_requested"):
            viewer.screen_export_requested.connect(self.export_screen_dicom)
        # IVUS "Export" of angle keyframes → reuse the export filename-tag
        # picker, then write the small JSON file.
        if hasattr(viewer, "angle_export_requested"):
            viewer.angle_export_requested.connect(self._on_angle_export)
        if hasattr(viewer, "set_tag_keywords"):
            viewer.set_anonymized(self._anon)
            viewer.set_tag_keywords(self._effective_kw(viewer))
            self._push_overlay_hidden(viewer)
        # Play-range markers → remember each series' MP4 export range.
        if hasattr(viewer, "play_range_changed"):
            viewer.play_range_changed.connect(self._on_play_range_changed)
        # DICOM-tag overlay text size: one slider per viewer, all kept in sync.
        if hasattr(viewer, "overlay_font_changed"):
            viewer.overlay_font_changed.connect(self._set_tag_font_pt)
        if hasattr(viewer, "set_overlay_font_pt"):
            viewer.set_overlay_font_pt(self._disp_tag_pt_of(viewer))
        # ペイン別の表示: a viewer new in a pane with its own 文字サイズ /
        # 画像の不透明度 takes them
        _pn = self._disp_pane_of(viewer)
        if _pn is not None and getattr(_pn, "_mdv_disp", None):
            self._disp_push_pane(_pn, ("text", "op"), only=viewer)
        # IVUS long-axis allowed only in 1x1 — apply the current layout's gate
        # to this (possibly just-created) viewer.
        if hasattr(viewer, "set_long_axis_allowed"):
            viewer.set_long_axis_allowed(self._layout_key == "1x1")
        # Cap how many panes may play a cine at once (avoids decode/render
        # overload across panes).
        if hasattr(viewer, "set_play_gate"):
            viewer.set_play_gate(self._play_gate_check)

    def _play_gate_check(self, viewer) -> bool:
        """Veto STARTING playback when _PLAY_CAP panes already play. Counts the
        cine viewers currently shown in OTHER panes; if that already reaches the
        cap, tell the user and refuse."""
        others = 0
        for pane in self._panes:
            v = pane.current_viewer()
            if v is None or v is viewer:
                continue
            if getattr(v, "is_playing", None) and v.is_playing():
                others += 1
        if others >= _PLAY_CAP:
            QMessageBox.information(
                self, t("Playback limit"),
                t("At most {n} data can play at once.\n"
                  "Stop one of the playing data to play another.", n=_PLAY_CAP),
            )
            return False
        return True

    def _on_play_range_changed(
        self, uid: str, start: int, end: int, total: int
    ) -> None:
        """A cine viewer's Play-range markers moved (or a series loaded).
        Remember the range for the MP4 export, dropping it when it spans the
        whole clip so the default stays "export every frame"."""
        if not uid:
            return
        if start <= 0 and end >= total - 1:
            self._mp4_ranges.pop(uid, None)
        else:
            self._mp4_ranges[uid] = (int(start), int(end))

    def _set_tag_font_pt(self, pt: int) -> None:
        """Record the new DICOM-tag overlay text size and keep the shell's
        global Tag-size slider in step (no recursion: blocked). The actual
        broadcast to every viewer is debounced via ``_tag_font_timer`` so a
        slider drag doesn't re-render all panes on every tick (see
        :py:meth:`_apply_tag_font_pt`)."""
        pt = int(pt)
        self._tag_font_pt = pt
        sl = getattr(self, "_tag_font_slider", None)
        if sl is not None and sl.value() != pt:
            sl.blockSignals(True)
            sl.setValue(pt)
            sl.blockSignals(False)
        # Coalesce a burst of valueChanged into one apply shortly after the
        # user stops dragging. (restart() resets the countdown each tick.)
        self._tag_font_timer.start()

    def image_opacity_set(self, pct: int) -> None:
        """画像の不透明度 (the top bar): the images of every viewer of every
        pane at *pct* % (CT: both of its panes; XA / IVUS repaint with
        ui.image_opacity). Session only (not saved)."""
        from multi_dicomviewer.ui import image_opacity as _io
        pct = _io.set_pct(pct)
        sl = getattr(self, "_img_opacity_slider", None)
        if sl is not None and sl.value() != pct:
            sl.blockSignals(True)
            sl.setValue(pct)
            sl.blockSignals(False)
        for pane in self._panes:
            own = getattr(pane, "_mdv_disp", {}).get("op")        # ペイン別の表示: its own
            for v in pane.all_viewers():
                if hasattr(v, "set_image_opacity_pct"):
                    if own is None:
                        v.set_image_opacity_pct(pct)
                    else:
                        v.set_image_opacity_pct(own, shared=False)
                else:                             # QPainter viewers: repaint
                    try:
                        v.update()
                        for c in v.findChildren(QWidget):
                            c.update()
                    except Exception:            # noqa: BLE001
                        pass

    def ct_result_font_set(self, pct: int, src=None) -> None:
        """文字サイズ (the top bar) / 結果文字サイズ (a CT viewer's slider):
        every on-image text except the DICOM tags, in every viewer of every
        pane (CT: both of its panes; XA / IVUS repaint with ui.text_scale),
        the two sliders kept in step, and it is saved. From the slider of a
        CT viewer (*src*) whose pane has its own size (ペイン別の表示): that
        pane's size only."""
        from multi_dicomviewer.ui import text_scale as _ts
        pn = self._disp_pane_of(src) if src is not None else None
        if pn is not None and "text" in getattr(pn, "_mdv_disp", {}):
            pn._mdv_disp["text"] = _ts.clamp(pct)
            self._disp_push_pane(pn, ("text",))
            self._disp_sync_bar()
            return
        pct = _ts.set_pct(pct)
        sl = getattr(self, "_text_size_slider", None)
        if sl is not None and sl.value() != pct:
            sl.blockSignals(True)
            sl.setValue(pct)
            sl.blockSignals(False)
        for pane in self._panes:
            own = getattr(pane, "_mdv_disp", {}).get("text")      # ペイン別の表示: its own
            for v in pane.all_viewers():
                if hasattr(v, "set_result_font_pct"):
                    if own is None:
                        v.set_result_font_pct(pct)
                    else:
                        v.set_result_font_pct(own, shared=False)
                else:                             # QPainter viewers: repaint
                    try:
                        v.update()
                        for c in v.findChildren(QWidget):
                            c.update()
                    except Exception:            # noqa: BLE001
                        pass
        try:
            from multi_dicomviewer.core import settings as _st
            _st.save_ui_state("ct_result_font_pct", pct)
        except Exception:                                # noqa: BLE001
            pass

    def _apply_tag_font_pt(self) -> None:
        """Broadcast the latest DICOM-tag overlay text size to every viewer in
        every pane so the size stays uniform across modalities. Debounced from
        :py:meth:`_set_tag_font_pt` so the (per-pane repaint / CT VTK render)
        cost is paid once per drag, not once per slider step."""
        pt = int(self._tag_font_pt)
        for pane in self._panes:
            ppt = int(getattr(pane, "_mdv_disp", {}).get("tag", pt))   # ペイン別の表示
            for v in pane.all_viewers():
                if hasattr(v, "set_overlay_font_pt"):
                    v.set_overlay_font_pt(ppt)

    def _open_tag_dialog_active(self) -> None:
        """Global "DICOM Tags" button (top row): open the overlay-tag picker
        for the ACTIVE pane's viewer (its modality's selection applies to
        every pane of that modality)."""
        v = self._active.current_viewer() if self._active is not None else None
        if v is None:
            QMessageBox.information(
                self, t("DICOM Tags"),
                t("Load a series first, then choose overlay items."),
            )
            return
        self._open_tag_dialog(v)

    # ------------------------------------------- anonymize / DICOM-tag overlay
    @staticmethod
    def _modality_of(viewer) -> str:
        """Classify *viewer* into one of the persisted-list buckets."""
        m = getattr(viewer, "handles_modality", "") or "OTHER"
        raw = ""
        if m == "IVUS" and hasattr(viewer, "current_header"):
            try:     # OCT / OFDI open in the IVUS viewer but keep their own list
                raw = getattr(viewer.current_header(), "Modality", "") or ""
            except Exception:                            # noqa: BLE001
                raw = ""
        return settings.tag_bucket(m, raw)

    def _migrate_tag_idents(self, viewer) -> None:
        """Self-heal legacy raw private-tag literals in *viewer*'s modality
        list to the stable private-creator key, resolved against the shown
        header. A selection saved before the private-creator change thus
        upgrades automatically just by viewing the series it was made on —
        no DICOM Tags re-confirm needed. No-op when nothing legacy resolves."""
        if viewer is None or not hasattr(viewer, "current_header"):
            return
        header = viewer.current_header()
        if header is None:
            return
        mod = self._modality_of(viewer)
        kws = self._tag_keywords_by_modality.get(mod, [])
        if not kws:
            return
        upgraded: list[str] = []
        seen: set[str] = set()
        changed = False
        for k in kws:
            nk = upgrade_private_literal(header, k)
            if nk != k:
                changed = True
            if nk not in seen:
                seen.add(nk)
                upgraded.append(nk)
        if changed:
            self._tag_keywords_by_modality[mod] = upgraded
            settings.save_tag_keywords_by_modality(
                self._tag_keywords_by_modality
            )

    def _effective_kw(self, viewer=None) -> list:
        """Keywords actually pushed to *viewer*: none while the overlay
        is hidden, otherwise the user's selection FOR THAT VIEWER's
        modality. Falls back to the active pane's modality when no
        viewer is supplied."""
        if viewer is None and self._active is not None:
            viewer = self._active.current_viewer()
        if self._disp_info_hidden(viewer):   # (its pane's own, if any)
            return []
        mod = self._modality_of(viewer) if viewer is not None else "OTHER"
        kws = list(self._tag_keywords_by_modality.get(mod, []))
        # No selection saved yet (fresh install / no tag_conditions.json) → show
        # the same starter tags the Mac viewer and the tag dialog use, instead of
        # an empty overlay that looks like "DICOM Info does nothing".
        if not kws and viewer is not None and hasattr(viewer, "current_header"):
            try:
                header = viewer.current_header()
            except Exception:                            # noqa: BLE001
                header = None
            if header is not None:
                kws = default_overlay_keywords(header)
        return kws

    def _push_overlay_hidden(self, viewer) -> None:
        """A new / re-shown viewer gets the shown-hidden state of the DICOM
        tag overlay too: an empty keyword list can't hide the pygfx CT viewer
        (it falls back to its default 6 tags — user 2026-12-19: a Mac CT
        dropped while DICOM Info was off showed 6 tags; DICOM Info on → all)."""
        if viewer is not None and hasattr(viewer, "set_overlay_hidden"):
            try:
                viewer.set_overlay_hidden(self._disp_info_hidden(viewer))
            except Exception:                            # noqa: BLE001
                traceback.print_exc()

    def _restore_display_state(self) -> None:
        """At start-up: every Anonymize / DICOM Info control (View menu,
        top row, Studies panel) shows the state restored from the last run
        (viewers opened later take it as they open)."""
        pairs = []
        for name, state in (("_anon_act", self._anon),
                            ("_anon_btn", self._anon),
                            ("_hide_overlay_act", self._overlay_hidden),
                            ("_tags_btn", not self._overlay_hidden)):
            w = getattr(self, name, None)
            if w is not None:
                pairs.append((w, state))
        for w, state in pairs:
            try:
                w.blockSignals(True)
                w.setChecked(bool(state))
                w.blockSignals(False)
            except RuntimeError:
                pass
        try:
            self.browser.set_anonymized(self._anon)
            self.browser.set_dicom_info_shown(not self._overlay_hidden)
        except Exception:                                # noqa: BLE001
            traceback.print_exc()

    def _apply_overlay_hidden(self, hidden: bool) -> None:
        """Core: push the (possibly empty) overlay to every viewer.
        Each viewer gets its OWN modality's list."""
        self._overlay_hidden = bool(hidden)
        settings.save_ui_state(self._OVERLAY_HIDDEN_KEY,
                               self._overlay_hidden)      # kept (12-19)
        for v in self._tag_viewers():
            v.set_tag_keywords(self._effective_kw(v))
            # The pygfx CT viewer shows default tags when none are selected, so
            # an empty keyword list can't hide it — toggle its overlay directly.
            if hasattr(v, "set_overlay_hidden"):
                v.set_overlay_hidden(self._disp_info_hidden(v))
        self.statusBar().showMessage(
            t("DICOM overlay: hidden") if hidden else t("DICOM overlay: shown")
        )

    def _set_overlay_shown(self, show: bool) -> None:
        """Single source of truth for the DICOM-info overlay show/hide. Keeps
        every control in step (all blocked to avoid re-entrancy): the tree's
        DICOM Info button, the top-row DICOM Info button and the View-menu
        'Hide DICOM overlay' action. All three toggle paths funnel here."""
        show = bool(show)
        self._apply_overlay_hidden(not show)
        self.browser.set_dicom_info_shown(show)        # already blocks signals
        if hasattr(self, "_hide_overlay_act"):
            self._hide_overlay_act.blockSignals(True)
            self._hide_overlay_act.setChecked(not show)
            self._hide_overlay_act.blockSignals(False)
        if hasattr(self, "_tags_btn"):
            self._tags_btn.blockSignals(True)
            self._tags_btn.setChecked(show)
            self._tags_btn.blockSignals(False)

    def _toggle_overlay_hidden(self, on: bool) -> None:
        """View ▸ Hide DICOM overlay (checked = hidden)."""
        self._set_overlay_shown(not on)

    def _on_dicom_info_btn(self, show: bool) -> None:
        """Tree 'DICOM Info' button (checked = show)."""
        self._set_overlay_shown(show)

    # ---- ペイン別の表示 (user 2027-01-02) -----------------------------------
    # Shift+click on a pane's title bar chooses it (a cyan frame, a teal
    # title bar; again = unchosen). While any pane is chosen the top bar's
    # DICOM Info / Tag size / Text size / Image opacity act on the chosen
    # panes only (kept on each as ViewerPane._mdv_disp, ui.pane_disp) and
    # show the first chosen pane's values; with none chosen they act as
    # before on every pane — a pane with its own value keeps it.
    # 「表示リセット」: every pane back to the initial display (own values
    # and the choice cleared). Session only.
    def _disp_sel(self) -> list:
        return [p for p in self._panes
                if getattr(p, "_disp_sel", False) and not p.isHidden()]

    def _disp_pane_of(self, viewer):
        if viewer is None:
            return None
        for p in self._panes:
            try:
                if any(v is viewer for v in p.all_viewers()):
                    return p
            except Exception:                            # noqa: BLE001
                continue
        return None

    def _disp_info_hidden(self, viewer) -> bool:
        """Whether *viewer*'s DICOM tags are hidden (its pane's own 「DICOM
        情報」 when it has one, else the top bar's)."""
        if getattr(self, "_disp_force_hidden", False):
            return True
        p = self._disp_pane_of(viewer)
        if p is not None and "info" in getattr(p, "_mdv_disp", {}):
            return not bool(p._mdv_disp["info"])
        return bool(self._overlay_hidden)

    def _disp_tag_pt_of(self, viewer) -> int:
        p = self._disp_pane_of(viewer)
        if p is not None and "tag" in getattr(p, "_mdv_disp", {}):
            return int(p._mdv_disp["tag"])
        return int(self._tag_font_pt)

    def _disp_val(self, pane, key):
        """*pane*'s value of *key* (its own, else the top bar's)."""
        if key in pane._mdv_disp:
            return pane._mdv_disp[key]
        from multi_dicomviewer.ui import image_opacity as _io
        from multi_dicomviewer.ui import text_scale as _ts
        return {"info": not self._overlay_hidden,
                "tag": int(self._tag_font_pt),
                "text": _ts.pct(), "op": _io.pct()}[key]

    def _disp_push_pane(self, pane, keys, only=None) -> None:
        """Give *pane*'s viewers (or just *only*) its values of *keys*."""
        from multi_dicomviewer.ui import image_opacity as _io
        from multi_dicomviewer.ui import text_scale as _ts
        for v in list(pane.all_viewers()):
            if only is not None and v is not only:
                continue
            try:
                if "info" in keys and hasattr(v, "set_tag_keywords"):
                    v.set_tag_keywords(self._effective_kw(v))
                    if hasattr(v, "set_overlay_hidden"):
                        v.set_overlay_hidden(self._disp_info_hidden(v))
                if "tag" in keys and hasattr(v, "set_overlay_font_pt"):
                    v.set_overlay_font_pt(self._disp_tag_pt_of(v))
                if "text" in keys:
                    own = pane._mdv_disp.get("text")
                    if hasattr(v, "set_result_font_pct"):
                        v.set_result_font_pct(
                            _ts.pct() if own is None else own,
                            shared=False)
                if "op" in keys:
                    own = pane._mdv_disp.get("op")
                    if hasattr(v, "set_image_opacity_pct"):
                        v.set_image_opacity_pct(
                            _io.pct() if own is None else own,
                            shared=False)
                if (("text" in keys or "op" in keys)
                        and not hasattr(v, "set_result_font_pct")):
                    v.update()                   # QPainter viewers: repaint
                    for c in v.findChildren(QWidget):
                        c.update()
            except Exception:                            # noqa: BLE001
                traceback.print_exc()

    def _disp_push_info_all(self) -> None:
        for p in self._panes:
            self._disp_push_pane(p, ("info",))

    def _disp_set(self, key, value) -> bool:
        """The chosen panes take *value* for *key*. False = none chosen."""
        sel = self._disp_sel()
        if not sel:
            return False
        for p in sel:
            p._mdv_disp[key] = value
            self._disp_push_pane(p, (key,))
        return True

    def _disp_select_toggle(self, pane) -> None:
        pane.set_disp_selected(not pane._disp_sel)
        self._disp_sync_bar()
        n = pane.index + 1
        msg = (t("ペイン {n} を選択しました（上のバーの DICOM情報・タグサイズ・"
                 "文字サイズ・画像の不透明度は、選んだペインだけに効きます。"
                 "タイトル帯の Shift+クリックで解除）", n=n)
               if pane._disp_sel else
               t("ペイン {n} の選択を解除しました", n=n))
        self.statusBar().showMessage(msg, 8000)

    def _disp_sync_bar(self) -> None:
        """The top bar shows the first chosen pane's values (cyan labels)
        while panes are chosen, else the shared ones."""
        sel = self._disp_sel()
        src = sel[0] if sel else None
        from multi_dicomviewer.ui import image_opacity as _io
        from multi_dicomviewer.ui import text_scale as _ts
        vals = ({k: self._disp_val(src, k) for k in ("info", "tag", "text",
                                                     "op")}
                if src is not None else
                {"info": not self._overlay_hidden,
                 "tag": int(self._tag_font_pt), "text": _ts.pct(),
                 "op": _io.pct()})
        for name, key, setter in (
                ("_tags_btn", "info", "setChecked"),
                ("_tag_font_slider", "tag", "setValue"),
                ("_text_size_slider", "text", "setValue"),
                ("_img_opacity_slider", "op", "setValue")):
            w = getattr(self, name, None)
            if w is None:
                continue
            w.blockSignals(True)
            getattr(w, setter)(bool(vals[key]) if key == "info"
                               else int(vals[key]))
            w.blockSignals(False)
        sty = "color:%s;" % ViewerPane._DISP_SEL_COLOR if sel else ""
        for name in ("_tagsz_lbl", "_textsz_lbl", "_imgop_lbl"):
            lab = getattr(self, name, None)
            if lab is not None:
                lab.setStyleSheet(sty)

    def _disp_tags_btn_toggled(self, show: bool) -> None:
        if not self._disp_set("info", bool(show)):
            self._set_overlay_shown(show)

    def _disp_tag_slider_moved(self, pt: int) -> None:
        if not self._disp_set("tag", int(pt)):
            self._set_tag_font_pt(pt)

    def _disp_text_slider_moved(self, pct: int) -> None:
        from multi_dicomviewer.ui import text_scale as _ts
        if not self._disp_set("text", _ts.clamp(pct)):
            self.ct_result_font_set(pct)

    def _disp_op_slider_moved(self, pct: int) -> None:
        from multi_dicomviewer.ui import image_opacity as _io
        if not self._disp_set("op", _io.clamp(pct)):
            self.image_opacity_set(pct)

    def _disp_reset(self) -> None:
        """「表示リセット」: every pane back to the initial display — the
        own values and the choice cleared, DICOM情報 as the start-up setting
        (show / hide / as last closed), the default tag size, 文字サイズ
        100 %, 画像の不透明度 100 %."""
        for p in self._panes:
            p._mdv_disp.clear()
            if p._disp_sel:
                p.set_disp_selected(False)
        self._set_overlay_shown(not settings.startup_tags_hidden(
            bool(self._overlay_hidden)))
        self._set_tag_font_pt(TAG_FONT_PT_DEFAULT)
        self._tag_font_timer.stop()
        self._apply_tag_font_pt()
        self.ct_result_font_set(100)
        self.image_opacity_set(100)
        self._disp_sync_bar()
        self.statusBar().showMessage(
            t("表示をリセットしました（全てのペイン）"), 6000)

    def _tag_viewers(self) -> list:
        out = []
        for pane in self._panes:
            for v in pane.all_viewers():
                if hasattr(v, "set_tag_keywords"):
                    out.append(v)
        return out

    def _set_anonymized(self, on: bool) -> None:
        on = bool(on)
        if on == self._anon:
            return
        self._anon = on
        settings.save_ui_state(self._ANON_STATE_KEY, on)  # kept (12-19)
        # Keep the menu action and the browser's "Anonymous" button in
        # lock-step without re-entering this slot.
        self._anon_act.blockSignals(True)
        self._anon_act.setChecked(on)
        self._anon_act.blockSignals(False)
        ab = getattr(self, "_anon_btn", None)
        if ab is not None:                  # top-row Anonymous button
            ab.blockSignals(True)
            ab.setChecked(on)
            ab.blockSignals(False)
        self.browser.set_anonymized(on)  # also reflects its own button
        for v in self._tag_viewers():
            v.set_anonymized(on)
        # Mask/unmask the Name + Date in every pane's top-band title now, so the
        # change is immediate (the title is otherwise only built on open).
        self._refresh_pane_titles()
        self.statusBar().showMessage(
            t("Anonymize: ON (case info masked on screen)")
            if on
            else t("Anonymize: OFF")
        )

    def _refresh_pane_titles(self) -> None:
        """Re-apply each loaded pane's top-band title (e.g. after the Anonymize
        toggle, so Name/Date mask or unmask without reopening the series)."""
        for pane in self._panes:
            if not pane.has_data():
                continue
            uid = pane.shown_series_uid()
            se = self._series_by_uid.get(uid) if uid else None
            if se is not None:
                pane._set_pane_title(self._pane_bar(se))

    # ------------------------------------------------ pane name (2027-01-02)
    def _pane_series(self, pane):
        """The Series *pane* shows (live or slept), or None."""
        if pane is None or not pane.has_data():
            return None
        uid = pane.shown_series_uid()
        return self._series_by_uid.get(uid) if uid else None

    def _pane_name_menu(self, pane) -> QMenu:
        """The band's right-click menu: 「ペイン名を設定…」 / 「ペイン名を消去」
        for the data the pane shows (the name belongs to the data)."""
        menu = QMenu(self)
        se = self._pane_series(pane)
        cur = settings.load_pane_name(se.series_uid) if se is not None else ""
        a_set = menu.addAction(t("Set pane name…"))
        a_set.setEnabled(se is not None)
        a_set.triggered.connect(lambda *_a, p=pane: self._pane_name_edit(p))
        a_clr = menu.addAction(t("Clear pane name"))
        a_clr.setEnabled(bool(cur))
        a_clr.triggered.connect(
            lambda *_a, s=se: s is not None and self._set_series_pane_name(s, ""))
        return menu

    def _pane_name_menu_exec(self, pane, pos) -> None:
        self._set_active_pane(pane)
        self._pane_name_menu(pane).exec(pos)

    def _ask_pane_name(self, cur: str):
        """(text, ok) from a one-line input (tests replace this)."""
        from PyQt6.QtWidgets import QInputDialog
        return QInputDialog.getText(
            self, t("Pane name"),
            t("Pane name for this data (shown in the pane band, the Info "
              "list and Orthogonal-View; empty = none):"),
            text=cur)

    def _pane_name_edit(self, pane) -> None:
        se = self._pane_series(pane)
        if se is None:
            return
        name, ok = self._ask_pane_name(settings.load_pane_name(se.series_uid))
        if ok:
            self._set_series_pane_name(se, name)

    def _set_series_pane_name(self, series, name: str) -> None:
        """Save *name* for *series* ('' = none) and show it at once in every
        pane showing that data and in the Info list."""
        settings.save_pane_name(series.series_uid, name)
        for pane in self._panes:
            if pane.has_data() and pane.shown_series_uid() == series.series_uid:
                pane._set_pane_title(self._pane_bar(series))
        tree = getattr(self.browser, "tree", None)
        if tree is not None and hasattr(tree, "refresh_pane_names"):
            tree.refresh_pane_names()

    def _open_anon_settings(self) -> None:
        """Right-click on the Anonymous button → choose which tags the
        Anonymize toggle AND Export (Anon DICOM) blank. Saves the profile and
        redraws overlays so a change takes effect immediately."""
        from multi_dicomviewer.ui.anon_dialog import AnonSettingsDialog
        dlg = AnonSettingsDialog(
            self._anon_tags, self._anon_emptify_private, self
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        tags, emptify_private = dlg.result_profile()
        self._anon_tags = tags
        self._anon_emptify_private = emptify_private
        anonymize.set_anon_profile(tags, emptify_private)
        settings.save_anon_profile(tags, emptify_private)
        # Redraw overlays so the new masking shows at once (when anon is on).
        for v in self._tag_viewers():
            if hasattr(v, "set_tag_keywords"):
                v.set_tag_keywords(self._effective_kw(v))
        self.statusBar().showMessage(
            t("Anonymize settings updated: {n} tag(s)", n=len(tags))
            + (t(" + private") if emptify_private else "")
        )

    def _open_settings(self) -> None:
        """Top-bar Settings button: display count + angio image quality + CT
        colour map, in one popup. Saved and applied live on OK. Export / Import
        (bottom-left) carry ALL the settings in one file."""
        from multi_dicomviewer.ui.settings_dialog import SettingsDialog
        caps = {"CT": self._live_cap[Modality.CT]}
        quality = settings.load_display_quality()
        lv_endo = settings.load_lv_endo_params()
        lv_wall = settings.load_lv_wall_bands()
        coronary = settings.load_coronary_params()
        mouse_grid = settings.load_mouse_grid()
        self._settings_imported = False
        dlg = SettingsDialog(caps, quality, self._open_ct_color,
                             on_advanced=self._open_advanced_quality,
                             parent=self, lv_endo=lv_endo, lv_wall=lv_wall,
                             coronary=coronary, mouse_grid=mouse_grid,
                             on_export=self._export_all_settings,
                             on_import=self._import_all_settings,
                             mem_budget=settings.load_mem_budget(),
                             startup_display=settings.load_startup_display(),
                             mem_used=sum(self._pane_mem(p)
                                          for p in self._live_panes()))
        if dlg.exec() != dlg.DialogCode.Accepted:
            if self._settings_imported:
                # Re-open on the imported values (the old dialog showed the
                # pre-import ones), so the user sees what they now have.
                QTimer.singleShot(0, self._open_settings)
            return
        layout_ok = self._save_settings_dialog(dlg)
        self._apply_saved_settings()
        if not layout_ok:
            QMessageBox.information(
                self, t("マウス操作グリッド"),
                t("各セルに操作を割り当ててください（配置は保存しませんでした）。"))
        self.statusBar().showMessage(
            t("Settings saved (3DCT {ct} live, memory budget {gb:.1f} GB)",
              ct=self._live_cap[Modality.CT], gb=self._mem_budget / 1024 ** 3))

    @staticmethod
    def _save_settings_dialog(dlg) -> bool:
        """Persist the Settings dialog's values (no live apply). Returns False
        when the mouse-grid layout was invalid (that part is then not saved)."""
        settings.save_startup_display(dlg.startup_display())
        settings.save_live_caps(dlg.caps())
        settings.save_mem_budget(*dlg.mem_budget())
        q = settings.load_display_quality()
        q.update(dlg.quality())
        settings.save_display_quality(q)
        settings.save_lv_endo_params(dlg.lv_endo())
        settings.save_lv_wall_bands(dlg.lv_wall())
        settings.save_coronary_params(dlg.coronary())
        # Mouse-operation grid: keep the toggle state; the timing values are
        # saved regardless of layout validity; the layout is saved when every
        # cell is a valid action (duplicates allowed, e.g. the combined
        # play/seek cell can appear more than once).
        mouse_grid = settings.load_mouse_grid()
        mouse_grid["reveal_ms"] = dlg.mouse_grid_reveal_ms()
        mouse_grid["display_ms"] = dlg.mouse_grid_display_ms()
        mouse_grid["lines"] = dlg.mouse_grid_lines()
        new_layout = dlg.mouse_grid_layout()
        layout_ok = (len(new_layout) == 9
                     and all(a in settings.MOUSE_GRID_ACTIONS for a in new_layout))
        if layout_ok:
            mouse_grid["layout"] = new_layout
        settings.save_mouse_grid(mouse_grid)
        return layout_ok

    def _apply_saved_settings(self, all_files: bool = False) -> None:
        """Push the persisted settings to the running app. *all_files* (after an
        Import) also re-reads what the Settings dialog doesn't edit: DICOM-tag
        overlay / Export-field lists, anonymize profile, CT colour map, language."""
        # Display count (over-cap panes sleep now; keep=active so the focused
        # pane is never the one demoted).
        self._live_cap = self._load_live_caps()
        self._mem_budget = settings.mem_budget_bytes()
        self._enforce_live_caps(keep=self._active)
        viewers = self._all_loaded_viewers()
        for v in viewers:
            # Angio quality (+ Advanced) -> canvases + S-Cine/S-Zoom/Denoise.
            if hasattr(v, "reload_display_quality"):
                v.reload_display_quality()
            # LV Auto-Endo params (drops a built Endo so a re-press rebuilds).
            if hasattr(v, "_lv_endo_adv_refresh"):
                v._lv_endo_adv_refresh()
            # LV wall-thickness colour bands -> repaint any live 壁厚 map.
            if hasattr(v, "_lv_wall_bands_refresh"):
                v._lv_wall_bands_refresh()
            # Coronary Tree / Territory appearance (VR tube / LM ratio / halo).
            if hasattr(v, "coronary_params_refresh"):
                v.coronary_params_refresh()
            if hasattr(v, "reload_mouse_grid"):
                v.reload_mouse_grid()
        cw = getattr(self, "_corotree_win", None)
        if cw is not None and hasattr(cw, "coronary_params_refresh"):
            cw.coronary_params_refresh()
        if not all_files:
            return
        cm = settings.load_ct_colormap()
        for v in viewers:
            if hasattr(v, "apply_global_colormap"):
                v.apply_global_colormap(cm["bands"], cm["opacity"],
                                        cm["smooth_mm"])
        _anon = settings.load_anon_profile()
        if _anon is not None:
            self._anon_tags, self._anon_emptify_private = _anon
        else:
            self._anon_tags = list(anonymize.DEFAULT_ANON_TAGS)
            self._anon_emptify_private = anonymize.DEFAULT_EMPTIFY_PRIVATE
        anonymize.set_anon_profile(self._anon_tags, self._anon_emptify_private)
        self._export_fields_by_modality = (
            settings.load_export_fields_by_modality())
        self._tag_keywords_by_modality = settings.load_tag_keywords_by_modality()
        for v in self._tag_viewers():
            v.set_tag_keywords(self._effective_kw(v))
        lang = settings.load_language(i18n.get_language())
        if lang != i18n.get_language():
            i18n.set_language(lang)
            self.retranslate_ui()

    def _export_all_settings(self, dlg) -> None:
        """Settings > Export: write ALL settings into one file. The values now
        in the dialog are included without committing them (the files are
        saved just for the export and then put back, so Cancel still cancels)."""
        path, _ = QFileDialog.getSaveFileName(
            dlg, t("Export settings"), settings.SETTINGS_BUNDLE_DEFAULT_NAME,
            t("Settings file") + " (*.txt);;" + t("All files") + " (*)")
        if not path:
            return
        snap = settings.snapshot_settings()
        try:
            self._save_settings_dialog(dlg)
            settings.export_settings_bundle(path)
        except (OSError, TypeError, ValueError) as exc:
            QMessageBox.critical(dlg, t("Export failed"), str(exc))
            return
        finally:
            settings.restore_settings(snap)
        QMessageBox.information(
            dlg, t("Export settings"),
            t("設定を書き出しました:\n{p}", p=path))

    def _import_all_settings(self, dlg) -> None:
        """Settings > Import: replace ALL settings with an exported file, apply
        them live, and re-open Settings on the imported values."""
        path, _ = QFileDialog.getOpenFileName(
            dlg, t("Import settings"), "",
            t("Settings file") + " (*.txt *.json);;" + t("All files") + " (*)")
        if not path:
            return
        ans = QMessageBox.question(
            dlg, t("Import settings"),
            t("現在の設定をすべて、このファイルの内容に置き換えます。よろしいですか？\n{p}",
              p=path))
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            settings.import_settings_bundle(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(
                dlg, t("Import failed"),
                t("Multi-DicomViewer の設定ファイルではありません。") + f"\n{exc}")
            return
        self._apply_saved_settings(all_files=True)
        self._settings_imported = True
        dlg.reject()
        self.statusBar().showMessage(t("設定をインポートしました: {p}", p=path))

    def _all_loaded_viewers(self) -> list:
        """Every cached viewer across all panes (deduplicated)."""
        seen, out = set(), []
        for pane in self._panes:
            for v in pane.all_viewers():
                if id(v) not in seen:
                    seen.add(id(v))
                    out.append(v)
        return out

    def _open_advanced_quality(self) -> None:
        """Settings ▸ Angio image quality ▸ Advanced… : fine denoise / sharpen /
        CLAHE with a live preview (XA + IVUS only). Saved + applied on OK."""
        from multi_dicomviewer.ui.advanced_quality_dialog import (
            AdvancedQualityDialog)
        dlg = AdvancedQualityDialog(settings.load_advanced_quality(), self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        settings.save_advanced_quality(dlg.values())
        for v in self._all_loaded_viewers():
            if hasattr(v, "reload_display_quality"):
                v.reload_display_quality()

    def _propagate_ct_colormap(self, source, bands, opacity, smooth) -> None:
        """Mirror a colour-map edit from *source* onto every other CT viewer so
        the HU colour map is shared app-wide (each already persisted it)."""
        for v in self._all_loaded_viewers():
            if v is not source and hasattr(v, "apply_global_colormap"):
                v.apply_global_colormap(bands, opacity, smooth)

    def _open_ct_color(self, parent=None) -> None:
        """Open the HU colour-map editor for a CT pane, modal ON TOP of the
        Settings popup (*parent*). Prefers the active pane's CT viewer; else the
        first loaded CT viewer. Tells the user to load a CT series if none open."""
        cands = []
        av = self._active.current_viewer() if self._active else None
        if av is not None:
            cands.append(av)
        cands += [v for v in self._all_loaded_viewers() if v is not av]
        for v in cands:
            if hasattr(v, "_open_setting") and getattr(v, "_vol", None) \
                    is not None:
                v._open_setting(parent=parent, modal=True)
                return
        QMessageBox.information(
            parent or self, t("CT colour"),
            t("Load a CT series first, then edit its HU colour map."))

    def _fit_studies_dock_width(self, width: int) -> None:
        """Thumbnail "Fit: min × 10 across" → widen the Studies dock toward
        *width* px (capped so the viewers keep room). Best-effort: the grid
        wraps to whatever actually fits."""
        dock = self._studies_dock
        if not dock.isVisible():
            dock.setVisible(True)
            self._update_info_btn_text()
        # Leave only a small slice for the panes so the Tree can get large;
        # resizeDocks still won't shrink the central area below its own minimum.
        cap = max(300, self.width() - 120)
        w = max(200, min(int(width), cap))
        self.resizeDocks([dock], [w], Qt.Orientation.Horizontal)

    def _step_studies_dock_width(self, delta: int) -> None:
        """◀ / ▶ toolbar buttons → widen/narrow the Studies dock by *delta* px.
        An always-available alternative to dragging the thin separator. Clamped
        to the dock minimum and to leaving the central panes usable room."""
        dock = self._studies_dock
        if not dock.isVisible():
            dock.setVisible(True)
            self._update_info_btn_text()
        # Leave only a small slice for the panes so the Tree can get large;
        # resizeDocks still clamps to the central area's own minimum width.
        cap = max(dock.minimumWidth(), self.width() - 120)
        w = max(dock.minimumWidth(), min(dock.width() + delta, cap))
        self.resizeDocks([dock], [w], Qt.Orientation.Horizontal)

    def _open_tag_dialog(self, viewer) -> None:
        header = (
            viewer.current_header()
            if hasattr(viewer, "current_header")
            else None
        )
        if header is None:
            QMessageBox.information(
                self,
                t("DICOM Tags"),
                t("Load a series first, then choose overlay items."),
            )
            return
        mod = self._modality_of(viewer)
        current = self._tag_keywords_by_modality.get(mod, [])
        seed = current or default_overlay_keywords(header)
        dlg = TagSelectionDialog(header, seed, self._anon, self)
        if dlg.exec():
            self._apply_tag_keywords(dlg.selected_keywords(), modality=mod)

    def _apply_tag_keywords(
        self,
        keywords,
        modality: str = "XA",
        persist: bool = True,
    ) -> None:
        """Set the overlay selection FOR *modality*, push it to that
        modality's viewers, and (by default) persist it so it survives
        the next app launch."""
        self._tag_keywords_by_modality[modality] = list(keywords)
        for v in self._tag_viewers():
            if self._modality_of(v) == modality:
                v.set_tag_keywords(self._effective_kw(v))
        if persist:
            settings.save_tag_keywords_by_modality(
                self._tag_keywords_by_modality
            )

    def _export_tag_conditions(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            t("Export DICOM tag overlay settings"),
            "tag_conditions.json",
            "JSON (*.json)",
        )
        if not path:
            return
        try:
            settings.export_tag_keywords(
                path, self._tag_keywords_by_modality
            )
        except OSError as exc:
            QMessageBox.critical(self, t("Export failed"), str(exc))
            return
        total = sum(
            len(v) for v in self._tag_keywords_by_modality.values()
        )
        self.statusBar().showMessage(
            t("Exported overlay settings ({n} items across modalities)",
              n=total)
        )

    def _import_tag_conditions(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            t("Import DICOM tag overlay settings"),
            "",
            "JSON (*.json)",
        )
        if not path:
            return
        try:
            imported = settings.import_tag_keywords(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, t("Import failed"), str(exc))
            return
        # Imported conditions become the new persisted defaults — accept
        # either a legacy single list (applied to every modality) or a
        # v2 per-modality dict.
        if isinstance(imported, list):
            by_mod = {mod: list(imported)
                       for mod in settings.TAG_MODALITIES}
        else:
            by_mod = imported
        self._tag_keywords_by_modality = by_mod
        for v in self._tag_viewers():
            v.set_tag_keywords(self._effective_kw(v))
        settings.save_tag_keywords_by_modality(
            self._tag_keywords_by_modality
        )
        kws = by_mod.get("XA", [])
        self.statusBar().showMessage(
            t("Imported overlay settings ({n} items)", n=len(kws))
        )

    def _tags_for_active_pane(self) -> None:
        ordered = [self._active] + [
            p for p in self._panes if p is not self._active
        ]
        for pane in ordered:
            v = pane.current_viewer()
            if (
                v is not None
                and hasattr(v, "current_header")
                and v.current_header() is not None
            ):
                self._open_tag_dialog(v)
                return
        QMessageBox.information(
            self,
            t("DICOM Tags"),
            t("Load a series first, then choose overlay items."),
        )

    # ----------------------------------------------- measurement history
    def _record_measurement(self, m) -> None:
        uid = self._cur_study_uid or "—"
        self._measure_history.setdefault(uid, []).append(m)
        if self._hist_dialog is not None and self._hist_dialog.isVisible():
            self._refresh_history_dialog()

    def _update_measurement(self, m) -> None:
        """A measure's points were edited → replace its Measure History entry in
        place (same figure number, new value). Scans newest-first for a matching
        mid across studies; appends if none (e.g. a measure created before this
        study had a history entry)."""
        uid = self._cur_study_uid or "—"
        for key in (uid, *[k for k in self._measure_history if k != uid]):
            hist = self._measure_history.get(key, [])
            for i in range(len(hist) - 1, -1, -1):
                if getattr(hist[i], "mid", None) == getattr(m, "mid", None):
                    hist[i] = m
                    if (self._hist_dialog is not None
                            and self._hist_dialog.isVisible()):
                        self._refresh_history_dialog()
                    return
        self._record_measurement(m)              # not found → file it fresh

    def _remove_measurement(self, mid: int) -> None:
        """Drop the most-recent history entry for source-measure *mid* — used
        when a trace is 'resumed' (un-committed to keep extending it) so the
        eventual re-commit doesn't leave a duplicate. Scans newest-first and
        removes one match across the current study (falls back to any study)."""
        uid = self._cur_study_uid or "—"
        for key in (uid, *[k for k in self._measure_history if k != uid]):
            hist = self._measure_history.get(key, [])
            for i in range(len(hist) - 1, -1, -1):
                if getattr(hist[i], "mid", None) == mid:
                    del hist[i]
                    if (self._hist_dialog is not None
                            and self._hist_dialog.isVisible()):
                        self._refresh_history_dialog()
                    return

    def _show_history(self) -> None:
        first = self._hist_dialog is None
        if first:
            self._hist_dialog = MeasureHistoryDialog(self)
        self._refresh_history_dialog()
        if first:
            # as wide as the longest entry, at most 80 % of the image area
            # (user 2026-12-31)
            try:
                fw = self._grid_host.width()
            except Exception:                            # noqa: BLE001
                fw = self.width()
            self._hist_dialog.fit_width(fw or self.width())
        self._hist_dialog.show()
        self._hist_dialog.raise_()
        self._hist_dialog.activateWindow()

    def _refresh_history_dialog(self) -> None:
        uid = self._cur_study_uid or "—"
        hist = self._measure_history.get(uid, [])
        self._hist_dialog.set_entries(t("Study Measurement History"), hist)
