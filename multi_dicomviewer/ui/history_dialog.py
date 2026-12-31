"""Measurement-history window.

A small modeless dialog the shell pops up on "Measure History". It only
renders a snapshot it is handed; the shell owns the per-study history
(kept in memory until the app exits) and re-pushes it when it changes
while the window is open.

Width (user 2026-12-31): on its first opening the window is as wide as its
longest entry (no wrapping) — at most 80 % of the image area's width; an
entry wider than that wraps at the right edge (no horizontal scrolling).
"""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialogButtonBox,
    QDialog,
    QLabel,
    QListWidget,
    QListView,
    QStyle,
    QVBoxLayout,
)

from multi_dicomviewer.i18n import t


#: the share of the image area's width the window may take on its first
#: opening (wider entries wrap)
MAX_FRAME_FRAC = 0.80
#: the narrowest first width (px)
MIN_W = 360


class MeasureHistoryDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(t("Measure History"))
        self.resize(360, 440)

        self._header = QLabel("—")
        self._header.setStyleSheet("color:#ccc; padding:2px;")
        self._list = QListWidget()
        # an entry wider than the window wraps at its right edge — never a
        # horizontal scroll bar
        self._list.setWordWrap(True)
        self._list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._list.setResizeMode(QListView.ResizeMode.Adjust)
        self._list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setHorizontalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.close)
        btns.accepted.connect(self.close)

        lay = QVBoxLayout(self)
        lay.addWidget(self._header)
        lay.addWidget(self._list, 1)
        lay.addWidget(btns)

    def set_entries(self, title: str, measurements) -> None:
        """Render *measurements* (a list of Measurement) under *title*."""
        measurements = list(measurements or [])
        self._header.setText(
            t("{title} — {count} item(s)").format(title=title, count=len(measurements))
        )
        self._list.clear()
        if not measurements:
            self._list.addItem(t("(No measurements yet)"))
            return
        for i, m in enumerate(measurements, 1):
            label = m.label() or "—"
            self._list.addItem(f"{i:>2}.  {m.kind}: {label}")

    def text_width(self) -> int:
        """The window width (px) that shows every entry and the header on one
        line each (an entry's own line breaks kept)."""
        fm = self._list.fontMetrics()
        w = 0
        for i in range(self._list.count()):
            for ln in (self._list.item(i).text() or "").split("\n"):
                w = max(w, fm.horizontalAdvance(ln))
        w = max(w, self._header.fontMetrics().horizontalAdvance(
            self._header.text()) + 4)
        st = self._list.style()
        sb = st.pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        fr = 2 * self._list.frameWidth()
        m = self.layout().contentsMargins()
        # the item's own padding / focus frame and a little slack
        return int(w + sb + fr + m.left() + m.right() + 16)

    def fit_width(self, frame_w: int) -> None:
        """The first opening's width: the entries' one-line width, at most
        MAX_FRAME_FRAC of the image area's width *frame_w* (wider ones then
        wrap); never narrower than MIN_W unless the area is."""
        cap = int(MAX_FRAME_FRAC * max(int(frame_w), 0))
        w = max(self.text_width(), MIN_W)
        if cap > 0:
            w = min(w, max(cap, 240))
        self.resize(w, self.height())
