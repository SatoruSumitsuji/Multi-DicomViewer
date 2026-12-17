"""Progress + result dialogs of the CPR Auto-Track (user 2026-11-18): the
trace runs in the foreground, so a progress window shows what it is doing
(trunk mm / branch k of n / total mm) with a 停止 button, and the result is
always shown in a dialog (also when nothing was found, with the reason).

While it runs a large red 「■ Auto-Track 停止」 button floats over the top of
the images (user 2026-11-25: how to stop was not obvious) — the progress
window's 停止 and a right-click anywhere stop it too."""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import (QApplication, QMessageBox, QProgressDialog,
                             QPushButton, QWidget)

from multi_dicomviewer.i18n import t


class _RightClickStop(QObject):
    """While Auto-Track runs: a right-click ANYWHERE (panes included) stops
    it (user 2026-11-19); other clicks / wheel outside the progress window
    are swallowed so the trace is not disturbed mid-way."""

    _MOUSE = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
              QEvent.Type.MouseButtonDblClick, QEvent.Type.Wheel)

    def __init__(self, owner):
        super().__init__()
        self._owner = owner

    def eventFilter(self, obj, ev):                      # noqa: N802
        try:
            if ev.type() not in self._MOUSE or not isinstance(obj, QWidget):
                return False
            for w in (self._owner._dlg, self._owner._stop_btn):
                if w is not None and (obj is w or w.isAncestorOf(obj)):
                    return False                     # the 停止 buttons etc.
            if (ev.type() == QEvent.Type.MouseButtonPress
                    and ev.button() == Qt.MouseButton.RightButton):
                self._owner._on_cancel()
            return True
        except Exception:                                # noqa: BLE001
            return False


class AutoTrackProgress:
    """``with AutoTrackProgress(parent) as pg: extend_vessel(...,
    cancel=pg.cancelled, progress=pg.update)``."""

    _STOP_STYLE = (
        "QPushButton { background:#d62828; color:white; font-weight:bold;"
        " font-size:%dpx; border:2px solid #7a0d0d; border-radius:7px;"
        " padding:%s; }"
        "QPushButton:hover { background:#e63946; }"
        "QPushButton:pressed { background:#9b1c1c; }")

    def __init__(self, parent=None, name: str = "", anchor=None,
                 draw_toggle: bool = False, below_stop: bool = False):
        self._parent = parent
        self._name = name
        # the window under the red stop button (image centre, top) instead
        # of the main window's top-left — Draw Line/Point's run, where no
        # trace is watched step by step (user 2026-12-16)
        self._below_stop = bool(below_stop)
        self._anchor = anchor          # the image area the stop button sits on
        self._draw_toggle = bool(draw_toggle)
        self._dlg = None
        self._stop_btn = None
        self._stop_box = None          # the floating window (checkbox + 停止)
        self._draw_chk = None
        self._cancel = False
        self._filter = None
        self._status = ""              # run(): the worker's latest text

    def __enter__(self):
        d = QProgressDialog(t("Auto-Track: 準備中…"), t("停止"), 0, 0,
                            self._parent)
        d.setWindowTitle(t("Auto-Track") + (f" — {self._name}"
                                            if self._name else ""))
        # not modal: the right-click stop has to reach the panes (the
        # filter below swallows every other click there meanwhile)
        d.setWindowModality(Qt.WindowModality.NonModal)
        d.setMinimumDuration(0)
        d.setAutoClose(False)
        d.setAutoReset(False)
        d.canceled.connect(self._on_cancel)
        cb = d.findChild(QPushButton)
        if cb is not None:                       # the dialog's 停止: red too
            cb.setStyleSheet(self._STOP_STYLE % (13, "4px 14px"))
        d.show()
        # keep the panes visible (the trace is watched step by step): the
        # window sits at the top-left of the main window, over the toolbar
        try:
            top = self._parent.window() if self._parent is not None else None
            if top is not None:
                g = top.frameGeometry()
                d.move(g.left() + 24, g.top() + 60)
        except Exception:                                # noqa: BLE001
            pass
        # painted NOW (user 2026-12-16: the window came a little late and
        # it looked as if nothing had started)
        d.repaint()
        QApplication.processEvents()
        QApplication.processEvents()
        self._dlg = d
        self._show_stop_button()
        if self._below_stop:
            self._move_below_stop()
        app = QApplication.instance()
        if app is not None:
            self._filter = _RightClickStop(self)
            app.installEventFilter(self._filter)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        return self

    def _move_below_stop(self) -> None:
        """The progress window just under the stop button, as wide as it
        and centred on it (user 2026-12-17: it grew to the right as its
        text changed — the width is fixed, the text wraps), or, with no
        button, centred under the top of the image area."""
        d = self._dlg
        if d is None:
            return
        try:
            box = self._stop_box
            if box is not None and box.isVisible():
                g = box.frameGeometry()
                from PyQt6.QtWidgets import QLabel
                lab = d.findChild(QLabel)
                if lab is not None:
                    lab.setWordWrap(True)
                extra = d.frameGeometry().width() - d.width()
                d.setFixedWidth(max(160, g.width() - extra))
                d.adjustSize()
                d.move(g.left(), g.bottom() + 10)
                d.raise_()
                d.repaint()
                QApplication.processEvents()
                return
            else:
                area = self._area_rect()
                if area is None:
                    return
                cx, y = area.center().x(), area.y() + 40
            d.adjustSize()
            d.move(cx - d.frameGeometry().width() // 2, y)
            d.raise_()
            d.repaint()
            QApplication.processEvents()
        except Exception:                                # noqa: BLE001
            pass

    def _area_rect(self):
        """Global rect the stop button is centred on: the union of the
        anchor widgets (the left + right image panes) — so it sits between
        the two images, just below their top."""
        from PyQt6.QtCore import QRect
        anc = self._anchor
        if anc is None:
            anc = self._parent.window() if self._parent is not None else None
        if anc is None:
            return None
        ws = list(anc) if isinstance(anc, (list, tuple)) else [anc]
        rect = None
        for w in ws:
            try:
                if w is None or not w.isVisible():
                    continue
                g = QRect(w.mapToGlobal(w.rect().topLeft()), w.size())
                rect = g if rect is None else rect.united(g)
            except Exception:                            # noqa: BLE001
                continue
        return rect

    def _show_stop_button(self) -> None:
        """The red stop button, floating between the two images just below
        their top (user 2026-11-25: closer, smaller) — a frameless
        always-on-top tool window: a child widget would hide under the GL
        canvas."""
        try:
            from PyQt6.QtWidgets import QCheckBox, QVBoxLayout, QWidget
            area = self._area_rect()
            box = QWidget()
            box.setWindowFlags(Qt.WindowType.Tool
                               | Qt.WindowType.FramelessWindowHint
                               | Qt.WindowType.WindowStaysOnTopHint)
            box.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(4)
            if self._draw_toggle:
                # (user 2026-12-04) once the trace is clearly going the right
                # way: stop drawing it and run on at full speed to its end
                c = QCheckBox(t("AutoTrack描画停止・計算継続"))
                c.setCursor(Qt.CursorShape.PointingHandCursor)
                c.setToolTip(t("方向が正しいと判断したらチェック：描画を止めて、"
                               "最遠位まで高速で追跡を続けます"))
                c.setStyleSheet(
                    "QCheckBox { background:#fff3c4; color:black;"
                    " font-weight:bold; font-size:16px; padding:5px 10px;"
                    " border:2px solid #b8860b; border-radius:6px; }")
                lay.addWidget(c)
                self._draw_chk = c
            b = QPushButton(t("■ Auto-Track 停止"))
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(t("右クリックでも停止できます"))
            b.setStyleSheet(self._STOP_STYLE % (25, "7px 25px"))   # ×1.8
            b.clicked.connect(self._on_cancel)
            lay.addWidget(b)
            box.adjustSize()
            if area is not None:
                box.move(area.x() + (area.width() - box.width()) // 2,
                         area.y() + 40)
            box.show()
            box.raise_()
            self._stop_btn = b
            self._stop_box = box
        except Exception:                                # noqa: BLE001
            self._stop_btn = None
            self._stop_box = None

    def __exit__(self, *exc):
        QApplication.restoreOverrideCursor()
        app = QApplication.instance()
        if app is not None and self._filter is not None:
            app.removeEventFilter(self._filter)
        self._filter = None
        if self._stop_box is not None:
            self._stop_box.close()
            self._stop_box.deleteLater()
            self._stop_box = None
            self._stop_btn = None
            self._draw_chk = None
        elif self._stop_btn is not None:
            self._stop_btn.close()
            self._stop_btn.deleteLater()
            self._stop_btn = None
        if self._dlg is not None:
            self._dlg.close()
            self._dlg.deleteLater()
            self._dlg = None
        return False

    def _on_cancel(self):
        self._cancel = True
        if self._stop_btn is not None:           # show that it was heard
            self._stop_btn.setEnabled(False)
            self._stop_btn.setText(t("停止中…"))

    def cancelled(self) -> bool:
        return self._cancel

    def draw_off(self) -> bool:
        """「AutoTrack描画停止・計算継続」 checked: the trace is not drawn
        any more (it runs on at full speed)."""
        c = self._draw_chk
        try:
            return c is not None and c.isChecked()
        except RuntimeError:                     # (already deleted)
            return False

    def text(self) -> str:
        return self._dlg.labelText() if self._dlg is not None else ""

    # ---- a long calculation that keeps the window moving (user 2026-12-16)
    _SPIN = "◐◓◑◒"

    def set_status(self, text: str) -> None:
        """The text shown by run() — safe to call from its worker thread
        (only stored; the GUI thread shows it at its next tick)."""
        self._status = str(text or "")

    def _tick(self, t0: float, k: int) -> None:
        import time
        if self._dlg is None:
            return
        sec = int(time.monotonic() - t0)
        self._dlg.setLabelText(
            (self._status + "\n" if self._status else "")
            + self._SPIN[k % len(self._SPIN)] + " "
            + t("計算中… {s} 秒", s=sec) + "\n" + t("右クリックで停止"))
        QApplication.processEvents()

    def run(self, fn, status: str = ""):
        """fn() in a worker thread while the window keeps moving (a
        turning mark + the seconds, the busy bar, 停止 answered at once) —
        a calculation on the GUI thread froze the window between its
        progress calls. fn must not touch Qt (report with set_status;
        stop on cancelled()). Its result returned / its error raised."""
        import threading
        import time
        if status:
            self._status = str(status)
        box = {}

        def work():
            try:
                box["res"] = fn()
            except BaseException as e:                   # noqa: BLE001
                box["exc"] = e
        th = threading.Thread(target=work, daemon=True)
        t0 = time.monotonic()
        self._tick(t0, 0)
        th.start()
        k = 1
        while th.is_alive():
            th.join(0.05)
            self._tick(t0, k // 3)
            k += 1
        if "exc" in box:
            raise box["exc"]
        return box.get("res")

    def update(self, stage, line_mm, total_mm, k=0, n=0, name="") -> None:
        if self._dlg is None:
            return
        if stage == "autotree":              # 全自動抽出: its stage
            s = t("全自動抽出：{s}…", s=name)
            self._dlg.setLabelText(s + "\n" + t("右クリックで停止"))
            QApplication.processEvents()
            return
        if stage == "seed":                  # Draw Point: its own text only
            s = name                         # (no 分枝 0 / 0・0 mm, 2026-12-11)
        elif stage == "batch_range":         # Draw(範囲内) line k of n
            s = t("自動延長 {k} / {n}：「{nm}」の点と点の間を描画中…",
                  k=k, n=n, nm=name)
        elif stage == "batch_ext":           # Draw(延長): from its end
            s = t("自動延長 {k} / {n}：「{nm}」を終点から延長中… {a:.0f} mm",
                  k=k, n=n, nm=name, a=line_mm)
        elif stage == "recentre":            # 中心点補正: line k of n
            s = t("中心点補正 {k} / {n}：「{nm}」を内腔の中心へ補正中…",
                  k=k, n=n, nm=name)
        elif stage == "batch":               # 側枝抽出: line k of n
            s = t("自動延長 {k} / {n}：「{nm}」を近位へ追跡中… {a:.0f} mm",
                  k=k, n=n, nm=name, a=line_mm)
        elif stage == "trunk":
            s = t("幹を追跡中… {a:.0f} mm（合計 {b:.0f} mm）", a=line_mm,
                  b=total_mm)
        else:
            s = t("分枝 {k} / {n} を追跡中…（合計 {b:.0f} mm）", k=k, n=n,
                  b=total_mm)
        self._dlg.setLabelText(s + "\n" + t("右クリックで停止"))
        QApplication.processEvents()


def show_result(parent, text: str, ok: bool = True, extra="",
                modeless: bool = False):
    """The Auto-Track result, always in a dialog. *extra* = one button text
    (→ returns True when chosen) or a list of them (→ returns the index of
    the one chosen, -1 for OK). *modeless*: the windows behind stay usable
    while it waits (a fork — the right pane can be rotated to compare the
    numbered candidates); it still returns only once answered."""
    many = isinstance(extra, (list, tuple))
    labels = list(extra) if many else ([extra] if extra else [])
    if not labels:
        (QMessageBox.information if ok else QMessageBox.warning)(
            parent, t("Auto-Track"), text)
        return -1 if many else False
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information if ok
                else QMessageBox.Icon.Warning)
    box.setWindowTitle(t("Auto-Track"))
    box.setText(text)
    btns = [box.addButton(s, QMessageBox.ButtonRole.AcceptRole)
            for s in labels]
    box.addButton(QMessageBox.StandardButton.Ok)
    if modeless:
        from PyQt6.QtCore import QEventLoop
        box.setWindowModality(Qt.WindowModality.NonModal)
        loop = QEventLoop()
        box.finished.connect(loop.quit)
        box.show()
        box.raise_()
        loop.exec()
    else:
        box.exec()
    hit = box.clickedButton()
    k = next((i for i, b in enumerate(btns) if b is hit), -1)
    return k if many else k == 0
