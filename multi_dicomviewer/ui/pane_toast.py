# -*- coding: utf-8 -*-
"""Short centred caption over a pane ("Zoom適応" when a tool key switches the
measure mode) — the frame blink alone was easy to miss.

A frameless, click-through TOP-LEVEL tool-tip window rather than a child
label: the CT panes are native OpenGL surfaces, which a sibling/child QLabel
cannot reliably paint over (Windows), whereas a separate window always does.
"""
from __future__ import annotations

from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtWidgets import QLabel

_toasts: list = []          # one label per pane shown at once (reused)
_gen = 0
_tag = None                 # the showing toast's tag (hide_pane_toast)

#: CT tool id → caption word (the tool buttons' names without the key).
_TOOL_WORDS = {"ZOOM": "Zoom", "MOVE": "Move", "ROTATE": "Rotate",
               "SPIN": "Spin", "PAGING": "Paging", "THICK": "Thick", "WL": "WL"}


#: the caption on a pane where the tool key does nothing (75 % transparent)
DIM_OPACITY = 0.25


def tool_inactive_on_pane(viewer, key: str, tool: str) -> bool:
    """True when *tool* really does NOTHING on pane *key* (user 2026-12-01:
    its caption is drawn faint there). A tool that acts differently but
    still acts (Rotate / Spin turning the short-axis, Paging along the
    centreline, a VR turned / zoomed / panned) is NOT inactive:
      - a VR pane: Paging / Thick (a drag only turns the model);
      - the short-axis pane (a CPR open): Thick;
      - Epi tracing: Move on the reference (non-trace) pane;
      - the LV short-axis / a locked long axis: Rotate / Paging (both)."""
    vr = getattr(viewer, "_vr_on", None) or {}
    if vr.get(key):
        return tool in ("PAGING", "THICK")
    if (getattr(viewer, "_cpr", None) is not None and key == "A"
            and tool == "THICK"):
        return True
    lv = getattr(viewer, "_lv", None)
    if (tool == "MOVE" and isinstance(lv, dict) and lv.get("pass") == "epi"
            and lv.get("sax") is None and key != lv.get("pane")):
        return True
    if tool in ("ROTATE", "PAGING"):
        for nm in ("_lv_sax_active", "_lv_axis_locked"):
            f = getattr(viewer, nm, None)
            try:
                if callable(f) and f():
                    return True
            except Exception:                        # noqa: BLE001
                pass
    return False


def show_tool_toast(viewer, tool: str) -> None:
    """CT viewers: after a tool key really switched the tool, show
    "<Tool>適応" centred on the panes for the Settings time
    (計測モード変更表示時間; 0 = off) — always on BOTH panes (user
    2026-12-01: it was on the active pane only when the tool acts
    differently on the two — a short-axis / VR open —, which read as the
    key sometimes showing on one pane only); on a pane where the tool does
    nothing it is drawn 75 % transparent (tool_inactive_on_pane)."""
    from multi_dicomviewer.core import settings
    from multi_dicomviewer.i18n import t
    try:
        ms = int(settings.load_display_quality().get("tool_toast_ms", 500))
    except (TypeError, ValueError):
        ms = 500
    if ms <= 0:
        return
    frames = getattr(viewer, "_frames", None) or {}
    keys = [k for k in ("A", "B") if k in frames]
    word = _TOOL_WORDS.get(tool, str(tool).capitalize())
    show_pane_toast([frames.get(k) for k in keys], t("{tool}適応", tool=word),
                    ms, opacity=[DIM_OPACITY if tool_inactive_on_pane(
                        viewer, k, tool) else 1.0 for k in keys])


def _new_label() -> QLabel:
    lab = QLabel()
    lab.setWindowFlags(Qt.WindowType.ToolTip
                       | Qt.WindowType.FramelessWindowHint
                       | Qt.WindowType.WindowStaysOnTopHint
                       | Qt.WindowType.WindowDoesNotAcceptFocus)
    lab.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    lab.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lab.setStyleSheet(
        "QLabel{background:rgba(0,0,0,170);color:#ffe000;"
        "border:2px solid #ff2020;border-radius:8px;"
        "padding:10px 22px;font-size:26px;font-weight:bold;}")
    return lab


def hide_pane_toast(tag) -> bool:
    """Hide the toast now when it is the one shown with *tag* (and still
    showing). True = hidden."""
    global _gen, _tag
    if tag is None or _tag != tag:
        return False
    _tag = None
    _gen += 1                                 # its timer no longer matters
    hid = False
    for lab in _toasts:
        try:
            hid = hid or lab.isVisible()
            lab.hide()
        except RuntimeError:
            pass
    return hid


def show_pane_toast(widgets, text: str, ms: int, opacity=None,
                    tag=None, at=None) -> None:
    """Show *text* centred over each visible widget in *widgets* (one widget
    or a list) for *ms* milliseconds (0 = nothing). A new toast replaces the
    ones still showing. *opacity*: one value per widget (1.0 = solid).
    *tag*: a name hide_pane_toast can take it away by before its time.
    *at*: a global QPoint — the (first) toast's TOP-CENTRE goes there instead
    of the widget's centre (e.g. above the gap between the two panes)."""
    global _gen, _tag
    if not isinstance(widgets, (list, tuple)):
        widgets = [widgets]
    if ms <= 0 or not text:
        return
    ops = list(opacity) if opacity is not None else []
    shown = []
    for i, w in enumerate(widgets):
        try:
            if w is not None and w.isVisible():
                shown.append((w, float(ops[i]) if i < len(ops) else 1.0))
        except RuntimeError:                  # widget deleted meanwhile
            pass
    for lab in _toasts:                       # drop the previous toast(s)
        try:
            lab.hide()
        except RuntimeError:
            pass
    if not shown:
        return
    while len(_toasts) < len(shown):
        _toasts.append(_new_label())
    for (w, op), lab in zip(shown, _toasts):
        try:
            lab.setWindowOpacity(op)
            lab.setText(text)
            lab.adjustSize()
            if at is not None and lab is _toasts[0]:
                lab.move(at.x() - lab.width() // 2, at.y())
            else:
                c = w.mapToGlobal(QPoint(w.width() // 2, w.height() // 2))
                lab.move(c.x() - lab.width() // 2,
                         c.y() - lab.height() // 2)
            lab.show()
            lab.raise_()
        except RuntimeError:
            continue
    _gen += 1
    gen = _gen
    _tag = tag

    def _hide():
        global _tag
        if gen == _gen:
            _tag = None
            for lab in _toasts:
                try:
                    lab.hide()
                except RuntimeError:
                    pass

    QTimer.singleShot(int(ms), _hide)
