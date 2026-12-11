"""Live language switch, safety net (user 2026-12-11).

Each window's ``retranslate_ui`` re-applies the strings it knows about, but a
hand-kept list always misses some controls (the CT LV bar stayed Japanese on
an English UI). :func:`retranslate_widgets` walks EVERY widget under the given
roots and re-applies any label / tooltip / title that is a known translation
(:func:`multi_dicomviewer.i18n.retranslate_text`) in the active language.
Dynamic text (file names, values, formatted strings) is not a table entry and
is left alone; user-entered text (line edits, combo items) is never touched.
"""
from __future__ import annotations

from PyQt6.QtWidgets import (QAbstractButton, QApplication, QDockWidget,
                             QGroupBox, QLabel, QWidget)

from multi_dicomviewer.i18n import retranslate_text


def _fix(getter, setter) -> bool:
    try:
        new = retranslate_text(getter())
    except Exception:                                    # noqa: BLE001
        return False
    if new is None:
        return False
    setter(new)
    return True


def retranslate_widget(w: QWidget) -> int:
    """Re-translate one widget's text / tooltip / title; returns the count."""
    n = 0
    full = getattr(w, "_full_text", None)            # FitButton (elided label)
    if isinstance(w, QAbstractButton):
        if isinstance(full, str):
            n += _fix(lambda: w._full_text, w.setText)
        else:
            n += _fix(w.text, w.setText)
    elif isinstance(w, QLabel):
        n += _fix(w.text, w.setText)
    elif isinstance(w, QGroupBox):
        n += _fix(w.title, w.setTitle)
    elif isinstance(w, QDockWidget):
        n += _fix(w.windowTitle, w.setWindowTitle)
    if isinstance(getattr(w, "_help_tip", None), str):   # FitButton help text
        n += _fix(lambda: w._help_tip, w.setHelpToolTip)
    else:
        n += _fix(w.toolTip, w.setToolTip)
    return n


def retranslate_widgets(roots=None) -> int:
    """Walk *roots* (default: every top-level widget) and all their children."""
    if roots is None:
        roots = QApplication.topLevelWidgets()
    n = 0
    seen: set = set()
    for r in roots:
        if r is None:
            continue
        for w in [r, *r.findChildren(QWidget)]:
            if id(w) in seen:
                continue
            seen.add(id(w))
            n += retranslate_widget(w)
    return n
