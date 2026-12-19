"""Live language switch, safety net (user 2026-12-11).

Each window's ``retranslate_ui`` re-applies the strings it knows about, but a
hand-kept list always misses some controls (the CT LV bar stayed Japanese on
an English UI). :func:`retranslate_widgets` walks EVERY widget under the given
roots and re-applies any label / tooltip / title that is a known translation
(:func:`multi_dicomviewer.i18n.retranslate_text`) in the active language.
Dynamic text (file names, values, formatted strings) is not a table entry and
is left alone; user-entered text (line edits, combo items) is never touched.

Exact redo (user 2026-12-20): a text is guessed back to its key only as a
last resort — 「保存」 and 「Save」 are both "Save" in English, 「全表示」 and
「すべて表示」 both "Show All", so after English → 日本語 the CoronaryTree
tab's 保存 / 全表示 stayed "Save" / "Show All". :func:`install` makes every
label / title / tooltip set from a :func:`~multi_dicomviewer.i18n.t` result
remember it (``_i18n_text`` / ``_i18n_tip``), and the walk redoes it from its
own key and placeholders (formatted texts too).
"""
from __future__ import annotations

from PyQt6.QtWidgets import (QAbstractButton, QApplication, QCheckBox,
                             QDockWidget, QGroupBox, QLabel, QPushButton,
                             QRadioButton, QWidget)

from multi_dicomviewer.i18n import Tr, redo, retranslate_text

_installed = False


def _note(w, attr, s) -> None:
    try:
        setattr(w, attr, s if isinstance(s, Tr) else None)
    except Exception:                                    # noqa: BLE001
        pass


def _wrap_init(cls, attr) -> None:
    orig = cls.__init__

    def __init__(self, *a, **k):
        orig(self, *a, **k)
        for x in a:
            if isinstance(x, str):
                _note(self, attr, x)
                break

    cls.__init__ = __init__


def _wrap_set(cls, name, attr) -> None:
    orig = getattr(cls, name)

    def setter(self, s, *a, **k):
        orig(self, s, *a, **k)
        _note(self, attr, s)

    setattr(cls, name, setter)


def install() -> None:
    """Once, before the UI is built: widgets remember the t() result they
    were given (constructor or setter) — see the module docstring."""
    global _installed
    if _installed:
        return
    _installed = True
    try:
        for cls in (QPushButton, QCheckBox, QRadioButton, QLabel, QGroupBox,
                    QDockWidget):
            _wrap_init(cls, "_i18n_text")
        _wrap_set(QAbstractButton, "setText", "_i18n_text")
        _wrap_set(QLabel, "setText", "_i18n_text")
        _wrap_set(QGroupBox, "setTitle", "_i18n_text")
        _wrap_set(QDockWidget, "setWindowTitle", "_i18n_text")
        _wrap_set(QWidget, "setToolTip", "_i18n_tip")
    except Exception:                                    # noqa: BLE001
        pass                     # (the walk still guesses keys back)


def _fix(getter, setter, attr=None, w=None) -> bool:
    try:
        cur = getter()
        new = redo(cur)                  # its own key (t() remembered it)
        kept = getattr(w, attr, None) if attr is not None else None
        if new is None and kept is not None and str(kept) == str(cur):
            new = redo(kept)             # (only while it is still shown)
            if new is not None:
                setattr(w, attr, new)
                if new == cur:
                    return False
                setter(new)
                return True
        if new is None:
            new = retranslate_text(cur)  # guessed back from the text
        elif new == cur:
            return False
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
            n += _fix(w.text, w.setText, "_i18n_text", w)
    elif isinstance(w, QLabel):
        n += _fix(w.text, w.setText, "_i18n_text", w)
    elif isinstance(w, QGroupBox):
        n += _fix(w.title, w.setTitle, "_i18n_text", w)
    elif isinstance(w, QDockWidget):
        n += _fix(w.windowTitle, w.setWindowTitle, "_i18n_text", w)
    if isinstance(getattr(w, "_help_tip", None), str):   # FitButton help text
        n += _fix(lambda: w._help_tip, w.setHelpToolTip)
    else:
        n += _fix(w.toolTip, w.setToolTip, "_i18n_tip", w)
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
