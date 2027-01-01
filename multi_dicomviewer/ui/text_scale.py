"""文字サイズ — the size of every on-image text EXCEPT the DICOM tags.

User 2026-12-11: like the top bar's Tag size slider, one 「文字サイズ」 slider
(next to it) sizes all other text drawn on the images — results, WW/WL,
angles, labels, hints, legends — in every viewer (CT, XA, IVUS …). The value
is a percentage of each text's default size and is shared with the CT
viewers' 結果文字サイズ slider (same saved setting, ``ct_result_font_pct``).
"""
from __future__ import annotations

#: slider range (% of the default size); the CT 結果文字サイズ uses the same
PCT_MIN = 50
PCT_MAX = 150
SETTING_KEY = "ct_result_font_pct"

_pct: int | None = None


def clamp(pct) -> int:
    return max(PCT_MIN, min(PCT_MAX, int(pct)))


def pct(owner=None) -> int:
    """The current size (%), read from the saved setting the first time;
    with *owner* (a widget): its pane's own size when it has one (ペイン別
    の表示, ui.pane_disp)."""
    global _pct
    if owner is not None:
        from multi_dicomviewer.ui import pane_disp
        v = pane_disp.lookup(owner, "text")
        if v is not None:
            return clamp(v)
    if _pct is None:
        try:
            from multi_dicomviewer.core import settings as _st
            _pct = clamp(int(_st.load_ui_state(SETTING_KEY, 100) or 100))
        except Exception:                                # noqa: BLE001
            _pct = 100
    return int(_pct)


def set_pct(value) -> int:
    """Set the size (%) for this session (the shell saves it)."""
    global _pct
    _pct = clamp(value)
    return _pct


def size(base, owner=None) -> int:
    """*base* (a default font size, pt or px) at the current size (of
    *owner*'s pane when given)."""
    return max(6, int(round(float(base) * pct(owner) / 100.0)))


def size_f(base, owner=None) -> float:
    return max(6.0, float(base) * pct(owner) / 100.0)


def scaled_font(font, owner=None):
    """A copy of the QFont *font* at the current size (point or pixel)."""
    from PyQt6.QtGui import QFont
    f = QFont(font)
    if f.pointSizeF() > 0:
        f.setPointSizeF(size_f(f.pointSizeF(), owner))
    elif f.pixelSize() > 0:
        f.setPixelSize(size(f.pixelSize(), owner))
    return f
