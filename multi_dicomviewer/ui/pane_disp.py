"""ペイン別の表示 (user 2027-01-02): a pane's own DICOM情報 / タグサイズ /
文字サイズ / 画像の不透明度.

A pane chosen by Shift+click on its title bar takes the top bar's four
display controls alone; the values are kept on the pane (the shell's
ViewerPane) as ``_mdv_disp`` = {"info": bool, "tag": pt, "text": %,
"op": %} — a key present overrides the top bar's value for every viewer
in that pane. 「表示リセット」 clears them (every pane follows the top bar
again). Session only (not saved).

Viewers reading a shared value (ui.text_scale / ui.image_opacity) pass
themselves as *owner*: the nearest parent widget holding ``_mdv_disp``
answers for them.
"""
from __future__ import annotations

ATTR = "_mdv_disp"
KEYS = ("info", "tag", "text", "op")


def lookup(owner, key):
    """The pane override *key* of the pane holding widget *owner*, or
    None (no owner / not in a pane / no such override)."""
    w = owner
    for _ in range(60):
        if w is None:
            return None
        d = getattr(w, ATTR, None)
        if d is not None:
            return d.get(key)
        try:
            w = w.parentWidget()
        except (AttributeError, RuntimeError, TypeError):
            return None
    return None
