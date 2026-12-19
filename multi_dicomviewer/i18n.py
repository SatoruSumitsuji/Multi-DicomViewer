"""Lightweight UI translation.

``t("English source")`` returns the string in the active language. English
is the canonical KEY (identity), so any untranslated / partially-translated
string safely falls back to the readable English source — migration can be
done module by module without ever showing a blank or a raw key.

Other languages provide an ``{english: translated}`` JSON table at
``resources/i18n/<code>.json``. Placeholders use ``str.format`` so callers
pass named values: ``t("At most {n} panes can play.", n=4)``.

The active language is chosen by the shell at startup (persisted via
:mod:`multi_dicomviewer.core.settings`); this module just holds the current
code and the lazily-loaded tables. ``t()`` reads the current code on every
call, so switching language is LIVE: the shell calls ``set_language`` then
walks the persistent widgets' ``retranslate_ui`` to re-apply strings in
place (no restart). On-demand dialogs / menus are rebuilt on open and pick
up the new language for free.
"""
from __future__ import annotations

import json
import os

#: code -> native display name, in menu order. English first (the keys).
LANGUAGES = {
    "en": "English",
    "ja": "日本語",
    "zh": "中文",
    "es": "Español",
}
DEFAULT = "en"

_lang = DEFAULT
_tables: dict[str, dict] = {}


def _table_path(code: str) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "resources", "i18n", f"{code}.json")


def _table(code: str) -> dict:
    """The {source: translated} map for *code*, loaded once. A missing/broken
    table is the empty map → t() returns its key.

    Keys are the source string as written in the code — English for most of
    the UI, Japanese for parts written in Japanese first. ``en.json`` maps
    those Japanese-source keys to English (English keys need no entry)."""
    if code not in _tables:
        tbl: dict = {}
        try:
            with open(_table_path(code), encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                tbl = {str(k): str(v) for k, v in loaded.items()}
        except Exception:          # noqa: BLE001 — missing table ⇒ keys
            tbl = {}
        _tables[code] = tbl
    return _tables[code]


def enabled_languages() -> dict:
    """Languages actually offered in the UI: English (the keys) plus any
    whose table file exists yet. Adding resources/i18n/<code>.json later
    (e.g. zh/es) makes it appear automatically — no code change."""
    out = {"en": LANGUAGES["en"]}
    for code, name in LANGUAGES.items():
        if code != "en" and os.path.exists(_table_path(code)):
            out[code] = name
    return out


def set_language(code: str) -> None:
    global _lang
    _lang = code if code in LANGUAGES else DEFAULT
    _table(_lang)              # warm the table so first t() is cheap


def get_language() -> str:
    return _lang


class Tr(str):
    """What :func:`t` returns: the translated text (a plain ``str`` in every
    use), remembering its key and placeholders. A live language switch can
    then redo a label exactly (:func:`redo`) instead of guessing the key back
    from the text — 「保存」 and 「Save」 are both "Save" in English, so a
    Save button switched English → 日本語 stayed "Save" (user 2026-12-20).
    Widgets that keep the Python string (FitButton's label / help tip, or
    one a plain widget remembered, ``ui.retranslate_walk.install``) are
    redone this way. ``t(a) + " " + t(b)`` and ``t("・").join(...)`` keep
    their parts (*parts*), so a joined tooltip is redone piece by piece."""

    key: str = ""
    kw: dict | None = None
    parts: list | None = None

    def __add__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        return _cat([self, other])

    def __radd__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        return _cat([other, self])

    def join(self, items):
        items = list(items)
        str.join(self, items)                    # (its TypeError for non-str)
        seq: list = []
        for i, x in enumerate(items):
            if i:
                seq.append(self)
            seq.append(x)
        return _cat(seq)


def _cat(seq) -> "Tr":
    """*seq* (str / Tr pieces) as one Tr remembering its pieces."""
    flat: list = []
    for p in seq:
        if isinstance(p, Tr) and p.parts is not None:
            flat.extend(p.parts)
        else:
            flat.append(p)
    out = Tr("".join(str.__str__(p) for p in flat))
    out.parts = flat
    return out


def tjoin(sep: str, items) -> "Tr":
    """``sep.join(items)`` remembering the t() pieces (see :class:`Tr`)."""
    return Tr.join(Tr(sep), items)


def t(text: str, **kwargs) -> str:
    """Translate *text* (English key) to the active language, filling any
    ``{name}`` placeholders from *kwargs*. Unknown keys fall back to the
    source — except that a Japanese-source key outside Japanese goes through
    the English table first, so no Japanese is left on a non-Japanese UI."""
    key = str(text)
    s = _table(_lang).get(key)
    if s is None:
        s = key if _lang == "ja" else _table("en").get(key, key)
    out = Tr(s.format(**kwargs) if kwargs else s)
    out.key = key
    out.kw = dict(kwargs) if kwargs else None
    return out


def redo(s):
    """*s* again in the ACTIVE language when it came from :func:`t` (its
    placeholders that came from t() redone too), else None."""
    if not isinstance(s, Tr):
        return None
    if s.parts is not None:
        if not any(isinstance(p, Tr) and (p.key or p.parts is not None)
                   for p in s.parts):
            return None
        return _cat([(redo(p) if isinstance(p, Tr) else None) or p
                     for p in s.parts])
    if not s.key:
        return None
    kw = {k: (redo(v) if isinstance(v, Tr) else None) or v
          for k, v in (s.kw or {}).items()}
    try:
        return t(s.key, **kw)
    except (KeyError, IndexError, ValueError):
        return None


# ---- live switch safety net: re-translate a string already ON SCREEN --------
# A widget's label was produced by t(key) in whatever language was active when
# it was set. Per-widget retranslate_ui lists can't name every control (the CT
# LV bar was left in Japanese after a switch to English — user 2026-12-11), so
# the shell also walks every widget and maps its current text back to its key
# through the tables (any language), then applies t(key) in the new language.
_reverse: dict[str, set] | None = None

#: Labels the code sets as a plain English literal on purpose (compact toolbar
#: buttons: not passed through t() even on a Japanese UI) whose text happens
#: to be a table key used elsewhere — never re-translated by the walk.
#: tools/test_language_switch_all_widgets.py finds such labels in the viewers.
KEEP_AS_IS = frozenset({
    "Angle", "Flip-H", "Flip-V", "Lt90°", "Rt90°", "Reset", "⏮ First",
    "▶ Play", "📏 Measure",
    "Master", "Edit", "Next ▶", "◀ Prev",            # MultiSync window
})


def _shown(code: str, key: str) -> str:
    s = _table(code).get(key)
    if s is None:
        s = key if code == "ja" else _table("en").get(key, key)
    return s


def _reverse_index() -> dict:
    """{text as shown in ANY language: {keys}} (built once)."""
    global _reverse
    if _reverse is None:
        keys: set = set()
        for code in LANGUAGES:
            keys.update(_table(code).keys())
        rev: dict = {}
        for k in keys:
            for code in LANGUAGES:
                rev.setdefault(_shown(code, k), set()).add(k)
        _reverse = rev
    return _reverse


def retranslate_text(text: str):
    """*text* (a label set by ``t(key)`` in some language) in the ACTIVE
    language, or None when it is not a known translation, is ambiguous (its
    candidate keys disagree in the active language) or is already right."""
    if not text or not isinstance(text, str) or text in KEEP_AS_IS:
        return None
    cands = _reverse_index().get(text)
    if not cands:
        return None
    outs = {_shown(_lang, k) for k in cands}
    if len(outs) != 1:
        return None
    new = outs.pop()
    return None if new == text else new
