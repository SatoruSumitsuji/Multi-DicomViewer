# -*- coding: utf-8 -*-
"""Live language switch reaches EVERY control (user 2026-12-11).

The CT viewer's LV bar (LVモード, 左室:, 心外膜, Epi境界, 血流, 壁厚短軸,
結果文字サイズ …) stayed Japanese after the UI was switched to English: the
per-viewer retranslate_ui lists don't name those controls. The shell now also
walks every widget of every window (ui.retranslate_walk) and re-applies any
label / tooltip that is a known translation in the active language.

- i18n.retranslate_text: a label shown in any language → the active one;
  unknown text (file names, values) and ambiguous ones → None;
- a CT viewer built while the UI is Japanese: after Language ▸ English no
  button / label shows a table translation of another language — the LV bar
  reads LV mode / LV: / Epi / Epi Border / Blood …, FitButton tooltips follow;
- 日本語 → 中文 → English (a label two switches stale) ends English; back to
  日本語 gives the Japanese labels again;
- dynamic text (a file name in a label) is untouched; labels the code
  sets as a plain English literal on purpose (Reset, Rt90°, ▶ Play …) stay
  English on a Japanese UI — every such label of the CT / XA / IVUS viewers
  is in i18n.KEEP_AS_IS (built once in English, once in Japanese, compared).

    python tools/test_language_switch_all_widgets.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import (QAbstractButton, QApplication, QLabel,  # noqa: E402
                             QMessageBox)

app = QApplication.instance() or QApplication([])
for _n in ("question", "information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0

from multi_dicomviewer import i18n  # noqa: E402
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
settings.save_language("ja")
i18n.set_language("ja")

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


# ---- pure mapping -------------------------------------------------------------
i18n.set_language("en")
check("retranslate_text: Japanese LV labels → English",
      [i18n.retranslate_text(s) for s in ("LVモード", "心外膜", "血流")]
      == ["LV Mode", "Epi", "Blood"])        # (Title Case, user 2026-12-25)
check("retranslate_text: already English / unknown → None",
      i18n.retranslate_text("LV Mode") is None
      and i18n.retranslate_text("Se031-40%.FullLv.json") is None
      and i18n.retranslate_text("") is None)
i18n.set_language("ja")
check("retranslate_text: English → Japanese",
      i18n.retranslate_text("LV Mode") == "LVモード")

from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer

w = MainWindow()
v = CTViewer()                     # built while the UI is Japanese
v.resize(1200, 700)
app.processEvents()
dyn = QLabel("Se031-40%.FullLv.json")


def labels(root):
    out = []
    for x in [root, *root.findChildren(QAbstractButton),
              *root.findChildren(QLabel)]:
        s = getattr(x, "_full_text", None)
        if not isinstance(s, str):
            s = x.text() if hasattr(x, "text") else ""
        out.append((x, s))
    return out


def stale(root, lang):
    """Labels that are a table translation but not in *lang*."""
    i18n.set_language(lang)
    return [s for _x, s in labels(root) if i18n.retranslate_text(s)]


lv_btns = [b for b in ("_lv_btn", "_lv_copyref_btn", "_lv_husnap_btn")
           if getattr(v, b, None) is not None]
ja_before = [s for _x, s in labels(v) if any("぀" <= c <= "鿿" for c in s)]
check("viewer built in Japanese has Japanese labels", len(ja_before) > 5,
      str(ja_before[:8]))

w._set_language("en")
app.processEvents()
left = stale(v, "en")
check("ja → en: no label of the CT viewer left in another language",
      not left, str(left[:10]))
check("ja → en: the LV mode button reads English",
      getattr(v, "_lv_btn", None) is None
      or "モード" not in v._lv_btn._full_text, v._lv_btn._full_text
      if getattr(v, "_lv_btn", None) else "")
tips = [b._help_tip for b in v.findChildren(QAbstractButton)
        if isinstance(getattr(b, "_help_tip", None), str) and b._help_tip]
check("ja → en: FitButton help tooltips follow",
      not [s for s in tips if i18n.retranslate_text(s)])
check("dynamic text untouched", dyn.text() == "Se031-40%.FullLv.json")

w._set_language("ja")
w._set_language("zh")
app.processEvents()
check("→ zh: nothing left in another language", not stale(v, "zh"))
w._set_language("ja")
app.processEvents()
ja_again = [s for _x, s in labels(v) if any("぀" <= c <= "鿿" for c in s)]
check("back to 日本語: Japanese labels again",
      not stale(v, "ja") and len(ja_again) >= len(ja_before) - 2,
      f"{len(ja_again)} vs {len(ja_before)}")
w._set_language("en")
app.processEvents()
check("ja → en again: nothing left", not stale(v, "en"))
check("main window too: nothing left in another language",
      not stale(w, "en"), str(stale(w, "en")[:8]))

# Literal-English labels of the viewers ⊆ KEEP_AS_IS (else the walk would
# translate a label the code keeps English on purpose).
from PyQt6.QtWidgets import QGroupBox  # noqa: E402


def texts(x):
    out = []
    for c in [x, *x.findChildren(QAbstractButton), *x.findChildren(QLabel),
              *x.findChildren(QGroupBox)]:
        s = getattr(c, "_full_text", None)
        if isinstance(s, str):
            out.append(s)
        elif isinstance(c, QGroupBox):
            out.append(c.title())
        else:
            out.append(c.text() if hasattr(c, "text") else "")
    return out


import importlib  # noqa: E402
for mod, cls in (("multi_dicomviewer.viewers.ct_viewer", "CTViewer"),
                 ("multi_dicomviewer.viewers.ct_viewer_pygfx", "CTViewer"),
                 ("multi_dicomviewer.viewers.xa_viewer", "XAViewer"),
                 ("multi_dicomviewer.viewers.ivus_viewer", "IVUSViewer")):
    try:
        C = getattr(importlib.import_module(mod), cls)
    except Exception:                                    # noqa: BLE001
        print(f"SKIP {mod} (not importable)")
        continue
    i18n.set_language("en")
    a = C()
    E = texts(a)
    i18n.set_language("ja")
    b = C()
    J = texts(b)
    lit = {e for e, j in zip(E, J) if e == j and e
           and e not in i18n.KEEP_AS_IS and i18n.retranslate_text(e)}
    check(f"{mod.rsplit('.', 1)[1]}: literal English labels are in KEEP_AS_IS",
          len(E) == len(J) and not lit, str(sorted(lit)))
    a.close()
    b.close()
w._set_language("ja")
app.processEvents()
keep = [s for _x, s in labels(v) if s in i18n.KEEP_AS_IS]
check("KEEP_AS_IS labels stay English on the Japanese UI",
      bool(keep) and "Reset" in keep, str(keep))

v.close()
w.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
