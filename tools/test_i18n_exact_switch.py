# -*- coding: utf-8 -*-
"""Live language switch redoes every label from its OWN key (user 2026-12-20).

The CoronaryTree tab's CPR row read 「Save」「Show All」 on a Japanese UI: the
switch guessed each label's key back from its text, and "Save" is both
「保存」 and 「Save」 in English, "Show All" both 「全表示」 and 「すべて表示」 —
ambiguous, so they were left in English. Now t() results remember their key
(i18n.Tr), joined ones their parts, and widgets remember the t() result they
were given (ui.retranslate_walk.install), so the switch is exact:

- t() → Tr (a str) with key / placeholders; redo() in another language; a
  placeholder that came from t() redone too; t(a) + " " + t(b), tjoin(),
  t("・").join() redone piece by piece; non-t() text → None;
- English → 日本語: QPushButton(t("保存")) reads 保存 while t("Save") stays
  Save; QLabel / QGroupBox / tooltips / formatted text follow; a label the
  code changed since (no longer the remembered text) is not put back;
- the CoronaryTree tab (保存 / 全表示 / 全非表示 / the count line) and the
  LV/Coronary/Territory tab (保存 / FullLV保存, blood なし / 全域 / LV) after
  English → 日本語, 中文 → 日本語 and 日本語 → English read as built
  directly in that language; the SyncCT bar's 📏 計測 too.

Fake HOME, no dialogs.

    python tools/test_i18n_exact_switch.py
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

from PyQt6.QtWidgets import (QApplication, QGroupBox, QLabel,  # noqa: E402
                             QMessageBox, QPushButton, QWidget,
                             QVBoxLayout)

app = QApplication.instance() or QApplication([])
for _n in ("question", "information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0

from multi_dicomviewer import i18n  # noqa: E402
from multi_dicomviewer.core import settings  # noqa: E402
from multi_dicomviewer.i18n import Tr, redo, t, tjoin  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# ---- Tr / redo -----------------------------------------------------------------
i18n.set_language("en")
a, b = t("保存"), t("Save")
check("t() → Tr (a str) with its key", isinstance(a, Tr) and isinstance(a, str)
      and a == "Save" and b == "Save" and a.key == "保存" and b.key == "Save")
i18n.set_language("ja")
check("redo: 保存 / Save told apart in 日本語",
      redo(a) == "保存" and redo(b) == "Save", (redo(a), redo(b)))
i18n.set_language("en")
f = t("{n} の表示 / 非表示（データは保持）", n=t("Epi境界"))
i18n.set_language("ja")
check("redo: a placeholder from t() redone too",
      redo(f) == "Epi境界 の表示 / 非表示（データは保持）", redo(f))
i18n.set_language("en")
j = t("全表示") + " " + t("全非表示")
j2 = tjoin(" / ", [t("全表示"), t("保存")])
j3 = t("・").join([t("全表示"), t("保存")])
c = t("{m} x", m=tjoin(" / ", [t("全表示"), "Se031"]))
i18n.set_language("ja")
check("redo: t(a) + ' ' + t(b) piece by piece", redo(j) == "全表示 全非表示",
      redo(j))
check("redo: tjoin / t('・').join", redo(j2) == "全表示 / 保存"
      and redo(j3) == "全表示・保存", (redo(j2), redo(j3)))
check("redo: a joined placeholder (non-t() pieces kept)",
      redo(c) == "全表示 / Se031 x", redo(c))
check("redo: non-t() text → None", redo("Save") is None
      and redo("Se031.cpr.json") is None and redo(Tr("x")) is None)

# ---- widgets (install) --------------------------------------------------------
from multi_dicomviewer.ui.retranslate_walk import (  # noqa: E402
    install, retranslate_widgets)

install()
i18n.set_language("en")
host = QWidget()
lay = QVBoxLayout(host)
bs, bS = QPushButton(t("保存")), QPushButton(t("Save"))
lb = QLabel(t("{n} 本 / ルート {r} / 未接続 {u}", n=3, r=1, u=0))
gb = QGroupBox(t("読込ファイル"))
bs.setToolTip(t("冠動脈ツリーを .corotree.json に保存") + "\n" + t("全表示"))
dyn = QPushButton(t("全表示"))
dyn.setText("Se031")                     # changed by the code since
for w in (bs, bS, lb, gb, dyn):
    lay.addWidget(w)
check("built in English", bs.text() == "Save" and bS.text() == "Save")
i18n.set_language("ja")
retranslate_widgets([host])
check("English → 日本語: QPushButton(t('保存')) → 保存, t('Save') stays",
      bs.text() == "保存" and bS.text() == "Save", (bs.text(), bS.text()))
check("… a formatted QLabel / a QGroupBox title follow",
      lb.text() == "3 本 / ルート 1 / 未接続 0" and gb.title() == "読込ファイル",
      (lb.text(), gb.title()))
check("… a joined tooltip follows",
      bs.toolTip() == "冠動脈ツリーを .corotree.json に保存\n全表示",
      bs.toolTip())
check("… a label changed since is left alone", dyn.text() == "Se031")
i18n.set_language("zh")
retranslate_widgets([host])
check("→ 中文: 保存 / Save", bs.text() == t("保存") and bS.text() == t("Save"))

# ---- the real windows: switched == built directly -------------------------------
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402


def snap(w):
    tw = w._corotree_win
    ap = getattr(w, "_analysis_panel", None)
    out = {"tree_save": tw._corotree_save_btn.text(),
           "show_all": tw._show_all_btn.text(),
           "hide_all": tw._hide_all_btn.text(),
           "hint": tw._hint.text(),
           "sv_meas": w._sv_meas_btn._full_text}
    if ap is not None:
        out.update({"terr_save": ap._terr_save.text(),
                    "full_save": ap._full_save.text(),
                    "blood": [ap._blood[k].text() for k in (None, "all", "lv")],
                    "tip_full": ap._full_save.toolTip()})
    return out


wins = []


def build(lang):
    settings.save_language(lang)
    i18n.set_language(lang)
    w = MainWindow()
    w._open_coronary_tree()
    app.processEvents()
    wins.append(w)
    return w


direct = {}
for lang in ("ja", "en", "zh"):
    w = build(lang)
    direct[lang] = snap(w)
check("日本語 built directly: 保存 / 全表示 / 全非表示, なし / 全域 / LV, 📏 計測",
      direct["ja"]["tree_save"] == "保存" and direct["ja"]["show_all"] == "全表示"
      and direct["ja"]["hide_all"] == "全非表示"
      and direct["ja"].get("blood", ["なし", "全域", "LV"])
      == ["なし", "全域", "LV"] and direct["ja"]["sv_meas"] == "📏 計測",
      direct["ja"])
check("English built directly: Save / Show All, None / All / LV",
      direct["en"]["tree_save"] == "Save" and direct["en"]["show_all"]
      == "Show All" and direct["en"].get("blood", ["None", "All", "LV"])
      == ["None", "All", "LV"], direct["en"])
for start, end in (("en", "ja"), ("zh", "ja"), ("ja", "en"), ("ja", "zh")):
    w = build(start)
    w._set_language(end)
    app.processEvents()
    got = snap(w)
    check(f"{start} → {end}: reads as built in {end}", got == direct[end],
          {k: (got[k], direct[end].get(k)) for k in got
           if got[k] != direct[end].get(k)})
for w in wins:
    w.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
