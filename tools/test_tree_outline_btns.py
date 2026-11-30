# -*- coding: utf-8 -*-
"""Coronary Tree tab: 接続 (row 1) and 保存 (row 3) stand out with an
outline (user 2026-11-30) — 保存 in the app's Save colour, 接続 in orange;
the other buttons stay plain. Offscreen, fake HOME.

    python tools/test_tree_outline_btns.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication, QPushButton  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


w = ctw.CoronaryTreeWindow(None)
check("接続: its button, outlined (orange)",
      w._connect_btn.text() == t("接続")
      and "border:2px solid #e08a00" in w._connect_btn.styleSheet())
check("保存: its button, outlined (the Save colour)",
      w._tree_save_btn.text() == t("保存")
      and "border:2px solid #7b3fa0" in w._tree_save_btn.styleSheet())
others = [b for b in w.findChildren(QPushButton)
          if b is not w._connect_btn and b is not w._tree_save_btn
          and b.text() in (t("読込"), t("フォルダ更新"), t("読込み"),
                           t("全消去"))]
check("… the other row buttons stay plain",
      others and all("border:2px" not in b.styleSheet() for b in others),
      [b.text() for b in others])

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
