"""MultiReg panel: 「Save MultiReg…」 / 「Load MultiReg…」 never clip their text
(user 2026-12-18: on the Mac the left end of the labels was cut off — the
Mac's buttons are wider than Windows' for the same text). Side by side when
both fit, else one under the other; re-checked on a language change.
"""
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_mr_io_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtWidgets import QApplication, QBoxLayout  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer import i18n  # noqa: E402
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui import coreg_window as cw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


def text_fits(b):
    """The label's full text inside the button (a few px of bevel)."""
    return b.fontMetrics().horizontalAdvance(b.text()) + 6 <= b.width()


LR = QBoxLayout.Direction.LeftToRight
TB = QBoxLayout.Direction.TopToBottom
for lang in ("ja", "en"):
    i18n.set_language(lang) if hasattr(i18n, "set_language") else None
    w = cw.CoregWindow([])
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    s, l_ = w._save_btn, w._load_btn
    d = w._io_row.direction()
    check(f"[{lang}] this style: the row's direction follows the fit",
          (d == LR) == w._io_row_fits(), (d, w._io_row_fits()))
    check(f"[{lang}] both labels whole", text_fits(s) and text_fits(l_),
          (s.text(), s.width(), l_.text(), l_.width()))
    # Mac-like: the same text in much wider buttons → one under the other
    css = "QPushButton { padding-left: 40px; padding-right: 40px; }"
    s.setStyleSheet(css)
    l_.setStyleSheet(css)
    w._fit_io_row()
    app.processEvents()
    check(f"[{lang}] wide buttons (Mac-like): one under the other",
          w._io_row.direction() == TB, w._io_row.direction())
    check(f"[{lang}] … stacked: Load under Save",
          l_.geometry().top() >= s.geometry().bottom(),
          (s.geometry(), l_.geometry()))
    check(f"[{lang}] … both labels whole", text_fits(s) and text_fits(l_),
          (s.width(), l_.width()))
    s.setStyleSheet("")
    l_.setStyleSheet("")
    w.retranslate_ui()                   # a language change re-checks it
    app.processEvents()
    check(f"[{lang}] normal again after a retranslate: as the fit says",
          (w._io_row.direction() == LR) == w._io_row_fits())
    w.close()

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
