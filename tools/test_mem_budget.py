# -*- coding: utf-8 -*-
"""Memory budget for live images (user 2026-12-09): the limit is the AMOUNT
of image data, not the number of studies.

- core.mem_budget: the PC's RAM, auto = 40 % of it, the user range, the
  measured footprints (CT by the platform's viewer, angio / IVUS ≈ 1.1×),
  "how many fit";
- settings: auto by default, a user GB persists, the CT count cap saved in
  the same file keeps it (and vice versa);
- main window: ONE budget for every live pane (CT + angio + IVUS) — the
  least-recently-used angio / IVUS panes go to stills first, the kept pane
  never; a 3DCT is NEVER made a still by the budget (user 2026-12-21: with
  4 live 3DCT panes set the Mac's budget left only 2 — the 3DCT count cap
  alone decides) but its memory counts; still over → False + a status
  message; angio has no count cap any more, the 3DCT count cap stays;
- Settings dialog: auto / GB, the guide (angio runs, one 3DCT's GB), the
  note says a 3DCT is not limited by the budget, no angio count spin.

    python tools/test_mem_budget.py
"""
import json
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

from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import mem_budget as mb  # noqa: E402
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


GB = mb.GB
# ---- core -------------------------------------------------------------------
ram = mb.physical_ram_bytes()
check("PC RAM read", ram > GB, f"{ram / GB:.1f} GB")
check("auto = 40 % in 0.5 GB steps",
      mb.auto_budget_gb(16 * GB) == 6.5 and mb.auto_budget_gb(8 * GB) == 3.0
      and mb.auto_budget_gb(32 * GB) == 13.0 and mb.auto_budget_gb(64 * GB) == 25.5)
check("max ≤ 80 %", mb.max_budget_gb(16 * GB) == 12.5
      and mb.max_budget_gb(64 * GB) == 51.0 and mb.max_budget_gb(1 * GB) == 1.0)
check("clamp: range, step, junk → auto",
      mb.clamp_budget_gb(0.2, 16 * GB) == 1.0
      and mb.clamp_budget_gb(100, 16 * GB) == 12.5
      and mb.clamp_budget_gb(3.3, 16 * GB) == 3.5
      and mb.clamp_budget_gb("x", 16 * GB) == 6.5
      and mb.clamp_budget_gb(float("nan"), 16 * GB) == 6.5)
raw300 = 300 * 512 * 512 * 4
MBy = 1024 ** 2
check("CT footprint, VTK (Windows): 1.9 × raw + 0.2 GB",
      mb.footprint_bytes(raw300, Modality.CT, "win32")
      == int(raw300 * 1.9 + 200 * MBy))
check("CT footprint, pygfx (macOS): 3.6 × raw + 0.45 GB",
      mb.footprint_bytes(raw300, "CT", "darwin") == int(raw300 * 3.6 + 450 * MBy))
check("angio / IVUS ≈ 1.1 × raw",
      mb.footprint_bytes(100 * MBy, Modality.XA) == int(110 * MBy + 10 * MBy)
      and mb.footprint_bytes(100 * MBy, "IVUS") == int(110 * MBy + 10 * MBy))
check("how many fit (16 GB Windows auto 6.5 GB): 300 sl ≈ 8, 150 sl ≈ 13",
      mb.how_many(6.5, mb.ct_bytes(300, platform="win32")) == 8
      and mb.how_many(6.5, mb.ct_bytes(150, platform="win32")) == 13,
      f"{mb.how_many(6.5, mb.ct_bytes(300, platform='win32'))} / "
      f"{mb.how_many(6.5, mb.ct_bytes(150, platform='win32'))}")
check("…angio 200 frames ≈ 100+",
      mb.how_many(6.5, mb.xa_bytes(200)) > 100)

# ---- settings -----------------------------------------------------------------
check("default: auto", settings.load_mem_budget() == (True, mb.auto_budget_gb()))
settings.save_mem_budget(False, 5.0)
check("user GB persists", settings.load_mem_budget() == (False, 5.0))
settings.save_live_caps({"CT": 3})
check("the CT cap save keeps the budget",
      settings.load_mem_budget() == (False, 5.0)
      and settings.load_live_caps()["CT"] == 3)
settings.save_mem_budget(False, 4.0)
check("the budget save keeps the CT cap", settings.load_live_caps()["CT"] == 3)
check("bytes", settings.mem_budget_bytes() == 4 * GB)
settings.save_mem_budget(True, 0)
d = json.loads(settings.LIVE_CAPS_PATH.read_text(encoding="utf-8"))
check("auto stored as 'auto'", d.get("mem_budget_gb") == "auto"
      and settings.load_mem_budget()[0] is True)

# ---- main window budget logic (its own methods on a light stand-in) -------------
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402


class Pane:
    def __init__(self, name, mod, gb, lv=False):
        self.name, self.mod, self.lv = name, mod, lv
        self._volume_bytes = int(gb * GB)
        self.still = False
        self._series_ref = name

    def is_still(self):
        return self.still

    def demote_to_still(self, series, state=None):
        self.still = True
        return True


class Bar:
    def __init__(self):
        self.msg = ""

    def showMessage(self, m, *a):
        self.msg = m


class Win:
    _pane_mem = staticmethod(MainWindow._pane_mem)
    _live_panes = MainWindow._live_panes
    _fit_mem_budget = MainWindow._fit_mem_budget
    _enforce_live_caps = MainWindow._enforce_live_caps
    _free_live_for_incoming = MainWindow._free_live_for_incoming

    def __init__(self, panes, budget_gb, ct_cap=4):
        self._panes = panes
        self._loads = set()
        self._pane_touch = {p: i for i, p in enumerate(panes)}   # list = LRU
        self._mem_budget = int(budget_gb * GB)
        self._live_cap = {Modality.CT: ct_cap}
        self.bar = Bar()

    def _pane_live_modality(self, p):
        return None if p.still else p.mod

    def _pane_lv_busy(self, p):
        return p.lv

    def statusBar(self):
        return self.bar


A = Pane("A", Modality.CT, 1.0)
B = Pane("B", Modality.XA, 0.1)
C = Pane("C", Modality.CT, 1.0, lv=True)
D = Pane("D", Modality.CT, 1.0)
w = Win([A, B, C, D], 3.0)
ok = w._fit_mem_budget(incoming=int(1.0 * GB))
# user 2026-12-21: 4 live 3DCT panes set, the Mac's budget left only 2 live
# — a 3DCT is never made a still by the budget (the count cap decides)
check("budget: angio given up (B); a 3DCT never, though the CTs go over "
      "→ False + the status bar says why",
      ok is False and B.still and not A.still and not C.still
      and not D.still
      and t("表示中の画像がメモリ予算（{b:.1f} GB）を超えています（推定 "
            "{u:.1f} GB）。3DCT はメモリ予算では静止画にしません（同時に"
            "表示する数は Settings の3DCT 同時操作画面数で決まります）。",
            b=3.0, u=4.0) == w.bar.msg,
      str([(p.name, p.still) for p in w._panes]) + " " + w.bar.msg)
check("…the LV-analysis pane is never demoted", not C.still)

big = [Pane(f"b{i}", Modality.CT, 1.5) for i in range(4)]
w = Win(list(big), 3.0, ct_cap=4)
w._enforce_live_caps(keep=big[-1])
check("4 big 3DCTs (6 GB) on a 3 GB budget, cap 4: all 4 stay live",
      not any(p.still for p in big), str([p.still for p in big]))

A2, C2 = Pane("A2", Modality.CT, 1.0, lv=True), Pane("C2", Modality.CT, 2.5)
w = Win([A2, C2], 2.0)
ok = w._fit_mem_budget(incoming=int(0.5 * GB), keep=C2)
check("over by protected / kept panes only → False + status message",
      ok is False and not A2.still and not C2.still and "GB" in w.bar.msg,
      w.bar.msg)

xs = [Pane(f"x{i}", Modality.XA, 0.05) for i in range(12)]
w = Win(list(xs), 3.0)
w._enforce_live_caps(keep=xs[-1])
check("angio: no count cap any more (12 small runs stay live)",
      not any(p.still for p in xs))

cts = [Pane(f"c{i}", Modality.CT, 0.4) for i in range(4)]
w = Win(list(cts), 10.0, ct_cap=2)
w._enforce_live_caps(keep=cts[-1])
check("3DCT count cap still applies (cap 2 → the 2 oldest demoted)",
      [p.still for p in cts] == [True, True, False, False])

E, F_, G = (Pane("E", Modality.CT, 0.8), Pane("F", Modality.XA, 0.5),
            Pane("G", Modality.CT, 0.8))
new = Pane("new", Modality.CT, 0.0)
w = Win([E, F_, G, new], 2.0, ct_cap=4)
w._free_live_for_incoming(new, Modality.CT, int(0.8 * GB))
check("before a load: the incoming CT's RAM counts; angio given up, "
      "the 3DCTs kept (cap 4)",
      F_.still and not E.still and not G.still and not new.still,
      str([(p.name, p.still) for p in w._panes]))
w = Win([E2 := Pane("E2", Modality.CT, 0.8), G2 := Pane("G2", Modality.CT,
                                                       0.8),
         new2 := Pane("new2", Modality.CT, 0.0)], 2.0, ct_cap=2)
w._free_live_for_incoming(new2, Modality.CT, int(0.8 * GB))
check("…the 3DCT count cap still frees the oldest (cap 2 → E2)",
      E2.still and not G2.still and not new2.still,
      str([(p.name, p.still) for p in w._panes]))

# ---- Settings dialog --------------------------------------------------------------
from PyQt6.QtWidgets import QLabel, QMessageBox  # noqa: E402

QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
from multi_dicomviewer.ui.settings_dialog import SettingsDialog  # noqa: E402

dlg = SettingsDialog({"CT": 2, "XA": 6}, settings.load_display_quality(), None,
                     mem_budget=(False, 4.0), mem_used=int(2.25 * GB))
check("dialog: user GB shown, editable", dlg._mem_gb.value() == 4.0
      and dlg._mem_gb.isEnabled() and not dlg._mem_auto.isChecked())
hint = dlg._mem_hint.text()
check("dialog: guide — angio runs, one 3DCT's GB (not a count) + in use "
      "now",
      t("Guide (512 × 512): angio 200 frames ≈ {x} runs. One 3DCT uses "
        "about {a:.1f} GB (500 slices) / {b:.1f} GB (300) / {c:.1f} GB "
        "(150).", x=mb.how_many(4.0, mb.xa_bytes(200)),
        a=mb.ct_bytes(500) / GB, b=mb.ct_bytes(300) / GB,
        c=mb.ct_bytes(150) / GB) in hint and "2.2" in hint, hint)
check("dialog: the note says a 3DCT is not limited by the budget",
      any(t("Angio and IVUS stay fully loaded up to the memory budget (the "
            "amount of image data counts, not the number of studies; the "
            "3DCTs shown count too). Beyond it the least-recently-used "
            "angio / IVUS panes become a still snapshot; click one to reload "
            "it. A 3DCT is never made a still by the budget: the Live 3DCT "
            "panes number below decides how many stay live.") == lb.text()
          for lb in dlg.findChildren(QLabel)))
check("dialog: no angio count spin; caps() = 3DCT only",
      list(dlg._spins) == ["CT"] and dlg.caps() == {"CT": 2})
dlg._mem_gb.setValue(mb.max_budget_gb())
check("dialog: above auto → a caution line",
      dlg._mem_hint.text().count("\n") >= 2
      or mb.max_budget_gb() <= mb.auto_budget_gb())
dlg._mem_auto.setChecked(True)
check("dialog: auto → the auto value, locked; mem_budget() = (True, auto)",
      not dlg._mem_gb.isEnabled()
      and dlg.mem_budget() == (True, mb.auto_budget_gb()))
dlg2 = SettingsDialog({"CT": 1}, settings.load_display_quality(), None)
check("dialog: no budget given → auto", dlg2.mem_budget()[0] is True)

src = (ROOT / "multi_dicomviewer" / "ui" / "main_window.py").read_text(
    encoding="utf-8")
check("main window: Settings saves the budget, re-reads it, load uses the "
      "estimated RAM",
      "settings.save_mem_budget(*dlg.mem_budget())" in src
      and src.count("self._mem_budget = settings.mem_budget_bytes()") == 2
      and "_mb.footprint_bytes(" in src
      and "_live_bytes_budget" not in src and "_CT_BUDGET_PER" not in src)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
