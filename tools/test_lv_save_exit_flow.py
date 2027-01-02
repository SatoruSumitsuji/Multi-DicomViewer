"""LV flow (user 2027-01-02), both CT viewers:

* 「Save」 of MV-AoV+Apex, 心外膜 (Epi) and Blood/Endo goes on to that step's
  「Exit」 once the file is written; a cancelled save stays in the step.
* 「Endo-Border(Auto)」 ON: LV-Blood first (the blood pool computed first if
  stale; re-sliced when shown), then Epi-Border, then the Endo — whatever
  their state (off, No-Blood, All-Blood). OFF changes nothing else.

The buttons are clicked on the real viewers; the save / exit / display work
behind them is replaced by recorders (the flow is what is tested).
"""
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_flow_home_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR

for _n in ("question", "information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


VIEWERS = []
try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as VtkViewer
    VIEWERS.append((VtkViewer, "VTK"))
except Exception as ex:                                  # noqa: BLE001
    print("SKIP VTK viewer:", ex)
try:
    import pygfx  # noqa: F401
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as GfxV
    VIEWERS.append((GfxV, "pygfx"))
except Exception as ex:                                  # noqa: BLE001
    print("SKIP pygfx viewer:", ex)


def run(cls, tag):
    v = cls()
    log = []

    def press(b):
        b.setEnabled(True)          # (greyed until the step is reached)
        b.setVisible(True)
        b.click()
    # ---------------------------------------------------------- Save → Exit
    v._lv_submode_exit = lambda: log.append("exit")
    v._lv_exit_valve = lambda: log.append("exit-valve")
    for ok in (True, None):
        log.clear()
        v._lv_save = lambda ok=ok: (log.append("save"), ok)[1]
        press(v._lv_save_btn)
        want = ["save", "exit"] if ok else ["save"]
        check(f"{tag}: Epi Save {'written → Exit' if ok else 'cancelled → stays'}",
              log == want, log)
    v._lv_valve_edit = "mitral"
    for ok in (True, None):
        log.clear()
        v._lv_mvapex_save = lambda ok=ok: (log.append("save"), ok)[1]
        press(v._lv_ve_save_btn)
        want = ["save", "exit-valve"] if ok else ["save"]
        check(f"{tag}: MV-AoV+Apex Save "
              f"{'written → Exit' if ok else 'cancelled → stays'}",
              log == want, log)
    log.clear()
    v._lv_valve_edit = "aortic"
    v._lv_save_valve = lambda w: log.append(("save-valve", w))
    press(v._lv_ve_save_btn)
    check(f"{tag}: another valve's Save: save only (no Exit)",
          log == [("save-valve", "aortic")], log)
    v._lv_valve_edit = None
    # Blood/Endo: a volume shown → save → Exit
    v._lvv = {"apex": (0.0, 0.0, 0.0), "last_ml": 100.0}
    for ok in (True, None):
        log.clear()
        v._lvv_do_save = lambda ok=ok: (log.append("save"), ok)[1]
        press(v._lvv_save_btn)
        want = ["save", "exit"] if ok else ["save"]
        check(f"{tag}: Blood/Endo Save "
              f"{'written → Exit' if ok else 'cancelled → stays'}",
              log == want, log)
    # no volume yet: 「Calculate volume, then save」 → Exit after the save
    v._lvv = {"apex": (0.0, 0.0, 0.0), "last_ml": None}
    pend = []
    v._lvv_calc = lambda then=None, display=True: pend.append(then)
    orig_exec, orig_clicked = QMessageBox.exec, QMessageBox.clickedButton
    QMessageBox.exec = lambda self: 0
    QMessageBox.clickedButton = lambda self: next(
        b for b in self.buttons()
        if self.buttonRole(b) == QMessageBox.ButtonRole.ActionRole)
    try:
        log.clear()
        v._lvv_do_save = lambda: (log.append("save"), True)[1]
        press(v._lvv_save_btn)
        check(f"{tag}: … no volume: nothing saved until it is computed",
              log == [] and len(pend) == 1 and callable(pend[0]), (log, pend))
        pend[0]()
        check(f"{tag}: … computed → saved → Exit", log == ["save", "exit"],
              log)
    finally:
        QMessageBox.exec, QMessageBox.clickedButton = orig_exec, orig_clicked
    del v._lvv_calc

    # ---- Endo-Border(Auto) ON → LV-Blood, then Epi-Border, then the Endo
    # (user 2027-01-02: in that order — LV-Blood applied after the Endo left
    # the right pane's blood off its place)
    ev = []
    fresh = [True]
    pend = []

    def epi_toggle(*_a):
        ev.append("epi")
        v._lvv_epi_show = v._lvv_epi_btn.isChecked()

    def set_blood(mode):
        ev.append(("blood", mode))
        v._lvv_mask_btn.setChecked(mode == "lv")
        v._lvv_mask_on = mode == "lv"
        v._lvv_hl_on = mode == "all"
    v._lvv_toggle_epi = epi_toggle
    v._lv_set_blood = set_blood
    v._lvv_toggle_auto_endo = lambda *_a: ev.append(
        ("endo", v._lvv_auto_endo_btn.isChecked()))
    v._lvv_sync_noblood_btn = lambda: None
    v._refresh = lambda *a, **k: ev.append("refresh")
    v._lvv_blood_fresh = lambda: fresh[0]

    def calc(then=None, display=True):
        ev.append(("calc", display))
        pend.append(then)
    v._lvv_calc = calc
    v._lvv_epi_surf = object()
    v._lvv = {"apex": (0.0, 0.0, 0.0), "last_ml": 100.0}
    v._lv_endo_ghost = False

    def reset(epi_on, blood, endo_on=False, is_fresh=True):
        v._lvv_auto_endo_btn.setChecked(endo_on)   # the click toggles it
        v._lvv_epi_btn.setChecked(epi_on)
        v._lvv_epi_show = epi_on
        set_blood(blood)
        fresh[0] = is_fresh
        ev.clear()
        pend.clear()

    ORDER = [("blood", "lv"), "refresh", "epi", ("endo", True)]
    for epi_on, blood, what in ((False, None, "both off / No-Blood"),
                                (False, "all", "All-Blood, Epi off")):
        reset(epi_on, blood)
        press(v._lvv_auto_endo_btn)
        check(f"{tag}: Endo-Border(Auto) ON ({what}) → LV-Blood (re-sliced), "
              "then Epi-Border, then the Endo", ev == ORDER
              and v._lvv_mask_on and v._lvv_epi_show
              and v._lvv_auto_endo_btn.isChecked(), ev)
    reset(True, None)
    press(v._lvv_auto_endo_btn)
    check(f"{tag}: … Epi already on → LV-Blood, then the Endo",
          ev == [("blood", "lv"), "refresh", ("endo", True)], ev)
    reset(True, "lv")
    press(v._lvv_auto_endo_btn)
    check(f"{tag}: … both already on → the Endo only",
          ev == [("endo", True)], ev)
    # the blood pool stale → computed (and shown) first
    reset(False, None, is_fresh=False)
    press(v._lvv_auto_endo_btn)
    check(f"{tag}: … blood pool stale → computed first (shown), the Endo "
          "waits (its button off meanwhile)",
          ev == [("calc", True)] and len(pend) == 1
          and not v._lvv_auto_endo_btn.isChecked(), ev)
    v._lvv_mask_btn.setChecked(True)        # (the compute shows LV-Blood)
    v._lvv_mask_on = True
    pend[0]()
    check(f"{tag}: … computed → Epi-Border, then the Endo (button on)",
          ev == [("calc", True), "epi", ("endo", True)]
          and v._lvv_auto_endo_btn.isChecked(), ev)
    reset(False, None, is_fresh=False)
    press(v._lvv_auto_endo_btn)
    check(f"{tag}: … a failed compute (never continues) leaves the Endo off",
          not v._lvv_auto_endo_btn.isChecked() and "epi" not in ev, ev)
    # turning it OFF: nothing else switched
    for epi_on, blood in ((False, None), (True, "lv"), (False, "all")):
        reset(epi_on, blood, endo_on=True)
        press(v._lvv_auto_endo_btn)
        check(f"{tag}: Endo-Border(Auto) OFF (Epi {epi_on}, blood {blood}) "
              "→ LV-Blood / Epi-Border left as they were",
              ev == [("endo", False)]
              and v._lvv_epi_btn.isChecked() == epi_on
              and v._lvv_mask_btn.isChecked() == (blood == "lv"), ev)
    # not ready (no Epi surface): the toggle alone (its own message)
    reset(False, None)
    v._lvv_epi_surf = None
    press(v._lvv_auto_endo_btn)
    check(f"{tag}: … not ready → the toggle alone, nothing turned on",
          ev == [("endo", True)], ev)
    v.close()


for cls, tag in VIEWERS:
    run(cls, tag)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
