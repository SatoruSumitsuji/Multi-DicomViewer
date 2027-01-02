"""LV flow (user 2027-01-02), both CT viewers:

* 「Save」 of MV-AoV+Apex, 心外膜 (Epi) and Blood/Endo goes on to that step's
  「Exit」 once the file is written; a cancelled save stays in the step.
* 「Endo-Border(Auto)」 turns LV-Blood and Epi-Border on, whatever their
  state (off, No-Blood, All-Blood); after the blood pool it computes first.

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

    # --------------------------------- Endo-Border(Auto) → LV-Blood, Epi on
    st = {}

    def epi_toggle(*_a):
        st["epi_calls"] = st.get("epi_calls", 0) + 1
        v._lvv_epi_show = v._lvv_epi_btn.isChecked()

    def set_blood(mode):
        st.setdefault("blood", []).append(mode)
        if mode == "lv":
            v._lvv_mask_btn.setChecked(True)
            v._lvv_mask_on = True
            v._lvv_hl_on = False
        elif mode is None:
            v._lvv_mask_btn.setChecked(False)
            v._lvv_mask_on = v._lvv_hl_on = False
        else:                                   # "all": the 全域HU tint
            v._lvv_mask_btn.setChecked(False)
            v._lvv_mask_on, v._lvv_hl_on = False, True
    calc_pending = []

    def auto_endo(*_a):
        st["endo"] = st.get("endo", 0) + 1
        if calc_pending:                        # a silent blood compute
            v._lvv_calc_then = calc_pending.pop()
    v._lvv_toggle_epi = epi_toggle
    v._lv_set_blood = set_blood
    v._lvv_toggle_auto_endo = auto_endo
    v._lvv_sync_noblood_btn = lambda: st.__setitem__("nb", True)
    v._lvv_epi_surf = object()
    v._lvv = {"apex": (0.0, 0.0, 0.0), "last_ml": 100.0}
    v._lvv_calc_then = None

    def reset(epi_on, blood, endo_on=False):
        st.clear()
        v._lvv_auto_endo_btn.setChecked(endo_on)   # the click toggles it
        v._lvv_epi_btn.setChecked(epi_on)
        v._lvv_epi_show = epi_on
        set_blood(blood)
        st.clear()

    for epi_on, blood, what in ((False, None, "both off / No-Blood"),
                                (True, None, "Epi on, No-Blood"),
                                (False, "lv", "LV-Blood on, Epi off")):
        reset(epi_on, blood)
        press(v._lvv_auto_endo_btn)
        check(f"{tag}: Endo-Border(Auto) ({what}) → LV-Blood + Epi-Border on",
              st.get("endo") == 1 and v._lvv_epi_btn.isChecked()
              and v._lvv_epi_show and v._lvv_mask_btn.isChecked()
              and v._lvv_mask_on,
              dict(st))
        check(f"{tag}: … only what was off is switched",
              st.get("epi_calls", 0) == (0 if epi_on else 1)
              and st.get("blood", []) == ([] if blood == "lv" else ["lv"]),
              dict(st))
    # All-Blood (the 全域HU tint) on → LV-Blood instead
    reset(True, None)
    v._lvv_hl_on = True
    press(v._lvv_auto_endo_btn)
    check(f"{tag}: … from All-Blood too", v._lvv_mask_on
          and st.get("blood") == ["lv"], dict(st))
    # the blood pool computing first → LV-Blood after it
    reset(False, None)
    done = []
    calc_pending.append(lambda: done.append("endo-finish"))
    press(v._lvv_auto_endo_btn)
    check(f"{tag}: … while the blood pool computes: Epi at once, LV-Blood "
          "waits", v._lvv_epi_show and not st.get("blood")
          and v._lvv_calc_then is not None, dict(st))
    then = v._lvv_calc_then
    v._lvv_calc_then = None
    then()
    check(f"{tag}: … computed → the Endo shown, then LV-Blood on",
          done == ["endo-finish"] and st.get("blood") == ["lv"]
          and v._lvv_mask_on, (done, dict(st)))
    # turning it OFF (user 2027-01-02): nothing else switched
    for epi_on, blood in ((False, None), (True, "lv"), (False, "all")):
        reset(epi_on, blood, endo_on=True)
        press(v._lvv_auto_endo_btn)
        check(f"{tag}: Endo-Border(Auto) turned OFF (Epi {epi_on}, "
              f"blood {blood}) → LV-Blood / Epi-Border left as they were",
              st.get("endo") == 1 and not v._lvv_auto_endo_btn.isChecked()
              and not st.get("blood") and not st.get("epi_calls")
              and v._lvv_epi_btn.isChecked() == epi_on
              and v._lvv_mask_btn.isChecked() == (blood == "lv"), dict(st))
    # not ready (no Epi surface): the toggle's own message, nothing forced
    reset(False, None)
    v._lvv_epi_surf = None
    press(v._lvv_auto_endo_btn)
    check(f"{tag}: … not ready → nothing turned on",
          not st.get("blood") and not st.get("epi_calls"), dict(st))
    v.close()


for cls, tag in VIEWERS:
    run(cls, tag)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
