# -*- coding: utf-8 -*-
"""「ペイン名」 (user 2027-01-02): a name the user gives the DATA (series)
shown in a pane, from the pane band's right-click menu.

- the band shows 「● Pane N - <ペイン名>」 alone (no name / date / numbers),
  in every pane showing that data; Anonymize does not mask it;
- 「ペイン名を消去」 / an empty entry gives the old band back; Cancel changes
  nothing; an empty pane's menu item is disabled;
- saved on this PC by series UID: a new window (a restart) shows it again;
- the Info panel's series list shows it (its own column, right after
  Instance No; the other columns keep their numbers);
- Orthogonal-View subtitles use it.
Fake HOME; no real dialogs or menus.

    python tools/test_pane_name.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp(prefix="mdv_pname_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QPoint  # noqa: E402
from PyQt6.QtGui import QImage  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for _n in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, _n,
            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
MENUS = []
QMenu.exec = lambda self, *a, **k: MENUS.append(self)
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries, XAPlane  # noqa: E402
from multi_dicomviewer.core.study_model import (  # noqa: E402
    Modality, Patient, Series, Study)
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


def pump(n=5):
    for _ in range(n):
        app.processEvents()


def make_tree():
    s1 = Series(series_uid="1.2.3.1", modality=Modality.XA,
                description="run A", number=3, instance_number=1,
                acq_time="20260101101010")
    s2 = Series(series_uid="1.2.3.2", modality=Modality.XA,
                description="run B", number=4, instance_number=1,
                acq_time="20260101102020")
    st = Study(study_uid="9.9", description="", date="2026-01-01",
               series={s1.series_uid: s1, s2.series_uid: s2})
    return {"P1": Patient(patient_id="P1", name="TEST^ONE",
                          studies={st.study_uid: st})}, s1, s2


def xa_ld(uid, f=4):
    vol = np.zeros((f, 64, 64), np.uint8)
    pl = XAPlane("A", "", None, f, vol)
    pl._ready[:] = True
    return LoadedSeries(modality=Modality.XA, volume=vol,
                        spacing_mm=(0.3, 0.3), cine_fps=15.0, window=255.0,
                        level=128.0, slice_mm=None, patient_basis=None,
                        series_uid=uid, xa_planes=[pl])


def window():
    m = MainWindow()
    m.resize(1200, 800)
    m.show()
    pump()
    if m._anon:
        m._set_anonymized(False)
    patients, s1, s2 = make_tree()
    m._patients = patients
    m._reindex_series_maps()
    m.browser.populate(patients)
    m._apply_layout("1x2")
    pump()
    return m, m._series_by_uid["1.2.3.1"], m._series_by_uid["1.2.3.2"]


def band(pane):
    return pane._title.text()


def menu_actions(m, pane):
    menu = m._pane_name_menu(pane)
    return {a.text(): a for a in menu.actions()}


SET, CLR = "Set pane name…", "Clear pane name"
m, s1, s2 = window()
P = m._panes
acts = menu_actions(m, P[0])
check("empty pane: 「ペイン名を設定…」 disabled, 「消去」 disabled",
      not acts[SET].isEnabled() and not acts[CLR].isEnabled(),
      {k: a.isEnabled() for k, a in acts.items()})

m._finish_open_series(P[0], s1, xa_ld(s1.series_uid))
m._finish_open_series(P[1], s1, xa_ld(s1.series_uid))
pump()
before = band(P[0])
check("before: the band shows name / date / numbers",
      before.startswith("● Pane 1 - ") and "3/1" in before, before)

# right-click on the band opens the menu (QMenu.exec recorded, not shown)
MENUS.clear()
P[0]._title.contextMenuEvent(SimpleNamespace(
    globalPos=lambda: QPoint(10, 10), accept=lambda: None))
pump()
check("band right-click → the pane-name menu",
      len(MENUS) == 1
      and [a.text() for a in MENUS[0].actions()] == [SET, CLR],
      [[a.text() for a in mm.actions()] for mm in MENUS])

acts = menu_actions(m, P[0])
check("loaded pane: 設定 enabled, 消去 disabled (no name yet)",
      acts[SET].isEnabled() and not acts[CLR].isEnabled())

asked = []
m._ask_pane_name = lambda cur: (asked.append(cur), ("LAO30 CRA20", False))[1]
acts[SET].trigger()
pump()
check("Cancel: nothing changes",
      band(P[0]) == before and settings.load_pane_names() == {},
      band(P[0]))

m._ask_pane_name = lambda cur: (asked.append(cur),
                                ("  LAO30\tCRA20  pre  ", True))[1]
menu_actions(m, P[0])[SET].trigger()
pump()
check("set: the band shows 「● Pane 1 - <ペイン名>」 alone",
      band(P[0]) == "● Pane 1 - LAO30 CRA20 pre", band(P[0]))
check("… the other pane showing the same data too",
      band(P[1]) == "● Pane 2 - LAO30 CRA20 pre", band(P[1]))
check("saved by series UID (one line, trimmed)",
      settings.load_pane_names() == {"1.2.3.1": "LAO30 CRA20 pre"},
      settings.load_pane_names())
tree = m.browser.tree
col = tree.PANE_NAME_COL


def row_text(se, c):
    return tree._items[id(se)].text(c)


check("Info list: its own column shows the name (others untouched)",
      row_text(s1, col) == "LAO30 CRA20 pre" and row_text(s2, col) == ""
      and row_text(s1, 6) == "run A",
      (row_text(s1, col), row_text(s2, col), row_text(s1, 6)))
check("… the column sits right after Instance No",
      tree.header().visualIndex(col) == 3
      and tree.headerItem().text(col) == "Pane Name",
      tree.header().visualIndex(col))

m._ask_pane_name = lambda cur: (asked.append(cur), ("", False))[1]
menu_actions(m, P[0])[SET].trigger()
check("the entry opens with the current name", asked[-1] == "LAO30 CRA20 pre",
      asked)

m._set_anonymized(True)
pump()
check("Anonymize ON: the band still shows the pane name",
      band(P[0]) == "● Pane 1 - LAO30 CRA20 pre", band(P[0]))
m._set_anonymized(False)
pump()

# Orthogonal-View subtitles
rec = []
m._ortho_panels_from_xa_viewer = (
    lambda v, lab="", nm="": rec.append((lab, nm)) or [])
m._open_orthogonal_view()
check("Orthogonal-View: the subtitle is 「Pane N - <ペイン名>」",
      ("Pane 1 - LAO30 CRA20 pre", "LAO30 CRA20 pre") in rec, rec)
del m._ortho_panels_from_xa_viewer
img = QImage(8, 8, QImage.Format.Format_RGB32)
img.fill(0)
cv = SimpleNamespace(_qimg=img, spacing_mm=None, isHidden=lambda: False)
fake = SimpleNamespace(
    _planes=[SimpleNamespace(name="Front", _ds=None),
             SimpleNamespace(name="Lateral", _ds=None)],
    canvas=cv, canvas2=cv, _active=0)
subs = [p["subtitle"] for p in m._ortho_panels_from_xa_viewer(
    fake, "Pane 1 - X", "X")]
check("… a biplane pane: 「<ペイン名> - Front / Lateral」",
      subs == ["X - Front", "X - Lateral"], subs)
subs = [p["subtitle"] for p in m._ortho_panels_from_xa_viewer(
    fake, "Pane 1")]
check("… without a name: Front / Lateral as before",
      subs == ["Front", "Lateral"], subs)

# restart: the same data shows its name again
m.close()
pump()
m2, t1, t2 = window()
check("restart: the Info list shows the saved name",
      m2.browser.tree._items[id(t1)].text(col) == "LAO30 CRA20 pre")
m2._finish_open_series(m2._panes[0], t1, xa_ld(t1.series_uid))
m2._finish_open_series(m2._panes[1], t2, xa_ld(t2.series_uid))
pump()
check("restart: the same data opened again shows its pane name",
      band(m2._panes[0]) == "● Pane 1 - LAO30 CRA20 pre", band(m2._panes[0]))
check("… other data keeps name / date / numbers",
      band(m2._panes[1]).startswith("● Pane 2 - ")
      and "4/1" in band(m2._panes[1]), band(m2._panes[1]))

menu_actions(m2, m2._panes[0])[CLR].trigger()
pump()
check("消去: the old band back, the Info list cell empty, nothing saved",
      band(m2._panes[0]).startswith("● Pane 1 - ")
      and "3/1" in band(m2._panes[0])
      and m2.browser.tree._items[id(t1)].text(col) == ""
      and settings.load_pane_names() == {},
      band(m2._panes[0]))

m2._ask_pane_name = lambda cur: ("abc", True)
menu_actions(m2, m2._panes[1])[SET].trigger()
m2._ask_pane_name = lambda cur: ("   ", True)
menu_actions(m2, m2._panes[1])[SET].trigger()
pump()
check("an empty entry clears it too",
      "4/1" in band(m2._panes[1]) and settings.load_pane_names() == {},
      band(m2._panes[1]))
check("not in the settings bundle (kept on this PC only)",
      settings.PANE_NAMES_PATH not in settings.SETTINGS_BUNDLE_FILES)
check("a long name is cut to PANE_NAME_MAX_CHARS",
      len(settings.clean_pane_name("x" * 500)) == settings.PANE_NAME_MAX_CHARS)

m2.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
