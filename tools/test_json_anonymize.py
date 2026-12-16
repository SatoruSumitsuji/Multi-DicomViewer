# -*- coding: utf-8 -*-
"""JSON匿名化 (Tools ▸ JSON Anonymizer…, user 2026-12-16). Made-up data only.

- an EpiLv-like file: series.patient / date / series_uid and src_dir emptied,
  the geometry (axes, planes, packed mask) byte-identical, series_number kept
- the output name drops the patient name / date ('Anon_Se006.EpiLv.json'),
  never overwrites (the original, or an earlier output → ' (2)')
- generic: nested / other key names (PatientName 'FAMILY^GIVEN', PatientID,
  StudyDate, uid, src_dirs list), absolute paths → the file name, the name
  inside other strings (a territory file's linked 'FAMILY;20250102_…' path)
- UIDs kept when the option is off; short ASCII names only as whole words
- the window: drop → the same folder by default, another folder when chosen,
  a folder dropped → its .json files; a non-JSON file is reported

    python tools/test_json_anonymize.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from multi_dicomviewer.core import json_anonymize as ja  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


tmp = tempfile.mkdtemp(prefix="mdv_anon_")
try:
    PACKED = "eJzt" + "A" * 3000                 # a long base64-ish mask
    epi = {
        "kind": "mdv-lvef", "version": 4, "n_planes": 12,
        "epi_axis": {"c": [1.0, 2.0, 3.0], "n": [0.0, 0.0, 1.0]},
        "epi_apex": [4.0, 5.0, 6.0],
        "epi_planes": {"0": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]},
        "series": {"patient": "TESTFAMILY", "date": "20250102",
                   "series_number": "6", "series_uid": "1.2.3.4.5"},
        "src_dir": "C:\\data\\TESTFAMILY_0001\\CT",
        "region": {"bbox": [0, 1, 2, 3, 4, 5], "packed": PACKED},
    }
    src = os.path.join(tmp, "TESTFAMILY;20250102_Se006.EpiLv.json")
    with open(src, "w", encoding="utf-8") as f:
        json.dump(epi, f, ensure_ascii=False)
    res = ja.anonymize_file(src)
    out = res["out"]
    check("EpiLv: output in the same folder, name without patient / date",
          os.path.dirname(out) == tmp
          and os.path.basename(out) == "Anon_Se006.EpiLv.json",
          os.path.basename(out))
    with open(out, encoding="utf-8") as f:
        d = json.load(f)
    check("EpiLv: patient / date / series_uid emptied",
          d["series"]["patient"] == "" and d["series"]["date"] == ""
          and d["series"]["series_uid"] == "", str(d["series"]))
    check("EpiLv: series_number kept", d["series"]["series_number"] == "6")
    check("EpiLv: src_dir emptied", d["src_dir"] == "")
    check("EpiLv: geometry + mask identical",
          all(d[k] == epi[k] for k in ("kind", "version", "n_planes",
                                       "epi_axis", "epi_apex", "epi_planes",
                                       "region")))
    raw = open(out, encoding="utf-8").read()
    check("EpiLv: no trace of the name / date / UID / folder in the file",
          all(s not in raw for s in ("TESTFAMILY", "20250102", "1.2.3.4.5",
                                     "data")))
    check("original untouched", json.load(open(src, encoding="utf-8")) == epi)
    codes = {c for _p, c in res["report"]}
    check("report: id / date / uid / folder, no values",
          {"id", "date", "uid", "folder"} <= codes
          and "TESTFAMILY" not in str(res["report"]), str(res["report"]))
    out2 = ja.anonymize_file(src)["out"]
    check("second run → ' (2)', the first output kept",
          os.path.basename(out2) == "Anon_Se006 (2).EpiLv.json"
          and os.path.exists(out), os.path.basename(out2))
    # The anonymized file still loads as an EpiLv (kind kept).
    from multi_dicomviewer.ui.main_window import MainWindow
    check("anonymized EpiLv still recognised as an LV file (kind 'epi')",
          MainWindow._lv_analysis_kind(d) == "epi")

    # ---- generic: other key names, nesting, paths in strings --------------
    other = {
        "Header": {"PatientName": "TESTFAMILY^GIVENNAME",
                   "PatientID": "ID98765", "StudyDate": "20250102",
                   "PatientSex": "M", "SeriesInstanceUID": "9.8.7"},
        "corotree": {"path": "C:/cases/TESTFAMILY;20250102_Se006.corotree.json",
                     "sha1": "ab12"},
        "items": [{"uid": "1.2.3", "label": "LAD", "note": "GIVENNAME check"},
                  {"src_dirs": ["C:/a/b", "D:/c"], "comment": "Line LM"}],
        "label": "Li",
    }
    new, rep, names, dates = ja.anonymize(other)
    check("nested PatientName / ID / StudyDate / Sex emptied",
          new["Header"]["PatientName"] == "" and new["Header"]["PatientID"] == ""
          and new["Header"]["StudyDate"] == "" and new["Header"]["PatientSex"] == "")
    check("SeriesInstanceUID + item uid emptied",
          new["Header"]["SeriesInstanceUID"] == "" and new["items"][0]["uid"] == "")
    check("linked path → file name, name + date out of it",
          new["corotree"]["path"] == "Anon;_Se006.corotree.json",
          new["corotree"]["path"])
    check("sha1 / branch label kept", new["corotree"]["sha1"] == "ab12"
          and new["items"][0]["label"] == "LAD")
    check("given name taken out of a free text",
          new["items"][0]["note"] == "Anon check", new["items"][0]["note"])
    check("src_dirs list emptied", new["items"][1]["src_dirs"] == [])
    check("sex 'M' not scrubbed from other text",
          new["items"][1]["comment"] == "Line LM")
    new2, _r, _n, _d = ja.anonymize(other, remove_uids=False)
    check("UIDs kept when the option is off",
          new2["Header"]["SeriesInstanceUID"] == "9.8.7"
          and new2["items"][0]["uid"] == "1.2.3")
    nm = {"series": {"patient": "Li"}, "a": "Line Li x", "b": "LI"}
    n3, _r, _n, _d = ja.anonymize(nm)
    check("short ASCII name: whole words only",
          n3["a"] == "Line Anon x" and n3["b"] == "Anon", str(n3))
    check("output name with nothing to drop gets '_anon'",
          ja.output_name("typical.EpiLv.json", [], []) == "typical_anon.EpiLv.json")

    # ---- the window ------------------------------------------------------
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    from multi_dicomviewer.ui.json_anonymizer_window import (
        JsonAnonymizerWindow)
    w = JsonAnonymizerWindow(start_dir=tmp)
    check("window: same folder is the default", w._same_rb.isChecked()
          and w.out_dir() is None)
    sub = os.path.join(tmp, "in")
    os.makedirs(sub)
    p1 = os.path.join(sub, "TESTFAMILY;20250102_Se006.EpiLv.json")
    shutil.copy(src, p1)
    with open(os.path.join(sub, "bad.json"), "w", encoding="utf-8") as f:
        f.write("{not json")
    with open(os.path.join(sub, "x.txt"), "w", encoding="utf-8") as f:
        f.write("x")
    # A drop only LISTS the files: nothing written, 匿名化実行 enabled.
    before = sorted(os.listdir(sub))
    check("window: 匿名化実行 greyed while the list is empty",
          not w._run_btn.isEnabled())
    added = w.add_files([sub])
    check("drop → 2 .json files listed, nothing written yet",
          len(added) == 2 and w._list.count() == 2
          and sorted(os.listdir(sub)) == before, str(added))
    check("drop → 匿名化実行 enabled", w._run_btn.isEnabled())
    w.add_files([p1])
    check("the same file dropped again is listed once", w._list.count() == 2)
    w.clear_files()
    check("一覧をクリア empties the list, nothing written",
          w._list.count() == 0 and not w._run_btn.isEnabled()
          and sorted(os.listdir(sub)) == before)
    w.add_files([sub])
    done = w.run()                               # 匿名化実行
    check("匿名化実行 writes; the list kept while a file failed",
          len(done) == 2 and w._list.count() == 2, str(done))
    check("the originals are still there after 匿名化実行",
          os.path.exists(p1) and os.path.exists(os.path.join(sub, "bad.json")))
    w.clear_files()
    for f in os.listdir(sub):
        if f.startswith("Anon"):
            os.remove(os.path.join(sub, f))
    w.add_files([p1])
    w.run()
    check("all written → the list is emptied", w._list.count() == 0)
    for f in os.listdir(sub):
        if f.startswith("Anon"):
            os.remove(os.path.join(sub, f))
    done = w.process([sub])                      # a folder
    outs = [o for _s, o in done]
    check("window: folder → its 2 .json files (txt ignored)", len(done) == 2,
          str(done))
    check("window: output beside the source",
          any(o and os.path.dirname(o) == sub for o in outs))
    check("window: a non-JSON file is reported, not written",
          any(o is None for o in outs)
          and "bad.json" in w._log.toPlainText())
    dest = os.path.join(tmp, "dest")
    os.makedirs(dest)
    w._other_rb.setChecked(True)
    w._dir_edit.setText(dest)
    done = w.process([p1])
    check("window: another folder when chosen",
          done and done[0][1] and os.path.dirname(done[0][1]) == dest,
          str(done))
    w._dir_edit.setText(os.path.join(tmp, "missing"))
    check("window: a missing output folder → nothing written",
          w.process([p1]) == [])
    # Tools menu entry wired
    msrc = (Path(__file__).resolve().parents[1] / "multi_dicomviewer" / "ui"
            / "main_window.py").read_text(encoding="utf-8")
    check("Tools menu has JSON Anonymizer…",
          't("JSON Anonymizer…")' in msrc
          and "self._jsonanon_act):" in msrc
          and "def _open_json_anonymizer(self)" in msrc)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
sys.stdout.flush()
os._exit(1 if fails else 0)
