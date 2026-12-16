"""JSON匿名化 — strip the case's identity from any JSON this app writes
(EpiLv / EndoLv / MVAoVLv / ApxLv / BldLv / FullLv / corotree / territory /
CalMeas / Case Presentation …), e.g. to keep a typical EpiLv.json as a
template for other cases (user 2026-12-16).

Generic, by key name and by value — no per-file-type list, so a JSON type
added later is covered too:
- patient / institution / physician / accession … keys → ""
- date keys (date, StudyDate …) → ""
- UID keys (series_uid, uid …) → "" (optional, on by default)
- folder keys (src_dir, src_dirs, ct_dir) → "" ; any other absolute path →
  its file name only
- the patient name / dates found above are also removed from every other
  short string (e.g. a file name 'NAME;20260629_Se006.FullLv.json' kept in
  a territory file) and from the output file name
Long strings (packed masks, base64) are never touched, so the geometry and
masks stay byte-identical."""
from __future__ import annotations

import json
import os
import re

ANON = "Anon"

# Key names compared lower-case with '_', '-', ' ' removed.
_ID_KEYS = {
    "patient", "patientname", "patientid", "patientsname", "patientbirthdate",
    "birthdate", "patientsbirthdate", "patientsex", "patientssex",
    "patientage", "patientsage", "otherpatientids", "otherpatientnames",
    "institution", "institutionname", "institutionaddress",
    "referringphysician", "referringphysiciansname", "physician",
    "performingphysiciansname", "operatorsname", "operator",
    "accession", "accessionnumber", "studyid",
}
_DATE_KEYS = {
    "date", "studydate", "seriesdate", "acquisitiondate", "contentdate",
    "studytime", "seriestime", "acquisitiontime", "contenttime",
    "acquisitiondatetime",
}
_UID_KEYS = {
    "uid", "seriesuid", "seriesinstanceuid", "studyuid", "studyinstanceuid",
    "sopinstanceuid", "frameofreferenceuid", "srcuid", "ctuid",
}
_FOLDER_KEYS = {"srcdir", "srcdirs", "ctdir", "srcfolder", "sourcedir"}
# IDs scrubbed from other strings too (sex / age are not: one letter)
_ID_SCRUB = {"patientid", "otherpatientids", "accession", "accessionnumber",
             "studyid"}

_MAX_SCRUB = 1024                 # longer strings (masks / base64) untouched
_ABS_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")
_DATE8 = re.compile(r"(?<!\d)(?:19|20)\d{6}(?!\d)")


def _norm(key) -> str:
    return re.sub(r"[_\- ]", "", str(key)).lower()


def _kind(key) -> str | None:
    k = _norm(key)
    if k in _ID_KEYS or k.startswith("patient"):
        return "id"
    if k in _DATE_KEYS:
        return "date"
    if k in _UID_KEYS or (k.endswith("uid") and len(k) <= 24):
        return "uid"
    if k in _FOLDER_KEYS:
        return "folder"
    return None


def _name_tokens(value) -> list:
    """Patient-name pieces to scrub elsewhere: the whole value and its parts
    split on DICOM '^' / spaces / ',' (pieces of 2+ characters)."""
    out = []
    s = str(value or "").strip()
    if not s:
        return out
    out.append(s)
    for p in re.split(r"[\^\s,]+", s):
        p = p.strip()
        if len(p) >= 2:
            out.append(p)
    return out


def _collect(obj, names: set, dates: set) -> None:
    """First pass: the patient name pieces and the dates to scrub."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kd = _kind(k)
            if kd == "id" and isinstance(v, str):
                if _norm(k) in ("patient", "patientname", "patientsname",
                                "otherpatientnames"):
                    names.update(_name_tokens(v))
                elif _norm(k) in _ID_SCRUB and len(v.strip()) >= 3:
                    names.add(v.strip())       # an ID → scrubbed too
            elif kd == "date" and isinstance(v, str):
                dates.update(_DATE8.findall(v))
            _collect(v, names, dates)
    elif isinstance(obj, list):
        for v in obj:
            _collect(v, names, dates)


def _scrub_text(s: str, names, dates) -> str:
    for n in names:
        if n.isascii():                # whole words only ('Li' ≠ 'Line')
            s = re.sub(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])",
                       ANON, s, flags=re.IGNORECASE)
        else:
            s = s.replace(n, ANON)
    for d in dates:
        s = s.replace(d, "")
    return s


def _blank(v):
    """The emptied value of the same shape: '' / [] / {} / None."""
    if isinstance(v, list):
        return []
    if isinstance(v, dict):
        return {}
    if isinstance(v, str):
        return ""
    return None


def anonymize(data, remove_uids: bool = True):
    """→ (anonymized copy, report, names, dates). *report*: list of
    (json path, action) — action: 'id' / 'date' / 'uid' / 'folder' (the
    value emptied), 'path' (an absolute path → its file name), 'text' (the
    patient name / a date taken out of a string); never the removed values."""
    names: set = set()
    dates: set = set()
    _collect(data, names, dates)
    # longest first so 'FAMILY^GIVEN' goes before 'FAMILY'
    names_l = sorted(names, key=len, reverse=True)
    report: list = []

    def walk(obj, path):
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                p = f"{path}.{k}" if path else str(k)
                kd = _kind(k)
                empty = v in ("", None, [], {})
                if kd in ("id", "date", "folder") or (
                        kd == "uid" and remove_uids):
                    out[k] = _blank(v)
                    if not empty:
                        report.append((p, kd))
                    continue
                out[k] = walk(v, p)
            return out
        if isinstance(obj, list):
            return [walk(v, f"{path}[{i}]") for i, v in enumerate(obj)]
        if isinstance(obj, str) and len(obj) <= _MAX_SCRUB:
            s = obj
            if _ABS_PATH.match(s.strip()):
                s = os.path.basename(s.strip().rstrip("\\/").replace("\\", "/"))
                report.append((path, "path"))
            s2 = _scrub_text(s, names_l, dates)
            if s2 != s:
                report.append((path, "text"))
            return s2
        return obj

    return walk(data, ""), report, names_l, sorted(dates)


def _split_suffix(fname: str):
    """'a;b_Se006.EpiLv.json' → ('a;b_Se006', '.EpiLv.json')."""
    i = fname.find(".")
    return (fname, "") if i <= 0 else (fname[:i], fname[i:])


def output_name(src_name: str, names, dates) -> str:
    """The anonymized file name: the patient name → 'Anon', dates dropped,
    left-over separators tidied; '_anon' added when nothing changed (so the
    original is never the target)."""
    stem, suf = _split_suffix(src_name)
    new = _scrub_text(stem, names, dates)
    new = re.sub(r"[;_\- ]{2,}", "_", new).strip(";_- ")
    if not new:
        new = ANON
    if new == stem:
        new = stem + "_anon"
    return new + suf


def free_path(path: str) -> str:
    """*path*, or 'name (2).ext' … when it exists (never overwrite)."""
    if not os.path.exists(path):
        return path
    d, f = os.path.split(path)
    stem, suf = _split_suffix(f)
    i = 2
    while True:
        p = os.path.join(d, f"{stem} ({i}){suf}")
        if not os.path.exists(p):
            return p
        i += 1


def anonymize_file(src: str, out_dir: str | None = None,
                   remove_uids: bool = True) -> dict:
    """Read *src*, write the anonymized copy (to *out_dir*, default: the same
    folder) under a new name, never over an existing file. → {"out", "report"}.
    Raises ValueError for a file that is not JSON."""
    with open(src, "r", encoding="utf-8-sig") as f:
        try:
            data = json.load(f)
        except ValueError as exc:
            raise ValueError(f"not JSON: {exc}") from exc
    new, report, names, dates = anonymize(data, remove_uids)
    d = out_dir or os.path.dirname(os.path.abspath(src))
    out = free_path(os.path.join(d, output_name(os.path.basename(src),
                                                names, dates)))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(new, f, ensure_ascii=False)
    return {"out": out, "report": report}
