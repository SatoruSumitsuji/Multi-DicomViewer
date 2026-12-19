"""AoRoute / LMend / Graft points kept one per JSON file (user
2026-12-14), so they can be used again later (dropped onto the window).

In the CT's CPR folder (CPR@…, with LM.cpr.json and the DrawPoint_…
folders — user 2026-12-17; an older ``Landmarks`` folder is still read):

* ``AoRoute.json`` / ``LMend.json`` — written when the button turns from
  red to green; set again → the old file goes to ``_deleted`` first.
* ``NoLM.json`` — 「No-LM」 chosen (no LM: LAD and LCX leave the aorta
  apart; its point is unused); LMend set → it goes to ``_deleted``, and
  the other way round.
* ``LADos.json`` / ``LCXos.json`` (user 2026-12-14, replaced by LMend
  on 12-15) are still read: the two become ONE LMend at their middle
  (normalize_ostia).
* ``Graft_<time>.json`` — one per Graft ×, written when it is placed.
* a point deleted (or undone) → its file moved to ``_deleted`` (never read).

Each file: ``{"format": "MDV-Landmark", "version": 1, "kind": ...,
"point_mm": [x, y, z], "series": {"series_uid", "series_number", "date"},
"src_dir": the CT's folder, "saved": ISO time}`` — no patient name. The
``src_dir`` (user 2026-12-19: a dropped AoRoute / LMend file opens its 3DCT)
is there since 2026-12-19; an older file has none (the CT is then found by
its series UID where it was last opened, else asked).
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np

FORMAT = "MDV-Landmark"
FOLDER_NAME = "Landmarks"
DELETED_DIR_NAME = "_deleted"
KINDS = ("AoRoute", "LMend", "NoLM", "LADos", "LCXos", "Graft")
#: the viewer's ostium keys ↔ the file kinds
OSTIUM_KIND = {"LM": "LMend", "LAD": "LADos", "LCX": "LCXos"}
KIND_OSTIUM = {v: k for k, v in OSTIUM_KIND.items()}
#: a Graft file is the × at this distance (mm) or nearer
SAME_MM = 0.05
#: the groups whose lines end ON the LMend (an LMend is theirs)
LM_GROUPS = ("LAD", "LCX", "LM")


def ostium_owned(ost_key: str, group: str) -> bool:
    """Is the ostium *ost_key* the line group *group*'s own end? The LMend
    ("LM") belongs to the LAD / LCX lines (and an LM line); an old
    LADos / LCXos to its own group only; no group known → yes."""
    g = str(group or "")
    k = str(ost_key or "")
    if not g:
        return True
    if k == "LM":
        return g in LM_GROUPS
    return k == g


def normalize_ostia(ostia) -> dict:
    """The ostia as kept since 2026-12-15: ``{"LM": xyz}`` (LMend) or {}.
    An old LADos + LCXos pair → their middle; one of them alone → it."""
    o = {}
    for k, v in (ostia or {}).items():
        try:
            P = np.asarray(v, float).reshape(3)
        except (TypeError, ValueError):
            continue
        if np.all(np.isfinite(P)):
            o[str(k)] = P.copy()
    if "LM" in o:
        return {"LM": o["LM"]}
    old = [o[k] for k in ("LAD", "LCX") if k in o]
    if not old:
        return {}
    return {"LM": np.mean(np.asarray(old, float), axis=0)}


def _stamp(now=None) -> str:
    return (now or datetime.now()).strftime("%Y%m%d_%H%M%S_%f")[:-3]


def _unique(path: str) -> str:
    if not os.path.exists(path):
        return path
    stem, ext = path[:-5], ".json"
    n = 2
    while os.path.exists(f"{stem}_{n}{ext}"):
        n += 1
    return f"{stem}_{n}{ext}"


def record(kind: str, P, series=None) -> dict:
    s = series or {}
    return {"format": FORMAT, "version": 1, "kind": str(kind),
            "point_mm": [round(float(c), 4)
                         for c in np.asarray(P, float).reshape(3)],
            "series": {k: str(s.get(k, "") or "")
                       for k in ("series_uid", "series_number", "date")},
            "src_dir": str(s.get("src_dir", "") or ""),
            "saved": datetime.now().isoformat(timespec="seconds")}


#: the LMend auto-trace log in the CPR folder — never read as data (user
#: 2026-12-19: dropped with the point files it is ignored)
LM_LOG_NAME = "LM_log.json"


def is_lm_log(path: str) -> bool:
    return os.path.basename(str(path)).lower() == LM_LOG_NAME.lower()


def move_to_deleted(path: str) -> str:
    """*path* moved into ``_deleted`` beside it (a time added to its name);
    the new path, '' when it could not be moved."""
    if not path or not os.path.isfile(path):
        return ""
    d = os.path.join(os.path.dirname(path), DELETED_DIR_NAME)
    try:
        os.makedirs(d, exist_ok=True)
        name = os.path.basename(path)
        stem = name[:-5] if name.lower().endswith(".json") else name
        dst = _unique(os.path.join(d, f"{stem}_{_stamp()}.json"))
        os.replace(path, dst)
        return dst
    except OSError:
        return ""


def save_point(folder: str, kind: str, P, series=None) -> str:
    """Write *kind*'s point *P* into *folder* (made if needed); an AoRoute /
    ostium file already there goes to ``_deleted`` first. The path, ''
    on failure."""
    if not folder or kind not in KINDS:
        return ""
    try:
        os.makedirs(folder, exist_ok=True)
        if kind == "Graft":
            path = _unique(os.path.join(folder, f"Graft_{_stamp()}.json"))
        else:
            path = os.path.join(folder, f"{kind}.json")
            if os.path.exists(path):
                move_to_deleted(path)
            # LMend ↔ No-LM: the one set now replaces the other (and the
            # old LADos / LCXos pair)
            rival = {"LMend": ("NoLM", "LADos", "LCXos"),
                     "NoLM": ("LMend", "LADos", "LCXos")}.get(kind, ())
            for r in rival:
                rp = os.path.join(folder, f"{r}.json")
                if os.path.exists(rp):
                    move_to_deleted(rp)
        if P is None:
            P = (0.0, 0.0, 0.0)                  # NoLM: no point
        with open(path, "w", encoding="utf-8") as f:
            json.dump(record(kind, P, series), f, ensure_ascii=False,
                      indent=1)
        return path
    except (OSError, ValueError):
        return ""


def read_file(path: str) -> dict | None:
    """The record in *path* (kind + point checked), else None."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    if not (isinstance(d, dict) and d.get("format") == FORMAT
            and d.get("kind") in KINDS):
        return None
    try:
        P = np.asarray(d.get("point_mm"), float).reshape(3)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(P)):
        return None
    d["point_mm"] = P
    d["path"] = path
    return d


def is_landmark_json(path: str) -> bool:
    return (str(path).lower().endswith(".json")
            and read_file(path) is not None)


def _in_deleted(path: str) -> bool:
    parts = os.path.abspath(path).replace("\\", "/").split("/")
    return any(x.lower() == DELETED_DIR_NAME for x in parts[:-1])


def folder_files(folder: str) -> list:
    """Every landmark file under *folder* (``_deleted`` skipped), sorted."""
    out = []
    try:
        for root, dirs, names in os.walk(folder):
            dirs[:] = [d for d in dirs if d.lower() != DELETED_DIR_NAME]
            for nm in names:
                p = os.path.join(root, nm)
                if nm.lower().endswith(".json") and not _in_deleted(p) \
                        and read_file(p) is not None:
                    out.append(p)
    except OSError:
        pass
    return sorted(out)


def delete_point(folder: str, kind: str, P=None) -> list:
    """The file(s) of *kind* (a Graft: the one at *P*) moved to
    ``_deleted``. The new paths."""
    if not folder or not os.path.isdir(folder):
        return []
    moved = []
    if kind != "Graft":
        p = os.path.join(folder, f"{kind}.json")
        if os.path.isfile(p):
            m = move_to_deleted(p)
            if m:
                moved.append(m)
        return moved
    if P is None:
        return []
    P = np.asarray(P, float).reshape(3)
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    for nm in names:
        p = os.path.join(folder, nm)
        if not (nm.lower().startswith("graft") and os.path.isfile(p)):
            continue
        d = read_file(p)
        if d is None or d["kind"] != "Graft":
            continue
        if float(np.linalg.norm(d["point_mm"] - P)) <= SAME_MM:
            m = move_to_deleted(p)
            if m:
                moved.append(m)
            break                                # one file per ×
    return moved


def no_lm_of(records, current=False) -> bool:
    """「No-LM」 after *records*: the newest of the LMend / NoLM (or an old
    LADos / LCXos) files decides; none of them → *current*."""
    best = None
    for r in records:
        if r.get("kind") in ("LMend", "NoLM", "LADos", "LCXos"):
            if best is None or str(r.get("saved", "")) >= str(
                    best.get("saved", "")):
                best = r
    if best is None:
        return bool(current)
    return best.get("kind") == "NoLM"


def merge(records, ostia=None, grafts=None, ao=None):
    """(ao, ostia, grafts) with *records* added: AoRoute / an ostium
    replaced by the newest file's point, a Graft added unless one is
    there already. The ostia come back normalized (one LMend, "LM");
    a NoLM file newer than every LMend one leaves no LMend."""
    if any(r.get("kind") in ("LMend", "NoLM", "LADos", "LCXos")
           for r in records) and no_lm_of(records):
        ostia = {}
        records = [r for r in records
                   if r.get("kind") not in ("LMend", "LADos", "LCXos")]
    records = [r for r in records if r.get("kind") != "NoLM"]
    if any(r.get("kind") == "LMend" for r in records):
        # an LMend file replaces the old pair (never mixed with it)
        ostia = {}
        records = [r for r in records
                   if r.get("kind") not in ("LADos", "LCXos")]
    elif any(r.get("kind") in ("LADos", "LCXos") for r in records):
        ostia = {}
    ostia = {k: np.asarray(v, float).reshape(3)
             for k, v in (ostia or {}).items()}
    grafts = [np.asarray(p, float).reshape(3) for p in grafts or []]
    best = {}
    for r in records:
        k = r["kind"]
        if k == "Graft":
            P = r["point_mm"]
            if not any(float(np.linalg.norm(P - Q)) <= SAME_MM
                       for Q in grafts):
                grafts.append(P.copy())
        else:
            if k not in best or str(r.get("saved", "")) >= str(
                    best[k].get("saved", "")):
                best[k] = r
    for k, r in best.items():
        if k == "AoRoute":
            ao = r["point_mm"].copy()
        else:
            ostia[KIND_OSTIUM[k]] = r["point_mm"].copy()
    return ao, normalize_ostia(ostia), grafts
