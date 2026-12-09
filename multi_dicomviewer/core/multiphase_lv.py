# -*- coding: utf-8 -*-
"""MultiPhase-LV (user 2026-12-09): several phases' LV results — each a
.FullLv.json (Epi region + Endo + blood masks, Apex / MV-AoV points) — shown
one at a time WITHOUT their CT, switched by a phase slider.

Pure data side (no Qt): load a phase, natural filename order, a grid check,
the common crop box all phases fit in, and one phase's label volume on that
box (only the shown phase is ever expanded — the rest stay as their compact
bool sub-boxes).

Labels: 0 background, 1 myocardium (Epi ∧ ¬Endo), 2 Endo cavity without
contrast blood (papillary / trabeculae), 3 contrast blood (in the Endo).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

from multi_dicomviewer.core import full_lv
from multi_dicomviewer.core.lv_function import decode_mask

MAX_PHASES = 20

#: RGBA per label (1 myocardium, 2 Endo cavity, 3 blood) — the LV colours
#: (Epi orange, Endo red, blood 水色).
LABEL_COLORS = ((1.00, 0.62, 0.20, 0.85),
                (0.85, 0.20, 0.20, 0.85),
                (0.45, 0.80, 1.00, 0.85))


@dataclass
class Phase:
    path: str
    name: str
    meta: dict
    spacing: tuple                    # (sx, sy, sz) mm
    vol_shape: tuple                  # (z, y, x) of the source CT
    epi: tuple                        # (bool comp, bbox z0 z1 y0 y1 x0 x1)
    endo: tuple
    blood: tuple = (None, None)
    apex: np.ndarray = None           # mm, volume-local (x, y, z)
    mv: np.ndarray = None             # the MV-AoV point, mm
    epi_ml: float = 0.0
    endo_ml: float = 0.0
    uid: str = ""
    src_dir: str = ""
    extra: dict = field(default_factory=dict)

    def bbox(self):
        """Union bbox of this phase's masks."""
        boxes = [b for _c, b in (self.epi, self.endo, self.blood)
                 if b is not None]
        z0 = min(b[0] for b in boxes); z1 = max(b[1] for b in boxes)
        y0 = min(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
        x0 = min(b[4] for b in boxes); x1 = max(b[5] for b in boxes)
        return (z0, z1, y0, y1, x0, x1)


def natural_key(path: str):
    """Sort key: digit runs compare as numbers ('p2' < 'p10')."""
    name = os.path.basename(str(path)).lower()
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", name)]


def _vol_shape(*entries):
    for e in entries:
        if isinstance(e, dict) and e.get("vol_shape"):
            try:
                return tuple(int(s) for s in e["vol_shape"])
            except (TypeError, ValueError):
                continue
    return None


def phase_from_data(data, path: str = "") -> Phase:
    """A parsed FullLv dict → Phase. ValueError (a readable reason) when the
    file can't be shown."""
    if not full_lv.is_full_lv(data):
        raise ValueError("not a FullLv.json")
    epi_d = data.get("epi") or {}
    bld = data.get("bld") or {}
    epi = decode_mask(epi_d.get("region"))
    endo = decode_mask(bld.get("endo"))
    if epi[0] is None:
        raise ValueError("no Epi region")
    if endo[0] is None:
        raise ValueError("no Endo")
    blood = decode_mask(bld.get("blood"))
    sp = full_lv.spacing(data)
    if len(sp) != 3:
        raise ValueError("no voxel spacing")
    shape = _vol_shape(bld.get("endo"), epi_d.get("region"), bld.get("blood"))
    if shape is None:                     # older file: the masks' extent
        bbs = [b for _c, b in (epi, endo, blood) if b is not None]
        shape = (max(b[1] for b in bbs), max(b[3] for b in bbs),
                 max(b[5] for b in bbs))
    apex = bld.get("apex")
    mv = (bld.get("mitral") or {}).get("c")
    if apex is None or mv is None:
        raise ValueError("no Apex / MV-AoV point")
    sx, sy, sz = (float(s) for s in sp)
    vml = sx * sy * sz / 1000.0
    return Phase(
        path=str(path), name=os.path.basename(str(path)),
        meta=full_lv.label_meta(data), spacing=(sx, sy, sz),
        vol_shape=tuple(shape), epi=epi, endo=endo, blood=blood,
        apex=np.asarray(apex, float).reshape(3),
        mv=np.asarray(mv, float).reshape(3),
        epi_ml=float(int(epi[0].sum())) * vml,
        endo_ml=float(int(endo[0].sum())) * vml,
        uid=full_lv.series_uid(data), src_dir=full_lv.src_dir(data))


def load_phase(path: str) -> Phase:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    return phase_from_data(data, path)


def load_phases(paths, progress=None):
    """(phases in natural filename order, [(path, reason)] not loaded). At
    most MAX_PHASES are kept (the rest are reported). *progress(i, n)*."""
    paths = sorted(dict.fromkeys(str(p) for p in paths), key=natural_key)
    phases, bad = [], []
    n = len(paths)
    for i, p in enumerate(paths):
        if progress is not None:
            progress(i, n)
        if len(phases) >= MAX_PHASES:
            bad.append((p, f"over {MAX_PHASES}"))
            continue
        try:
            phases.append(load_phase(p))
        except ValueError as exc:
            bad.append((p, str(exc)))
    return phases, bad


def grid_check(phases, ref=None):
    """(kept, [(phase, reason)]): every phase must share the voxel spacing
    of *ref* (default the first) — one display grid for all of them."""
    if not phases:
        return [], []
    ref = ref or phases[0]
    keep, bad = [], []
    for ph in phases:
        if np.allclose(ph.spacing, ref.spacing, atol=1e-3):
            keep.append(ph)
        else:
            bad.append((ph, "spacing {} ≠ {}".format(
                tuple(round(s, 3) for s in ph.spacing),
                tuple(round(s, 3) for s in ref.spacing))))
    return keep, bad


def common_box(phases, margin: int = 10):
    """(z0, z1, y0, y1, x0, x1) — the union of every phase's masks plus a
    margin (voxels), inside the largest source volume."""
    bbs = [ph.bbox() for ph in phases]
    zmax = max(ph.vol_shape[0] for ph in phases)
    ymax = max(ph.vol_shape[1] for ph in phases)
    xmax = max(ph.vol_shape[2] for ph in phases)
    return (max(0, min(b[0] for b in bbs) - margin),
            min(zmax, max(b[1] for b in bbs) + margin),
            max(0, min(b[2] for b in bbs) - margin),
            min(ymax, max(b[3] for b in bbs) + margin),
            max(0, min(b[4] for b in bbs) - margin),
            min(xmax, max(b[5] for b in bbs) + margin))


def box_offset_mm(box, spacing):
    """The box origin in volume-local mm (x, y, z)."""
    sx, sy, sz = spacing
    return np.array([box[4] * sx, box[2] * sy, box[0] * sz], float)


def _paint(out, box, mask, value, where=None):
    comp, bb = mask
    if comp is None:
        return
    z0, y0, x0 = box[0], box[2], box[4]
    bz0, bz1, by0, by1, bx0, bx1 = bb
    a = (max(bz0, z0), min(bz1, box[1]))
    b = (max(by0, y0), min(by1, box[3]))
    c = (max(bx0, x0), min(bx1, box[5]))
    if a[1] <= a[0] or b[1] <= b[0] or c[1] <= c[0]:
        return
    src = comp[a[0] - bz0:a[1] - bz0, b[0] - by0:b[1] - by0,
               c[0] - bx0:c[1] - bx0]
    dst = out[a[0] - z0:a[1] - z0, b[0] - y0:b[1] - y0, c[0] - x0:c[1] - x0]
    if where is None:
        dst[src] = value
    else:
        dst[src & (dst == where)] = value


def label_volume(phase: Phase, box) -> np.ndarray:
    """uint8 [z, y, x] labels of *phase* on *box* (see the module doc)."""
    shape = (box[1] - box[0], box[3] - box[2], box[5] - box[4])
    out = np.zeros(shape, np.uint8)
    _paint(out, box, phase.epi, 1)                 # Epi interior
    _paint(out, box, phase.endo, 2)                # Endo cavity over it
    _paint(out, box, phase.blood, 3, where=2)      # blood inside the Endo
    return out


def full_label_volume(phase: Phase, shape=None) -> np.ndarray:
    """The labels on the phase's whole source volume (for the CT display)."""
    shape = tuple(shape or phase.vol_shape)
    return label_volume(phase, (0, shape[0], 0, shape[1], 0, shape[2]))


def move(order, src: int, dst: int):
    """*order* with the item at *src* moved to index *dst*."""
    order = list(order)
    if not (0 <= src < len(order)):
        return order
    item = order.pop(src)
    dst = max(0, min(int(dst), len(order)))
    order.insert(dst, item)
    return order
