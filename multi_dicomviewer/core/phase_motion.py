# -*- coding: utf-8 -*-
"""最少ブレ位相 (user 2026-12-21): which of several phases of the same 3DCT
examination has the least motion.

Each phase's axial slices (the body axis = the volume's first axis) are
compared with the slice just before and just after: the mean absolute HU
difference over the WHOLE slice (every pixel — motion near the edges
matters too), averaged over the slices nearest the middle of the volume
(*n_slices*, 200 by default; all of them when the volume has fewer). A
phase blurred by motion shows steps between neighbouring slices, so the
phase with the SMALLEST score has the least motion. Only phases with the
same number of slices are compared (the same examination).

Pure numpy; about 1 s for 4 phases of 200 slices of 512 × 512."""
from __future__ import annotations

import numpy as np

#: the slices compared, nearest the middle of the volume
N_SLICES = 200

#: the first two closer than this (% of the first's score): said to be about
#: the same — the index cannot tell them apart (provisional, user 2026-12-21:
#: three phases all at 7.9 HU)
NEAR_PCT = 1.0


def display_digits(scores) -> int:
    """Decimals to show the scores with (user 2026-12-21: 「数値として表示」
    — three phases all read 7.9 HU): 3, or 4 when two scores, or a score's
    lead over the first, would still read the same at 3."""
    sc = [float(s) for s in scores]
    for dg in (3,):
        txt = [f"{s:.{dg}f}" for s in sc]
        same = len(set(txt)) < len(txt)
        zero = any(f"{s - sc[0]:.{dg}f}" == f"{0:.{dg}f}" for s in sc[1:])
        if not (same or zero):
            return dg
    return 4


def slice_range(nz: int, n_slices: int = N_SLICES) -> tuple[int, int]:
    """[lo, hi) of the slices scored: *n_slices* round the middle, each with
    a slice before and after it (so 1 … nz − 2)."""
    nz = int(nz)
    if nz < 3:
        return (1, 1)
    n = max(1, min(int(n_slices), nz - 2))
    lo = max(1, nz // 2 - n // 2)
    hi = min(nz - 1, lo + n)
    lo = max(1, hi - n)
    return (lo, hi)


def motion_score(vol, n_slices: int = N_SLICES) -> float | None:
    """The motion score of one phase (mean absolute HU difference of each
    scored slice to the slice before and to the slice after, over the whole
    slice); None for fewer than 3 slices."""
    v = np.asarray(vol)
    if v.ndim != 3 or v.shape[0] < 3:
        return None
    lo, hi = slice_range(v.shape[0], n_slices)
    tot, cnt = 0.0, 0
    prev = v[lo - 1].astype(np.float32)
    cur = v[lo].astype(np.float32)
    for z in range(lo, hi):
        nxt = v[z + 1].astype(np.float32)
        tot += float(np.abs(cur - prev).mean()) + float(
            np.abs(nxt - cur).mean())
        cnt += 2
        prev, cur = cur, nxt
    return tot / cnt if cnt else None


def rank_phases(items, n_slices: int = N_SLICES) -> dict:
    """*items* = [(key, volume)]. Returns {"ranked": [(key, score)] least
    motion first, "skipped": [(key, reason)]}: "slices" — not the number of
    slices most phases have (the first one's on a tie) — or "empty"."""
    vols = [(k, np.asarray(v)) for k, v in items if v is not None]
    skipped = [(k, "empty") for k, v in items if v is None]
    counts = {}
    for _k, v in vols:
        if v.ndim == 3:
            counts[v.shape[0]] = counts.get(v.shape[0], 0) + 1
    nz = None
    if counts:
        first = next(v.shape[0] for _k, v in vols if v.ndim == 3)
        best = max(counts.values())
        nz = first if counts.get(first) == best else max(
            counts, key=lambda z: counts[z])
    ranked = []
    for k, v in vols:
        if v.ndim != 3 or v.shape[0] != nz:
            skipped.append((k, "slices"))
            continue
        s = motion_score(v, n_slices)
        if s is None:
            skipped.append((k, "empty"))
        else:
            ranked.append((k, s))
    ranked.sort(key=lambda ks: ks[1])
    return {"ranked": ranked, "skipped": skipped, "slices": nz}
