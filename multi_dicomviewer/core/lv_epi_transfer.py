"""lv_epi_transfer — use the Epi border of ANOTHER phase as the starting Epi.

Copy Ref Epi Data (user 2026-12-08): for multi-phase work (SyncCT …) the Epi
saved for one cardiac phase (its EpiLv.json) seeds the Epi of a new phase:

1. the new phase has its own MV-AoV point and Apex point (its long axis);
2. the reference Epi surface is rebuilt (its deepest traced extent, on its own
   axis) — NOT copied plane by plane, since the plane count and the θ = 0
   direction can differ between the two files;
3. the surface is carried onto the new axis: along the axis by 按分 (the
   distance from the apex × L_new / L_ref, L = apex → MV-AoV point), the radii
   unchanged, the directions turned by the smallest rotation taking the old
   axis onto the new one (the walls keep their anatomical side);
4. it is cut on the new phase's long-axis planes (the current plane count),
   each wall's points on the trace guide levels (GUIDE_FRACS of apex → MV-AoV
   point, the white dotted lines), and both basal ends of every plane run
   into the new MV-AoV point (the tent).

The caller then runs HU補正 + スプライン補正 (same search width as a new Epi)
and the user edits as usual. Pure numpy, no GUI; the result is NOT saved.
"""
from __future__ import annotations

import numpy as np

from .lv_axis import LVAxis
from .lv_epi_convert import TENT_GAP_MM, tent_model
from .lv_measure import LV_PLANE_COUNTS, LVModel

#: The long-axis trace guides (white dotted lines ⟂ the axis, CT viewers'
#: _lv_draw_axis_guides) as fractions of apex → MV-AoV point: the copied Epi
#: gets its editable wall points on exactly these levels (user 2026-12-11).
GUIDE_FRACS = (0.0625, 0.125, 0.25, 0.5, 0.75, 0.875, 0.9375)

#: Shortest apex → MV-AoV point distance (mm) either phase may have.
MIN_LENGTH_MM = 10.0


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def rotation_between(a, b) -> np.ndarray:
    """The smallest rotation (3×3) taking the unit direction *a* onto *b*."""
    a, b = _unit(a), _unit(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if c < -1.0 + 1e-9:                       # opposite: half turn about ⟂ a
        p = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(p) < 1e-6:
            p = np.cross(a, [0.0, 1.0, 0.0])
        p = _unit(p)
        return 2.0 * np.outer(p, p) - np.eye(3)
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + (k @ k) / (1.0 + c)


def has_epi(data) -> bool:
    """True if *data* is an LV border dict holding an Epi border."""
    return (isinstance(data, dict) and data.get("kind") == "mdv-lvef"
            and bool(data.get("epi_planes")))


def geometry_mismatch(data, shape, spacing) -> str:
    """'' when the reference file's volume grid (saved "vol_geom", or the
    region mask's "vol_shape") matches *shape* / *spacing*; otherwise what
    differs. A file with neither record can't be checked → ''."""
    shape = [int(s) for s in shape]
    g = data.get("vol_geom") if isinstance(data, dict) else None
    if isinstance(g, dict):
        out = []
        if g.get("shape") and [int(s) for s in g["shape"]] != shape:
            out.append(f"size {list(g['shape'])} ≠ {shape}")
        if g.get("spacing") and spacing is not None and not np.allclose(
                np.asarray(g["spacing"], float), np.asarray(spacing, float),
                atol=1e-3):
            out.append("voxel spacing "
                       f"{[round(float(x), 3) for x in g['spacing']]} ≠ "
                       f"{[round(float(x), 3) for x in spacing]}")
        return ", ".join(out)
    reg = data.get("region") if isinstance(data, dict) else None
    vs = (reg or {}).get("vol_shape") if isinstance(reg, dict) else None
    if vs and [int(s) for s in vs] != shape:
        return f"size {list(vs)} ≠ {shape}"
    return ""


def transfer(data, apex, axis_dir, radial0, point, n_planes):
    """Carry the Epi of the reference EpiLv dict *data* onto the new phase's
    axis (*apex*, *axis_dir*, *radial0*) closing at its MV-AoV *point*, cut on
    *n_planes* long-axis planes. Returns ``(epi_dict, "")`` — a fresh tent-form
    EpiLv dict with only the Epi (not HU-corrected, no volume / region / Endo /
    series of the reference) — or ``(None, reason)``."""
    try:                       # the Epi only (an Endo of that phase is not used)
        ref = LVModel.from_dict({k: v for k, v in data.items()
                                 if not str(k).startswith("endo")})
    except Exception as exc:                            # noqa: BLE001
        return None, f"unreadable EpiLv ({exc})"
    surf = ref._full_surface("epi")
    rax = getattr(ref, "epi_axis", None)
    if surf is None or rax is None or not ref.epi_planes:
        return None, "the file has no Epi border"
    apex_r = np.asarray(rax.apex, float)
    dir_r = _unit(rax.axis)
    pts = np.vstack([np.asarray(p, float).reshape(-1, 3)
                     for p in ref.epi_planes.values()])
    len_r = float(((pts - apex_r) @ dir_r).max())
    if len_r <= MIN_LENGTH_MM:
        return None, "the reference Epi is too short"
    apex = np.asarray(apex, float).reshape(3)
    point = np.asarray(point, float).reshape(3)
    ax = LVAxis.from_frame(apex, axis_dir, radial0)
    len_n = float((point - apex) @ ax.axis)
    if len_n <= MIN_LENGTH_MM:
        return None, "the MV-AoV point is too close to the apex"
    scale = len_n / len_r
    rot = rotation_between(dir_r, ax.axis)
    rings = []
    for k in range(len(surf.along)):
        d = np.asarray(surf.ring_world(k), float) - apex_r
        a = d @ dir_r
        rv = d - a[:, None] * dir_r[None, :]
        rings.append(apex + (a * scale)[:, None] * ax.axis[None, :] + rv @ rot.T)
    n = int(n_planes) if int(n_planes) in LV_PLANE_COUNTS else ref.n_planes
    m = tent_model(rings, ax, apex, point, n, len_n - TENT_GAP_MM,
                   levels=[f * len_n for f in GUIDE_FRACS])
    if m is None:
        return None, "the reference Epi does not reach the new long-axis planes"
    out = m.to_dict()
    out.pop("epi_hu_done", None)
    ser = data.get("series") if isinstance(data.get("series"), dict) else {}
    out["copied_from"] = {
        "series_number": str(ser.get("series_number", "") or ""),
        "saved_at": str(data.get("saved_at", "") or ""),
        "length_ratio": round(scale, 4),
    }
    return out, ""
