"""壁厚短軸 at the apex (user 2026-12-23): the radial wall thickness is
measured from each short-axis level's centre (its cavity centroid, or the
Epi section centroid where there is no cavity), not from the long axis.

The MV-AoV tent axis runs apex → MV-AoV point, so near the apex it can lie
well off a small cavity; measured from the axis, the wall on the side away
from the cavity read 0 mm (a red wedge in the end-systolic apex). Headless."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multi_dicomviewer.core.lv_wallthickness import (  # noqa: E402
    FILL_GAP_DEG, _fill_theta, wall_thickness_radial_field)

SP = 0.5
N = 120
C = N // 2


def _stack(cavity_dy):
    """An apical short-axis stack: Epi disc r 20 mm; a cavity r 3 mm
    *cavity_dy* mm above the disc centre (None = no cavity)."""
    z, y, x = np.mgrid[0:10, 0:N, 0:N]
    X = (x - N / 2) * SP
    Y = (y - N / 2) * SP
    epi = (X ** 2 + Y ** 2) <= 20 ** 2
    if cavity_dy is None:
        endo = np.zeros_like(epi)
    else:
        endo = (X ** 2 + (Y - cavity_dy) ** 2) <= 3 ** 2
    return endo, epi


def _thick(endo, epi, axis_dy):
    apex = np.array([N / 2 * SP, N / 2 * SP + axis_dy, 0.0])   # (x, y, z) mm
    return wall_thickness_radial_field(endo, epi, (SP, SP, SP), apex,
                                       (0, 0, 1), (1, 0, 0))


def test_eccentric_axis():
    # the cavity 6 mm above the centre, the long axis 14 mm BELOW it
    endo, epi = _stack(6.0)
    th, st = _thick(endo, epi, -14.0)
    up = th[5, C + 24, C]             # through the cavity side: 20 - 6 - 3
    down = th[5, C - 36, C]           # the far side: 20 + 6 - 3
    left, right = th[5, C, C - 36], th[5, C, C + 36]
    print(f"up {up:.1f}  down {down:.1f}  left {left:.1f}  right {right:.1f}")
    assert abs(up - 11.0) <= 1.0, up
    assert abs(down - 23.0) <= 1.5, down      # was 0 (the red wedge)
    assert left > 12.0 and right > 12.0, (left, right)   # were 3.3
    assert abs(left - right) <= 1.0, (left, right)
    myo = epi & ~endo
    assert float(th[myo].min()) > 8.0, float(th[myo].min())   # no 0 mm wedge
    print("ECCENTRIC AXIS OK", {k: round(v, 1) for k, v in st.items()})


def test_independent_of_axis_offset():
    # the same anatomy, the axis anywhere inside: the same thickness map
    endo, epi = _stack(6.0)
    a, _ = _thick(endo, epi, 0.0)
    b, _ = _thick(endo, epi, -14.0)
    myo = epi & ~endo
    diff = float(np.abs(a[myo] - b[myo]).max())
    print(f"axis 0 vs -14 mm: max diff {diff:.2f} mm")
    assert diff <= 1.0, diff
    print("AXIS-INDEPENDENT OK")


def test_cap_without_cavity():
    # the apical cap (no cavity): the wall = the Epi radius from its centroid
    endo, epi = _stack(None)
    th, _ = _thick(endo, epi, -14.0)
    vals = th[5][epi[5]]
    edge = th[5, C, C + 38]
    print(f"cap: edge {edge:.1f}  min {vals.min():.1f}")
    assert abs(edge - 20.0) <= 1.0, edge
    assert float(vals.min()) > 15.0, float(vals.min())   # not 6 from the axis
    print("CAP OK")


def test_fill_small_gaps_only():
    g = np.zeros((1, 120))
    g[0, :30] = 5.0                   # 90 non-empty, a 90-cell gap …
    g[0, 40:] = 7.0                   # … no: a 10-cell gap 30..39
    g2 = g.copy()
    g2[0, 50:] = 0.0                  # + a 70-cell gap 50..119
    gap = int(round(FILL_GAP_DEG / 360.0 * 120))
    f = _fill_theta(g2, gap)
    assert (f[0, 30:40] > 0).all(), f[0, 30:40]          # small: filled
    assert (f[0, 50:120] == 0).all(), f[0, 50:120]        # wide: left empty
    f_all = _fill_theta(g2)
    assert (f_all[0] > 0).all()                           # None: all (old)
    print("FILL GAPS OK")


if __name__ == "__main__":
    test_eccentric_axis()
    test_independent_of_axis_offset()
    test_cap_without_cavity()
    test_fill_small_gaps_only()
    print("ALL OK")
