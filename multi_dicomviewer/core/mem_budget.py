"""Memory budget for LIVE image data (user 2026-12-09).

The limit on how many series stay fully loaded is the AMOUNT of image data,
not the number of studies: a 150-slice LV CT is a third of a 500-slice one.
So the app keeps one budget (GB of RAM) for every live pane together — CT,
angio and IVUS — and demotes the least-recently-used panes to memory-light
stills when a new series would go over it.

The footprint of a series is estimated as raw pixel bytes × a factor + a
fixed per-pane overhead, MEASURED (2026-12-09, committed memory per extra
pane, 150 / 300-slice 512² CTs, 200-frame angio, 2000-frame IVUS):
  * CT, VTK viewer (Windows / Linux): ≈ 1.9 × raw + 0.2 GB (float32 volume,
    the VTK copy, render windows);
  * CT, pygfx viewer (macOS): ≈ 3.6 × raw + 0.45 GB (the volume, the padded
    texture copy, the GPU texture, canvases — measured with wgpu on Windows;
    Apple's unified memory may differ);
  * angio / IVUS: ≈ 1.1 × raw (frames kept in their own 8 / 16-bit type).
The first CT of a session also costs a one-time ≈ 0.7 GB (the 3-D engine) that
is not per pane — part of what the budget's headroom covers.
The default budget is a share of the PC's physical RAM, so the same setting
suits an 8 GB laptop and a 64 GB workstation. Pure Python / ctypes, no Qt.
"""
from __future__ import annotations

import os
import sys

_MB = 1024 ** 2
#: RAM footprint ≈ raw pixel bytes × factor + overhead (see above).
FOOTPRINT_FACTOR = {"XA": 1.1, "IVUS": 1.1}
FOOTPRINT_OVERHEAD = {"XA": 10 * _MB, "IVUS": 10 * _MB}
CT_FACTOR = {"pygfx": 3.6, "vtk": 1.9}
CT_OVERHEAD = {"pygfx": 450 * _MB, "vtk": 200 * _MB}
DEFAULT_FACTOR = 1.5


def ct_backend(platform: str | None = None) -> str:
    """'pygfx' on macOS, else 'vtk' (the app's CT viewer choice)."""
    return "pygfx" if (platform or sys.platform) == "darwin" else "vtk"
#: Auto budget = this share of the physical RAM (the OS, the app itself, the
#: analyses' work arrays and the GPU's share of RAM need the rest).
AUTO_FRACTION = 0.40
#: The user may raise it up to this share.
MAX_FRACTION = 0.80
MIN_GB = 1.0
STEP_GB = 0.5
GB = 1024 ** 3
#: Fallback when the RAM size can't be read.
FALLBACK_RAM = 8 * GB


def physical_ram_bytes() -> int:
    """Installed physical RAM in bytes (Windows / macOS / Linux); FALLBACK_RAM
    when it can't be read."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return int(ms.ullTotalPhys)
        elif sys.platform == "darwin":
            import subprocess
            out = subprocess.run(["sysctl", "-n", "hw.memsize"],
                                 capture_output=True, text=True, timeout=5)
            v = int(out.stdout.strip())
            if v > 0:
                return v
        else:
            v = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            if v > 0:
                return int(v)
    except Exception:                                    # noqa: BLE001
        pass
    return FALLBACK_RAM


def _round_step(gb: float) -> float:
    return round(float(gb) / STEP_GB) * STEP_GB


def auto_budget_gb(ram: int | None = None) -> float:
    """The automatic budget (GB): AUTO_FRACTION of the RAM, in STEP_GB."""
    ram = physical_ram_bytes() if ram is None else int(ram)
    return max(MIN_GB, _round_step(ram * AUTO_FRACTION / GB))


def max_budget_gb(ram: int | None = None) -> float:
    """The largest budget the user may set (GB)."""
    import math
    ram = physical_ram_bytes() if ram is None else int(ram)
    return max(MIN_GB, math.floor(ram * MAX_FRACTION / GB / STEP_GB) * STEP_GB)


def clamp_budget_gb(v, ram: int | None = None) -> float:
    """*v* (GB) clamped to [MIN_GB, max_budget_gb] in STEP_GB; the auto value
    when *v* is not a number."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return auto_budget_gb(ram)
    if x != x:                                           # NaN
        return auto_budget_gb(ram)
    return min(max_budget_gb(ram), max(MIN_GB, _round_step(x)))


def footprint_bytes(raw_bytes, modality, platform: str | None = None) -> int:
    """Estimated RAM a live series uses: raw pixel bytes × the modality's
    factor + its per-pane overhead (*modality* a Modality enum or its value
    string; CT by the platform's viewer)."""
    key = str(getattr(modality, "value", modality) or "")
    raw = max(0, int(raw_bytes or 0))
    if key == "CT":
        be = ct_backend(platform)
        return int(raw * CT_FACTOR[be] + CT_OVERHEAD[be])
    return int(raw * FOOTPRINT_FACTOR.get(key, DEFAULT_FACTOR)
               + FOOTPRINT_OVERHEAD.get(key, 0))


def ct_bytes(slices, rows=512, cols=512, platform: str | None = None) -> int:
    """Footprint of a CT of *slices* slices (float32 volume)."""
    return footprint_bytes(int(slices) * int(rows) * int(cols) * 4, "CT",
                           platform)


def xa_bytes(frames, rows=512, cols=512, bytes_per_px=1) -> int:
    """Footprint of an angio run of *frames* frames."""
    return footprint_bytes(int(frames) * int(rows) * int(cols) * int(bytes_per_px),
                           "XA")


def how_many(budget_gb: float, each_bytes: int) -> int:
    """How many series of *each_bytes* footprint fit in *budget_gb*."""
    each = max(1, int(each_bytes))
    return int(float(budget_gb) * GB // each)
