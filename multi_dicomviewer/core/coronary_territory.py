"""Coronary perfusion-territory core (headless, GUI-free).

Model
-----
A set of coronary centrelines organised into trees whose ROOTS are the explicit
major vessels ``LM`` / ``LAD`` / ``LCX`` / ``RCA``, each drawn as a pure segment
(LM = ostium→bifurcation, LAD/LCX from that bifurcation). An absent vessel
(anomaly) is simply not drawn.  Every other vessel is a *branch* that
attaches to an already-drawn vessel by snapping its PROXIMAL end (its first
sample) to the nearest sample on any existing vessel — roots *or* branches, so
multi-level sub-branches (D9→D9a, X12→X12a, R4→R16a…) are supported.

Direction convention: a vessel's ``points`` run PROXIMAL → DISTAL, so index 0
is proximal (an ostium for a root, the junction on the parent for a branch) and
the last index is the distal free end.

Territory
---------
Given a myocardial voxel cloud, each voxel is assigned to its nearest centreline
sample (a KD-tree nearest-neighbour = the Voronoi allocation).  The perfusion
territory *distal to* a chosen centreline point (vessel ``vid``, sample ``idx``)
is every voxel whose assigned sample is distal to that point along the tree:
the rest of that vessel (samples ≥ idx) plus every downstream sub-branch in
full, recursively.

Coordinates match the rest of the app: world-mm = voxel_index · spacing, origin
0, arrays indexed ``[z, y, x]``; there is no affine.  Centreline ``points`` are
(M, 3) float world-mm.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:                                    # cKDTree is the fast path (scipy is a dep)
    from scipy.spatial import cKDTree as _KDTree
except Exception:                       # pragma: no cover - brute-force fallback
    _KDTree = None

#: The roles that start a NEW tree (an explicit ostial trunk). Each major vessel
#: is its OWN root, drawn as a pure segment: LM = ostium→LAD/LCX bifurcation,
#: LAD/LCX = from that bifurcation, RCA = its own. An absent vessel (anomaly) is
#: simply not drawn. "Left system" reporting sums LM+LAD+LCX.
ROOT_ROLES = ("LM", "LAD", "LCX", "RCA")

#: Old role names (when LAD/LCX were labelled by their LM origin) → new names, so
#: pre-existing .corotree.json / .cpr.json still load as the right roots.
ROLE_ALIASES = {"LM-LAD": "LAD", "LM-LCX": "LCX"}


def normalize_role(role):
    """Map a possibly-legacy role name to the current vocabulary."""
    return ROLE_ALIASES.get(role, role)


#: Draw Point groups (user 2026-12-13); "" = なし
SEED_GROUPS = ("LM", "LAD", "LCX", "RCA")     # (+ LM: user 2026-12-18)


def seed_group_of(val) -> str:
    """A saved seed_group value → "LAD" / "LCX" / "RCA" or "" (なし)."""
    return val if val in SEED_GROUPS else ""


def seed_group_common(groups) -> str:
    """The group of a line from its points' groups: the one group when all
    are the same, else "" (なし: mixed, or none)."""
    gs = {seed_group_of(g) for g in groups or []}
    return gs.pop() if len(gs) == 1 else ""


def _pts_list(v):
    """A saved list of points (mm) → [[x, y, z]] or None."""
    if not isinstance(v, list) or not v:
        return None
    try:
        return np.asarray(v, float).reshape(-1, 3).tolist()
    except (TypeError, ValueError):
        return None


@dataclass
class Vessel:
    """One coronary centreline. ``points`` (M,3) world-mm run proximal→distal."""

    vid: str
    name: str
    role: str                           # a ROOT_ROLES value, or "branch"
    points: np.ndarray
    parent: str | None = None           # parent vessel id (None for a root)
    junction: int | None = None         # sample index ON THE PARENT at the branch
    ctrl: np.ndarray | None = None      # clicked control points (for redraw)
    #: the line was auto-traced (Auto on when drawn, or 一括AutoTrace / menu)
    auto_traced: bool = False
    #: FinTrace column: the user marked the trace (Auto or Manual) as finished
    fin_traced: bool = False
    #: 状況 △ (user 2026-12-03, 6.1.0): 一括自動延長 extended the line —
    #: not confirmed (◯) yet, not untouched (×) either; ◯ wins
    auto_ext: bool = False
    #: 除外 / Excl. column: left out of the Territory (no myocardium is
    #: assigned to its own centreline — e.g. RCA #1-3 or an LM without
    #: real side branches; the nearest other vessel takes those voxels)
    excluded: bool = False
    #: Coronary Tree list columns DetailName / FixName (→ file name on rename)
    detail_name: str = ""
    fix_name: str = ""
    #: Draw Point group (user 2026-12-13): "LAD" / "LCX" / "RCA" when every
    #: point the line was grown from was of that group, "" = なし (mixed
    #: groups, or a line not from Draw Point)
    seed_group: str = ""
    #: hand-placed points the auto trace came from (undo of 一括AutoTrace)
    ctrl_manual: np.ndarray | None = None
    #: the connection point ON THE PARENT (3-D, mm) — set when connected
    #: (user 2026-11-27): the drawn direction and the connected proximal /
    #: distal are kept apart. The proximal end is the end at this point, and
    #: the junction index is re-snapped to it whenever the parent's line is
    #: replaced / reversed (an index alone went stale). Not saved: it is
    #: derived again from parent + junction on load.
    anchor: np.ndarray | None = None
    #: Draw(範囲内) "range" / Draw(延長) "extend" (user 2026-11-29); "" = an
    #: older line (側枝抽出 extends it proximally to the tree, as before)
    draw_mode: str = ""
    #: set with Draw(範囲内) / (延長) and saved, 側枝抽出 not run on it yet
    batch_pending: bool = False
    #: 中心点補正 done, a flag per ctrl point (user 2026-12-05); None = none
    recentred: list | None = None
    #: manual points (user 2026-12-15): ctrl points the user moved / marked
    #: 「手動補正」 — never Center-Corrected; their positions (mm)
    manual_pts: list | None = None

    def __post_init__(self):
        self.points = np.asarray(self.points, float).reshape(-1, 3)
        if self.ctrl is not None:
            self.ctrl = np.asarray(self.ctrl, float).reshape(-1, 3)
        if self.ctrl_manual is not None:
            self.ctrl_manual = np.asarray(self.ctrl_manual, float).reshape(-1, 3)
        if self.anchor is not None:
            self.anchor = np.asarray(self.anchor, float).reshape(3)

    @property
    def n(self) -> int:
        return int(len(self.points))


class CoronaryTree:
    """A collection of coronary vessels forming up to three trees."""

    def __init__(self):
        # Insertion order == draw order; a branch may only attach to a vessel
        # already in the dict (parents are always drawn before their children).
        self.vessels: dict[str, Vessel] = {}
        #: ONE FixName for the whole tree (e.g. "@030"): ファイル名更新 names each
        #: line's .cpr.json <vessel name> + FixName.
        self.fix_name: str = ""
        #: Ao 基部点 (user 2026-12-02): world mm of the aortic root, set on
        #: entering CoronaryTreeモード. A trunk's end nearer it is PROXIMAL
        #: (orient_roots), whatever order its points were placed in.
        self.ao_root = None
        #: LADos / LCXos (user 2026-12-14): the ostia set with their
        #: buttons, {"LAD": xyz, "LCX": xyz} — every Auto-Track stops on
        #: them; Draw Point needs both
        self.ostia: dict = {}
        #: Graft block points (user 2026-12-14): no Auto-Track enters
        #: the graft side of an anastomosis there
        self.grafts: list = []
        #: 「No-LM」 chosen (user 2026-12-15): no LM — no LMend asked for
        self.no_lm: bool = False

    def carry_marks(self, old) -> None:
        """The AoRoute点 / ostia / Graft points of *old* (a tree being
        replaced) kept where this one has none."""
        if old is None:
            return
        if self.ao_root is None and getattr(old, "ao_root", None) \
                is not None:
            self.ao_root = old.ao_root
        if not self.ostia and getattr(old, "ostia", None):
            self.ostia = {k: np.asarray(v, float).copy()
                          for k, v in old.ostia.items()}
        if not self.grafts and getattr(old, "grafts", None):
            self.grafts = [np.asarray(p, float).copy() for p in old.grafts]
        if not self.ostia and getattr(old, "no_lm", False):
            self.no_lm = True

    # ------------------------------------------------------- Ao 基部点
    def set_ao_root(self, P) -> list:
        """Set the Ao 基部点 and put every trunk proximal→distal by it.
        Returns the vids reversed."""
        self.ao_root = (None if P is None
                        else np.asarray(P, float).reshape(3).copy())
        return self.orient_roots()

    def _ao_far_first(self, v) -> bool:
        """True when vessel *v*'s LAST point is nearer the Ao 基部点 than its
        first (= it runs distal→proximal)."""
        if self.ao_root is None or v is None or v.n < 2:
            return False
        A = np.asarray(self.ao_root, float)
        d0 = float(np.linalg.norm(np.asarray(v.points[0], float) - A))
        d1 = float(np.linalg.norm(np.asarray(v.points[-1], float) - A))
        return d1 < d0

    def orient_roots(self) -> list:
        """Every trunk (LM / LAD / LCX / RCA) proximal→distal: the end nearer
        the Ao 基部点 first (reversed when needed — its branches' junctions
        follow). No Ao 基部点: nothing changes. Returns the vids reversed."""
        flipped = []
        if self.ao_root is None:
            return flipped
        for vid, v in list(self.vessels.items()):
            if normalize_role(v.role) in ROOT_ROLES and self._ao_far_first(v):
                self.reverse_vessel(vid)
                flipped.append(vid)
        return flipped

    # ------------------------------------------------------------ build
    def add_root(self, vid: str, name: str, role: str, points) -> Vessel:
        """Add an explicit root trunk (LM / LAD / LCX / RCA). First point is the
        ostium (proximal)."""
        role = normalize_role(role)
        if role not in ROOT_ROLES:
            raise ValueError(f"root role must be one of {ROOT_ROLES!r}, got {role!r}")
        if vid in self.vessels:
            raise ValueError(f"duplicate vessel id {vid!r}")
        v = Vessel(vid=vid, name=name, role=role, points=points)
        self.vessels[vid] = v
        return v

    def add_branch(self, vid: str, name: str, points,
                   snap_tol_mm: float = 3.0) -> dict:
        """Attach a branch by snapping its FIRST point to the nearest sample
        among all existing vessels → that vessel becomes the parent and the
        nearest sample index the junction.

        Returns a dict ``{ok, parent, junction, dist_mm, reason}``. When the
        nearest existing sample is farther than ``snap_tol_mm`` the vessel is
        NOT added and ``ok`` is False with ``reason='too-far'`` (so the UI can
        ask the user to drag the start onto a vessel and retry)."""
        pts = np.asarray(points, float).reshape(-1, 3)
        if pts.size == 0:
            return {"ok": False, "reason": "empty"}
        if not self.vessels:
            return {"ok": False, "reason": "no-parent"}
        if vid in self.vessels:
            raise ValueError(f"duplicate vessel id {vid!r}")
        parent, jidx, dist = self._nearest_sample(pts[0])
        if dist > snap_tol_mm:
            return {"ok": False, "reason": "too-far", "dist_mm": float(dist),
                    "parent": parent, "junction": int(jidx)}
        self.vessels[vid] = Vessel(vid=vid, name=name, role="branch",
                                   points=pts, parent=parent, junction=int(jidx))
        self._set_anchor(vid)
        return {"ok": True, "parent": parent, "junction": int(jidx),
                "dist_mm": float(dist)}

    def set_parent(self, vid: str, parent: str, junction: int | None = None):
        """Manually attach a branch to *parent* (fallback for an unconnected
        branch, or to fix a wrong auto-connect). When *junction* is not given it
        uses whichever of the branch's TWO endpoints is nearest the parent as the
        proximal side — reversing the branch (points/ctrl) if that is its last
        point — so the direction comes out proximal→distal regardless of how it
        was drawn. A parent that would make a loop (the branch itself / a
        line hanging on it) is refused: nothing changes, False returned
        (user 2026-12-03: two lines each other's parent vanished from the
        list). True when attached."""
        v = self.vessels[vid]
        p = self.vessels[parent]
        if parent == vid or parent in self.descendants(vid):
            return False
        if junction is None:
            df = np.linalg.norm(p.points - v.points[0], axis=1)
            dl = np.linalg.norm(p.points - v.points[-1], axis=1)
            jf, jl = int(np.argmin(df)), int(np.argmin(dl))
            if dl[jl] < df[jf]:                  # last point is the nearer end
                self.reverse_vessel(vid)
                junction = int(np.argmin(
                    np.linalg.norm(p.points - v.points[0], axis=1)))
            else:
                junction = jf
        v.parent = parent
        v.junction = int(junction)
        v.role = "branch"
        self._set_anchor(vid)
        return True

    def reaches_root(self, vid: str) -> bool:
        """True when *vid*'s parent chain ends at an LM / LAD / LCX / RCA
        (a trunk itself too) — not at a loose line, a loop or a line that is
        gone."""
        seen = set()
        v = self.vessels.get(vid)
        while v is not None and v.vid not in seen:
            seen.add(v.vid)
            if v.role in ROOT_ROLES:
                return True
            if v.parent is None:
                return False
            v = self.vessels.get(v.parent)
        return False

    def repair_parents(self) -> list[str]:
        """Undo a broken connection (user 2026-12-03): a line whose parent is
        gone, a trunk (LM / LAD / LCX / RCA) with a parent, and lines that
        are each other's parent (a loop — none of them reachable from a
        trunk or the 未接続 group, so missing from the list yet drawn) get
        no parent: they come back as 未接続 (their own branches stay on
        them). Returns the vids changed."""
        fixed = []
        for vid, v in self.vessels.items():
            if v.parent is None:
                continue
            if v.role in ROOT_ROLES or v.parent == vid \
                    or v.parent not in self.vessels:
                v.parent = None
                v.junction = None
                self._set_anchor(vid)
                fixed.append(vid)
        for vid in list(self.vessels):
            # walk up from each line; a chain that comes back on itself is a
            # loop → the line where it closes is let go
            path, v = [], self.vessels[vid]
            while v is not None and v.parent is not None:
                if v.vid in path:
                    v.parent = None
                    v.junction = None
                    self._set_anchor(v.vid)
                    fixed.append(v.vid)
                    break
                path.append(v.vid)
                v = self.vessels.get(v.parent)
        return fixed

    # ------------------------------------------- connection anchor (3-D)
    #: an anchor this far (mm) from both ends of its branch is not trusted
    #: (a stale junction index) → derived again from the geometry
    _ANCHOR_TRUST_MM = 6.0

    def _set_anchor(self, vid: str) -> None:
        """Record the connection point on the parent from parent + junction."""
        v = self.vessels.get(vid)
        p = self.vessels.get(v.parent) if (v is not None and v.parent) else None
        if p is None or p.n == 0 or v.junction is None:
            if v is not None:
                v.anchor = None
            return
        j = max(0, min(int(v.junction), p.n - 1))
        v.junction = j
        v.anchor = np.asarray(p.points[j], float).copy()
        v._akey = (v.parent, j)

    def anchor(self, vid: str):
        """The connection point of branch *vid* on its parent (3-D), or None.
        Derived (once) from parent + junction; a junction index that has gone
        stale (its point far from BOTH ends of the branch) is replaced by the
        parent sample nearest the branch's nearer end."""
        v = self.vessels.get(vid)
        p = self.vessels.get(v.parent) if (v is not None and v.parent) else None
        if p is None or p.n == 0 or v.n == 0:
            return None
        if v.anchor is not None and getattr(v, "_akey", None) == (
                v.parent, v.junction):
            return v.anchor
        ends = (np.asarray(v.points[0], float), np.asarray(v.points[-1], float))
        if v.junction is not None and 0 <= int(v.junction) < p.n:
            A = np.asarray(p.points[int(v.junction)], float)
            if min(float(np.linalg.norm(e - A)) for e in ends) \
                    <= self._ANCHOR_TRUST_MM:
                v.anchor = A.copy()
                v._akey = (v.parent, v.junction)
                return v.anchor
        best = None
        for e in ends:
            d = np.linalg.norm(p.points - e, axis=1)
            j = int(np.argmin(d))
            if best is None or d[j] < best[0]:
                best = (float(d[j]), j)
        v.junction = best[1]
        v.anchor = np.asarray(p.points[best[1]], float).copy()
        v._akey = (v.parent, v.junction)
        return v.anchor

    def _resnap_children(self, vid: str, anchors: dict) -> None:
        """After *vid*'s points changed: each direct child's junction = the
        new parent sample nearest its (pre-change) anchor."""
        p = self.vessels.get(vid)
        if p is None or p.n == 0:
            return
        for c, A in anchors.items():
            cv = self.vessels.get(c)
            if cv is None or cv.parent != vid or A is None:
                continue
            j = int(np.argmin(np.linalg.norm(p.points - A, axis=1)))
            cv.junction = j
            cv.anchor = np.asarray(p.points[j], float).copy()
            cv._akey = (cv.parent, j)

    def replace_points(self, vid: str, points, ctrl=None,
                       keep_direction: bool = True) -> bool:
        """Replace vessel *vid*'s line (re-edit / Auto-Track / folder update)
        WITHOUT breaking the tree: the children's junctions follow their
        anchors, and (*keep_direction*) the new line keeps the direction the
        tree had — a re-edit saved in the drawn order (or a Resume from the
        start, which reverses it) no longer flips a connected line. Returns
        True when the new line was reversed to keep the direction."""
        v = self.vessels[vid]
        anchors = {c: self.anchor(c) for c in self.children(vid)}
        self.anchor(vid)                         # its own (on its parent)
        pts = np.asarray(points, float).reshape(-1, 3)
        ct = None if ctrl is None else np.asarray(ctrl, float).reshape(-1, 3)
        flipped = False
        if keep_direction and v.n >= 2 and len(pts) >= 2:
            o0, o1 = v.points[0], v.points[-1]
            same = (np.linalg.norm(pts[0] - o0) + np.linalg.norm(pts[-1] - o1))
            rev = (np.linalg.norm(pts[0] - o1) + np.linalg.norm(pts[-1] - o0))
            if rev < same:
                pts = pts[::-1].copy()
                if ct is not None:
                    ct = ct[::-1].copy()
                flipped = True
        v.points = pts
        if ctrl is not None:
            v.ctrl = ct
        self._resnap_children(vid, anchors)
        return flipped

    def _nearest_sample(self, xyz):
        """(vid, sample_index, dist_mm) of the nearest sample across all vessels."""
        xyz = np.asarray(xyz, float)
        best = (None, -1, np.inf)
        for vid, v in self.vessels.items():
            d = np.linalg.norm(v.points - xyz, axis=1)
            j = int(np.argmin(d))
            if d[j] < best[2]:
                best = (vid, j, float(d[j]))
        return best

    # --------------------------------------------------------- topology
    def roots(self) -> list[str]:
        """The trunk vessels — those whose ROLE is a root (LM/LAD/LCX/RCA).
        (An unconnected branch also has parent None but is NOT a root.)"""
        return [vid for vid, v in self.vessels.items() if v.role in ROOT_ROLES]

    def children(self, vid: str) -> list[str]:
        return [c for c, v in self.vessels.items() if v.parent == vid]

    def unconnected(self) -> list[str]:
        """Branch vessels not yet attached to the tree (parent None)."""
        return [vid for vid, v in self.vessels.items()
                if v.role not in ROOT_ROLES and v.parent is None]

    # --------------------------------------------------- batch build
    def add_vessel(self, vid: str, name: str, role: str, points,
                   ctrl=None) -> Vessel:
        """Add a vessel WITHOUT connecting it (parent stays None). *role* is a
        ROOT_ROLES value (a trunk) or 'branch' (attached later by connect_all).
        Used by the batch .cpr.json load."""
        if vid in self.vessels:
            raise ValueError(f"duplicate vessel id {vid!r}")
        v = Vessel(vid=vid, name=name, role=normalize_role(role),
                   points=points, ctrl=ctrl)
        self.vessels[vid] = v
        return v

    def set_role(self, vid: str, role: str) -> None:
        """Change a vessel's role. Switching to a root role detaches it (a trunk
        has no parent); switching to 'branch' leaves it for connect_all."""
        role = normalize_role(role)
        v = self.vessels[vid]
        v.role = role
        if role in ROOT_ROLES:
            v.parent = None
            v.junction = None

    def reverse_vessel(self, vid: str) -> None:
        """Flip a vessel's proximal↔distal direction (its points and ctrl)."""
        v = self.vessels[vid]
        anchors = {c: self.anchor(c) for c in self.children(vid)}
        self.anchor(vid)
        v.points = v.points[::-1].copy()
        if v.ctrl is not None:
            v.ctrl = v.ctrl[::-1].copy()
        self._resnap_children(vid, anchors)      # their junctions follow

    def _nearest_endpoint_to(self, vid: str, targets):
        """Nearest attachment of vessel *vid*'s TWO endpoints to any vessel in
        *targets* (ids). Returns {parent, junction, dist, end} or None. 'end' is
        which endpoint ('first'/'last') was the nearer (→ the proximal side)."""
        v = self.vessels[vid]
        if v.n < 2:
            return None
        per_end = {}
        for end, xyz in (("first", v.points[0]), ("last", v.points[-1])):
            xyz = np.asarray(xyz, float)
            for pvid in targets:
                if pvid == vid:
                    continue
                p = self.vessels[pvid]
                d = np.linalg.norm(p.points - xyz, axis=1)
                j = int(np.argmin(d))
                b = per_end.get(end)
                if b is None or d[j] < b["dist"]:
                    per_end[end] = {"parent": pvid, "junction": j,
                                    "dist": float(d[j]), "end": end}
        f, l_ = per_end.get("first"), per_end.get("last")
        if f is None or l_ is None:
            return f or l_
        # Both ends near the tree: a line is drawn FROM its parent (user
        # 2026-11-27, proximal → distal), so the drawing start wins unless
        # the other end is clearly (> 1.5 mm) closer.
        if f["dist"] <= l_["dist"] + self._START_PREF_MM:
            return f
        return l_

    #: connect: the drawing start is preferred unless the other end is
    #: this much (mm) nearer the tree
    _START_PREF_MM = 1.5

    def connect_all(self, snap_tol_mm: float = 3.0) -> dict:
        """Grow the tree by proximity: roots anchor it; each unconnected branch
        attaches by whichever of its TWO endpoints is nearest a CONNECTED vessel
        (within *snap_tol_mm*), reversing the branch so proximal = first. Repeats
        until no more attach (so multi-level D9→D9a resolves). Prior connections
        are kept, so it can be called again after loading more vessels. Returns
        {connected:[vid…] newly attached, unconnected:[vid…] still loose}.
        Only a line whose chain reaches a trunk counts as connected (user
        2026-12-03: a branch hung on a LOOSE line is not — the loose line
        was attached to its own branch, a loop), and never a line below
        the one attached."""
        self.repair_parents()
        connected = set(self.roots())
        for vid, v in self.vessels.items():
            if v.role not in ROOT_ROLES and v.parent is not None \
                    and self.reaches_root(vid):
                connected.add(vid)                 # keep prior connections
        pending = self.unconnected()
        newly, changed = [], True
        while changed and pending:
            changed = False
            for vid in list(pending):
                best = self._nearest_endpoint_to(
                    vid, connected - set(self.descendants(vid)) - {vid})
                if best is not None and best["dist"] <= snap_tol_mm:
                    # on a BRANCH's proximal end (its own junction): a
                    # sibling — on that branch's parent at the same point
                    # (user 2026-12-12: the two parts of a 端側 cut each
                    # end to end on the line that touched them)
                    pv = self.vessels[best["parent"]]
                    if (pv.role not in ROOT_ROLES and pv.parent is not None
                            and pv.junction is not None
                            and pv.parent in connected
                            and abs(int(best["junction"])
                                    - self.proximal_idx(best["parent"])) <= 1):
                        best = dict(best, parent=pv.parent,
                                    junction=int(pv.junction))
                    if best["end"] == "last":       # near end is distal → flip
                        self.reverse_vessel(vid)
                    v = self.vessels[vid]
                    v.parent = best["parent"]
                    v.junction = int(best["junction"])
                    self._set_anchor(vid)
                    connected.add(vid)
                    connected.update(self.descendants(vid))   # now on the tree
                    pending.remove(vid)
                    newly.append(vid)
                    changed = True
        return {"connected": newly, "unconnected": list(pending)}

    def end_side_hit(self, tol_mm: float = 5.0, skip=()):
        """端側 (user 2026-12-12): a line's END within *tol_mm* of the MIDDLE
        of an UNATTACHED line (a branch with no parent) — at least *tol_mm*
        along it from both its ends, and neither of its ends within *tol_mm*
        of that end (that is an ordinary end-to-end). The closest one →
        (that line's id, its sample index) — to be cut there so the three
        ends meet; None. *skip*: lines left out (a cut refused)."""
        ends = [(vid, np.asarray(p, float)) for vid, v in self.vessels.items()
                if v.n >= 2 for p in (v.points[0], v.points[-1])]
        best = None
        for yid, y in self.vessels.items():
            if (yid in skip or y.role in ROOT_ROLES or y.parent is not None
                    or y.n < 4):
                continue
            P = np.asarray(y.points, float)
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0),
                                                      axis=1))]
            for xid, E in ends:
                if xid == yid or self.vessels[xid].parent == yid:
                    continue
                if min(np.linalg.norm(E - P[0]),
                       np.linalg.norm(E - P[-1])) <= tol_mm:
                    continue
                d = np.linalg.norm(P - E, axis=1)
                j = int(np.argmin(d))
                if (d[j] > tol_mm or arc[j] < tol_mm
                        or arc[-1] - arc[j] < tol_mm or not 1 <= j <= y.n - 2):
                    continue
                if best is None or d[j] < best[0]:
                    best = (float(d[j]), yid, j)
        return None if best is None else (best[1], best[2])

    def descendants(self, vid: str) -> list[str]:
        """All vessels downstream of ``vid`` (its whole sub-tree, exclusive)."""
        out, stack, seen = [], list(self.children(vid)), {vid}
        while stack:
            c = stack.pop()
            if c in seen:                  # a loop (never valid) → stop
                continue
            seen.add(c)
            out.append(c)
            stack.extend(self.children(c))
        return out

    def ancestors(self, vid: str) -> list[str]:
        """Parent, grand-parent, … of ``vid`` (loop-safe)."""
        out, seen = [], {vid}
        v = self.vessels.get(vid)
        while v is not None and v.parent is not None \
                and v.parent not in seen:
            seen.add(v.parent)
            out.append(v.parent)
            v = self.vessels.get(v.parent)
        return out

    # ------------------------------------------------------- assignment
    def _stack(self):
        """Concatenate every vessel's samples into one point cloud for the
        KD-tree. Returns (pts (P,3), owner_code (P,) int, owner_idx (P,) int,
        code_to_vid list) where owner_code indexes code_to_vid."""
        pts, code, idx, code_to_vid = [], [], [], []
        kept = [(vid, v) for vid, v in self.vessels.items()
                if not getattr(v, "excluded", False)]
        # A line that does not reach a trunk (LM / LAD / LCX / RCA — 未接続,
        # or hung on one) has no system: the myocardium nearest it was left
        # uncoloured — holes in the LV (user 2026-12-11, Draw Point lines
        # not all connected yet) — and counted in no root. Left out like
        # 除外: the nearest connected line takes those voxels. (Kept when no
        # line reaches a trunk — nothing would be assigned then.)
        if any(self.reaches_root(vid) for vid, _v in kept):
            kept = [(vid, v) for vid, v in kept if self.reaches_root(vid)]
        for c, (vid, v) in enumerate(kept):
            pts.append(v.points)
            code.append(np.full(v.n, c, int))
            idx.append(np.arange(v.n))
            code_to_vid.append(vid)
        if not pts:
            return (np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, int), [])
        return (np.vstack(pts), np.concatenate(code),
                np.concatenate(idx), code_to_vid)

    def assign(self, voxel_xyz, max_dist_mm: float | None = None) -> dict:
        """Nearest-centreline assignment for a voxel cloud.

        ``voxel_xyz`` is (V,3) world-mm. Returns a dict with:
          - ``code`` (V,) int — vessel code (index into ``code_to_vid``), or -1
            when unassigned (no vessels, or farther than ``max_dist_mm``).
          - ``idx``  (V,) int — nearest sample index on that vessel (-1 if none).
          - ``dist`` (V,) float — distance in mm.
          - ``code_to_vid`` list — code → vessel id.
        """
        V = np.asarray(voxel_xyz, float).reshape(-1, 3)
        P, owner_code, owner_idx, code_to_vid = self._stack()
        if len(P) == 0 or len(V) == 0:
            return {"code": np.full(len(V), -1, int),
                    "idx": np.full(len(V), -1, int),
                    "dist": np.full(len(V), np.inf),
                    "code_to_vid": code_to_vid}
        if _KDTree is not None:
            kd = _KDTree(P)
            try:                         # every core (user 2026-12-03: Calc
                dist, nn = kd.query(V, k=1, workers=-1)   # slow to show)
            except TypeError:            # an old SciPy without workers
                dist, nn = kd.query(V, k=1)
        else:                            # pragma: no cover - fallback
            d2 = ((V[:, None, :] - P[None, :, :]) ** 2).sum(-1)
            nn = d2.argmin(1)
            dist = np.sqrt(d2[np.arange(len(V)), nn])
        code = owner_code[nn].copy()
        idx = owner_idx[nn].copy()
        dist = np.asarray(dist, float)
        if max_dist_mm is not None:
            far = dist > max_dist_mm
            code[far] = -1
            idx[far] = -1
        return {"code": code, "idx": idx, "dist": dist,
                "code_to_vid": code_to_vid}

    # -------------------------------------------------- distal territory
    def runs_reversed(self, vid: str) -> bool:
        """True when a 「枝」 line's samples run DISTAL→PROXIMAL (user
        2026-11-25: a branch drawn / batch-traced from its distal end toward
        the tree is stored that way, so its territory came out on the wrong
        side of the target). LM / LAD / LCX / RCA always run proximal→distal.
        A branch on a parent: its proximal end is the end at the junction
        point on the parent; an unattached branch: reversed (drawn from the
        distal end)."""
        v = self.vessels.get(vid)
        if v is None or v.n < 2:
            return False
        if normalize_role(v.role) in ROOT_ROLES:
            # a trunk: the end nearer the Ao 基部点 is proximal (user
            # 2026-12-02: an RCA stored distal→proximal); none set → as stored
            return self._ao_far_first(v)
        p = self.vessels.get(v.parent) if v.parent else None
        if p is None or p.n < 1:
            if self.ao_root is not None:
                return self._ao_far_first(v)     # unattached: by the Ao point
            return True
        J = self.anchor(vid)                     # the connection point (3-D)
        if J is None:
            return False
        d0 = float(np.linalg.norm(np.asarray(v.points[0], float) - J))
        d1 = float(np.linalg.norm(np.asarray(v.points[-1], float) - J))
        return d1 < d0

    def proximal_idx(self, vid: str) -> int:
        """The sample index of a vessel's PROXIMAL end (its whole territory
        starts here): 0, or the last index for a reversed 「枝」."""
        v = self.vessels.get(vid)
        if v is None:
            return 0
        return v.n - 1 if self.runs_reversed(vid) else 0

    def distal_set(self, vid: str, idx: int) -> tuple[str, int, set[str]]:
        """For a chosen point (vessel ``vid``, sample ``idx``) return
        ``(vid, start_idx, full)``: on ``vid`` samples ≥ ``start_idx`` are
        distal, and every vessel id in ``full`` is entirely distal (a downstream
        sub-branch). A voxel is in the territory iff its assigned sample is on
        ``vid`` at index ≥ start_idx, or on a vessel in ``full``."""
        start = int(idx)
        rev = self.runs_reversed(vid)         # 「枝」 stored distal→proximal
        # A child is fully distal iff it branches off THIS vessel at or after the
        # chosen point (before it in index for a reversed 「枝」); every vessel
        # below such a child is fully distal too.
        full: set[str] = set()
        queue = [c for c in self.children(vid)
                 if self.vessels[c].junction is not None
                 and (self.vessels[c].junction <= start if rev
                      else self.vessels[c].junction >= start)]
        while queue:
            f = queue.pop()
            if f in full:
                continue
            full.add(f)
            queue.extend(self.children(f))     # descendants of a distal vessel
        return vid, start, full

    def territory_mask(self, assign_result: dict, vid: str, idx: int) -> np.ndarray:
        """Boolean array (V,) over the assigned voxels: True where the voxel's
        assigned centreline sample is distal to the chosen (vid, idx)."""
        code = assign_result["code"]
        a_idx = assign_result["idx"]
        code_to_vid = assign_result["code_to_vid"]
        vid_to_code = {v: c for c, v in enumerate(code_to_vid)}
        _, start, full = self.distal_set(vid, idx)
        out = np.zeros(len(code), bool)
        # chosen vessel, distal portion
        if vid in vid_to_code:
            cc = vid_to_code[vid]
            side = (a_idx <= start) if self.runs_reversed(vid) \
                else (a_idx >= start)
            out |= (code == cc) & side
        # fully-distal downstream sub-branches
        full_codes = [vid_to_code[v] for v in full if v in vid_to_code]
        if full_codes:
            out |= np.isin(code, full_codes)
        return out

    # ----------------------------------------------------- (de)serialise
    def to_json(self, series: dict | None = None,
                snap_tol_mm: float = 3.0) -> dict:
        """Serialise the whole tree to a plain dict for a ``.corotree.json``
        file. Sampled ``points`` are stored (self-contained → territory loads
        without re-sampling); ``ctrl`` is kept too when present, for redraw.
        Vessel order is preserved (parents before children)."""
        vessels = []
        for vid, v in self.vessels.items():
            d = {"vid": vid, "name": v.name, "role": v.role,
                 "parent": v.parent, "junction": v.junction,
                 "points": np.asarray(v.points, float).round(4).tolist()}
            if v.ctrl is not None:
                d["ctrl"] = np.asarray(v.ctrl, float).round(4).tolist()
            if v.auto_traced:
                d["auto_traced"] = True
            if v.fin_traced:
                d["fin_traced"] = True
            if v.auto_ext:
                d["auto_ext"] = True
            if v.excluded:
                d["territory_excluded"] = True
            if v.detail_name:
                d["detail_name"] = v.detail_name
            if v.fix_name:
                d["fix_name"] = v.fix_name
            if v.seed_group:
                d["seed_group"] = v.seed_group
            if v.ctrl_manual is not None:
                d["ctrl_manual"] = np.asarray(v.ctrl_manual, float).round(4).tolist()
            if v.draw_mode:
                d["draw_mode"] = v.draw_mode
            if v.batch_pending:
                d["batch_pending"] = True
            if v.recentred and v.ctrl is not None \
                    and len(v.recentred) == len(v.ctrl):
                d["recentred"] = [bool(x) for x in v.recentred]
            if v.manual_pts:
                d["manual_pts"] = np.asarray(v.manual_pts, float).round(
                    4).tolist()
            vessels.append(d)
        out = {"format": "MDV-CoroTree", "version": 1,
               "type": "coronary-tree", "snap_tol_mm": float(snap_tol_mm),
               "vessels": vessels}
        if self.fix_name:
            out["fix_name"] = self.fix_name
        if self.ao_root is not None:
            out["ao_root"] = np.asarray(self.ao_root, float).round(4).tolist()
        if self.ostia:
            out["ostia"] = {k: np.asarray(v, float).round(4).tolist()
                            for k, v in self.ostia.items()}
        if self.no_lm and "LM" not in (self.ostia or {}):
            out["no_lm"] = True
        if self.grafts:
            out["graft_blocks"] = [np.asarray(p, float).round(4).tolist()
                                   for p in self.grafts]
        if series is not None:
            out["series"] = series
        return out

    @classmethod
    def from_json(cls, data: dict) -> "CoronaryTree":
        """Rebuild a tree from a ``.corotree.json`` dict (order preserved)."""
        tree = cls()
        for d in (data or {}).get("vessels", []):
            pts = d.get("points")
            if pts is None:                         # tolerate ctrl-only files
                pts = d.get("ctrl", [])
            tree.vessels[d["vid"]] = Vessel(
                vid=d["vid"], name=d.get("name", ""),
                role=normalize_role(d.get("role", "branch")),
                points=np.asarray(pts, float),
                parent=d.get("parent"),
                junction=(None if d.get("junction") is None
                          else int(d["junction"])),
                ctrl=(np.asarray(d["ctrl"], float) if d.get("ctrl") is not None
                      else None),
                auto_traced=bool(d.get("auto_traced", False)),
                fin_traced=bool(d.get("fin_traced", False)),
                auto_ext=bool(d.get("auto_ext", False)),
                excluded=bool(d.get("territory_excluded", False)),
                detail_name=str(d.get("detail_name", "") or ""),
                fix_name=str(d.get("fix_name", "") or ""),
                seed_group=seed_group_of(d.get("seed_group")),
                ctrl_manual=(np.asarray(d["ctrl_manual"], float)
                             if d.get("ctrl_manual") else None),
                draw_mode=(d.get("draw_mode")
                           if d.get("draw_mode") in ("range", "extend")
                           else ""),
                batch_pending=bool(d.get("batch_pending", False)),
                recentred=([bool(x) for x in d["recentred"]]
                           if isinstance(d.get("recentred"), list) else None),
                manual_pts=_pts_list(d.get("manual_pts")))
        # The tree's FixName; an older file kept it per vessel → the first one.
        fx = (data or {}).get("fix_name")
        if not (isinstance(fx, str) and fx.strip()):
            fx = next((v.fix_name for v in tree.vessels.values()
                       if v.fix_name), "")
        tree.fix_name = (fx or "").strip()
        ao = (data or {}).get("ao_root")
        if isinstance(ao, (list, tuple)) and len(ao) == 3:
            try:
                tree.ao_root = np.asarray(ao, float).reshape(3)
            except (TypeError, ValueError):
                tree.ao_root = None
        os_ = (data or {}).get("ostia")
        if isinstance(os_, dict):
            for k, v in os_.items():
                try:
                    tree.ostia[str(k)] = np.asarray(v, float).reshape(3)
                except (TypeError, ValueError):
                    pass
            # LADos / LCXos (12-14) → one LMend at their middle (12-15)
            from multi_dicomviewer.core.coronary_landmark_files import (
                normalize_ostia)
            tree.ostia = normalize_ostia(tree.ostia)
        tree.no_lm = bool((data or {}).get("no_lm")) \
            and "LM" not in tree.ostia
        for p in (data or {}).get("graft_blocks") or []:
            try:
                tree.grafts.append(np.asarray(p, float).reshape(3))
            except (TypeError, ValueError):
                pass
        tree.repair_parents()                    # a saved loop / lost parent
        return tree


# -------------------------------------------------------- mask <-> world
def voxel_centers_from_mask(mask_zyx, bbox, spacing_xyz):
    """Voxel-centre world-mm coords of every True voxel in a sub-volume mask.

    ``mask_zyx`` is a bool array indexed [z,y,x]; ``bbox`` = (z0,z1,y0,y1,x0,x1)
    is its offset into the full volume; ``spacing_xyz`` = (sx,sy,sz) mm. Returns
    ``(centers (V,3) world-mm, zyx (V,3) int)`` where zyx are FULL-volume indices
    — so a computed territory boolean can be scattered straight back into the
    volume grid. World convention: world = voxel_index · spacing (origin 0)."""
    mask = np.asarray(mask_zyx, bool)
    z0, _z1, y0, _y1, x0, _x1 = bbox
    sx, sy, sz = spacing_xyz
    zl, yl, xl = np.nonzero(mask)
    z = zl + z0
    y = yl + y0
    x = xl + x0
    centers = np.stack([x * sx, y * sy, z * sz], axis=1).astype(float)
    zyx = np.stack([z, y, x], axis=1).astype(int)
    return centers, zyx


def myocardium_voxels(lvf):
    """LV compact-layer (Epi minus Endo) voxels of an LVFunction-like object →
    ``(centers (V,3) world-mm, local_zyx (V,3) int, shape, voxel_ml)``.

    Duck-typed on ``lvf.epi`` / ``lvf.endo`` (bool [z,y,x] on a common grid),
    ``lvf.spacing_zyx`` = (sz,sy,sx) and ``lvf.origin`` = world (x,y,z) of local
    index 0 — exactly the fields ``core.lv_function.LVFunction`` exposes. World
    coords use the SAME convention as the centrelines (world = origin +
    index·spacing), so an LV mask and the coronary tree line up without any
    affine. ``local_zyx`` indexes the mask grid, so a territory can be scattered
    straight back onto it."""
    myo = np.asarray(lvf.epi, bool) & ~np.asarray(lvf.endo, bool)
    sz, sy, sx = (float(s) for s in lvf.spacing_zyx)
    origin = getattr(lvf, "origin", None)
    ox, oy, oz = (0.0, 0.0, 0.0) if origin is None else (
        float(origin[0]), float(origin[1]), float(origin[2]))
    zl, yl, xl = np.nonzero(myo)
    centers = np.stack([ox + xl * sx, oy + yl * sy, oz + zl * sz],
                       axis=1).astype(float)
    local_zyx = np.stack([zl, yl, xl], axis=1).astype(int)
    return centers, local_zyx, myo.shape, (sz * sy * sx) / 1000.0


def tree_from_specs(specs, snap_tol_mm: float = 3.0):
    """Build a CoronaryTree from an ORDERED list of vessel specs (draw order,
    parents before children). Each spec is a dict with ``vid``, ``name``,
    ``role`` (a ROOT_ROLES value → root, else a branch) and ``points`` (M,3
    world-mm, proximal→distal). Returns ``(tree, results)`` where results[i] is
    None for a root or the add_branch() dict for a branch (so the caller can see
    which branches failed the snap)."""
    tree = CoronaryTree()
    results = []
    for s in specs:
        if normalize_role(s.get("role")) in ROOT_ROLES:
            tree.add_root(s["vid"], s["name"], s["role"], s["points"])
            results.append(None)
        else:
            results.append(tree.add_branch(
                s["vid"], s["name"], s["points"], snap_tol_mm=snap_tol_mm))
    return tree, results


class TerritoryEngine:
    """Ties the coronary tree to an LV compact-layer myocardium and answers
    "territory distal to a point" as a voxel mask + volume. The heavy step (the
    nearest-centreline assignment of every myocardial voxel) runs ONCE in the
    constructor; each territory query is then a cheap tree walk + boolean."""

    def __init__(self, tree: CoronaryTree, lvf, max_dist_mm: float | None = None):
        self.tree = tree
        (self.centers, self.local_zyx,
         self.shape, self.voxel_ml) = myocardium_voxels(lvf)
        self.assignment = tree.assign(self.centers, max_dist_mm=max_dist_mm)

    @property
    def myocardium_ml(self) -> float:
        return float(len(self.centers)) * self.voxel_ml

    def territory(self, vid: str, idx: int):
        """(mask_v (V,) bool over the myocardial voxels, volume_ml) distal to the
        chosen coronary point."""
        mask_v = self.tree.territory_mask(self.assignment, vid, idx)
        return mask_v, float(int(mask_v.sum())) * self.voxel_ml

    def territory_grid(self, vid: str, idx: int) -> np.ndarray:
        """The territory scattered back onto the myocardium [z,y,x] mask grid."""
        mask_v, _ = self.territory(vid, idx)
        grid = np.zeros(self.shape, bool)
        sel = self.local_zyx[mask_v]
        grid[sel[:, 0], sel[:, 1], sel[:, 2]] = True
        return grid

    def assigned_grid(self):
        """The full per-vessel assignment as an int-label [z,y,x] grid for a
        multi-colour overlay: 0 = unassigned, otherwise vessel code + 1. Returns
        ``(grid, code_to_vid)``."""
        grid = np.zeros(self.shape, np.int32)
        code = self.assignment["code"]
        keep = code >= 0
        sel = self.local_zyx[keep]
        grid[sel[:, 0], sel[:, 1], sel[:, 2]] = code[keep] + 1
        return grid, self.assignment["code_to_vid"]


# ---------------------------------------------------------- text report
#: Roots that make up the LEFT coronary system (summed for LM-lesion reporting).
_LEFT_ROLES = ("LM", "LAD", "LCX")


def short_vessel_name(name: str) -> str:
    """A readable vessel label from a long CPR filename stem, e.g.
    'PATIENT;20260629_Se006@LM-LAD@202609231139' → 'LM-LAD'."""
    import re
    toks = str(name).split("@")
    if len(toks) < 2:
        return name
    keep = [x for x in toks[1:] if not re.fullmatch(r"[0-9;]+", x)]
    return "@".join(keep) if keep else toks[1]


def format_territory_report(tree: CoronaryTree, lvf,
                            max_dist_mm: float | None = None):
    """Human-readable CT Territory report as a list of text lines — the SAME
    output for the headless tool (tools/territory_report.py) and the Tools ▸
    Territory panel. Pure (no Qt). Returns ``(lines, engine)`` so a caller can
    reuse the engine (e.g. for an overlay) without recomputing."""
    eng = TerritoryEngine(tree, lvf, max_dist_mm=max_dist_mm)
    total = eng.myocardium_ml
    myo_only = lvf.myocardial_volume_ml()

    def pct(ml):
        return f"{100.0 * ml / total:5.1f}%" if total > 0 else "  n/a"

    L = [f"Myocardium (Epi & ~Endo) : {myo_only:8.1f} mL",
         f"  assigned voxels total  : {total:8.1f} mL"]
    if max_dist_mm is not None:
        L.append(f"  assignment cap         : {max_dist_mm:g} mm")
    L.append("")
    roots = tree.roots()
    by_role: dict = {}
    L.append("Per-root territory (whole subtree, from ostium):")
    for vid in roots:
        v = tree.vessels[vid]
        _mask, ml = eng.territory(vid, tree.proximal_idx(vid))
        by_role[v.role] = by_role.get(v.role, 0.0) + ml
        L.append(f"  {v.role:<4} {short_vessel_name(v.name):<16} : "
                 f"{ml:8.1f} mL  {pct(ml)}")
    if not roots:
        L.append("  (no roots set — assign LM/LAD/LCX/RCA roles first)")
    excl = [short_vessel_name(v.name) for v in tree.vessels.values()
            if getattr(v, "excluded", False)]
    if excl:
        L.append(f"  excluded (Excl.)        : {', '.join(excl)}")
    c2v0 = set(eng.assignment["code_to_vid"])
    loose = [short_vessel_name(v.name) for vid, v in tree.vessels.items()
             if vid not in c2v0 and not getattr(v, "excluded", False)]
    if loose and c2v0:
        L.append(f"  not on a trunk (left out): {', '.join(loose)}")
    left = sum(by_role.get(r, 0.0) for r in _LEFT_ROLES)
    if left > 0:
        present = [r for r in _LEFT_ROLES if by_role.get(r)]
        L.append("")
        L.append(f"Left system ({'+'.join(present)}) : {left:8.1f} mL  "
                 f"{pct(left)}")
    code = eng.assignment["code"]
    unassigned_ml = float(int((code < 0).sum())) * eng.voxel_ml
    if unassigned_ml > 0:
        L.append("")
        L.append(f"Unassigned (beyond cap)  : {unassigned_ml:8.1f} mL  "
                 f"{pct(unassigned_ml)}")
    L.append("")
    L.append("Per-vessel own share (nearest voxels), largest first:")
    c2v = eng.assignment["code_to_vid"]
    uniq, cnt = np.unique(code[code >= 0], return_counts=True)
    for u, c in sorted(zip(uniq, cnt), key=lambda x: -x[1]):
        vid = c2v[int(u)]
        ml = float(c) * eng.voxel_ml
        L.append(f"  {short_vessel_name(tree.vessels[vid].name):<18} : "
                 f"{ml:8.1f} mL  {pct(ml)}")
    return L, eng
