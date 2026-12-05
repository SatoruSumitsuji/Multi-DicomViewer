"""Mac (pygfx) VR coronary tubes — lit 3-D tubes drawn offscreen and laid
over the VR pane by the overlay (Plan A, user 2026-12-05).

The Mac VR shows two images: the GPU MIP while rotating (perspective
camera) and the CPU DVR stop-frame when still (parallel projection, an
opaque QImage on top of the GPU canvas). A tube living in the GPU scene
would be covered by the stop-frame, so the tubes get their own small
offscreen scene, rendered with whichever camera matches the image on
screen, and the overlay draws the result (RGBA, transparent around the
tubes) on top — the same tubes in both states.

Front / back: an invisible OCCLUDER (the heart crop's surface, inset a few
mm so a vessel running on the epicardium stays in front of it) writes only
depth, so the far-side tree is hidden by the depth test, per pixel.

Look = the Windows tubes (ct_viewer._vr_coro_material): lit Phong with a
white highlight, 16 sides, round caps, real lumen radii, a soft dark halo
(inverted hull: a slightly larger tube, back faces only).
"""
from __future__ import annotations

import numpy as np

import pygfx as gfx
from rendercanvas.offscreen import RenderCanvas

from multi_dicomviewer.core import vr_tube

#: occluder inset (mm): the heart surface is pulled in by this much so a
#: centreline a few mm inside the epicardium still draws (Windows lifts the
#: tubes 7 mm toward the camera for the same reason)
OCC_INSET_MM = 7.0
#: occluder grid (mm) — it is never seen, so coarse is fine and fast
OCC_GRID_MM = 2.0

#: Phong look — tuned side by side against the Windows VTK tubes
AMBIENT = 0.8
LIGHT = 2.6
SHININESS = 45.0
SPECULAR = (0.4, 0.4, 0.4)

#: VR 左室 surface (Windows _vr_terr_material, sample C: matte) — tuned side
#: by side against the VTK surface; user 2026-12-05 sample D: a bit brighter,
#: a soft broad highlight like the Windows one
SURF_SHININESS = 11.0
SURF_SPECULAR = (0.42, 0.42, 0.42)
#: the surface has its OWN lights (a separate scene drawn first, sharing the
#: depth buffer): Windows' ambient 0.26 / diffuse 0.80 is far less ambient
#: than the tubes' — fitted to the VTK render (tools sample, mean |Δ|)
SURF_GAIN = 1.0
SURF_AMBIENT = 0.06
SURF_LIGHT = 3.4
#: with the surface on, the tubes float this far toward the camera so a
#: centreline a few mm inside the epicardium is not buried (Windows:
#: _VR_CORO_LIFT_MM); the far-side tree stays behind the heart
LIFT_MM = 7.0


def occluder_mesh(mask, dims, inset_mm: float = OCC_INSET_MM,
                  grid_mm: float = OCC_GRID_MM):
    """(positions, indices) of the inset heart surface of bool *mask*
    [z, y, x] with voxel size *dims* (sx, sy, sz) mm, in the unpadded
    voxel×spacing world frame; None if there is nothing to occlude."""
    if mask is None:
        return None
    m = np.asarray(mask, bool)
    if not m.any():
        return None
    try:
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        from skimage.measure import marching_cubes
    except Exception:                                    # noqa: BLE001
        return None
    sx, sy, sz = (float(d) for d in dims)
    zz, yy, xx = np.where(m)
    pad = 2
    z0, z1 = max(0, zz.min() - pad), min(m.shape[0], zz.max() + pad + 1)
    y0, y1 = max(0, yy.min() - pad), min(m.shape[1], yy.max() + pad + 1)
    x0, x1 = max(0, xx.min() - pad), min(m.shape[2], xx.max() + pad + 1)
    st = [max(1, int(round(grid_mm / s))) for s in (sz, sy, sx)]
    sub = m[z0:z1:st[0], y0:y1:st[1], x0:x1:st[2]]
    sp = (sz * st[0], sy * st[1], sx * st[2])
    sub = np.pad(sub, 1)
    inside = distance_transform_edt(sub, sampling=sp) > inset_mm
    if not inside.any():
        return None
    f = gaussian_filter(inside.astype(np.float32), 1.0)
    try:
        verts, faces, _n, _v = marching_cubes(f, 0.5, spacing=sp)
    except Exception:                                    # noqa: BLE001
        return None
    # (z, y, x) mm in the padded sub-grid → world (x, y, z)
    verts = verts - np.array(sp)                          # undo the pad
    world = np.column_stack([verts[:, 2] + x0 * sx,
                             verts[:, 1] + y0 * sy,
                             verts[:, 0] + z0 * sz])
    return (np.ascontiguousarray(world, np.float32),
            np.ascontiguousarray(faces, np.uint32))


def build_tubes(vessels, radius_of):
    """Merged tube + halo geometry for *vessels* — dicts with "points"
    (N, 3 mm), "rgb" (0-255 ×3) and "radius" (float mm fallback).
    *radius_of(path)* gives per-point lumen radii or None. Returns
    (tube, halo) — each (positions, normals, colours, indices) or None."""
    tp, tn, tc, ti = [], [], [], []
    hp, hn, hi = [], [], []
    halo_w = vessels[0].get("halo", 0.35) if vessels else 0.35
    nt = nh = 0
    for ves in vessels:
        path = vr_tube.smooth_path(ves["points"])
        if len(path) < 2:
            continue
        rp = radius_of(path) if radius_of is not None else None
        if rp is None:
            rp = np.full(len(path), float(ves["radius"]))
        rp = np.asarray(rp, float)
        m = vr_tube.tube_mesh(path, rp)
        if m is None:
            continue
        pos, nor, idx = m
        # vertex colours are linear in pygfx: sRGB → linear, or they wash out
        rgb = (np.asarray(ves["rgb"], np.float32)[:3] / 255.0) ** 2.2
        tp.append(pos)
        tn.append(nor)
        tc.append(np.tile(np.append(rgb, 1.0), (len(pos), 1)))
        ti.append(idx + nt)
        nt += len(pos)
        h = vr_tube.tube_mesh(path, rp + halo_w)
        if h is not None:
            hp.append(h[0])
            hn.append(h[1])
            hi.append(h[2] + nh)
            nh += len(h[0])
    tube = halo = None
    if tp:
        tube = (np.vstack(tp), np.vstack(tn),
                np.ascontiguousarray(np.vstack(tc), np.float32),
                np.vstack(ti).astype(np.uint32))
    if hp:
        halo = (np.vstack(hp), np.vstack(hn), None,
                np.vstack(hi).astype(np.uint32))
    return tube, halo


class VrCoroRenderer:
    """Offscreen pygfx scene: occluder (depth only) + halo + lit tubes."""

    def __init__(self):
        self.canvas = RenderCanvas(size=(64, 64), pixel_ratio=1)
        self.renderer = gfx.WgpuRenderer(self.canvas)
        self.scene = gfx.Scene()
        self.group = gfx.Group()                 # mirrored for Flip-H / V
        self.scene.add(self.group)
        self.tgroup = gfx.Group()                # tubes: mirror + lift
        self.scene.add(self.tgroup)
        self.surf = None
        self._surf_key = None
        self._mirror_m = np.eye(4)
        # the 左室 surface: its own scene + lights, rendered before the tubes
        self.sscene = gfx.Scene()
        self.sgroup = gfx.Group()
        self.sscene.add(self.sgroup)
        self.s_amb = gfx.AmbientLight(intensity=SURF_AMBIENT)
        self.sscene.add(self.s_amb)
        self.s_light = gfx.DirectionalLight(intensity=SURF_LIGHT)
        self.sscene.add(self.s_light)
        self.s_light_target = gfx.WorldObject()
        self.sscene.add(self.s_light_target)
        self.s_light.target = self.s_light_target
        self.scene.add(gfx.AmbientLight(intensity=AMBIENT))
        self.light = gfx.DirectionalLight(intensity=LIGHT)
        self.scene.add(self.light)
        self.light_target = gfx.WorldObject()
        self.scene.add(self.light_target)
        self.light.target = self.light_target
        self.tube = self.halo = self.occ = None
        self.ortho = gfx.OrthographicCamera(maintain_aspect=False)
        self._occ_key = None
        self._tube_key = None
        self._mirror = 0

    # ---- content ---------------------------------------------------------
    def set_occluder(self, mask, dims) -> None:
        key = (id(mask), tuple(float(d) for d in dims))
        if key == self._occ_key:
            return
        self._occ_key = key
        if self.occ is not None:
            self.group.remove(self.occ)
            self.occ = None
        mm = occluder_mesh(mask, dims) if mask is not None else None
        if mm is None:
            return
        pos, idx = mm
        mat = gfx.MeshBasicMaterial(color=(0, 0, 0, 0), alpha_mode="blend",
                                    depth_write=True, side="both")
        mat.render_queue = 1000                  # before the tubes
        self.occ = gfx.Mesh(gfx.Geometry(positions=pos, indices=idx), mat)
        self.occ.visible = self.surf is None
        self.group.add(self.occ)

    def set_tubes(self, key, tube, halo, halo_rgba) -> None:
        """*key*: anything hashable — unchanged → nothing rebuilt."""
        full_key = (key, tuple(halo_rgba))
        if full_key == self._tube_key:
            return
        self._tube_key = full_key
        for node in (self.tube, self.halo):
            if node is not None:
                self.tgroup.remove(node)
        self.tube = self.halo = None
        if halo is not None and halo_rgba[3] > 0:
            pos, nor, _c, idx = halo
            mat = gfx.MeshBasicMaterial(
                color=tuple(halo_rgba), alpha_mode="blend", side="back")
            mat.render_queue = 2500
            self.halo = gfx.Mesh(
                gfx.Geometry(positions=pos, normals=nor, indices=idx), mat)
            self.tgroup.add(self.halo)
        if tube is not None:
            pos, nor, col, idx = tube
            mat = gfx.MeshPhongMaterial(
                color_mode="vertex", shininess=SHININESS,
                specular=SPECULAR, side="front")
            mat.render_queue = 2000
            self.tube = gfx.Mesh(gfx.Geometry(
                positions=pos, normals=nor, colors=col, indices=idx), mat)
            self.tgroup.add(self.tube)
        self._apply_sides()

    def set_surface(self, key, surf) -> None:
        """The VR 左室 surface (core.vr_surface.lv_surface output) or None.
        *key*: hashable — unchanged → nothing rebuilt. While a surface is on
        it occludes the far-side tree itself (the inset occluder is off)."""
        if key == self._surf_key:
            return
        self._surf_key = key
        if self.surf is not None:
            self.sgroup.remove(self.surf)
            self.surf = None
        if surf is not None:
            pos, nor, rgba, idx = surf
            col = np.empty_like(rgba)
            col[:, :3] = (np.clip(rgba[:, :3] * SURF_GAIN, 0, 1)) ** 2.2
            col[:, 3] = rgba[:, 3]
            see_through = bool((rgba[:, 3] < 0.999).any())
            mat = gfx.MeshPhongMaterial(
                color_mode="vertex", shininess=SURF_SHININESS,
                specular=SURF_SPECULAR, side="front",
                alpha_mode="blend" if see_through else "solid")
            mat.render_queue = 2600 if see_through else 1500
            self.surf = gfx.Mesh(gfx.Geometry(
                positions=pos, normals=nor,
                colors=np.ascontiguousarray(col, np.float32), indices=idx),
                mat)
            self.sgroup.add(self.surf)
        if self.occ is not None:
            self.occ.visible = self.surf is None
        self._apply_sides()

    def has_tubes(self) -> bool:
        return self.tube is not None

    def has_surface(self) -> bool:
        return self.surf is not None

    def _apply_sides(self) -> None:
        # a mirror (odd number of flipped axes) reverses the winding
        odd = self._mirror % 2 == 1
        if self.tube is not None:
            self.tube.material.side = "back" if odd else "front"
        if self.halo is not None:
            self.halo.material.side = "front" if odd else "back"
        if self.surf is not None:
            self.surf.material.side = "back" if odd else "front"

    def set_mirror(self, fh: bool, fv: bool, cx: float, cy: float) -> None:
        """Mirror the content about x = cx / y = cy (the GPU MIP's Flip-H/V)."""
        M = np.eye(4)
        if fh:
            M[0, 0], M[0, 3] = -1.0, 2.0 * cx
        if fv:
            M[1, 1], M[1, 3] = -1.0, 2.0 * cy
        self.group.local.matrix = M
        self.sgroup.local.matrix = M
        self.tgroup.local.matrix = M
        self._mirror_m = M
        self._mirror = int(bool(fh)) + int(bool(fv))
        self._apply_sides()

    # ---- render ----------------------------------------------------------
    def _render(self, cam, w, h, ratio, eye, target):
        self.canvas.set_logical_size(int(w), int(h))
        self.canvas.set_pixel_ratio(float(ratio))
        self.light.local.position = tuple(float(c) for c in eye)
        self.light_target.local.position = tuple(float(c) for c in target)
        # tubes: mirror, then lift toward the camera when the surface is on
        T = np.eye(4)
        if self.surf is not None:
            d = np.asarray(eye, float) - np.asarray(target, float)
            ln = float(np.linalg.norm(d))
            if ln > 1e-9:
                T[:3, 3] = d / ln * LIFT_MM
        self.tgroup.local.matrix = T @ self._mirror_m
        self.s_amb.intensity = SURF_AMBIENT
        self.s_light.intensity = SURF_LIGHT
        self.s_light.local.position = tuple(float(c) for c in eye)
        self.s_light_target.local.position = tuple(float(c) for c in target)

        def _draw():
            if self.surf is not None:
                self.renderer.render(self.sscene, cam, flush=False)
            self.renderer.render(self.scene, cam)
        self.canvas.request_draw(_draw)
        return np.asarray(self.canvas.draw())

    def render_ortho(self, ctr, right, up, back, half_w, half_h, w, h,
                     ratio=1.0):
        """RGBA (H, W, 4) uint8 seen through the parallel DVR basis
        (right, up, back right-handed, centre *ctr*, half extents mm)."""
        ctr = np.asarray(ctr, float)
        back = np.asarray(back, float)
        dist = 4.0 * max(half_w, half_h) + 400.0
        eye = ctr + back * dist
        cam = self.ortho
        cam.width = 2.0 * float(half_w)
        cam.height = 2.0 * float(half_h)
        cam.local.position = tuple(float(c) for c in eye)
        cam.world.reference_up = tuple(float(c) for c in up)
        cam.look_at(tuple(float(c) for c in ctr))
        cam.depth_range = (1.0, 2.0 * dist)
        return self._render(cam, w, h, ratio, eye, ctr)

    def render_camera(self, cam, w, h, ratio=1.0, target=None):
        """RGBA through an existing pygfx camera (the GPU MIP's vr_cam)."""
        eye = np.asarray(cam.world.position, float)
        tgt = (np.asarray(target, float) if target is not None
               else eye - np.asarray(cam.world.forward, float) * -100.0)
        return self._render(cam, w, h, ratio, eye, tgt)
