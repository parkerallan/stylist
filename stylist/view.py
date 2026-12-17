# SPDX-License-Identifier: GPL-3.0-or-later
"""Between the screen and the head: rays under the mouse, screen positions of points, moving in the view plane."""
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Vector

from . import core


def mouse(event):
    return Vector((event.mouse_region_x, event.mouse_region_y))


def ray_local(context, hair, coord):
    region, rv3d = context.region, context.region_data
    o = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    d = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
    mi = hair.matrix_world.inverted()
    return mi @ o, (mi.to_3x3() @ d).normalized()


def hit_head(context, hair, coord):
    """Where the mouse ray meets the head: (location, normal) in head space, or None."""
    bvh = core.head_bvh(hair.stylist.head)
    if bvh is None:
        return None
    o, d = ray_local(context, hair, coord)
    loc, nrm, _i, _dist = bvh.ray_cast(o, d)
    if loc is None:
        return None
    if nrm.dot(d) > 0:
        nrm = -nrm
    return loc, nrm


def on_view_plane(context, hair, coord, depth_local):
    """The place under the mouse at the same depth as depth_local (head space)."""
    region, rv3d = context.region, context.region_data
    mw = hair.matrix_world
    w = view3d_utils.region_2d_to_location_3d(region, rv3d, coord, mw @ Vector(depth_local))
    return mw.inverted() @ w


def place(context, hair, coord, fallback=None):
    """A new point under the mouse: on the head (lifted by the surface offset), else level with `fallback`."""
    hit = hit_head(context, hair, coord)
    if hit is not None:
        return hit[0] + hit[1] * hair.stylist.surface_offset
    if fallback is not None:
        return on_view_plane(context, hair, coord, fallback)
    return None


def screen(context, hair, P):
    """Region pixel positions (n, 2) of head-space points (n, 3), and which are in front of the viewer."""
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    region, rv3d = context.region, context.region_data
    M = np.array(rv3d.perspective_matrix @ hair.matrix_world)
    H = np.hstack([P, np.ones((len(P), 1))]) @ M.T
    w = H[:, 3]
    ok = w > 1e-9
    ws = np.where(ok, w, 1.0)
    xy = np.stack([(H[:, 0] / ws * 0.5 + 0.5) * region.width, (H[:, 1] / ws * 0.5 + 0.5) * region.height], axis=1)
    return xy, ok


def hidden(context, hair, co, slack=0.002):
    """True if the head is between the viewer and this point."""
    bvh = core.head_bvh(hair.stylist.head)
    if bvh is None:
        return False
    xy, ok = screen(context, hair, [co])
    if not ok[0]:
        return True
    o, d = ray_local(context, hair, Vector((float(xy[0][0]), float(xy[0][1]))))
    loc, _n, _i, dist = bvh.ray_cast(o, d)
    if loc is None:
        return False
    return dist < (Vector(co) - o).dot(d) - hair.stylist.surface_offset * 2 - core.head_size(hair.stylist.head) * slack


def seg_intersect(p, p2, q, q2):
    """Where 2D segment p-p2 crosses q-q2: the fraction along p-p2, or None."""
    r = p2 - p
    s = q2 - q
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return None
    qp = q - p
    t = (qp[0] * s[1] - qp[1] * s[0]) / den
    u = (qp[0] * r[1] - qp[1] * r[0]) / den
    if 0 <= t <= 1 and 0 <= u <= 1:
        return t
    return None
