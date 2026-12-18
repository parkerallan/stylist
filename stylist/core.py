# SPDX-License-Identifier: GPL-3.0-or-later
"""Helpers shared by the operators: finding the hair, the head's surface, and editing guides."""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import geom

_bvh_cache = {}


def get_hair(context):
    """The hair the tools work on: the active object if it is one, otherwise the scene's chosen hair."""
    ob = context.object
    if ob is not None and ob.type == 'MESH' and ob.stylist.is_hair:
        return ob
    ob = context.scene.stylist.active_hair
    if ob is not None and ob.stylist.is_hair and ob.name in context.view_layer.objects:
        return ob
    return None


def head_bvh(head, force=False):
    """BVH of the head in its own space (with its modifiers), cached until the mesh changes size."""
    if head is None or head.type != 'MESH':
        return None
    key = head.name
    sig = (len(head.data.vertices), len(head.data.polygons), len(head.modifiers))
    hit = _bvh_cache.get(key)
    if hit is not None and hit[0] == sig and not force:
        return hit[1]
    try:
        deps = bpy.context.evaluated_depsgraph_get()
        tree = BVHTree.FromObject(head, deps)
    except Exception:
        me = head.data
        tree = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])
    _bvh_cache[key] = (sig, tree)
    return tree


def clear_cache():
    _bvh_cache.clear()


def head_size(head):
    if head is None:
        return 1.0
    return max(max(head.dimensions) / max(max(abs(s) for s in head.scale), 1e-9), 1e-6)


def outward(bvh, pts):
    """For each point, the direction pointing away from the head."""
    out = np.zeros((len(pts), 3))
    for i, p in enumerate(pts):
        if bvh is None:
            v = Vector(p)
            out[i] = v.normalized() if v.length > 1e-9 else (0, 0, 1)
            continue
        loc, nrm, _idx, dist = bvh.find_nearest(Vector(p))
        if loc is None:
            out[i] = (0, 0, 1)
            continue
        v = Vector(p) - loc
        if dist is None or dist < 1e-6 or v.dot(nrm) < 0:
            out[i] = nrm
        else:
            out[i] = v.normalized()
    return out


def push_out(bvh, pts, offset, size):
    """Lift the parts of a sampled curve that dip just under the head's surface back above it.
    Points far below a face, or off the side of an open edge such as the neck, are left alone."""
    if bvh is None or offset <= 0:
        return pts
    out = pts.copy()
    limit = size * 0.12
    for i, p in enumerate(pts):
        loc, nrm, _idx, dist = bvh.find_nearest(Vector(p))
        if loc is None:
            continue
        v = Vector(p) - loc
        depth = v.dot(nrm)
        if depth >= offset:
            continue
        if dist > 1e-9 and (dist > limit or abs(depth) / dist < 0.6):
            continue
        out[i] = loc + nrm * offset
    return out


def lift(h, bvh, pts):
    """push_out with the hair's own settings, when Keep Above Head is on."""
    if not h.keep_above:
        return pts
    return push_out(bvh, pts, h.surface_offset, head_size(h.head))


def surface_distance(bvh, pts):
    if bvh is None:
        return np.linalg.norm(pts, axis=1)
    d = np.zeros(len(pts))
    for i, p in enumerate(pts):
        hit = bvh.find_nearest(Vector(p))
        d[i] = hit[3] if hit[0] is not None else 0.0
    return d


def stick(bvh, co, offset):
    """The nearest place on the head's surface, lifted by offset."""
    if bvh is None:
        return Vector(co)
    loc, nrm, _i, _d = bvh.find_nearest(Vector(co))
    if loc is None:
        return Vector(co)
    return loc + nrm * offset


# ---------------------------------------------------------------- guides

def guide_map(h):
    return {g.uid: g for g in h.guides}


def group_by_uid(h, uid):
    for g in h.groups:
        if g.uid == uid:
            return g
    return None


def active_group(h):
    if not h.groups:
        return None
    return h.groups[min(max(h.active_group, 0), len(h.groups) - 1)]


def editable(h, g):
    grp = group_by_uid(h, g.group)
    return grp is None or (grp.visible and not grp.locked)


def visible(h, g):
    grp = group_by_uid(h, g.group)
    return grp is None or grp.visible


def new_uid(h):
    uid = h.next_uid
    h.next_uid = uid + 1
    return uid


def copy_props(src, dst):
    for p in src.bl_rna.properties:
        if p.identifier == 'rna_type' or p.is_readonly:
            continue
        try:
            setattr(dst, p.identifier, getattr(src, p.identifier))
        except Exception:
            pass


def add_group(h, name='Group', color=None):
    grp = h.groups.add()
    grp.uid = new_uid(h)
    grp.name = name
    if color is not None:
        grp.color = color
    return grp


def add_guide(h, points, group_uid=None, like=None):
    """Add a guide through the given positions (head space). Settings are copied from `like` or the hair's defaults."""
    like_uid = like.uid if like is not None else None
    g = h.guides.add()
    g.uid = new_uid(h)
    if like_uid is not None:
        like = guide_map(h)[like_uid]   # adding to the collection can move the items in memory
    if group_uid is None:
        grp = active_group(h) or add_group(h, 'Group')
        group_uid = grp.uid
    g.group = group_uid
    for co in points:
        p = g.points.add()
        p.co = co
    copy_props(like.lock if like is not None else h.lock_defaults, g.lock)
    copy_props(like.card if like is not None else h.card_defaults, g.card)
    return g


def remove_guides(h, uids):
    uids = set(uids)
    for i in reversed(range(len(h.guides))):
        if h.guides[i].uid in uids:
            h.guides.remove(i)
    for g in h.guides:
        if g.parent in uids:
            g.parent = 0      # its parent is gone: the arm becomes a curve of its own
    for i in reversed(range(len(h.walls))):
        if h.walls[i].a in uids or h.walls[i].b in uids:
            h.walls.remove(i)


def coords(g):
    a = np.empty(len(g.points) * 3)
    g.points.foreach_get('co', a)
    return a.reshape(-1, 3)


def set_coords(g, P):
    P = np.asarray(P, dtype=float)
    while len(g.points) < len(P):
        g.points.add()
    while len(g.points) > len(P):
        g.points.remove(len(g.points) - 1)
    g.points.foreach_set('co', P.ravel())


def point_arrays(g):
    n = len(g.points)
    w = np.empty(n)
    t = np.empty(n)
    g.points.foreach_get('width', w)
    g.points.foreach_get('tilt', t)
    return w, t


def point_scale_y(g):
    y = np.empty(len(g.points))
    g.points.foreach_get('scale_y', y)
    return y


def copy_point(src, dst):
    """Give dst the width, thickness and tilt of src."""
    dst.width, dst.scale_y, dst.tilt = src.width, src.scale_y, src.tilt


def selected_guides(h):
    return [g for g in h.guides if editable(h, g) and any(p.select for p in g.points)]


def deselect_all(h):
    for g in h.guides:
        for p in g.points:
            p.select = False
            p.order = 0
    for w in h.walls:
        w.select = False


def dense(g, sub=10):
    """Smooth curve through a guide's points, for drawing and picking."""
    P = coords(g)
    if len(P) < 2:
        return P
    pts, _ = geom.spline(P, sub)
    return pts


def next_order(h):
    """The number for the next point picked, so merging knows which point was selected first or last."""
    return max((p.order for g in h.guides for p in g.points), default=0) + 1


# ---------------------------------------------------------------- forked curves

def is_arm(g, gm):
    """True if g grows from another curve (a split end or a branch)."""
    return g.parent != 0 and g.parent != g.uid and g.parent in gm


def root_of(h, g, gm=None):
    """The curve a fork grows from: g itself unless g is an arm."""
    gm = gm or guide_map(h)
    seen = {g.uid}
    while is_arm(g, gm):
        g = gm[g.parent]
        if g.uid in seen:
            break
        seen.add(g.uid)
    return g


def family(h, g, gm=None):
    """Every line of the forked curve g belongs to, parents before their arms."""
    gm = gm or guide_map(h)
    root = root_of(h, g, gm)
    kids = {}
    for x in h.guides:
        if is_arm(x, gm):
            kids.setdefault(x.parent, []).append(x)
    out, todo = [], [root]
    while todo:
        x = todo.pop(0)
        if any(y.uid == x.uid for y in out):
            continue
        out.append(x)
        todo += kids.get(x.uid, [])
    return out


def add_arm(h, parent, points):
    """A new arm of `parent`'s fork. points[0] must lie on the point it grows from."""
    puid, pgroup = parent.uid, parent.group
    a = add_guide(h, points, pgroup, like=parent)
    a.parent = puid
    return a
