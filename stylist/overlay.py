# SPDX-License-Identifier: GPL-3.0-or-later
"""Drawing the guides in the viewport: curves, points, root and tip markers, mirror images, and tool feedback."""
import math

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import build, core

_handles = []
_cache = {}
_tag = 0

# feedback from the tool that is running: world-space polyline, and 2D shapes in region pixels
temp_line = []          # list of 3D points (head space of temp_owner)
temp_owner = None       # name of the hair object the temp line belongs to
temp_2d = []            # list of (kind, data, colour): ('LINE', (a, b)), ('CIRCLE', (centre, radius)), ('BOX', (a, b))

SELECT = (1.0, 0.62, 0.1, 1.0)
ROOT = (1.0, 1.0, 1.0, 1.0)
TIP = (0.1, 0.1, 0.1, 1.0)


def tag():
    """Something the overlay shows changed (selection, points): rebuild its batches at the next redraw."""
    global _tag
    _tag += 1


def redraw():
    wm = bpy.context.window_manager
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _lines(pts):
    if len(pts) < 2:
        return []
    out = np.empty((2 * (len(pts) - 1), 3), dtype=np.float32)
    out[0::2] = pts[:-1]
    out[1::2] = pts[1:]
    return out.tolist()


def _collect(ob):
    """Geometry of the overlay, grouped by colour: {'lines': [(rgba, width, coords)], 'points': [(rgba, size, coords)]}."""
    h = ob.stylist
    bvh = core.head_bvh(h.head)
    lines, points = [], []
    sel_pts, pts, roots, tips = [], [], [], []
    gm = core.guide_map(h)
    for grp in h.groups:
        if not grp.visible:
            continue
        col = (min(1, grp.color[0] * 0.6 + 0.4), min(1, grp.color[1] * 0.6 + 0.4), min(1, grp.color[2] * 0.6 + 0.4), 1.0)
        plain, bright, ghost = [], [], []
        for g in h.guides:
            if g.group != grp.uid or len(g.points) == 0:
                continue
            P = core.coords(g)
            d = core.lift(h, bvh, core.dense(g, 10)) if len(P) > 1 else P
            seg = _lines(d)
            any_sel = any(p.select for p in g.points)
            if any_sel:
                bright += seg
            else:
                plain += seg
            if grp.mirror and len(d) > 1:
                m = d.copy()
                m[:, 0] *= -1
                ghost += _lines(m)
            arm = core.is_arm(g, gm)
            for i, p in enumerate(g.points):
                if arm and i == 0:
                    continue        # an arm's first point is its parent's point
                (sel_pts if p.select else pts).append(tuple(p.co))
            if len(P) > 1 and not arm:
                roots.append(tuple(P[0]))
                tips.append(tuple(P[-1]))
        if plain:
            lines.append((col, 2.0, plain))
        if bright:
            lines.append(((1.0, 0.85, 0.5, 1.0), 2.5, bright))
        if ghost:
            lines.append(((col[0], col[1], col[2], 0.35), 1.5, ghost))
    if roots:
        points.append((ROOT, 11.0, roots))
    if tips:
        points.append((TIP, 9.0, tips))
    if pts:
        points.append(((0.85, 0.85, 0.85, 1.0), 6.0, pts))
    if sel_pts:
        points.append((SELECT, 8.0, sel_pts))
    return lines, points


def _batches(ob):
    key = ob.name
    sig = (build.revision, _tag, len(ob.stylist.guides))
    hit = _cache.get(key)
    if hit is not None and hit[0] == sig:
        return hit[1], hit[2]
    lines, points = _collect(ob)
    sh_l = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    sh_p = gpu.shader.from_builtin('POINT_UNIFORM_COLOR')
    bl = [(c, w, batch_for_shader(sh_l, 'LINES', {'pos': co})) for c, w, co in lines]
    bp = [(c, s, batch_for_shader(sh_p, 'POINTS', {'pos': co})) for c, s, co in points]
    _cache.clear()
    _cache[key] = (sig, bl, bp)
    return bl, bp


def _draw_view():
    context = bpy.context
    space = context.space_data
    if space is None or space.type != 'VIEW_3D' or not space.overlay.show_overlays:
        return
    ob = core.get_hair(context)
    if ob is None or not ob.visible_get():
        return
    try:
        bl, bp = _batches(ob)
    except Exception:
        import traceback
        traceback.print_exc()
        return
    sh_l = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    sh_p = gpu.shader.from_builtin('POINT_UNIFORM_COLOR')
    vp = gpu.state.viewport_get()
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE' if ob.stylist.in_front else 'LESS_EQUAL')
    gpu.state.depth_mask_set(False)
    with gpu.matrix.push_pop():
        gpu.matrix.multiply_matrix(ob.matrix_world)
        sh_l.bind()
        sh_l.uniform_float('viewportSize', (vp[2], vp[3]))
        for col, width, batch in bl:
            sh_l.uniform_float('lineWidth', width)
            sh_l.uniform_float('color', col)
            batch.draw(sh_l)
        if temp_line and temp_owner == ob.name and len(temp_line) > 1:
            b = batch_for_shader(sh_l, 'LINES', {'pos': _lines(np.asarray(temp_line, dtype=np.float32))})
            sh_l.uniform_float('lineWidth', 2.5)
            sh_l.uniform_float('color', (1.0, 0.9, 0.2, 1.0))
            b.draw(sh_l)
        sh_p.bind()
        for col, size, batch in bp:
            gpu.state.point_size_set(size)
            sh_p.uniform_float('color', col)
            batch.draw(sh_p)
        if temp_line and temp_owner == ob.name:
            gpu.state.point_size_set(8.0)
            sh_p.uniform_float('color', (1.0, 0.9, 0.2, 1.0))
            batch_for_shader(sh_p, 'POINTS', {'pos': [tuple(p) for p in temp_line]}).draw(sh_p)
    gpu.state.depth_test_set('NONE')
    gpu.state.depth_mask_set(True)
    gpu.state.blend_set('NONE')
    gpu.state.point_size_set(1.0)


def _draw_pixel():
    if not temp_2d:
        return
    sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    vp = gpu.state.viewport_get()
    gpu.state.blend_set('ALPHA')
    sh.bind()
    sh.uniform_float('viewportSize', (vp[2], vp[3]))
    sh.uniform_float('lineWidth', 1.5)
    for kind, data, col in temp_2d:
        if kind == 'LINE':
            a, b = data
            co = [(a[0], a[1], 0), (b[0], b[1], 0)]
        elif kind == 'BOX':
            a, b = data
            c = [(a[0], a[1], 0), (b[0], a[1], 0), (b[0], b[1], 0), (a[0], b[1], 0)]
            co = [c[0], c[1], c[1], c[2], c[2], c[3], c[3], c[0]]
        else:
            ctr, r = data
            ring = [(ctr[0] + r * math.cos(t), ctr[1] + r * math.sin(t), 0) for t in np.linspace(0, 2 * math.pi, 49)]
            co = []
            for i in range(48):
                co += [ring[i], ring[i + 1]]
        sh.uniform_float('color', col)
        batch_for_shader(sh, 'LINES', {'pos': co}).draw(sh)
    gpu.state.blend_set('NONE')


def clear_temp():
    global temp_owner
    temp_line.clear()
    temp_2d.clear()
    temp_owner = None


def set_temp_line(ob, pts):
    global temp_owner
    temp_owner = ob.name
    temp_line[:] = [tuple(p) for p in pts]


def register():
    if bpy.app.background:
        return
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(_draw_view, (), 'WINDOW', 'POST_VIEW'))
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(_draw_pixel, (), 'WINDOW', 'POST_PIXEL'))


def unregister():
    for hnd in _handles:
        bpy.types.SpaceView3D.draw_handler_remove(hnd, 'WINDOW')
    _handles.clear()
    _cache.clear()
    clear_temp()
