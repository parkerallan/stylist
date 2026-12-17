# SPDX-License-Identifier: GPL-3.0-or-later
"""Editing guides in the viewport: draw, select, move, brush, scissors, and the one-click edits."""
import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty
from bpy.types import Operator
from mathutils import Vector

from . import words, build, core, geom, overlay, view


def hair_poll(context):
    return core.get_hair(context) is not None


def in_view3d(context):
    return context.area is not None and context.area.type == 'VIEW_3D' and context.region_data is not None


def done(context, ob, mesh=True):
    """After an edit: rebuild the hair and refresh the overlay."""
    if mesh:
        build.rebuild(ob)
    overlay.tag()
    overlay.redraw()


def pick(context, ob, m, radius=14.0):
    """What is under the mouse: ('POINT', guide, index), ('CURVE', guide, None) or None."""
    h = ob.stylist
    mm = np.array([m[0], m[1]])
    best, bd = None, radius
    for g in h.guides:
        if not core.editable(h, g) or len(g.points) == 0:
            continue
        xy, ok = view.screen(context, ob, core.coords(g))
        d = np.linalg.norm(xy - mm, axis=1)
        d[~ok] = 1e9
        i = int(np.argmin(d))
        if d[i] < bd:
            bd, best = float(d[i]), ('POINT', g, i)
    if best is not None:
        return best
    bd = radius * 0.7
    for g in h.guides:
        if not core.editable(h, g) or len(g.points) < 2:
            continue
        xy, ok = view.screen(context, ob, core.dense(g, 8))
        d = np.linalg.norm(xy - mm, axis=1)
        d[~ok] = 1e9
        if float(d.min()) < bd:
            bd, best = float(d.min()), ('CURVE', g, None)
    return best


class MoveState:
    """Moving the selected points with the mouse, shared by click-drag, G and Extend."""

    def begin(self, context, ob, start):
        h = ob.stylist
        self.mv_start = Vector(start)
        self.mv_items = []
        tol = core.head_size(h.head) * 1e-5
        chosen = []
        for g in h.guides:
            if not core.editable(h, g):
                continue
            for i, p in enumerate(g.points):
                if p.select:
                    chosen.append(Vector(p.co))
                    self.mv_items.append((g.uid, i, Vector(p.co)))
        # points welded to a selected point move with it
        have = {(u, i) for u, i, _c in self.mv_items}
        if chosen:
            for g in h.guides:
                if not core.editable(h, g):
                    continue
                for i, p in enumerate(g.points):
                    if (g.uid, i) in have:
                        continue
                    co = Vector(p.co)
                    if any((co - c).length <= tol for c in chosen):
                        self.mv_items.append((g.uid, i, co))
        return bool(self.mv_items)

    def apply(self, context, ob, event):
        h = ob.stylist
        gm = core.guide_map(h)
        slide = context.scene.stylist.slide != bool(event.ctrl)
        bvh = core.head_bvh(h.head) if slide else None
        cur = view.mouse(event)
        for uid, i, orig in self.mv_items:
            g = gm.get(uid)
            if g is None or i >= len(g.points):
                continue
            a = view.on_view_plane(context, ob, self.mv_start, orig)
            b = view.on_view_plane(context, ob, cur, orig)
            co = orig + (b - a)
            if slide:
                co = core.stick(bvh, co, h.surface_offset)
            g.points[i].co = co
        done(context, ob)

    def restore(self, context, ob):
        gm = core.guide_map(ob.stylist)
        for uid, i, orig in self.mv_items:
            g = gm.get(uid)
            if g is not None and i < len(g.points):
                g.points[i].co = orig
        done(context, ob)


class STYLIST_OT_select(Operator, MoveState):
    bl_idname = 'stylist.select'
    bl_label = 'Select or Move'
    bl_description = 'Click a point or a guide to select it. Drag a point to move it. Drag on empty space to box select'
    bl_options = {'REGISTER', 'UNDO'}

    extend: BoolProperty(name='Extend', default=False, description='Add to the selection')

    @classmethod
    def poll(cls, context):
        return hair_poll(context) and in_view3d(context)

    def invoke(self, context, event):
        self.ob = core.get_hair(context)
        self.start = view.mouse(event)
        self.hit = pick(context, self.ob, self.start)
        self.state = 'WAIT'
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _click(self, context):
        h = self.ob.stylist
        hit = self.hit
        if not self.extend:
            core.deselect_all(h)
        if hit is not None:
            kind, g, i = hit
            if kind == 'POINT':
                g.points[i].select = (not g.points[i].select) if self.extend else True
            else:
                for p in g.points:
                    p.select = True
            h.active_guide = g.uid
            grp_i = next((k for k, grp in enumerate(h.groups) if grp.uid == g.group), None)
            if grp_i is not None:
                h.active_group = grp_i

    def modal(self, context, event):
        ob = self.ob
        h = ob.stylist
        m = view.mouse(event)
        if event.type == 'MOUSEMOVE':
            if self.state == 'WAIT' and (m - self.start).length > 4:
                if self.hit is not None:
                    kind, g, i = self.hit
                    already = g.points[i].select if kind == 'POINT' else all(p.select for p in g.points)
                    if not already:
                        self._click(context)
                    h.active_guide = g.uid
                    self.state = 'MOVE' if self.begin(context, ob, self.start) else 'NONE'
                else:
                    self.state = 'BOX'
            if self.state == 'MOVE':
                self.apply(context, ob, event)
            elif self.state == 'BOX':
                overlay.temp_2d[:] = [('BOX', (tuple(self.start), tuple(m)), (1, 1, 1, 0.8))]
                overlay.redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if self.state == 'WAIT':
                self._click(context)
                done(context, ob, mesh=False)
            elif self.state == 'BOX':
                lo = np.minimum(np.array(self.start), np.array(m))
                hi = np.maximum(np.array(self.start), np.array(m))
                if not self.extend:
                    core.deselect_all(h)
                for g in h.guides:
                    if not core.editable(h, g) or len(g.points) == 0:
                        continue
                    xy, ok = view.screen(context, ob, core.coords(g))
                    inside = ok & np.all((xy >= lo) & (xy <= hi), axis=1)
                    for i in np.nonzero(inside)[0]:
                        g.points[int(i)].select = True
                overlay.clear_temp()
                done(context, ob, mesh=False)
            elif self.state == 'MOVE':
                done(context, ob)
            return {'FINISHED'}
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            if self.state == 'MOVE':
                self.restore(context, ob)
            overlay.clear_temp()
            overlay.redraw()
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


class STYLIST_OT_move(Operator, MoveState):
    bl_idname = 'stylist.move'
    bl_label = 'Move Points'
    bl_description = 'Move the selected points with the mouse. Hold Ctrl to keep them on the head. Click to confirm'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context) and in_view3d(context)

    def invoke(self, context, event):
        self.ob = core.get_hair(context)
        if not self.begin(context, self.ob, view.mouse(event)):
            self.report({'INFO'}, 'Select points to move first')
            return {'CANCELLED'}
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'MOUSEMOVE':
            self.apply(context, self.ob, event)
        elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            self.apply(context, self.ob, event)
            return {'FINISHED'}
        elif event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.restore(context, self.ob)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


class STYLIST_OT_draw(Operator):
    bl_idname = 'stylist.draw'
    bl_label = 'Draw Guide'
    bl_description = ('Click on the head to place the points of a new guide, root first; Enter or right-click finishes. '
                      'Or drag to draw the guide in one stroke')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context) and in_view3d(context)

    def invoke(self, context, event):
        self.ob = core.get_hair(context)
        if self.ob.stylist.head is None:
            self.report({'WARNING'}, 'This hair has no head to draw on')
            return {'CANCELLED'}
        self.pts = []
        self.stroke = []
        self.down = True
        self.freehand = False
        self.start = view.mouse(event)
        first = view.place(context, self.ob, self.start)
        if first is None:
            self.report({'INFO'}, words.say('Start the guide on the head', context))
            return {'CANCELLED'}
        self.pts.append(Vector(first))
        self.stroke.append(Vector(first))
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set('Click: add point   Drag: freehand   Enter / Right-click: finish   Backspace: undo point   Esc: cancel')
        self._show(context, None)
        return {'RUNNING_MODAL'}

    def _show(self, context, cursor):
        pts = self.stroke if self.freehand else list(self.pts)
        if cursor is not None and not self.freehand:
            pts = pts + [cursor]
        overlay.set_temp_line(self.ob, pts)
        overlay.redraw()

    def _finish(self, context):
        ob = self.ob
        h = ob.stylist
        context.workspace.status_text_set(None)
        overlay.clear_temp()
        pts = self.pts
        if self.freehand:
            tol = core.head_size(h.head) * 0.0006 * context.scene.stylist.simplify
            pts = [Vector(p) for p in geom.simplify(np.array([tuple(p) for p in self.stroke]), tol)]
        if len(pts) < 2:
            overlay.redraw()
            return {'CANCELLED'}
        core.deselect_all(h)
        g = core.add_guide(h, pts)
        for p in g.points:
            p.select = True
        h.active_guide = g.uid
        done(context, ob)
        return {'FINISHED'}

    def modal(self, context, event):
        m = view.mouse(event)
        ob = self.ob
        if event.type == 'MOUSEMOVE':
            if self.down and not self.freehand and len(self.pts) == 1 and (m - self.start).length > 6:
                self.freehand = True
            if self.freehand and self.down:
                co = view.place(context, ob, m, self.stroke[-1])
                if co is not None and (Vector(co) - self.stroke[-1]).length > 1e-6:
                    self.stroke.append(Vector(co))
                self._show(context, None)
            else:
                self._show(context, view.place(context, ob, m, self.pts[-1]))
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE':
            if event.value == 'RELEASE':
                self.down = False
                if self.freehand:
                    return self._finish(context)
            elif event.value in {'PRESS', 'DOUBLE_CLICK'}:
                self.down = True
                co = view.place(context, ob, m, self.pts[-1])
                if co is not None and (Vector(co) - self.pts[-1]).length > 1e-6:
                    self.pts.append(Vector(co))
                if event.value == 'DOUBLE_CLICK':
                    return self._finish(context)
                self._show(context, None)
            return {'RUNNING_MODAL'}
        if event.type in {'RET', 'NUMPAD_ENTER', 'RIGHTMOUSE', 'SPACE'} and event.value == 'PRESS':
            return self._finish(context)
        if event.type == 'BACK_SPACE' and event.value == 'PRESS':
            if len(self.pts) > 1:
                self.pts.pop()
            self._show(context, view.place(context, ob, m, self.pts[-1]))
            return {'RUNNING_MODAL'}
        if event.type == 'ESC' and event.value == 'PRESS':
            context.workspace.status_text_set(None)
            overlay.clear_temp()
            overlay.redraw()
            return {'CANCELLED'}
        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM'} or event.type.startswith('NUMPAD_') or event.type.startswith('NDOF'):
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}


class STYLIST_OT_brush(Operator):
    bl_idname = 'stylist.brush'
    bl_label = 'Brush'
    bl_description = 'Drag to push every point inside the brush circle'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context) and in_view3d(context)

    def invoke(self, context, event):
        self.ob = core.get_hair(context)
        ob = self.ob
        h = ob.stylist
        st = context.scene.stylist
        self.prev = view.mouse(event)
        self.items = []
        for g in h.guides:
            if not core.editable(h, g):
                continue
            for i, p in enumerate(g.points):
                if st.brush_front_only and view.hidden(context, ob, p.co):
                    continue
                self.items.append((g.uid, i))
        self.orig = {(u, i): Vector(core.guide_map(h)[u].points[i].co) for u, i in self.items}
        overlay.temp_2d[:] = [('CIRCLE', (tuple(self.prev), st.brush_size), (1, 1, 1, 0.8))]
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        ob = self.ob
        h = ob.stylist
        st = context.scene.stylist
        if event.type == 'MOUSEMOVE':
            m = view.mouse(event)
            gm = core.guide_map(h)
            slide = st.slide != bool(event.ctrl)
            bvh = core.head_bvh(h.head) if slide else None
            if self.items:
                P = np.array([tuple(gm[u].points[i].co) for u, i in self.items])
                xy, ok = view.screen(context, ob, P)
                d = np.linalg.norm(xy - np.array(self.prev), axis=1)
                wgt = np.clip(1 - (d / st.brush_size) ** 2, 0, 1) ** 2 * st.brush_strength
                wgt[~ok] = 0
                for k in np.nonzero(wgt > 1e-4)[0]:
                    u, i = self.items[int(k)]
                    p = gm[u].points[i]
                    co = Vector(p.co)
                    a = view.on_view_plane(context, ob, self.prev, co)
                    b = view.on_view_plane(context, ob, m, co)
                    co = co + (b - a) * float(wgt[k])
                    if slide:
                        co = core.stick(bvh, co, h.surface_offset)
                    p.co = co
            self.prev = m
            overlay.temp_2d[:] = [('CIRCLE', (tuple(m), st.brush_size), (1, 1, 1, 0.8))]
            done(context, ob)
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            overlay.clear_temp()
            done(context, ob)
            return {'FINISHED'}
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            gm = core.guide_map(h)
            for (u, i), co in self.orig.items():
                gm[u].points[i].co = co
            overlay.clear_temp()
            done(context, ob)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


class STYLIST_OT_brush_size(Operator):
    bl_idname = 'stylist.brush_size'
    bl_label = 'Change Brush Size'
    bl_description = 'Make the brush larger or smaller'
    bl_options = {'INTERNAL'}

    factor: FloatProperty(default=1.2)

    def execute(self, context):
        st = context.scene.stylist
        st.brush_size = int(max(5, min(500, round(st.brush_size * self.factor))))
        return {'FINISHED'}


def cut_guide(h, g, u_cut, co_cut, delete_tip):
    """Split guide g at control parameter u_cut. Returns the new tip-side guide, or None."""
    P = core.coords(g)
    w, t = core.point_arrays(g)
    k = int(np.floor(u_cut + 1e-9))
    k = max(0, min(k, len(P) - 2))
    f = u_cut - k
    wc = w[k] + (w[k + 1] - w[k]) * f
    tc = t[k] + (t[k + 1] - t[k]) * f
    root_idx = list(range(0, k + 1))
    tip_idx = list(range(k + 1, len(P)))
    if f < 1e-3 and k > 0:
        root_idx = root_idx[:-1]
    if f > 1 - 1e-3 and len(tip_idx) > 1:
        tip_idx = tip_idx[1:]
    root = [(P[i], w[i], t[i]) for i in root_idx] + [(co_cut, wc, tc)]
    tip = [(co_cut, wc, tc)] + [(P[i], w[i], t[i]) for i in tip_idx]
    new = None
    if not delete_tip and len(tip) >= 2:
        new = core.add_guide(h, [x[0] for x in tip], g.group, like=g)
        # adding to the collection can move it in memory: find g again
        g = core.guide_map(h)[g.uid]
        for p, x in zip(new.points, tip):
            p.width, p.tilt = float(x[1]), float(x[2])
    core.set_coords(g, np.array([x[0] for x in root]))
    for p, x in zip(g.points, root):
        p.width, p.tilt, p.select = float(x[1]), float(x[2]), False
    return new


class STYLIST_OT_scissors(Operator):
    bl_idname = 'stylist.scissors'
    bl_label = 'Scissors'
    bl_description = 'Drag a line across guides to cut them. Hold Ctrl to delete the part towards the tip'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context) and in_view3d(context)

    def invoke(self, context, event):
        self.ob = core.get_hair(context)
        self.start = view.mouse(event)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        ob = self.ob
        m = view.mouse(event)
        if event.type == 'MOUSEMOVE':
            overlay.temp_2d[:] = [('LINE', (tuple(self.start), tuple(m)), (1, 0.3, 0.2, 1))]
            overlay.redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            overlay.clear_temp()
            n = self.cut(context, m, context.scene.stylist.scissors_delete != bool(event.ctrl))
            done(context, ob)
            if n == 0:
                self.report({'INFO'}, words.say('The line did not cross any guide', context))
                return {'CANCELLED'}
            return {'FINISHED'}
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            overlay.clear_temp()
            overlay.redraw()
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def cut(self, context, end, delete_tip):
        ob = self.ob
        h = ob.stylist
        a = np.array(self.start)
        b = np.array(end)
        if np.linalg.norm(b - a) < 3:
            return 0
        sel = {g.uid for g in core.selected_guides(h)}
        cuts = []
        for g in h.guides:
            if len(g.points) < 2 or not core.editable(h, g) or (sel and g.uid not in sel):
                continue
            pts, u = geom.spline(core.coords(g), 16)
            xy, ok = view.screen(context, ob, pts)
            for i in range(len(pts) - 1):
                if not (ok[i] and ok[i + 1]):
                    continue
                t = view.seg_intersect(xy[i], xy[i + 1], a, b)
                if t is None:
                    continue
                co = pts[i] + (pts[i + 1] - pts[i]) * t
                if view.hidden(context, ob, co, 0.08):
                    continue
                uc = u[i] + (u[i + 1] - u[i]) * t
                if len(g.points) == 2:
                    uc = uc * 1.0   # spline of two points is parametrised 0..1 already
                cuts.append((g.uid, float(uc), co))
                break
        for uid, uc, co in cuts:
            cut_guide(h, core.guide_map(h)[uid], uc, co, delete_tip)
        return len(cuts)


# ---------------------------------------------------------------- one-click edits

class _Edit(Operator):
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context)


class STYLIST_OT_select_all(_Edit):
    bl_idname = 'stylist.select_all'
    bl_label = 'Select All'
    bl_description = 'Select every point, or deselect everything if all are already selected'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        pts = [p for g in h.guides if core.editable(h, g) for p in g.points]
        state = not all(p.select for p in pts) if pts else False
        for p in pts:
            p.select = state
        done(context, ob, mesh=False)
        return {'FINISHED'}


class STYLIST_OT_select_linked(_Edit):
    bl_idname = 'stylist.select_linked'
    bl_label = 'Select Whole Guide'
    bl_description = 'Select all the points of every guide that has a selected point'

    def execute(self, context):
        ob = core.get_hair(context)
        for g in core.selected_guides(ob.stylist):
            for p in g.points:
                p.select = True
        done(context, ob, mesh=False)
        return {'FINISHED'}


class STYLIST_OT_delete(_Edit):
    bl_idname = 'stylist.delete'
    bl_label = 'Delete'
    bl_description = 'Delete the selected points. A guide left with fewer than two points is removed'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        gone = []
        for g in h.guides:
            if not core.editable(h, g):
                continue
            for i in reversed(range(len(g.points))):
                if g.points[i].select:
                    g.points.remove(i)
            if len(g.points) < 2:
                gone.append(g.uid)
        core.remove_guides(h, gone)
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_reverse(_Edit):
    bl_idname = 'stylist.reverse'
    bl_label = 'Reverse'
    bl_description = 'Swap the root and the tip of the selected guides'

    def execute(self, context):
        ob = core.get_hair(context)
        for g in core.selected_guides(ob.stylist):
            n = len(g.points)
            data = [(tuple(p.co), p.width, p.tilt, p.select) for p in g.points]
            for p, d in zip(g.points, reversed(data)):
                p.co, p.width, p.tilt, p.select = d
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_subdivide(_Edit):
    bl_idname = 'stylist.subdivide'
    bl_label = 'Add Points'
    bl_description = 'Add a point between every pair of neighbouring selected points'

    def execute(self, context):
        ob = core.get_hair(context)
        count = 0
        for g in core.selected_guides(ob.stylist):
            P = core.coords(g)
            w, t = core.point_arrays(g)
            sel = [p.select for p in g.points]
            pts, u = geom.spline(P, 16)
            if len(P) == 2:
                u = u * 1.0
            rows = []
            for i in range(len(P)):
                rows.append((P[i], w[i], t[i], sel[i]))
                if i + 1 < len(P) and sel[i] and sel[i + 1]:
                    um = i + 0.5 if len(P) > 2 else 0.5
                    co = np.array([np.interp(um, u, pts[:, k]) for k in range(3)])
                    rows.append((co, (w[i] + w[i + 1]) / 2, (t[i] + t[i + 1]) / 2, True))
                    count += 1
            core.set_coords(g, np.array([r[0] for r in rows]))
            for p, r in zip(g.points, rows):
                p.width, p.tilt, p.select = float(r[1]), float(r[2]), bool(r[3])
        if not count:
            self.report({'INFO'}, words.say('Select two neighbouring points on a guide', context))
            return {'CANCELLED'}
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_trim(_Edit):
    bl_idname = 'stylist.trim'
    bl_label = 'Change Length'
    bl_description = 'Make the selected guides shorter or longer from the tip'

    factor: FloatProperty(name='Length', default=0.9, min=0.05, max=4.0, description='New length as a multiple of the current length')

    def execute(self, context):
        ob = core.get_hair(context)
        for g in core.selected_guides(ob.stylist):
            if len(g.points) < 2:
                continue
            core.set_coords(g, geom.trim_points(core.coords(g), self.factor))
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_extend(_Edit):
    bl_idname = 'stylist.extend'
    bl_label = 'Extend'
    bl_description = 'Add a new point past the tip (or past the root, if the root is selected) and move it with the mouse'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        made = []
        for g in core.selected_guides(h):
            if len(g.points) < 2:
                continue
            n = len(g.points)
            at_root = g.points[0].select and not g.points[n - 1].select
            a = Vector(g.points[0 if at_root else n - 1].co)
            b = Vector(g.points[1 if at_root else n - 2].co)
            like = g.points[0 if at_root else n - 1]
            w, t = like.width, like.tilt
            p = g.points.add()
            p.co = a + (a - b) * 0.6
            p.width, p.tilt = w, t
            if at_root:
                g.points.move(len(g.points) - 1, 0)
            made.append((g.uid, 0 if at_root else len(g.points) - 1))
        if not made:
            self.report({'INFO'}, words.say('Select a guide to extend', context))
            return {'CANCELLED'}
        core.deselect_all(h)
        gm = core.guide_map(h)
        for uid, i in made:
            gm[uid].points[i].select = True
        done(context, ob)
        return {'FINISHED'}

    def invoke(self, context, event):
        res = self.execute(context)
        if 'FINISHED' in res and in_view3d(context):
            bpy.ops.stylist.move('INVOKE_DEFAULT')
        return res


class STYLIST_OT_duplicate(_Edit):
    bl_idname = 'stylist.duplicate'
    bl_label = 'Duplicate'
    bl_description = 'Copy the selected guides, with their settings and the connections between them, and move the copies'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        src = [g.uid for g in core.selected_guides(h)]
        if not src:
            self.report({'INFO'}, words.say('Select guides to duplicate', context))
            return {'CANCELLED'}
        mapping = {}
        for uid in src:
            g = core.guide_map(h)[uid]
            P = core.coords(g)
            w, t = core.point_arrays(g)
            new = core.add_guide(h, P, g.group, like=core.guide_map(h)[uid])
            for p, wi, ti in zip(new.points, w, t):
                p.width, p.tilt = float(wi), float(ti)
            mapping[uid] = new.uid
        for i in range(len(h.walls)):
            w = h.walls[i]
            if w.a in mapping and w.b in mapping:
                vals = (w.segments, w.bulge, w.offset, mapping[w.a], mapping[w.b])
                nw = h.walls.add()
                nw.segments, nw.bulge, nw.offset, nw.a, nw.b = vals
        core.deselect_all(h)
        gm = core.guide_map(h)
        for uid in mapping.values():
            for p in gm[uid].points:
                p.select = True
        done(context, ob)
        return {'FINISHED'}

    def invoke(self, context, event):
        res = self.execute(context)
        if 'FINISHED' in res and in_view3d(context):
            bpy.ops.stylist.move('INVOKE_DEFAULT')
        return res


class STYLIST_OT_weld(_Edit):
    bl_idname = 'stylist.weld'
    bl_label = 'Weld'
    bl_description = 'Bring the selected points together at their middle. Welded points then move as one, and locks close there'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        pts = [p for g in h.guides if core.editable(h, g) for p in g.points if p.select]
        if len(pts) < 2:
            self.report({'INFO'}, 'Select two or more points to weld')
            return {'CANCELLED'}
        mid = sum((Vector(p.co) for p in pts), Vector()) / len(pts)
        for p in pts:
            p.co = mid
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_point_copy(_Edit):
    bl_idname = 'stylist.point_copy'
    bl_label = 'Copy to Selected Points'
    bl_description = 'Give every selected point the width and tilt of the first selected point'

    def execute(self, context):
        ob = core.get_hair(context)
        pts = [p for g in core.selected_guides(ob.stylist) for p in g.points if p.select]
        if len(pts) < 2:
            return {'CANCELLED'}
        for p in pts[1:]:
            p.width, p.tilt = pts[0].width, pts[0].tilt
        done(context, ob)
        return {'FINISHED'}


CLASSES = (STYLIST_OT_select, STYLIST_OT_move, STYLIST_OT_draw, STYLIST_OT_brush, STYLIST_OT_brush_size, STYLIST_OT_scissors,
           STYLIST_OT_select_all, STYLIST_OT_select_linked, STYLIST_OT_delete, STYLIST_OT_reverse, STYLIST_OT_subdivide,
           STYLIST_OT_trim, STYLIST_OT_extend, STYLIST_OT_duplicate, STYLIST_OT_weld, STYLIST_OT_point_copy)
