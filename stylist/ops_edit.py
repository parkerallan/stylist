# SPDX-License-Identifier: GPL-3.0-or-later
"""Editing guides in the viewport: draw, select, move, brush, scissors, and the one-click edits."""
import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty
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
    gm = core.guide_map(h)
    mm = np.array([m[0], m[1]])
    best, bd = None, radius
    for g in h.guides:
        if not core.editable(h, g) or len(g.points) == 0:
            continue
        xy, ok = view.screen(context, ob, core.coords(g))
        d = np.linalg.norm(xy - mm, axis=1)
        d[~ok] = 1e9
        if core.is_arm(g, gm):
            d[0] = 1e9      # an arm's first point is its parent's point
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
        self.mv_axis = None         # None, or (axis 0-2, 'GLOBAL' or 'LOCAL')
        self.mv_center = sum((c for _u, _i, c in self.mv_items), Vector()) / max(len(self.mv_items), 1)
        self.mv_offset = Vector()
        return bool(self.mv_items)

    def constrain_key(self, context, ob, event):
        """X, Y or Z while moving: move along that axis, as when moving vertices. The same key again: along the
        hair's own axis, then free again."""
        if event.type not in {'X', 'Y', 'Z'} or event.value != 'PRESS':
            return False
        k = 'XYZ'.index(event.type)
        cur = self.mv_axis
        if cur is None or cur[0] != k:
            self.mv_axis = (k, 'GLOBAL')
        elif cur[1] == 'GLOBAL':
            self.mv_axis = (k, 'LOCAL')
        else:
            self.mv_axis = None
        self.apply(context, ob, event)
        return True

    def _axis_dir(self, ob):
        k, space = self.mv_axis
        e = Vector((0.0, 0.0, 0.0))
        e[k] = 1.0
        if space == 'GLOBAL':
            e = ob.matrix_world.inverted().to_3x3() @ e
        return e.normalized()

    def _on_axis(self, context, ob, coord):
        """The place on the axis line through the moved points nearest the mouse ray (head space), or None."""
        from mathutils import geometry
        c = self.mv_center
        n = self._axis_dir(ob)
        o, d = view.ray_local(context, ob, coord)
        hit = geometry.intersect_line_line(c, c + n, o, o + d)
        return hit[0] if hit is not None else None

    def _show_axis(self, context, ob):
        if self.mv_axis is None:
            overlay.temp_2d[:] = []
            if context.area is not None:
                context.area.header_text_set(None)
            return
        k, space = self.mv_axis
        cols = ((1.0, 0.25, 0.3, 0.9), (0.45, 0.85, 0.2, 0.9), (0.3, 0.55, 1.0, 0.9))
        c = self.mv_center
        xy, ok = view.screen(context, ob, [c, c + self._axis_dir(ob) * core.head_size(ob.stylist.head) * 0.05])
        lines = []
        if ok[0] and ok[1]:
            a, b = Vector(xy[0]), Vector(xy[1])
            if (b - a).length > 1e-6:
                u = (b - a).normalized() * 10000
                lines.append(('LINE', (tuple(a - u), tuple(a + u)), cols[k]))
        overlay.temp_2d[:] = lines
        if context.area is not None:
            context.area.header_text_set(f'Move along {space.lower()} {"XYZ"[k]}')

    def end_move(self, context):
        overlay.clear_temp()
        if context.area is not None:
            context.area.header_text_set(None)
        overlay.redraw()

    def apply(self, context, ob, event):
        h = ob.stylist
        gm = core.guide_map(h)
        cur = view.mouse(event)
        if getattr(self, 'mv_axis', None) is not None:
            a = self._on_axis(context, ob, self.mv_start)
            b = self._on_axis(context, ob, cur)
            if a is not None and b is not None:
                self.mv_offset = b - a
            for uid, i, orig in self.mv_items:
                g = gm.get(uid)
                if g is not None and i < len(g.points):
                    g.points[i].co = orig + self.mv_offset
            self._show_axis(context, ob)
            done(context, ob)
            return
        if hasattr(self, 'mv_axis'):
            self._show_axis(context, ob)
        slide = context.scene.stylist.slide != bool(event.ctrl)
        bvh = core.head_bvh(h.head) if slide else None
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
    bl_label = 'Select'
    bl_description = 'Click a point or a guide to select it. Drag to box select'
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
                if g.points[i].select:
                    g.points[i].order = core.next_order(h)
            else:
                for x in core.family(h, g):
                    for p in x.points:
                        p.select = True
            g = core.root_of(h, g)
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
                self.state = 'BOX'      # dragging always box selects; G moves points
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
                gm = core.guide_map(h)
                nxt = core.next_order(h)
                for g in h.guides:
                    if not core.editable(h, g) or len(g.points) == 0:
                        continue
                    xy, ok = view.screen(context, ob, core.coords(g))
                    inside = ok & np.all((xy >= lo) & (xy <= hi), axis=1)
                    if core.is_arm(g, gm):
                        inside[0] = False
                    for i in np.nonzero(inside)[0]:
                        p = g.points[int(i)]
                        if not p.select:
                            p.select = True
                            p.order = nxt
                            nxt += 1
                overlay.clear_temp()
                done(context, ob, mesh=False)
            elif self.state == 'MOVE':
                self.end_move(context)
                done(context, ob)
            return {'FINISHED'}
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            if self.state == 'MOVE':
                self.end_move(context)
                self.restore(context, ob)
            overlay.clear_temp()
            overlay.redraw()
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


class STYLIST_OT_move(Operator, MoveState):
    bl_idname = 'stylist.move'
    bl_label = 'Move Points'
    bl_description = ('Move the selected points with the mouse. Press X, Y or Z to move along that axis (again: the '
                      "hair's own axis). Press G again to slide them along their curve. Click to confirm")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context) and in_view3d(context)

    def invoke(self, context, event):
        self.ob = core.get_hair(context)
        if not self.begin(context, self.ob, view.mouse(event)):
            self.report({'INFO'}, 'Select points to move first')
            return {'CANCELLED'}
        self.sliding = None
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _slide_begin(self, context):
        """G again: slide each selected point along its own curve, as it is now."""
        ob = self.ob
        h = ob.stylist
        gm = core.guide_map(h)
        tol = core.head_size(h.head) * 1e-5
        drivers, riders = [], []
        for uid, i, orig in self.mv_items:
            g = gm[uid]
            if g.points[i].select and not (i == 0 and core.is_arm(g, gm)):
                drivers.append([uid, i, orig])
            else:
                riders.append([uid, i, orig])
        self.sliding = []
        for uid, i, orig in drivers:
            P = core.coords(gm[uid])
            n = len(P)
            pts, u = geom.spline(P, 24)
            if n == 2:
                u = u * 1.0
            near = [P[j] for j in (i - 1, i + 1) if 0 <= j < n]
            xy, ok = view.screen(context, ob, [orig] + [Vector(x) for x in near])
            p0 = Vector(xy[0])
            dirs = []
            for k, j in enumerate([j for j in (i - 1, i + 1) if 0 <= j < n]):
                d = Vector(xy[k + 1]) - p0
                if ok[k + 1] and d.length > 1e-3:
                    dirs.append((j - i, d))
            self.sliding.append((uid, i, orig, pts, u, dirs))
        # points on a sliding point (where splits and branches grow) go with it
        self.slide_riders = []
        for uid, i, orig in riders:
            k = next((k for k, d in enumerate(drivers) if (d[2] - orig).length <= tol), None)
            self.slide_riders.append((uid, i, orig, k))
        self.mv_axis = None
        self._slide(context, None)

    def _slide(self, context, event):
        ob = self.ob
        gm = core.guide_map(ob.stylist)
        delta = Vector((0.0, 0.0)) if event is None else view.mouse(event) - self.mv_start
        moved = []
        for uid, i, orig, pts, u, dirs in self.sliding:
            best = (0.0, 0)
            for side, d in dirs:
                f = delta.dot(d) / d.length_squared
                if f > best[0]:
                    best = (f, side)
            f = min(best[0], 0.999)
            ut = i + best[1] * f
            co = Vector([float(np.interp(ut, u, pts[:, k])) for k in range(3)])
            g = gm.get(uid)
            if g is not None and i < len(g.points):
                g.points[i].co = co
            moved.append(co - orig)
        for uid, i, orig, k in self.slide_riders:
            g = gm.get(uid)
            if g is not None and i < len(g.points):
                g.points[i].co = orig + (moved[k] if k is not None else Vector())
        overlay.temp_2d[:] = []
        if context.area is not None:
            context.area.header_text_set('Slide along the curve   G: move')
        done(context, ob)

    def modal(self, context, event):
        if event.type == 'G' and event.value == 'PRESS':
            self.restore(context, self.ob)
            if self.sliding is None:
                self._slide_begin(context)
                self._slide(context, event)
            else:
                self.sliding = None
                if context.area is not None:
                    context.area.header_text_set(None)
                self.apply(context, self.ob, event)
        elif event.type == 'MOUSEMOVE':
            if self.sliding is not None:
                self._slide(context, event)
            else:
                self.apply(context, self.ob, event)
        elif self.sliding is not None and event.type in {'X', 'Y', 'Z'}:
            pass
        elif self.constrain_key(context, self.ob, event):
            pass
        elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            if self.sliding is not None:
                self._slide(context, event)
            else:
                self.apply(context, self.ob, event)
            self.end_move(context)
            return {'FINISHED'}
        elif event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.end_move(context)
            self.restore(context, self.ob)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


class STYLIST_OT_rotate(Operator, MoveState):
    bl_idname = 'stylist.rotate'
    bl_label = 'Rotate Points'
    bl_description = ('Rotate the selected points around their middle with the mouse. Press X, Y or Z to rotate around '
                      "that axis (again: the hair's own axis). With one point selected, turn the curve's mesh around "
                      'the curve at that point instead. Click to confirm')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context) and in_view3d(context)

    def invoke(self, context, event):
        self.ob = core.get_hair(context)
        h = self.ob.stylist
        if not self.begin(context, self.ob, view.mouse(event)):
            self.report({'INFO'}, 'Select points to rotate first')
            return {'CANCELLED'}
        sel = [Vector(p.co) for g in h.guides if core.editable(h, g) for p in g.points if p.select]
        self.mv_center = sum(sel, Vector()) / len(sel)
        self.angle = 0.0
        self.prev = None
        # one point (or points all on one spot): nothing to turn around, so turn the mesh at that point (its tilt)
        tol = core.head_size(h.head) * 1e-5
        self.tilt = None
        if all((c - self.mv_center).length <= tol for c in sel):
            self.tilt = []
            for g in h.guides:
                if not core.editable(h, g):
                    continue
                for i, p in enumerate(g.points):
                    if p.select:
                        P = core.coords(g)
                        a, b = P[max(i - 1, 0)], P[min(i + 1, len(P) - 1)]
                        self.tilt.append((g.uid, i, p.tilt, Vector(b - a).normalized()))
        context.window_manager.modal_handler_add(self)
        self._apply_rot(context, event)
        return {'RUNNING_MODAL'}

    def _screen_center(self, context):
        xy, ok = view.screen(context, self.ob, [self.mv_center])
        return Vector(xy[0]) if ok[0] else None

    def _apply_rot(self, context, event):
        from mathutils import Matrix
        ob = self.ob
        c2 = self._screen_center(context)
        m = view.mouse(event)
        if c2 is not None and (m - c2).length > 2:
            a = m - c2
            ang = math.atan2(a.y, a.x)
            if self.prev is not None:
                d = ang - self.prev
                d = (d + math.pi) % (2 * math.pi) - math.pi
                self.angle += d
            self.prev = ang
        # turning on screen anticlockwise turns the points anticlockwise as seen
        rv3d = context.region_data
        toward = ob.matrix_world.inverted().to_3x3() @ (rv3d.view_rotation @ Vector((0.0, 0.0, 1.0)))
        if self.mv_axis is None:
            axis = toward.normalized()
        else:
            axis = self._axis_dir(ob)
        gm = core.guide_map(ob.stylist)
        if self.tilt is not None:
            for uid, i, t0, tan in self.tilt:
                g = gm.get(uid)
                if g is not None and i < len(g.points):
                    g.points[i].tilt = t0 + (self.angle if tan.dot(toward) >= 0 else -self.angle)
            overlay.temp_2d[:] = [('LINE', (tuple(c2), tuple(m)), (1, 1, 1, 0.6))] if c2 is not None else []
            if context.area is not None:
                context.area.header_text_set(f'Tilt {math.degrees(self.angle):.1f}\u00b0')
            done(context, ob)
            return
        ang = self.angle if axis.dot(toward) >= 0 else -self.angle
        R = Matrix.Rotation(ang, 3, axis)
        for uid, i, orig in self.mv_items:
            g = gm.get(uid)
            if g is not None and i < len(g.points):
                g.points[i].co = self.mv_center + R @ (orig - self.mv_center)
        lines = []
        if c2 is not None:
            lines.append(('LINE', (tuple(c2), tuple(m)), (1, 1, 1, 0.6)))
        if self.mv_axis is not None:
            self._show_axis(context, ob)
            lines += overlay.temp_2d[:]
        overlay.temp_2d[:] = lines
        if context.area is not None:
            what = '' if self.mv_axis is None else f'  around {self.mv_axis[1].lower()} {"XYZ"[self.mv_axis[0]]}'
            context.area.header_text_set(f'Rotate {math.degrees(self.angle):.1f}\u00b0{what}')
        done(context, ob)

    def modal(self, context, event):
        if event.type == 'MOUSEMOVE':
            self._apply_rot(context, event)
        elif event.type in {'X', 'Y', 'Z'} and event.value == 'PRESS':
            k = 'XYZ'.index(event.type)
            cur = self.mv_axis
            if cur is None or cur[0] != k:
                self.mv_axis = (k, 'GLOBAL')
            elif cur[1] == 'GLOBAL':
                self.mv_axis = (k, 'LOCAL')
            else:
                self.mv_axis = None
            self._apply_rot(context, event)
        elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            self.end_move(context)
            return {'FINISHED'}
        elif event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.end_move(context)
            if self.tilt is not None:
                gm = core.guide_map(self.ob.stylist)
                for uid, i, t0, _tan in self.tilt:
                    if uid in gm and i < len(gm[uid].points):
                        gm[uid].points[i].tilt = t0
            self.restore(context, self.ob)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


class STYLIST_OT_resize(Operator, MoveState):
    bl_idname = 'stylist.resize'
    bl_label = 'Scale Points'
    bl_description = ('Scale the positions of the selected points around their middle with the mouse, as for curve '
                      "points. Press X, Y or Z to scale along that axis only (again: the hair's own axis). With one "
                      "point selected, scale the curve's mesh there instead (X: width, Y: thickness). Click to confirm")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context) and in_view3d(context)

    def invoke(self, context, event):
        self.ob = core.get_hair(context)
        h = self.ob.stylist
        sel = [Vector(p.co) for g in h.guides if core.editable(h, g) for p in g.points if p.select]
        if sel:
            c = sum(sel, Vector()) / len(sel)
            tol = core.head_size(h.head) * 1e-5
            if all((x - c).length <= tol for x in sel):
                # one point: there is nothing to spread apart, so scale the curve's mesh at it (X width, Y thickness)
                bpy.ops.stylist.scale('INVOKE_DEFAULT')
                return {'CANCELLED'}
        if not self.begin(context, self.ob, view.mouse(event)):
            self.report({'INFO'}, 'Select points to scale first')
            return {'CANCELLED'}
        self.mv_center = sum(sel, Vector()) / len(sel)
        xy, ok = view.screen(context, self.ob, [self.mv_center])
        self.c2 = Vector(xy[0]) if ok[0] else view.mouse(event)
        self.d0 = max((view.mouse(event) - self.c2).length, 1.0)
        context.window_manager.modal_handler_add(self)
        self._scale(context, event)
        return {'RUNNING_MODAL'}

    def _scale(self, context, event):
        ob = self.ob
        m = view.mouse(event)
        f = (m - self.c2).length / self.d0
        c = self.mv_center
        n = self._axis_dir(ob) if self.mv_axis is not None else None
        gm = core.guide_map(ob.stylist)
        for uid, i, orig in self.mv_items:
            g = gm.get(uid)
            if g is None or i >= len(g.points):
                continue
            if n is None:
                g.points[i].co = c + (orig - c) * f
            else:
                g.points[i].co = orig + n * ((orig - c).dot(n) * (f - 1.0))
        lines = [('LINE', (tuple(self.c2), tuple(m)), (1, 1, 1, 0.6))]
        if self.mv_axis is not None:
            self._show_axis(context, ob)
            lines += overlay.temp_2d[:]
        overlay.temp_2d[:] = lines
        if context.area is not None:
            what = '' if self.mv_axis is None else f'  along {self.mv_axis[1].lower()} {"XYZ"[self.mv_axis[0]]}'
            context.area.header_text_set(f'Scale {f:.3f}{what}')
        done(context, ob)

    def modal(self, context, event):
        if event.type == 'MOUSEMOVE':
            self._scale(context, event)
        elif event.type in {'X', 'Y', 'Z'} and event.value == 'PRESS':
            k = 'XYZ'.index(event.type)
            cur = self.mv_axis
            if cur is None or cur[0] != k:
                self.mv_axis = (k, 'GLOBAL')
            elif cur[1] == 'GLOBAL':
                self.mv_axis = (k, 'LOCAL')
            else:
                self.mv_axis = None
            self._scale(context, event)
        elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            self.end_move(context)
            return {'FINISHED'}
        elif event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.end_move(context)
            self.restore(context, self.ob)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


class STYLIST_OT_scale(Operator):
    bl_idname = 'stylist.scale'
    bl_label = 'Scale Width and Thickness'
    bl_description = ("Scale the width and thickness of the curve's mesh at the selected points with the mouse. "
                      'Press X for width only, Y for thickness only (again: both). Click to confirm')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context) and in_view3d(context)

    def invoke(self, context, event):
        self.ob = core.get_hair(context)
        h = self.ob.stylist
        self.items = [(g.uid, i, p.width, p.scale_y) for g in h.guides if core.editable(h, g)
                      for i, p in enumerate(g.points) if p.select]
        if not self.items:
            self.report({'INFO'}, 'Select points to scale first')
            return {'CANCELLED'}
        gm = core.guide_map(h)
        centre = sum((Vector(gm[u].points[i].co) for u, i, _w, _y in self.items), Vector()) / len(self.items)
        xy, ok = view.screen(context, self.ob, [centre])
        self.c2 = Vector(xy[0]) if ok[0] else view.mouse(event)
        self.d0 = max((view.mouse(event) - self.c2).length, 1.0)
        self.which = 'XY'
        context.window_manager.modal_handler_add(self)
        self._apply(context, event)
        return {'RUNNING_MODAL'}

    def _apply(self, context, event):
        m = view.mouse(event)
        f = (m - self.c2).length / self.d0
        gm = core.guide_map(self.ob.stylist)
        for u, i, w0, y0 in self.items:
            g = gm.get(u)
            if g is None or i >= len(g.points):
                continue
            p = g.points[i]
            p.width = w0 * f if 'X' in self.which else w0
            p.scale_y = y0 * f if 'Y' in self.which else y0
        overlay.temp_2d[:] = [('LINE', (tuple(self.c2), tuple(m)), (1, 1, 1, 0.6))]
        if context.area is not None:
            what = {'XY': 'X and Y', 'X': 'X', 'Y': 'Y'}[self.which]
            context.area.header_text_set(f'Scale {what}: {f:.3f}')
        done(context, self.ob)

    def _end(self, context):
        overlay.clear_temp()
        if context.area is not None:
            context.area.header_text_set(None)
        overlay.redraw()

    def modal(self, context, event):
        if event.type == 'MOUSEMOVE':
            self._apply(context, event)
        elif event.type in {'X', 'Y'} and event.value == 'PRESS':
            self.which = 'XY' if self.which == event.type else event.type
            self._apply(context, event)
        elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            self._end(context)
            return {'FINISHED'}
        elif event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            gm = core.guide_map(self.ob.stylist)
            for u, i, w0, y0 in self.items:
                if u in gm and i < len(gm[u].points):
                    gm[u].points[i].width, gm[u].points[i].scale_y = w0, y0
            self._end(context)
            done(context, self.ob)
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
        if h.mode == 'CURVES' and context.scene.stylist.snap:
            build.snap_join(h, g.uid)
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
    y = core.point_scale_y(g)
    k = int(np.floor(u_cut + 1e-9))
    k = max(0, min(k, len(P) - 2))
    f = u_cut - k
    wc = w[k] + (w[k + 1] - w[k]) * f
    tc = t[k] + (t[k + 1] - t[k]) * f
    yc = y[k] + (y[k + 1] - y[k]) * f
    root_idx = list(range(0, k + 1))
    tip_idx = list(range(k + 1, len(P)))
    if f < 1e-3 and k > 0:
        root_idx = root_idx[:-1]
    if f > 1 - 1e-3 and len(tip_idx) > 1:
        tip_idx = tip_idx[1:]
    root = [(P[i], w[i], t[i], y[i]) for i in root_idx] + [(co_cut, wc, tc, yc)]
    tip = [(co_cut, wc, tc, yc)] + [(P[i], w[i], t[i], y[i]) for i in tip_idx]
    # arms growing from the part towards the tip go with it
    uid = g.uid
    gm = core.guide_map(h)
    Rp = np.array([x[0] for x in root])
    Tp = np.array([x[0] for x in tip])
    tip_arms = [a.uid for a in h.guides if a.parent == uid and core.is_arm(a, gm) and
                np.linalg.norm(Tp - np.array(a.points[0].co), axis=1).min() <
                np.linalg.norm(Rp - np.array(a.points[0].co), axis=1).min()]
    new = None
    if not delete_tip and len(tip) >= 2:
        new = core.add_guide(h, [x[0] for x in tip], g.group, like=g)
        # adding to the collection can move it in memory: find g again
        g = core.guide_map(h)[uid]
        for p, x in zip(new.points, tip):
            p.width, p.tilt, p.scale_y = float(x[1]), float(x[2]), float(x[3])
    gm = core.guide_map(h)
    for a in tip_arms:
        gm[a].parent = new.uid if new is not None else 0
    core.set_coords(g, np.array([x[0] for x in root]))
    for p, x in zip(g.points, root):
        p.width, p.tilt, p.scale_y, p.select = float(x[1]), float(x[2]), float(x[3]), False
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
        h = ob.stylist
        for g in core.selected_guides(h):
            for x in core.family(h, g):
                for p in x.points:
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
            if g.parent and len(g.points) and g.points[0].select:
                g.parent = 0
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
        gm = core.guide_map(ob.stylist)
        for g in core.selected_guides(ob.stylist):
            if core.is_arm(g, gm):
                continue
            data = [(tuple(p.co), p.width, p.tilt, p.scale_y, p.select) for p in g.points]
            for p, d in zip(g.points, reversed(data)):
                p.co, p.width, p.tilt, p.scale_y, p.select = d
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_subdivide(_Edit):
    bl_idname = 'stylist.subdivide'
    bl_label = 'Add Points'
    bl_description = 'Add a point between every pair of neighbouring selected points'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        gm = core.guide_map(h)
        tol = core.head_size(h.head) * 1e-5
        picked = [Vector(p.co) for g in h.guides if core.editable(h, g) for p in g.points if p.select]
        count = 0
        for g in core.selected_guides(h):
            P = core.coords(g)
            w, t = core.point_arrays(g)
            y = core.point_scale_y(g)
            sel = [p.select for p in g.points]
            if core.is_arm(g, gm) and not sel[0]:
                # an arm's first point is hidden under its parent's point: selecting that point selects it
                sel[0] = any((Vector(g.points[0].co) - c).length <= tol for c in picked)
            pts, u = geom.spline(P, 16)
            if len(P) == 2:
                u = u * 1.0
            rows = []
            new_at = []
            for i in range(len(P)):
                new_at.append(len(rows))
                rows.append((P[i], w[i], t[i], sel[i], y[i]))
                if i + 1 < len(P) and sel[i] and sel[i + 1]:
                    um = i + 0.5 if len(P) > 2 else 0.5
                    co = np.array([np.interp(um, u, pts[:, k]) for k in range(3)])
                    rows.append((co, (w[i] + w[i + 1]) / 2, (t[i] + t[i + 1]) / 2, True, (y[i] + y[i + 1]) / 2))
                    count += 1
            core.set_coords(g, np.array([r[0] for r in rows]))
            for p, r in zip(g.points, rows):
                p.width, p.tilt, p.select, p.scale_y = float(r[1]), float(r[2]), bool(r[3]), float(r[4])
            # fills stay on the points they were made between
            old = np.arange(len(P), dtype=float)
            for wl in h.walls:
                for side in ('a', 'b'):
                    if getattr(wl, side) == g.uid:
                        for key in ('u' + side + '0', 'u' + side + '1'):
                            u0 = getattr(wl, key)
                            if u0 >= 0:
                                setattr(wl, key, float(np.interp(u0, old, new_at)))
                for si, key in ((0, 'pa'), (1, 'pb')):
                    if getattr(wl, key):
                        path = [(u, float(np.interp(x, old, new_at)) if u == g.uid and x >= 0 else x,
                                 float(np.interp(y, old, new_at)) if u == g.uid and y >= 0 else y)
                                for u, x, y in build.fill_path(wl, si)]
                        setattr(wl, key, build.path_text(path))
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
    bl_description = ('Add a new point past the tip (or past the root, if the root is selected) and move it with the mouse. '
                      'With only middle points selected, grow a branch of the same guide from each of them instead')

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        gm = core.guide_map(h)
        made = []
        grow = []       # (guide uid, point index) to branch from
        for g in core.selected_guides(h):
            if len(g.points) < 2:
                continue
            n = len(g.points)
            arm = core.is_arm(g, gm)
            ends = g.points[n - 1].select or (g.points[0].select and not arm)
            if not ends and h.mode == 'CURVES':
                grow += [(g.uid, i) for i in range(1 if arm else 0, n - 1) if g.points[i].select]
                continue
            at_root = g.points[0].select and not g.points[n - 1].select and not arm
            a = Vector(g.points[0 if at_root else n - 1].co)
            b = Vector(g.points[1 if at_root else n - 2].co)
            like = g.points[0 if at_root else n - 1]
            w, t, y = like.width, like.tilt, like.scale_y
            p = g.points.add()
            p.co = a + (a - b) * 0.6
            p.width, p.tilt, p.scale_y = w, t, y
            if at_root:
                g.points.move(len(g.points) - 1, 0)
                build.shift_fills(h, g.uid)
            made.append((g.uid, 0 if at_root else len(g.points) - 1))
        bvh = core.head_bvh(h.head)
        for uid, i in grow:
            g = core.guide_map(h)[uid]
            P = core.coords(g)
            a = P[i]
            tan = geom.unit(P[i + 1] - P[i - 1] if i > 0 else P[i + 1] - P[i])
            side = np.cross(tan, core.outward(bvh, [a])[0])
            side = geom.unit(side) if np.linalg.norm(side) > 1e-9 else geom.any_perp(tan)
            seg = float(np.mean([np.linalg.norm(P[j + 1] - P[j]) for j in range(max(i - 1, 0), min(i + 1, len(P) - 1))]))
            tip = a + geom.unit(tan + side) * seg * 0.8
            w, t, y = g.points[i].width, g.points[i].tilt, g.points[i].scale_y
            arm = core.add_arm(h, g, [a, tip])
            for p in arm.points:
                p.width, p.tilt, p.scale_y = w, t, y
            made.append((arm.uid, 1))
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
    bl_description = 'Copy the selected guides, with their settings and the fills between them, and move the copies'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        src = [g.uid for g in core.selected_guides(h)]
        if not src:
            self.report({'INFO'}, words.say('Select guides to duplicate', context))
            return {'CANCELLED'}
        mapping = {}
        parents = {g.uid: g.parent for g in h.guides}
        for uid in src:
            g = core.guide_map(h)[uid]
            P = core.coords(g)
            w, t = core.point_arrays(g)
            y = core.point_scale_y(g)
            new = core.add_guide(h, P, g.group, like=core.guide_map(h)[uid])
            for p, wi, ti, yi in zip(new.points, w, t, y):
                p.width, p.tilt, p.scale_y = float(wi), float(ti), float(yi)
            mapping[uid] = new.uid
        gm = core.guide_map(h)
        for uid, nu in mapping.items():
            gm[nu].parent = mapping.get(parents.get(uid, 0), 0)
        for i in range(len(h.walls)):
            w = h.walls[i]
            if w.a in mapping and w.b in mapping:
                vals = (w.segments, w.bulge, w.offset, mapping[w.a], mapping[w.b], w.ua0, w.ua1, w.ub0, w.ub1,
                        build.path_text([(mapping.get(u, u), x, y) for u, x, y in build.fill_path(w, 0)]),
                        build.path_text([(mapping.get(u, u), x, y) for u, x, y in build.fill_path(w, 1)]))
                nw = h.walls.add()
                (nw.segments, nw.bulge, nw.offset, nw.a, nw.b, nw.ua0, nw.ua1, nw.ub0, nw.ub1,
                 nw.pa, nw.pb) = vals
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


def _close_points(h, cos, skip, tol):
    """Points lying on any of `cos` (arms growing there), other than those in `skip`: (guide uid, index)."""
    out = []
    for g in h.guides:
        for i, p in enumerate(g.points):
            if (g.uid, i) in skip:
                continue
            if any((Vector(p.co) - c).length <= tol for c in cos):
                out.append((g.uid, i))
    return out


def _reverse(g):
    data = [(tuple(p.co), p.width, p.tilt, p.scale_y, p.select, p.order) for p in g.points]
    for p, d in zip(g.points, reversed(data)):
        p.co, p.width, p.tilt, p.scale_y, p.select, p.order = d


class STYLIST_OT_merge(_Edit):
    bl_idname = 'stylist.merge'
    bl_label = 'Merge'
    bl_description = ('Make the selected points one point: at the first or last one selected, or at their middle. '
                      'The ends of two guides join them into one guide; an end merged onto the middle of another '
                      'guide becomes a branch of it')

    at: EnumProperty(name='At', items=[('FIRST', 'At First', 'Merge at the point selected first'),
                                       ('LAST', 'At Last', 'Merge at the point selected last'),
                                       ('CENTER', 'At Center', 'Merge at the middle of the selected points')])

    def invoke(self, context, event):
        if self.properties.is_property_set('at'):
            return self.execute(context)

        def draw(menu, _context):
            menu.layout.operator_enum('stylist.merge', 'at')

        context.window_manager.popup_menu(draw, title='Merge')
        return {'CANCELLED'}

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        gm = core.guide_map(h)
        tol = core.head_size(h.head) * 1e-5
        sel = [(g.uid, i, p.order, Vector(p.co)) for g in h.guides if core.editable(h, g)
               for i, p in enumerate(g.points) if p.select]
        if len(sel) < 2:
            self.report({'INFO'}, 'Select two points to merge')
            return {'CANCELLED'}
        if self.at == 'FIRST':
            target = min(sel, key=lambda x: x[2])[3]
        elif self.at == 'LAST':
            target = max(reversed(sel), key=lambda x: x[2])[3]
        else:
            target = sum((x[3] for x in sel), Vector()) / len(sel)
        chosen = {(u, i) for u, i, _o, _c in sel}
        # arms growing from a merged point stay on it
        riders = _close_points(h, [x[3] for x in sel], chosen, tol)
        uids = list(dict.fromkeys(u for u, _i, _o, _c in sel))
        what = 'Merged'
        if len(uids) == 1:
            g = gm[uids[0]]
            idx = sorted(i for _u, i, _o, _c in sel)
            g.points[idx[0]].co = target
            for i in reversed(idx[1:]):
                g.points.remove(i)
            if len(g.points) < 2:
                core.remove_guides(h, [g.uid])
        elif len(sel) == 2:
            what = self._two(h, gm, sel[0][:2], sel[1][:2], target)
        else:
            for u, i, _o, _c in sel:
                gm[u].points[i].co = target
            what = 'Welded'
        gm = core.guide_map(h)
        for u, i in riders:
            g = gm.get(u)
            if g is not None and i < len(g.points):
                g.points[i].co = target
        self.report({'INFO'}, words.say(what, context))
        done(context, ob)
        return {'FINISHED'}

    def _two(self, h, gm, pa, pb, target):
        A, B = gm[pa[0]], gm[pb[0]]
        if core.root_of(h, A, gm).uid == core.root_of(h, B, gm).uid:
            A.points[pa[1]].co = target
            B.points[pb[1]].co = target
            return 'Welded: both points are on the same guide'

        def kind(g, i):
            if i == len(g.points) - 1:
                return 'TIP'
            if i == 0 and not core.is_arm(g, gm):
                return 'ROOT'
            return 'MID'

        ka, kb = kind(A, pa[1]), kind(B, pb[1])
        if ka != 'MID' and kb != 'MID':
            # join: X keeps the merged point as its tip, Y follows it from its root
            best = None
            for X, kx, Y, ky in ((A, ka, B, kb), (B, kb, A, ka)):
                if core.is_arm(Y, gm) or (kx == 'ROOT' and core.is_arm(X, gm)):
                    continue
                flips = (kx == 'ROOT') + (ky == 'TIP')
                if best is None or flips < best[0]:
                    best = (flips, X, kx, Y, ky)
            if best is not None:
                _f, X, kx, Y, ky = best
                if kx == 'ROOT':
                    _reverse(X)
                if ky == 'TIP':
                    _reverse(Y)
                xu, yu = X.uid, Y.uid
                rows = [(tuple(p.co), p.width, p.tilt, p.scale_y) for p in Y.points][1:]
                X.points[len(X.points) - 1].co = target
                for co, w, t, y in rows:
                    p = X.points.add()
                    p.co, p.width, p.tilt, p.scale_y = co, w, t, y
                for g in h.guides:
                    if g.parent == yu:
                        g.parent = xu
                core.remove_guides(h, [yu])
                return 'Joined into one guide'
        elif ka != 'MID' or kb != 'MID':
            E, ke, M, ie, im = (A, ka, B, pa[1], pb[1]) if ka != 'MID' else (B, kb, A, pb[1], pa[1])
            if not core.is_arm(E, gm):
                if ke == 'TIP':
                    _reverse(E)
                E.points[0].co = target
                M.points[im].co = target
                E.parent = M.uid
                for x in core.family(h, E):
                    x.group = M.group
                return 'Made a branch'
        A.points[pa[1]].co = target
        B.points[pb[1]].co = target
        return 'Welded: these points cannot become one guide'


class STYLIST_OT_split_end(_Edit):
    bl_idname = 'stylist.split_end'
    bl_label = 'Split End'
    bl_description = 'Split each selected tip into two tips. The guide and its mesh stay one piece and fork there'

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return super().poll(context) and ob.stylist.mode == 'CURVES'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        bvh = core.head_bvh(h.head)
        tips = [g.uid for g in core.selected_guides(h) if len(g.points) >= 2 and g.points[len(g.points) - 1].select]
        if not tips:
            self.report({'INFO'}, words.say('Select the tip of a guide', context))
            return {'CANCELLED'}
        new_tips = []
        for uid in tips:
            g = core.guide_map(h)[uid]
            n = len(g.points)
            P = core.coords(g)
            a, t = P[n - 2], P[n - 1]
            seg = float(np.linalg.norm(t - a))
            tan = geom.unit(t - a) if seg > 1e-9 else np.array([0.0, 0.0, -1.0])
            side = np.cross(tan, core.outward(bvh, [t])[0])
            side = geom.unit(side) if np.linalg.norm(side) > 1e-9 else geom.any_perp(tan)
            root = core.root_of(h, g)
            # each tip goes to the middle of its half of the lock, a little further out
            size = root.card.width * 0.3 if h.mode == 'CARDS' else root.lock.radius * 0.6
            d = min(size, seg * 0.4)
            g.points[n - 1].co = t + side * d
            src_a, src_t = g.points[n - 2], g.points[n - 1]
            ya, yt = src_a.scale_y, src_t.scale_y
            wa, ta = src_a.width, src_a.tilt
            wt, tt = src_t.width, src_t.tilt
            arm = core.add_arm(h, g, [a, t - side * d])
            arm.points[0].width, arm.points[0].tilt, arm.points[0].scale_y = wa, ta, ya
            arm.points[1].width, arm.points[1].tilt, arm.points[1].scale_y = wt, tt, yt
            new_tips += [(uid, n - 1), (arm.uid, 1)]
        core.deselect_all(h)
        gm = core.guide_map(h)
        for uid, i in new_tips:
            gm[uid].points[i].select = True
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_point_copy(_Edit):
    bl_idname = 'stylist.point_copy'
    bl_label = 'Copy to Selected Points'
    bl_description = 'Give every selected point the Scale X, Scale Y and tilt of the first selected point'

    def execute(self, context):
        ob = core.get_hair(context)
        pts = [p for g in core.selected_guides(ob.stylist) for p in g.points if p.select]
        if len(pts) < 2:
            return {'CANCELLED'}
        for p in pts[1:]:
            core.copy_point(pts[0], p)
        done(context, ob)
        return {'FINISHED'}


CLASSES = (STYLIST_OT_select, STYLIST_OT_move, STYLIST_OT_rotate, STYLIST_OT_resize, STYLIST_OT_scale, STYLIST_OT_draw, STYLIST_OT_brush, STYLIST_OT_brush_size, STYLIST_OT_scissors,
           STYLIST_OT_select_all, STYLIST_OT_select_linked, STYLIST_OT_delete, STYLIST_OT_reverse, STYLIST_OT_subdivide,
           STYLIST_OT_trim, STYLIST_OT_extend, STYLIST_OT_duplicate, STYLIST_OT_point_copy,
           STYLIST_OT_merge, STYLIST_OT_split_end)
