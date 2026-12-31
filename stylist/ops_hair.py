# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair-level operators: head, new hair, groups, symmetry, connected edges, hair from one curve, UVs."""

import json
import math
import os

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy.types import Operator
from mathutils import Vector

from . import build, core, geom, keep, materials, overlay, texture_ops
from .ops_edit import done, hair_poll

GROUP_COLOURS = [(0.35, 0.2, 0.1), (0.8, 0.55, 0.2), (0.15, 0.3, 0.6), (0.6, 0.15, 0.2), (0.2, 0.5, 0.3), (0.5, 0.3, 0.6)]


class STYLIST_OT_set_head(Operator):
    bl_idname = 'stylist.set_head'
    bl_label = 'Set Head'
    bl_description = 'Use the selected mesh as the head that hair is drawn on'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.object
        return ob is not None and ob.type == 'MESH' and not ob.stylist.is_hair

    def execute(self, context):
        context.scene.stylist.head = context.object
        core.clear_cache()
        return {'FINISHED'}


class STYLIST_OT_new_hair(Operator):
    bl_idname = 'stylist.new_hair'
    bl_label = 'New Hair'
    bl_description = 'Start a new hair on the head'
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(name='Mode', items=[
        ('CURVES', 'Curve Hair', 'Anime-style hair: locks built from curves as a quad mesh'),
        ('CARDS', 'Hair Cards', 'Flat strips, each showing a lock from a strand texture')])

    @classmethod
    def poll(cls, context):
        return context.scene.stylist.head is not None

    def execute(self, context):
        st = context.scene.stylist
        head = st.head
        name = 'Curve Hair' if self.mode == 'CURVES' else 'Hair Cards'
        me = bpy.data.meshes.new(name)
        ob = bpy.data.objects.new(name, me)
        coll = head.users_collection[0] if head.users_collection else context.collection
        coll.objects.link(ob)
        ob.parent = head
        h = ob.stylist
        h.is_hair = True
        h.mode = self.mode
        h.head = head
        size = core.head_size(head)
        h.surface_offset = size * 0.008
        h.in_front = self.mode == 'CURVES'   # curves sit inside their locks, so show them through the hair
        h.loop_step = size / 24
        lk = h.lock_defaults
        lk.radius = size * 0.03
        lk.curl_radius = size * 0.05
        h.card_defaults.width = size * 0.14
        core.add_group(h, 'Hair', GROUP_COLOURS[0])
        if self.mode == 'CARDS':
            texture_ops.add_variant(h, 'DENSE')
            texture_ops.regenerate(ob, immediate=True)
        build.rebuild(ob)
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        st.active_hair = ob
        overlay.tag()
        return {'FINISHED'}


class STYLIST_OT_rebuild(Operator):
    bl_idname = 'stylist.rebuild'
    bl_label = 'Refresh'
    bl_description = 'Rebuild the hair from its guides. Use this after changing the head mesh'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context)

    def execute(self, context):
        core.clear_cache()
        ob = core.get_hair(context)
        build.rebuild(ob, ask_all=True)
        done(context, ob, mesh=False)
        return {'FINISHED'}


class STYLIST_OT_replace_edits(Operator):
    bl_idname = 'stylist.replace_edits'
    bl_label = 'Replace Mesh Edits'
    bl_description = 'Build the mesh of these hair curves again, replacing the edits made to it'
    bl_options = {'UNDO', 'INTERNAL'}

    name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(
            self, event, title='Replace your mesh edits?', confirm_text='Replace',
            message='This change needs a new mesh for hair you edited by hand. Cancel keeps your edits and undoes the change.')

    def execute(self, context):
        ob = bpy.data.objects.get(self.name)
        if ob is None:
            return {'CANCELLED'}
        keep.replace_edits(ob)
        done(context, ob, mesh=False)
        return {'FINISHED'}

    def cancel(self, context):
        name = self.name

        def back():
            ob = bpy.data.objects.get(name)
            if ob is not None and name in keep.waiting:
                keep.keep_edits(ob)
                overlay.tag()
                overlay.redraw()
                bpy.ops.ed.undo_push(message='Keep Mesh Edits')
        bpy.app.timers.register(back, first_interval=0.0)


# ---------------------------------------------------------------- groups

class _Hair(Operator):
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hair_poll(context)


class STYLIST_OT_group_add(_Hair):
    bl_idname = 'stylist.group_add'
    bl_label = 'Add Group'
    bl_description = 'Add a group. New guides go into the selected group'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        n = len(h.groups)
        core.add_group(h, f'Group {n + 1}', GROUP_COLOURS[n % len(GROUP_COLOURS)])
        h.active_group = n
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_group_remove(_Hair):
    bl_idname = 'stylist.group_remove'
    bl_label = 'Remove Group'
    bl_description = 'Delete the selected group and every guide in it'

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and len(ob.stylist.groups) > 1

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        grp = core.active_group(h)
        core.remove_guides(h, [g.uid for g in h.guides if g.group == grp.uid])
        h.groups.remove(h.active_group)
        h.active_group = max(0, min(h.active_group, len(h.groups) - 1))
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_group_assign(_Hair):
    bl_idname = 'stylist.group_assign'
    bl_label = 'Move to Group'
    bl_description = 'Move the selected guides into the selected group'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        grp = core.active_group(h)
        for g in core.selected_guides(h):
            for x in core.family(h, g):
                x.group = grp.uid
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_group_select(_Hair):
    bl_idname = 'stylist.group_select'
    bl_label = 'Select Group'
    bl_description = 'Select every guide in the selected group'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        grp = core.active_group(h)
        core.deselect_all(h)
        for g in h.guides:
            if g.group == grp.uid:
                for p in g.points:
                    p.select = True
        done(context, ob, mesh=False)
        return {'FINISHED'}


class STYLIST_OT_snap_mirror(_Hair):
    bl_idname = 'stylist.snap_mirror'
    bl_label = 'Snap to Mirror Plane'
    bl_description = 'Move the selected points onto the middle of the head, so mirrored halves meet exactly'

    def execute(self, context):
        ob = core.get_hair(context)
        n = 0
        for g in core.selected_guides(ob.stylist):
            for p in g.points:
                if p.select:
                    p.co[0] = 0.0
                    n += 1
        if not n:
            return {'CANCELLED'}
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_apply_symmetry(_Hair):
    bl_idname = 'stylist.apply_symmetry'
    bl_label = 'Apply Symmetry'
    bl_description = 'Turn the mirror image of the selected group into real guides you can edit separately'

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        if ob is None:
            return False
        grp = core.active_group(ob.stylist)
        return grp is not None and grp.mirror

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        grp = core.active_group(h)
        uid_grp = grp.uid
        tol = core.head_size(h.head) * 1e-5
        mapping = {}
        for uid in [g.uid for g in h.guides if g.group == uid_grp]:
            g = core.guide_map(h)[uid]
            P = core.coords(g)
            w, t = core.point_arrays(g)
            y = core.point_scale_y(g)
            if np.all(np.abs(P[:, 0]) < tol):
                mapping[uid] = uid      # a guide lying on the mirror plane is its own image
                continue
            P = P.copy()
            P[:, 0] *= -1
            new = core.add_guide(h, P, uid_grp, like=g)
            for p, wi, ti, yi in zip(new.points, w, t, y):
                p.width, p.tilt, p.scale_y = float(wi), float(-ti), float(yi)
            mapping[uid] = new.uid
        gm = core.guide_map(h)
        for uid, nu in mapping.items():
            if nu != uid and gm[uid].parent in mapping:
                gm[nu].parent = mapping[gm[uid].parent]
        for i in range(len(h.walls)):
            w = h.walls[i]
            if w.a in mapping and w.b in mapping and (mapping[w.a] != w.a or mapping[w.b] != w.b):
                vals = (w.segments, w.bulge, w.offset, mapping[w.a], mapping[w.b], w.ua0, w.ua1, w.ub0, w.ub1,
                        build.path_text([(mapping.get(u, u), x, y) for u, x, y in build.fill_path(w, 0)]),
                        build.path_text([(mapping.get(u, u), x, y) for u, x, y in build.fill_path(w, 1)]))
                nw = h.walls.add()
                (nw.segments, nw.bulge, nw.offset, nw.a, nw.b, nw.ua0, nw.ua1, nw.ub0, nw.ub1,
                 nw.pa, nw.pb) = vals
        core.group_by_uid(h, uid_grp).mirror = False
        done(context, ob)
        return {'FINISHED'}


# ---------------------------------------------------------------- curve hair: walls

def _curve_poll(context):
    ob = core.get_hair(context)
    return ob is not None and ob.stylist.mode == 'CURVES'


def _fill_paths(h):
    """The selected points of each of two hair curves as a path [(uid, first point, last point)] that can run
    on from a curve into a split or branch growing at its last selected point. None unless exactly two curves."""
    gm = core.guide_map(h)
    tol = core.head_size(h.head) * 1e-5

    def sel(g):
        idx = {i for i, p in enumerate(g.points) if p.select}
        if core.is_arm(g, gm):
            q = Vector(g.points[0].co)
            if any(p.select and (Vector(p.co) - q).length <= tol for p in gm[g.parent].points):
                idx.add(0)
        return idx

    out = []
    roots = [g for g in h.guides if not core.is_arm(g, gm) and core.editable(h, g)]
    for root in roots:
        fam = core.family(h, root, gm)
        picked = {g.uid: sel(g) for g in fam}
        if sum(len(v - ({0} if core.is_arm(gm[u], gm) else set())) for u, v in picked.items()) < 2:
            continue
        g = next((x for x in fam if picked[x.uid]), None)
        path = []
        i0 = min(picked[g.uid])
        while g is not None:
            idx = picked[g.uid]
            i = i0
            while i + 1 in idx:
                i += 1
            path.append((g.uid, i0, i))
            q = Vector(g.points[i].co)
            arms = [a for a in fam if a.parent == g.uid and core.is_arm(a, gm) and 1 in picked[a.uid]
                    and (Vector(a.points[0].co) - q).length <= tol and i + 1 not in idx]
            g = max(arms, key=lambda a: len(picked[a.uid]), default=None)
            i0 = 0
        path = [x for x in path if x[2] > x[1]]
        if path:
            out.append(path)
    return out if len(out) == 2 else None


class STYLIST_OT_wall_add(_Hair):
    bl_idname = 'stylist.wall_add'
    bl_label = 'Fill'
    bl_description = 'Fill between the selected points of two hair curves'

    @classmethod
    def poll(cls, context):
        return _curve_poll(context)

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        paths = _fill_paths(h)
        if paths is None:
            self.report({'INFO'}, 'Select two or more points on each of two hair curves')
            return {'CANCELLED'}
        pa, pb = paths
        gm = core.guide_map(h)

        def end(path, last):
            u, i0, i1 = path[-1] if last else path[0]
            return Vector(gm[u].points[i1 if last else i0].co)
        A0, A1, B0, B1 = end(pa, False), end(pa, True), end(pb, False), end(pb, True)
        if (A0 - B0).length + (A1 - B1).length > (A0 - B1).length + (A1 - B0).length:
            pb = [(u, i1, i0) for u, i0, i1 in reversed(pb)]
        a, b = pa[0][0], pb[0][0]
        w = next((x for x in h.walls if {x.a, x.b} == {a, b}), None)
        if w is None:
            w = h.walls.add()
        w.a, w.b = a, b
        w.ua0, w.ua1, w.ub0, w.ub1 = float(pa[0][1]), float(pa[0][2]), float(pb[0][1]), float(pb[0][2])
        w.pa, w.pb = build.path_text(pa), build.path_text(pb)
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_wall_remove(_Hair):
    bl_idname = 'stylist.wall_remove'
    bl_label = 'Unfill'
    bl_description = 'Remove the fill between the selected hair curves'

    @classmethod
    def poll(cls, context):
        return _curve_poll(context)

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        sel = {g.uid for g in core.selected_guides(h)}
        n = 0
        for i in reversed(range(len(h.walls))):
            if h.walls[i].a in sel and h.walls[i].b in sel:
                h.walls.remove(i)
                n += 1
        if not n:
            self.report({'INFO'}, 'No fill between the selected hair curves')
            return {'CANCELLED'}
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_wall_copy(_Hair):
    bl_idname = 'stylist.wall_copy'
    bl_label = 'Copy to Selected Fills'
    bl_description = 'Give every selected fill these settings'

    @classmethod
    def poll(cls, context):
        return _curve_poll(context)

    def execute(self, context):
        ob = core.get_hair(context)
        ws = selected_walls(ob.stylist)
        if len(ws) < 2:
            return {'CANCELLED'}
        for w in ws[1:]:
            w.segments, w.bulge, w.offset = ws[0].segments, ws[0].bulge, ws[0].offset
        done(context, ob)
        return {'FINISHED'}


def selected_walls(h):
    sel = {g.uid for g in core.selected_guides(h)}
    return [w for w in h.walls if w.a in sel and w.b in sel]


# ---------------------------------------------------------------- curve hair: profiles and details

class STYLIST_OT_profile_toggle(_Hair):
    bl_idname = 'stylist.profile_toggle'
    bl_label = 'Add Profile'
    bl_description = 'Sweep a cross-section along each selected curve, turning it into a lock on its own'

    enable: BoolProperty(default=True)

    @classmethod
    def poll(cls, context):
        return _curve_poll(context)

    def execute(self, context):
        ob = core.get_hair(context)
        sel = core.selected_guides(ob.stylist)
        if not sel:
            self.report({'INFO'}, 'Select one or more curves')
            return {'CANCELLED'}
        for g in sel:
            g.lock.use_profile = self.enable
        done(context, ob)
        return {'FINISHED'}


class STYLIST_OT_settings_copy(_Hair):
    bl_idname = 'stylist.settings_copy'
    bl_label = 'Copy Settings'
    bl_description = 'Copy the lock or card settings shown here to other guides'

    target: EnumProperty(items=[('SELECTED', 'Selected', 'Every selected line'), ('GROUP', 'Group', 'Every line in the same group'),
                                ('DEFAULT', 'Default', 'Use these settings for new lines you draw')])

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        src = active_guide(h)
        if src is None:
            return {'CANCELLED'}
        attr = 'card' if h.mode == 'CARDS' else 'lock'
        if self.target == 'DEFAULT':
            core.copy_props(getattr(src, attr), h.card_defaults if h.mode == 'CARDS' else h.lock_defaults)
            return {'FINISHED'}
        targets = core.selected_guides(h) if self.target == 'SELECTED' else [g for g in h.guides if g.group == src.group]
        for g in targets:
            if g.uid != src.uid:
                core.copy_props(getattr(src, attr), getattr(g, attr))
        done(context, ob)
        return {'FINISHED'}


def active_guide(h):
    """The guide whose settings the sidebar shows: the last one clicked if still selected, else the first selected."""
    gm = core.guide_map(h)
    sel = [core.root_of(h, g, gm) for g in core.selected_guides(h)]
    for g in sel:
        if g.uid == h.active_guide:
            return g
    return sel[0] if sel else None


class STYLIST_OT_split_ends(_Hair):
    bl_idname = 'stylist.split_ends'
    bl_label = 'Split Ends'
    bl_description = 'Split each selected profiled lock into two that part towards the tip'

    width: FloatProperty(name='Width', default=1.0, min=0.0, soft_max=4.0, description='How far apart the two tips end up, as a multiple of the lock size')
    start: FloatProperty(name='Start', default=0.5, min=0.0, max=0.95, subtype='FACTOR', description='Where along the lock the split begins')

    @classmethod
    def poll(cls, context):
        return _curve_poll(context)

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        bvh = core.head_bvh(h.head)
        in_wall = {u for w in h.walls for u in (w.a, w.b)}
        uids = [g.uid for g in core.selected_guides(h) if g.lock.use_profile and g.uid not in in_wall]
        if not uids:
            self.report({'INFO'}, 'Select one or more curves that have a profile')
            return {'CANCELLED'}
        core.deselect_all(h)
        for uid in uids:
            g = core.guide_map(h)[uid]
            n = max(len(g.points), 5)
            P = geom.trim_points(core.coords(g), 1.0, n)
            _T, S, _N = geom.frames_transport(P, core.outward(bvh, P[:1])[0])
            t = np.linspace(0, 1, n)
            x = np.clip((t - self.start) / max(1e-6, 1 - self.start), 0, 1)
            push = (x * x * (3 - 2 * x)) * self.width * g.lock.radius * 0.5
            radius = g.lock.radius
            for sign in (-1.0, 1.0):
                new = core.add_guide(h, P + S * (sign * push)[:, None], core.guide_map(h)[uid].group, like=core.guide_map(h)[uid])
                new.lock.radius = radius * 0.7
                for p in new.points:
                    p.select = True
        core.remove_guides(h, uids)
        done(context, ob)
        return {'FINISHED'}


# ---------------------------------------------------------------- custom profiles

def _preset_path():
    try:
        base = bpy.utils.extension_path_user(__package__, path='', create=True)
    except Exception:
        base = bpy.utils.user_resource('CONFIG', path='stylist', create=True)
    return os.path.join(base, 'profiles.json')


def save_profile_presets(scene):
    data = {p.name: [tuple(q.co) for q in p.points] for p in scene.stylist.profiles}
    try:
        old = {}
        if os.path.exists(_preset_path()):
            with open(_preset_path(), encoding='utf-8') as f:
                old = json.load(f)
        old.update(data)
        with open(_preset_path(), 'w', encoding='utf-8') as f:
            json.dump(old, f, indent=1)
        return True
    except Exception:
        return False


class STYLIST_OT_profile_new(Operator):
    bl_idname = 'stylist.profile_new'
    bl_label = 'New Profile'
    bl_description = 'Make your own cross-section, starting from a built-in one'
    bl_options = {'REGISTER', 'UNDO'}

    base: EnumProperty(name='Start From', items=[(k, geom.PROFILE_LABELS[k], '') for k in geom.PROFILES])

    def execute(self, context):
        st = context.scene.stylist
        p = st.profiles.add()
        name, n = 'Profile', 1
        while st.profiles.get(name if n == 1 else f'{name} {n}') is not None:
            n += 1
        p.name = name if n == 1 else f'{name} {n}'
        for co in geom.PROFILES[self.base]:
            p.points.add().co = co
        st.active_profile = len(st.profiles) - 1
        return {'FINISHED'}


class STYLIST_OT_profile_remove(Operator):
    bl_idname = 'stylist.profile_remove'
    bl_label = 'Remove Profile'
    bl_description = 'Delete the selected custom profile. Locks using it fall back to the diamond'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.stylist.profiles) > 0

    def execute(self, context):
        st = context.scene.stylist
        st.profiles.remove(st.active_profile)
        st.active_profile = max(0, min(st.active_profile, len(st.profiles) - 1))
        build.rebuild_all()
        return {'FINISHED'}


class STYLIST_OT_profile_point(Operator):
    bl_idname = 'stylist.profile_point'
    bl_label = 'Edit Profile Points'
    bl_description = 'Add a corner after the given one, or remove it'
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty()
    remove: BoolProperty(default=False)

    def execute(self, context):
        st = context.scene.stylist
        if not st.profiles:
            return {'CANCELLED'}
        p = st.profiles[st.active_profile]
        n = len(p.points)
        if self.remove:
            if n <= 3:
                self.report({'INFO'}, 'A profile needs at least three points')
                return {'CANCELLED'}
            p.points.remove(self.index)
        else:
            a = Vector(p.points[self.index].co)
            b = Vector(p.points[(self.index + 1) % n].co)
            q = p.points.add()
            q.co = (a + b) / 2
            p.points.move(len(p.points) - 1, self.index + 1)
        build.rebuild_all()
        return {'FINISHED'}


class STYLIST_OT_profile_save(Operator):
    bl_idname = 'stylist.profile_save'
    bl_label = 'Save as Preset'
    bl_description = 'Keep this file\'s custom profiles so they can be loaded into other files'
    bl_options = {'REGISTER'}

    def execute(self, context):
        if save_profile_presets(context.scene):
            self.report({'INFO'}, 'Profiles saved')
            return {'FINISHED'}
        self.report({'WARNING'}, 'Could not save the profiles')
        return {'CANCELLED'}


class STYLIST_OT_profile_load(Operator):
    bl_idname = 'stylist.profile_load'
    bl_label = 'Load Presets'
    bl_description = 'Add your saved profile presets to this file'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        st = context.scene.stylist
        try:
            with open(_preset_path(), encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            self.report({'INFO'}, 'No saved profiles yet')
            return {'CANCELLED'}
        for name, pts in data.items():
            if st.profiles.get(name) is None:
                p = st.profiles.add()
                p.name = name
                for co in pts:
                    p.points.add().co = co
        return {'FINISHED'}


class STYLIST_OT_generate_uv(_Hair):
    bl_idname = 'stylist.generate_uv'
    bl_label = 'Generate UVs'
    bl_description = ('Unroll every lock into a flat strip and pack them all into one square UV map. '
                      'Editing the hair afterwards clears the UVs; press again when you are done')

    @classmethod
    def poll(cls, context):
        return _curve_poll(context)

    def execute(self, context):
        ob = core.get_hair(context)
        if not ob.stylist.show_mesh:
            self.report({'INFO'}, 'Turn on Show Hair first')
            return {'CANCELLED'}
        if ob.mode in {'EDIT', 'SCULPT'}:
            self.report({'INFO'}, 'Go back to Object Mode first')
            return {'CANCELLED'}
        build.rebuild(ob, with_uv=True)
        if not ob.stylist.has_uv:
            self.report({'INFO'}, 'There are no locks to unwrap yet')
            return {'CANCELLED'}
        self.report({'INFO'}, f'UVs made for {len(ob.data.polygons)} faces')
        return {'FINISHED'}


CLASSES = (STYLIST_OT_set_head, STYLIST_OT_new_hair, STYLIST_OT_rebuild, STYLIST_OT_replace_edits, STYLIST_OT_group_add, STYLIST_OT_group_remove,
           STYLIST_OT_group_assign, STYLIST_OT_group_select, STYLIST_OT_snap_mirror, STYLIST_OT_apply_symmetry,
           STYLIST_OT_wall_add, STYLIST_OT_wall_remove, STYLIST_OT_wall_copy,
           STYLIST_OT_profile_toggle, STYLIST_OT_settings_copy, STYLIST_OT_generate_uv, STYLIST_OT_split_ends,
           STYLIST_OT_profile_new, STYLIST_OT_profile_remove, STYLIST_OT_profile_point, STYLIST_OT_profile_save,
           STYLIST_OT_profile_load)
