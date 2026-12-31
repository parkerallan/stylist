# SPDX-License-Identifier: GPL-3.0-or-later
"""The Stylist tab of the 3D viewport sidebar."""
import bpy
from bpy.types import Panel, UIList
from bl_ui.space_toolsystem_common import ToolSelectPanelHelper

from . import words, core, tools
from .ops_hair import active_guide, selected_walls


class _Panel(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Stylist'


def _hair(context):
    ob = core.get_hair(context)
    return (ob, ob.stylist) if ob is not None else (None, None)


class STYLIST_UL_groups(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, 'color', text='')
        row.prop(item, 'name', text='', emboss=False)
        row.prop(item, 'mirror', text='', icon='MOD_MIRROR')
        row.prop(item, 'locked', text='', icon='LOCKED' if item.locked else 'UNLOCKED', emboss=False)
        row.prop(item, 'visible', text='', icon='HIDE_OFF' if item.visible else 'HIDE_ON', emboss=False)


class STYLIST_UL_variants(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=str(index + 1))
        row.prop(item, 'name', text='', emboss=False)
        row.prop(item, 'count', text='Strands')
        row.operator('stylist.look_reset', text='', icon='LOOP_BACK', emboss=False).index = index


class STYLIST_UL_cards(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        n = sum(1 for g in data.guides[:index + 1] if not g.parent)
        row = layout.row(align=True)
        row.label(text=f'Card {n}')
        row.prop(item.card, 'look', text='')

    def filter_items(self, context, data, propname):
        flags = [self.bitflag_filter_item if not g.parent else 0 for g in data.guides]
        return flags, []


class STYLIST_UL_profiles(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.prop(item, 'name', text='', emboss=False)


class STYLIST_PT_main(_Panel):
    bl_label = 'Stylist'

    def draw(self, context):
        layout = self.layout
        st = context.scene.stylist
        active = _active_tool(context)
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for t in tools.TOOLS:
            grid.operator('wm.tool_set_by_id', text=t.bl_label.replace('Stylist ', ''), depress=t.bl_idname == active,
                          icon_value=ToolSelectPanelHelper._icon_value_from_icon_handle(t.bl_icon)).name = t.bl_idname
        col = layout.column(align=True)
        col.prop(st, 'head')
        col.operator('stylist.set_head', icon='USER')
        col = layout.column(align=True)
        col.label(text='New Hair:')
        row = col.row(align=True)
        row.operator('stylist.new_hair', text='Curve Hair', icon='CURVE_BEZCURVE').mode = 'CURVES'
        row.operator('stylist.new_hair', text='Hair Cards', icon='MESH_PLANE').mode = 'CARDS'
        ob, h = _hair(context)
        layout.separator()
        layout.prop(st, 'active_hair')
        if ob is None:
            layout.label(text='Set a head, then start a new hair', icon='INFO')
            return
        box = layout.box()
        box.label(text=('Curve Hair' if h.mode == 'CURVES' else 'Hair Cards') + f':  {h.tri_count} triangles', icon='MESH_DATA')
        row = box.row(align=True)
        row.prop(h, 'show_mesh', toggle=True)
        row.prop(h, 'in_front', toggle=True)
        box.prop(h, 'surface_offset')
        box.prop(h, 'keep_above')
        box.operator('stylist.rebuild', icon='FILE_REFRESH')


# the settings of each tool, shown while that tool is active
TOOL_SETTINGS = {
    'stylist.tool_select': ('slide',),
    'stylist.tool_draw': ('simplify',),
    'stylist.tool_scissors': ('scissors_delete',),
    'stylist.tool_brush': ('brush_size', 'brush_strength', 'brush_front_only', 'slide'),
}


def _active_tool(context):
    tool = context.workspace.tools.from_space_view3d_mode('OBJECT', create=False) if context.workspace else None
    return tool.idname if tool is not None else ''


class STYLIST_PT_tool(_Panel):
    bl_label = 'Tool Settings'

    @classmethod
    def poll(cls, context):
        return core.get_hair(context) is not None and _active_tool(context) in TOOL_SETTINGS

    def draw(self, context):
        col = self.layout.column()
        for name in TOOL_SETTINGS[_active_tool(context)]:
            col.prop(context.scene.stylist, name)


class STYLIST_PT_groups(_Panel):
    bl_label = 'Groups'

    @classmethod
    def poll(cls, context):
        return core.get_hair(context) is not None

    def draw(self, context):
        layout = self.layout
        ob, h = _hair(context)
        row = layout.row()
        row.template_list('STYLIST_UL_groups', '', h, 'groups', h, 'active_group', rows=3)
        col = row.column(align=True)
        col.operator('stylist.group_add', text='', icon='ADD')
        col.operator('stylist.group_remove', text='', icon='REMOVE')
        row = layout.row(align=True)
        row.operator('stylist.group_assign', icon='IMPORT')
        row.operator('stylist.group_select', icon='RESTRICT_SELECT_OFF')
        grp = core.active_group(h)
        if grp is not None:
            col = layout.column(align=True)
            col.prop(grp, 'mirror', icon='MOD_MIRROR')
            row = col.row(align=True)
            row.operator('stylist.snap_mirror')
            row.operator('stylist.apply_symmetry')


class STYLIST_PT_guides(_Panel):
    bl_label = 'Guides'
    _mode = 'CARDS'

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == cls._mode

    def draw(self, context):
        layout = self.layout
        ob, h = _hair(context)
        sel = core.selected_guides(h)
        pts = [p for g in sel for p in g.points if p.select]
        gm = core.guide_map(h)
        n_curves = sum(1 for g in h.guides if not core.is_arm(g, gm))
        n_sel = len({core.root_of(h, g, gm).uid for g in sel})
        layout.label(text=words.say(f'{n_curves} guides,  {n_sel} selected,  {len(pts)} points selected', context))
        col = layout.column(align=True)
        row = col.row(align=True)
        row.operator('stylist.extend', icon='FORWARD')
        row.operator('stylist.trim', text='Shorten').factor = 0.9
        row.operator('stylist.trim', text='Lengthen').factor = 1.1
        row = col.row(align=True)
        row.operator('stylist.subdivide', icon='PLUS')
        row.operator('stylist.reverse', icon='ARROW_LEFTRIGHT')
        row = col.row(align=True)
        row.operator('stylist.duplicate', icon='DUPLICATE')
        row.operator_menu_enum('stylist.merge', 'at', text='Merge', icon='AUTOMERGE_OFF')
        row.operator('stylist.split_end', icon='MOD_TRIANGULATE')
        if h.mode == 'CURVES':
            row = col.row(align=True)
            row.operator('stylist.wall_add', icon='MESH_GRID')
            row.operator('stylist.wall_remove', icon='X')
            col.prop(context.scene.stylist, 'snap')
        row = col.row(align=True)
        row.operator('stylist.select_all')
        row.operator('stylist.delete', icon='X')
        if pts:
            box = layout.box()
            box.label(text='Selected Point')
            box.prop(pts[0], 'width')
            box.prop(pts[0], 'tilt')
            if len(pts) > 1:
                box.operator('stylist.point_copy')
        if h.mode == 'CURVES':
            ws = selected_walls(h)
            if ws:
                box = layout.box()
                box.label(text=f'Fill ({len(ws)} selected)')
                box.prop(ws[0], 'segments')
                box.prop(ws[0], 'bulge')
                box.prop(ws[0], 'offset')
                if len(ws) > 1:
                    box.operator('stylist.wall_copy')


class STYLIST_PT_curves(STYLIST_PT_guides):
    bl_label = 'Curves'
    _mode = 'CURVES'


class STYLIST_PT_lock(_Panel):
    bl_label = 'Profile, Tips and Details'

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CURVES'

    def draw(self, context):
        layout = self.layout
        ob, h = _hair(context)
        g = active_guide(h)
        if g is None:
            layout.label(text='Select a curve to give it a profile', icon='INFO')
        else:
            lk = g.lock
            layout.prop(lk, 'use_profile', toggle=True, icon='MOD_SKIN')
            if lk.use_profile:
                def section(title, icon='NONE'):
                    box = layout.box()
                    box.label(text=title, icon=icon)
                    return box.column(align=True)
                col = section('Overall Shape', 'MOD_SKIN')
                col.prop(lk, 'profile', text='')
                if lk.profile == 'POLYGON':
                    col.prop(lk, 'sides')
                col.prop(lk, 'radius')
                col.prop(lk, 'thickness')
                col.prop(lk, 'taper_root')
                col.prop(lk, 'end_scale')
                col = section('Tip and Ends', 'SHARPCURVE')
                col.prop(lk, 'tip_style', text='')
                if lk.tip_style in ('POINT', 'CHISEL'):
                    col.prop(lk, 'tip_length')
                row = col.row(align=True)
                row.prop(lk, 'cap_root')
                row.prop(lk, 'cap_tip')
                col = section('Hair Type', 'FORCE_MAGNETIC')
                col.prop(lk, 'hair_type', text='')
                if lk.hair_type == 'WAVY':
                    col.prop(lk, 'wave_count')
                    col.prop(lk, 'wave_size')
                    col.prop(lk, 'wave_angle')
                    col.prop(lk, 'wave_start')
                elif lk.hair_type == 'CURLY':
                    col.prop(lk, 'curl_turns')
                    col.prop(lk, 'curl_radius')
                    col.prop(lk, 'curl_tighten')
                    col.prop(lk, 'curl_start')
                col = section('Noise', 'RNDCURVE')
                col.prop(lk, 'noise')
                col.prop(lk, 'noise_scale')
                col.prop(lk, 'noise_seed')
                col = section('Variation (each lock differs)', 'MOD_NOISE')
                col.prop(lk, 'vary_width')
                col.prop(lk, 'vary_length')
                col.prop(lk, 'vary_rotation')
                col.prop(lk, 'vary_seed')
                col = section('Braid', 'MOD_SCREW')
                col.prop(lk, 'braid')
                if lk.braid:
                    col.prop(lk, 'braid_strands')
                    col.prop(lk, 'braid_tightness')
                    col.prop(lk, 'braid_spread')
                layout.operator('stylist.split_ends', icon='MOD_TRIANGULATE')
                row = layout.row(align=True)
                row.label(text='Copy to:')
                row.operator('stylist.settings_copy', text='Selected').target = 'SELECTED'
                row.operator('stylist.settings_copy', text='Group').target = 'GROUP'
                row.operator('stylist.settings_copy', text='New Curves').target = 'DEFAULT'


class STYLIST_PT_profiles(_Panel):
    bl_label = 'Profile Editor'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CURVES'

    def draw(self, context):
        layout = self.layout
        st = context.scene.stylist
        row = layout.row()
        row.template_list('STYLIST_UL_profiles', '', st, 'profiles', st, 'active_profile', rows=2)
        col = row.column(align=True)
        col.operator_menu_enum('stylist.profile_new', 'base', text='', icon='ADD')
        col.operator('stylist.profile_remove', text='', icon='REMOVE')
        if st.profiles and st.active_profile < len(st.profiles):
            p = st.profiles[st.active_profile]
            layout.label(text='Corners, in order around the outline:')
            col = layout.column(align=True)
            for i, q in enumerate(p.points):
                row = col.row(align=True)
                row.prop(q, 'co', text='')
                op = row.operator('stylist.profile_point', text='', icon='ADD')
                op.index, op.remove = i, False
                op = row.operator('stylist.profile_point', text='', icon='REMOVE')
                op.index, op.remove = i, True
            layout.label(text='X: across the lock.  Y: away from the head.')
        row = layout.row(align=True)
        row.operator('stylist.profile_save', icon='FILE_TICK')
        row.operator('stylist.profile_load', icon='FILE_FOLDER')


class STYLIST_PT_mesh(_Panel):
    bl_label = 'Mesh'

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CURVES'

    def draw(self, context):
        layout = self.layout
        ob, h = _hair(context)
        col = layout.column(align=True)
        col.prop(h, 'loop_step')
        col.prop(h, 'deviation')
        col.prop(h, 'smooth')
        if h.smooth:
            row = col.row(align=True)
            row.prop(h, 'sharp')
            sub = row.row(align=True)
            sub.active = h.sharp
            sub.prop(h, 'sharp_angle', text='')
        layout.label(text=f'{h.tri_count} triangles', icon='MESH_DATA')
        layout.label(text='Hair colour is each group\'s colour')
        row = layout.row(align=True)
        row.operator('stylist.generate_uv', icon='UV')
        row.label(text='UVs: made' if h.has_uv else 'UVs: none', icon='CHECKMARK' if h.has_uv else 'BLANK1')


class STYLIST_PT_cards(_Panel):
    bl_label = 'Cards'

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CARDS'

    def draw(self, context):
        layout = self.layout
        ob, h = _hair(context)
        if h.guides:
            layout.template_list('STYLIST_UL_cards', '', h, 'guides', h, 'card_index', rows=4)
        g = active_guide(h)
        if g is None:
            layout.label(text='Draw a guide: every guide carries a card', icon='INFO')
            c = h.card_defaults
            layout.label(text='Settings for new cards:')
        else:
            c = g.card
            layout.label(text='Selected card:')
        col = layout.column(align=True)
        col.prop(c, 'width')
        col.prop(c, 'segments')
        col.prop(c, 'strip_ratio')
        col.prop(c, 'max_strips')
        col.prop(c, 'taper_root')
        col.prop(c, 'taper_tip')
        col.prop(c, 'twist')
        col = layout.column(align=True)
        col.prop(c, 'flip')
        if g is not None:
            row = layout.row(align=True)
            row.label(text='Copy to:')
            row.operator('stylist.settings_copy', text='Selected').target = 'SELECTED'
            row.operator('stylist.settings_copy', text='Group').target = 'GROUP'
            row.operator('stylist.settings_copy', text='New Cards').target = 'DEFAULT'
        layout.prop(h, 'sort_cards')
        layout.label(text=f'{h.tri_count} triangles', icon='MESH_DATA')


class STYLIST_PT_texture(_Panel):
    bl_label = 'Strand Texture'

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CARDS'

    def draw(self, context):
        layout = self.layout
        ob, h = _hair(context)
        if h.image is not None and h.image.preview is not None:
            layout.template_icon(icon_value=h.image.preview.icon_id, scale=9.0)
        layout.prop(h, 'texture_size')
        row = layout.row()
        row.template_list('STYLIST_UL_variants', '', h, 'variants', h, 'active_variant', rows=3)
        col = row.column(align=True)
        col.operator_menu_enum('stylist.variant_add', 'preset', text='', icon='ADD')
        col.operator('stylist.variant_remove', text='', icon='REMOVE')
        if not h.variants or h.active_variant >= len(h.variants):
            return
        v = h.variants[h.active_variant]
        row = layout.row(align=True)
        row.label(text='Hair Type:')
        for t, label in (('STRAIGHT', 'Straight'), ('WAVY', 'Wavy'), ('CURLY', 'Curly')):
            row.operator('stylist.hair_type', text=label).type = t
        box = layout.box()
        box.label(text='Strands')
        col = box.column(align=True)
        col.prop(v, 'count')
        col.prop(v, 'length')
        col.prop(v, 'length_random')
        col.prop(v, 'spread')
        col.prop(v, 'root_thickness')
        col.prop(v, 'tip_thickness')
        col.prop(v, 'ends')
        if v.ends == 'SHAPED':
            col.prop(v, 'end_shape')
        box = layout.box()
        box.label(text='Shape')
        col = box.column(align=True)
        col.prop(v, 'wave_size')
        col.prop(v, 'wave_frequency')
        col.prop(v, 'clump')
        col.prop(v, 'clump_count')
        col.prop(v, 'frizz')
        col.prop(v, 'flyaways')
        col.prop(v, 'seed')
        box = layout.box()
        box.label(text='Colour')
        col = box.column(align=True)
        col.prop(v, 'color')
        col.prop(v, 'root_darken')
        col.prop(v, 'tip_lighten')
        col.prop(v, 'variation')
        col.prop(v, 'highlight_amount')
        col.prop(v, 'highlight_width')
        col.prop(v, 'highlight_color')
        box.operator('stylist.colour_all', icon='COPYDOWN')
        col = layout.column(align=True)
        col.operator('stylist.texture_refresh', icon='FILE_REFRESH')
        col.operator('stylist.texture_save', icon='IMAGE_DATA')


class STYLIST_PT_shortcuts(_Panel):
    bl_label = 'Shortcuts'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        for title, rows in tools.SHORTCUTS:
            box = layout.box()
            box.label(text=title)
            col = box.column(align=True)
            for key, what in rows:
                row = col.split(factor=0.42)
                row.label(text=key)
                row.label(text=words.say(what, context))


CLASSES = (STYLIST_UL_groups, STYLIST_UL_variants, STYLIST_UL_cards, STYLIST_UL_profiles, STYLIST_PT_main, STYLIST_PT_tool, STYLIST_PT_groups, STYLIST_PT_guides, STYLIST_PT_curves,
           STYLIST_PT_lock, STYLIST_PT_profiles, STYLIST_PT_mesh, STYLIST_PT_cards, STYLIST_PT_texture,
           STYLIST_PT_shortcuts)
