# SPDX-License-Identifier: GPL-3.0-or-later
"""The strand texture inside Blender: drawing it into an image, variants, saving it as a PNG."""
import bpy
import numpy as np
from bpy.props import EnumProperty, StringProperty
from bpy.types import Operator

from . import build, core, texture

_pending_full = set()


def variant_dict(v):
    d = {}
    for f in texture.FIELDS:
        val = getattr(v, f)
        d[f] = tuple(val) if hasattr(val, '__len__') and not isinstance(val, str) else val
    d['end_shape'] = end_shape_points(v.end_shape) if v.ends == 'SHAPED' else None
    return d


def end_shape_points(ob):
    """The End Shape curve as (x, y) points in its own plane, left to right; None if there is no usable curve."""
    if ob is None or ob.type != 'CURVE':
        return None
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        P = np.array([v.co[:2] for v in me.vertices], dtype=float)
    finally:
        ev.to_mesh_clear()
    if len(P) < 2 or np.ptp(P[:, 0]) < 1e-9:
        return None
    return P


def _write(ob, size):
    h = ob.stylist
    atlas = texture.render_atlas([variant_dict(v) for v in h.variants], size)
    img = h.image
    if img is None:
        img = bpy.data.images.new(f'{ob.name} Strands', size, size, alpha=True)
        h.image = img
    if img.size[0] != size or img.size[1] != size:
        img.scale(size, size)
    img.pixels.foreach_set(atlas[::-1].ravel())
    img.update()
    try:
        img.pack()
    except Exception:
        pass
    # small picture for the sidebar, over a grey checker so the transparency shows
    n = 128
    step = max(1, size // n)
    small = atlas[::step, ::step][:n, :n]
    if small.shape[0] == n and small.shape[1] == n:
        yy, xx = np.mgrid[0:n, 0:n]
        check = np.where(((yy // 8) + (xx // 8)) % 2 == 0, 0.38, 0.5).astype(np.float32)
        a = small[..., 3:4]
        pv = np.ones((n, n, 4), dtype=np.float32)
        pv[..., :3] = small[..., :3] * a + check[..., None] * (1 - a)
        prev = img.preview_ensure()
        prev.image_size = (n, n)
        prev.image_pixels_float.foreach_set(pv[::-1].ravel())


def _full():
    for name in list(_pending_full):
        _pending_full.discard(name)
        ob = bpy.data.objects.get(name)
        if ob is not None and ob.stylist.is_hair:
            _write(ob, int(ob.stylist.texture_size))
    return None


def regenerate(ob, immediate=False):
    """Redraw the strand texture. Large textures are drawn small first so sliders stay responsive."""
    h = ob.stylist
    if h.mode != 'CARDS':
        return
    if not h.variants:
        add_variant(h, 'DENSE')
    size = int(h.texture_size)
    if size > 1024 and not immediate and not bpy.app.background:
        _write(ob, 1024)
        _pending_full.add(ob.name)
        if bpy.app.timers.is_registered(_full):
            bpy.app.timers.unregister(_full)
        bpy.app.timers.register(_full, first_interval=0.8)
    else:
        _write(ob, size)
    from . import materials
    materials.ensure(ob)


def add_variant(h, preset='MEDIUM', like=None):
    v = h.variants.add()
    v.name = preset.title()
    src = dict(texture.PRESETS.get(preset, {}))
    if like is not None:     # what the preset doesn't set stays as the current look has it
        for f in texture.FIELDS:
            if f not in src and f != 'seed':
                v_ = getattr(like, f)
                src.setdefault(f, tuple(v_) if f.endswith('color') else v_)
    for k, val in src.items():
        setattr(v, k, val)
    v.preset = preset
    v.seed = len(h.variants)
    return v


PRESET_ITEMS = texture.LOOK_ITEMS


class STYLIST_OT_card_look(Operator):
    bl_idname = 'stylist.card_look'
    bl_label = 'Look'
    bl_description = 'Give the selected cards this look (with no cards selected: every card)'
    bl_options = {'REGISTER', 'UNDO'}

    preset: EnumProperty(name='Look', items=PRESET_ITEMS)

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CARDS'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        idx = next((i for i, v in enumerate(h.variants)
                    if v.preset == self.preset or (not v.preset and v.name == self.preset.title())), None)
        if idx is None:
            like = h.variants[h.active_variant] if h.variants and h.active_variant < len(h.variants) else None
            add_variant(h, self.preset, like)
            idx = len(h.variants) - 1
        cards = core.selected_guides(h) or [g for g in h.guides if core.editable(h, g)]
        for g in cards:
            g.card.variant = idx + 1
        h.active_variant = idx
        regenerate(ob)
        build.rebuild(ob)
        return {'FINISHED'}


class STYLIST_OT_variant_add(Operator):
    bl_idname = 'stylist.variant_add'
    bl_label = 'Add Variant'
    bl_description = 'Add another lock to the strand texture, starting from a preset'
    bl_options = {'REGISTER', 'UNDO'}

    preset: EnumProperty(name='Start From', items=[
        ('DENSE', 'Dense', 'A full lock for covering the scalp'),
        ('MEDIUM', 'Medium', 'A general-purpose lock'),
        ('SPARSE', 'Sparse', 'A thin lock for breaking up the surface'),
        ('FLYAWAY', 'Flyaway', 'A few loose strands'),
        ('LASH', 'Lash', 'A row of eyelashes')])

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CARDS'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        like = h.variants[h.active_variant] if h.variants and h.active_variant < len(h.variants) else None
        add_variant(h, self.preset, like)
        h.active_variant = len(h.variants) - 1
        regenerate(ob)
        build.rebuild(ob)
        return {'FINISHED'}


class STYLIST_OT_look_reset(Operator):
    bl_idname = 'stylist.look_reset'
    bl_label = 'Reset Look'
    bl_description = 'Set every setting of this look back to its preset\'s default'
    bl_options = {'REGISTER', 'UNDO'}

    index: bpy.props.IntProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CARDS'

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        if not 0 <= self.index < len(h.variants):
            return {'CANCELLED'}
        v = h.variants[self.index]
        key = v.preset or v.name.upper()
        if key not in texture.PRESETS:
            return {'CANCELLED'}
        # every setting back to its default, then the preset's own values
        for prop in v.bl_rna.properties:
            k = prop.identifier
            if k in ('rna_type', 'name', 'preset', 'seed') or prop.is_readonly:
                continue
            if prop.type in ('FLOAT', 'INT', 'BOOLEAN'):
                setattr(v, k, tuple(prop.default_array) if getattr(prop, 'is_array', False) else prop.default)
            elif prop.type == 'ENUM':
                setattr(v, k, prop.default)
        for k, val in texture.PRESETS[key].items():
            setattr(v, k, val)
        regenerate(ob)
        build.rebuild(ob)
        return {'FINISHED'}


class STYLIST_OT_variant_remove(Operator):
    bl_idname = 'stylist.variant_remove'
    bl_label = 'Remove Variant'
    bl_description = 'Remove the selected lock from the strand texture'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CARDS' and len(ob.stylist.variants) > 1

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        h.variants.remove(h.active_variant)
        h.active_variant = max(0, min(h.active_variant, len(h.variants) - 1))
        regenerate(ob)
        build.rebuild(ob)
        return {'FINISHED'}


class STYLIST_OT_hair_type(Operator):
    bl_idname = 'stylist.hair_type'
    bl_label = 'Set Hair Type'
    bl_description = 'Set the wave and frizz sliders of this variant for a hair type'
    bl_options = {'REGISTER', 'UNDO'}

    type: EnumProperty(name='Hair Type', items=[('STRAIGHT', 'Straight', ''), ('WAVY', 'Wavy', ''), ('CURLY', 'Curly', '')])
    all_variants: bpy.props.BoolProperty(name='All Variants', default=True, description='Apply to every variant, not only the selected one')

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CARDS' and len(ob.stylist.variants) > 0

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        targets = list(h.variants) if self.all_variants else [h.variants[h.active_variant]]
        for v in targets:
            for k, val in texture.HAIR_TYPES[self.type].items():
                setattr(v, k, val)
        regenerate(ob)
        return {'FINISHED'}


class STYLIST_OT_colour_all(Operator):
    bl_idname = 'stylist.colour_all'
    bl_label = 'Copy Colour to All Variants'
    bl_description = 'Give every variant the colour settings of the selected one'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CARDS' and len(ob.stylist.variants) > 1

    def execute(self, context):
        ob = core.get_hair(context)
        h = ob.stylist
        src = h.variants[h.active_variant]
        for v in h.variants:
            if v != src:
                for f in ('color', 'root_darken', 'tip_lighten', 'variation', 'highlight_amount', 'highlight_width', 'highlight_color'):
                    setattr(v, f, getattr(src, f))
        regenerate(ob)
        return {'FINISHED'}


class STYLIST_OT_texture_refresh(Operator):
    bl_idname = 'stylist.texture_refresh'
    bl_label = 'Redraw Texture'
    bl_description = 'Draw the strand texture again at the chosen resolution'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CARDS'

    def execute(self, context):
        ob = core.get_hair(context)
        regenerate(ob, immediate=True)
        build.rebuild(ob)
        return {'FINISHED'}


class STYLIST_OT_texture_save(Operator):
    bl_idname = 'stylist.texture_save'
    bl_label = 'Save Texture as PNG'
    bl_description = 'Write the strand texture to a PNG file'
    bl_options = {'REGISTER'}

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default='*.png', options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        ob = core.get_hair(context)
        return ob is not None and ob.stylist.mode == 'CARDS' and ob.stylist.image is not None

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = bpy.path.abspath('//') + 'hair_strands.png'
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        ob = core.get_hair(context)
        regenerate(ob, immediate=True)
        path = bpy.path.ensure_ext(self.filepath, '.png')
        save_png(ob.stylist.image, path)
        self.report({'INFO'}, f'Saved {path}')
        return {'FINISHED'}


def save_png(img, path):
    """Write the image's own pixels to a PNG, without any render colour changes."""
    img.file_format = 'PNG'
    img.save(filepath=path, save_copy=True)


CLASSES = (STYLIST_OT_card_look, STYLIST_OT_look_reset, STYLIST_OT_variant_add, STYLIST_OT_variant_remove, STYLIST_OT_hair_type, STYLIST_OT_colour_all,
           STYLIST_OT_texture_refresh, STYLIST_OT_texture_save)
