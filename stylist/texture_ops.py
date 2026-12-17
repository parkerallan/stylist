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
        add_variant(h, 'MEDIUM')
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
    if like is not None:
        for f in ('color', 'root_darken', 'tip_lighten', 'variation', 'highlight_amount', 'highlight_width', 'highlight_color',
                  'wave_size', 'wave_frequency'):
            src.setdefault(f, tuple(getattr(like, f)) if f.endswith('color') else getattr(like, f))
    for k, val in src.items():
        setattr(v, k, val)
    v.seed = len(h.variants)
    return v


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
        ('BROW', 'Brow', 'Short thick hairs for eyebrows'),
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


CLASSES = (STYLIST_OT_variant_add, STYLIST_OT_variant_remove, STYLIST_OT_hair_type, STYLIST_OT_colour_all,
           STYLIST_OT_texture_refresh, STYLIST_OT_texture_save)
