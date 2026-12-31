# SPDX-License-Identifier: GPL-3.0-or-later
"""Everything Stylist stores in the .blend file: the hair on an object, tool settings on the scene."""
import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)
from bpy.types import PropertyGroup

from . import geom
from .texture import LOOK_ITEMS


def _look_index(h, c):
    """Index of the look a card shows."""
    nv = len(h.variants)
    return c.variant - 1 if 1 <= c.variant <= nv else 0


def _look_get(self):
    h = self.id_data.stylist
    if not h.variants:
        return 0
    v = h.variants[_look_index(h, self)]
    key = v.preset or v.name.upper()
    keys = [k for k, _n, _d in LOOK_ITEMS]
    return keys.index(key) if key in keys else 0


def _look_set(self, value):
    """Give this card a look: the strand texture's look of that name, added to the texture if missing."""
    from . import texture_ops
    ob = self.id_data
    h = ob.stylist
    key = LOOK_ITEMS[value][0]
    idx = next((i for i, v in enumerate(h.variants) if v.preset == key or (not v.preset and v.name.upper() == key)), None)
    if idx is None:
        like = h.variants[h.active_variant] if h.variants and h.active_variant < len(h.variants) else None
        texture_ops.add_variant(h, key, like)
        idx = len(h.variants) - 1
        _dirty_tex[ob.name] = True
    self.variant = idx + 1
    _dirty_mesh.add(ob.name)
    _schedule(0.05)


def _card_index_get(self):
    return next((i for i, g in enumerate(self.guides) if g.uid == self.active_guide), -1)


def _card_index_set(self, value):
    """Clicking a card in the list selects that card."""
    from . import core
    if not 0 <= value < len(self.guides):
        return
    g = core.root_of(self, self.guides[value])
    core.deselect_all(self)
    for x in core.family(self, g):
        for p in x.points:
            p.select = True
    self.active_guide = g.uid
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()

_dirty_mesh = set()
_dirty_tex = {}
_enum_keep = []


def _flush():
    from . import build, texture_ops
    names = list(_dirty_mesh)
    _dirty_mesh.clear()
    for name in names:
        ob = bpy.data.objects.get(name)
        if ob is not None and ob.stylist.is_hair:
            try:
                build.rebuild(ob)
            except Exception:
                import traceback
                traceback.print_exc()
    for name in list(_dirty_tex):
        ob = bpy.data.objects.get(name)
        _dirty_tex.pop(name, None)
        if ob is not None and ob.stylist.is_hair:
            try:
                texture_ops.regenerate(ob)
            except Exception:
                import traceback
                traceback.print_exc()
    return 0.3 if _dirty_mesh else None


def _schedule(delay=0.0):
    if not bpy.app.timers.is_registered(_flush):
        bpy.app.timers.register(_flush, first_interval=delay)


def rebuild_later(ob):
    _dirty_mesh.add(ob.name)
    _schedule(0.3)


def tag_mesh(self, context):
    """A setting that shapes the hair changed: rebuild the hair mesh shortly."""
    ob = self.id_data
    if isinstance(ob, bpy.types.Object):
        _dirty_mesh.add(ob.name)
        _schedule()


def tag_texture(self, context):
    """A strand texture setting changed: redraw the texture shortly."""
    ob = self.id_data
    if isinstance(ob, bpy.types.Object):
        _dirty_tex[ob.name] = True
        _dirty_mesh.add(ob.name)
        _schedule(0.12)


def tag_scene_profiles(self, context):
    """A custom profile changed: rebuild every hair that could use it."""
    for ob in bpy.data.objects:
        if ob.type == 'MESH' and ob.stylist.is_hair and ob.stylist.mode == 'CURVES':
            _dirty_mesh.add(ob.name)
    _schedule()


def profile_items(self, context):
    # fixed numbers, so a saved choice keeps pointing at the same shape when shapes are added
    items = [(k, geom.PROFILE_LABELS[k], 'Built-in ' + geom.PROFILE_LABELS[k].lower() + ' cross-section', '', i)
             for i, k in enumerate(geom.PROFILES)]
    items.append(('POLYGON', 'Polygon', 'Round cross-section with the number of sides set in Sides', '', 999))
    scene = context.scene if context else None
    if scene is not None:
        for j, p in enumerate(scene.stylist.profiles):
            items.append(('C:' + p.name, p.name, 'Custom cross-section', '', len(geom.PROFILES) + j))
    _enum_keep[:] = items
    return items


class StylistPoint(PropertyGroup):
    co: FloatVectorProperty(name='Position', size=3, subtype='XYZ', description='Position of the point, in the head\'s own space')
    width: FloatProperty(name='Scale X', default=1.0, update=tag_mesh,
                         description="Width of the curve's mesh at this point, as a multiple of its overall width")
    scale_y: FloatProperty(name='Scale Y', default=1.0, update=tag_mesh,
                           description="Thickness of the curve's mesh at this point, as a multiple of its overall thickness")
    tilt: FloatProperty(name='Tilt', default=0.0, subtype='ANGLE', update=tag_mesh,
                        description='Rotation of the lock or card around its line at this point')
    select: BoolProperty(name='Selected')
    order: IntProperty(default=0, options={'HIDDEN'},
                       description='When this point was picked, so merging knows which point was selected first or last')


class StylistLockSettings(PropertyGroup):
    use_profile: BoolProperty(name='Hair From One Curve', default=False, update=tag_mesh,
                              description='Sweep a cross-section along this curve to make a lock from it alone')
    profile: EnumProperty(name='Shape', items=profile_items, update=tag_mesh, description='Cross-section swept along the curve')
    sides: IntProperty(name='Sides', default=6, min=3, max=32, update=tag_mesh,
                       description='Number of sides of the Polygon shape')
    radius: FloatProperty(name='Width', default=0.05, min=0.0, subtype='DISTANCE', update=tag_mesh,
                          description='Half the width of the lock in its middle')
    thickness: FloatProperty(name='Thickness', default=1.0, min=0.0, soft_max=4.0, subtype='FACTOR', update=tag_mesh,
                             description="How thick the lock is compared with its shape's own proportions (1 = as drawn)")
    taper_root: FloatProperty(name='Root Width', default=1.0, min=0.0, soft_max=3.0, subtype='FACTOR', update=tag_mesh,
                              description='Width of the lock at the root, as a multiple of its middle width')
    end_scale: FloatProperty(name='End Width', default=1.0, min=0.0, soft_max=3.0, subtype='FACTOR', update=tag_mesh,
                             description='Width of the lock towards the tip, as a multiple of its middle width')
    tip_style: EnumProperty(name='Tip', update=tag_mesh, description='How the lock ends', items=[
        ('POINT', 'Point', 'The end of the lock narrows to a point'),
        ('BLUNT', 'Square', 'The lock keeps its full width and ends in a square cut, as for bangs'),
        ('CHISEL', 'Chisel', 'The lock keeps its full width and flattens to a single straight edge at the end')])
    tip_length: FloatProperty(name='Tip Length', default=0.25, min=0.01, max=1.0, subtype='FACTOR', update=tag_mesh,
                              description='How much of the lock the pointed tip takes up')
    cap_root: BoolProperty(name='Cap Root', default=True, update=tag_mesh, description='Close the hole at the root of the lock')
    cap_tip: BoolProperty(name='Cap Tip', default=True, update=tag_mesh, description='Close the hole at the tip of a blunt lock')
    curl_turns: FloatProperty(name='Turns', default=3.0, min=0.0, soft_max=12.0, update=tag_mesh, description='Number of turns of the spiral')
    curl_radius: FloatProperty(name='Curl Radius', default=0.05, min=0.0, subtype='DISTANCE', update=tag_mesh, description='Radius of the spiral')
    curl_tighten: FloatProperty(name='Tighten', default=0.3, min=0.0, max=0.95, subtype='FACTOR', update=tag_mesh,
                                description='Make the spiral smaller and closer together towards the tip')
    curl_start: FloatProperty(name='Start', default=0.1, min=0.0, max=0.9, subtype='FACTOR', update=tag_mesh,
                              description='Where along the lock the curl begins')
    noise: FloatProperty(name='Noise', default=0.0, min=0.0, subtype='DISTANCE', update=tag_mesh,
                         description='Push the lock off its curve in an uneven, natural way by up to this distance')
    noise_scale: FloatProperty(name='Noise Detail', default=2.0, min=0.1, soft_max=10.0, update=tag_mesh,
                               description='How many bumps the noise makes along the lock')
    noise_seed: IntProperty(name='Noise Seed', default=0, min=0, update=tag_mesh, description='Pick a different noise pattern')
    vary_width: FloatProperty(name='Vary Width', default=0.0, min=0.0, max=1.0, subtype='FACTOR', update=tag_mesh,
                              description='Make each lock randomly narrower, up to this share of its width')
    vary_length: FloatProperty(name='Vary Length', default=0.0, min=0.0, max=0.9, subtype='FACTOR', update=tag_mesh,
                               description='Make each lock randomly shorter, up to this share of its length')
    vary_rotation: FloatProperty(name='Vary Rotation', default=0.0, min=0.0, max=3.1416, subtype='ANGLE', update=tag_mesh,
                                 description='Turn each lock around its curve by a random amount up to this angle')
    vary_seed: IntProperty(name='Seed', default=0, min=0, update=tag_mesh,
                           description='Pick a different random set; locks with the same settings still differ from each other')
    hair_type: EnumProperty(name='Hair Type', default='STRAIGHT', update=tag_mesh, description='Straight, wavy or curly lock', items=[
        ('STRAIGHT', 'Straight', 'The lock follows its curve'),
        ('WAVY', 'Wavy', 'The lock swings from side to side along its curve'),
        ('CURLY', 'Curly', 'The lock winds into a spiral around its curve')])
    wave_count: FloatProperty(name='Waves', default=3.0, min=0.0, soft_max=12.0, update=tag_mesh,
                              description='Number of waves along the lock')
    wave_size: FloatProperty(name='Wave Size', default=0.01, min=0.0, subtype='DISTANCE', update=tag_mesh,
                             description='How far the lock swings to each side')
    wave_angle: FloatProperty(name='Wave Direction', default=0.0, subtype='ANGLE', update=tag_mesh,
                              description='0: the lock swings sideways along the head; 90°: it swings away from the head and back')
    wave_start: FloatProperty(name='Start', default=0.15, min=0.0, max=0.9, subtype='FACTOR', update=tag_mesh,
                              description='Where along the lock the waves begin')
    braid: BoolProperty(name='Braid', default=False, update=tag_mesh, description='Make a braid along this curve in place of a single lock')
    braid_strands: IntProperty(name='Strands', default=3, min=2, max=4, update=tag_mesh, description='Number of strands in the braid')
    braid_tightness: FloatProperty(name='Tightness', default=8.0, min=1.0, soft_max=30.0, update=tag_mesh,
                                   description='Number of crossings along the braid')
    braid_spread: FloatProperty(name='Braid Width', default=0.7, min=0.1, max=2.0, update=tag_mesh,
                                description='How far the strands swing sideways, as a multiple of the lock size')


class StylistCardSettings(PropertyGroup):
    width: FloatProperty(name='Width', default=0.1, min=0.0, subtype='DISTANCE', update=tag_mesh, description='Width of the card')
    segments: IntProperty(name='Segments', default=6, min=1, max=64, update=tag_mesh,
                          description='Number of quads between each pair of points on the guide')
    strip_ratio: FloatProperty(name='Strip Ratio', default=0.75, min=0.0, max=1.0, subtype='FACTOR', update=tag_mesh,
                               description='Cut the card into strips across its width where a bend makes its inside edge '
                                           'shorter than this fraction of its outside edge')
    max_strips: IntProperty(name='Max Strips', default=4, min=1, max=16, update=tag_mesh,
                            description='Most strips a card is cut into at a bend')
    taper_root: FloatProperty(name='Root Width', default=1.0, min=0.0, max=2.0, subtype='FACTOR', update=tag_mesh,
                              description='Width of the card at the root, as a multiple of its width')
    taper_tip: FloatProperty(name='Tip Width', default=0.8, min=0.0, max=2.0, subtype='FACTOR', update=tag_mesh,
                             description='Width of the card at the tip, as a multiple of its width')
    twist: FloatProperty(name='Twist', default=0.0, subtype='ANGLE', update=tag_mesh,
                         description='Turn the card by this much between root and tip')
    variant: IntProperty(name='Variant', default=0, min=0, max=64, update=tag_mesh,
                         description='Which look of the strand texture this card shows. 0 uses the first look; 1 is the first')
    flip: BoolProperty(name='Flip', default=False, update=tag_mesh, description='Mirror the texture left to right on this card')
    look: EnumProperty(name='Look', items=LOOK_ITEMS, get=_look_get, set=_look_set, description='The look this card shows')


class StylistGuide(PropertyGroup):
    uid: IntProperty()
    group: IntProperty()
    # an arm of a forked curve (a split end or a branch) grows from a point of its parent: its first point sits on
    # that point. 0 for a curve of its own. The whole fork is one curve and one piece of mesh, with the root's settings
    parent: IntProperty(default=0)
    points: CollectionProperty(type=StylistPoint)
    lock: PointerProperty(type=StylistLockSettings)
    card: PointerProperty(type=StylistCardSettings)


class StylistWall(PropertyGroup):
    """A fill between two hair curves, from point ua0 to ua1 on curve a and ub0 to ub1 on curve b (point
    positions along each curve: 1.0 is the second point; -1 is the last point). ub0 pairs with ua0."""
    a: IntProperty()
    b: IntProperty()
    ua0: FloatProperty(default=0.0, options={'HIDDEN'}, update=tag_mesh)
    ua1: FloatProperty(default=-1.0, options={'HIDDEN'}, update=tag_mesh)
    ub0: FloatProperty(default=0.0, options={'HIDDEN'}, update=tag_mesh)
    ub1: FloatProperty(default=-1.0, options={'HIDDEN'}, update=tag_mesh)
    # each side as 'uid,from,to;uid,from,to': a side can run on into a split or a branch (empty: a/ua0/ua1)
    pa: StringProperty(default='', options={'HIDDEN'}, update=tag_mesh)
    pb: StringProperty(default='', options={'HIDDEN'}, update=tag_mesh)
    select: BoolProperty(default=False)
    segments: IntProperty(name='Segments', default=2, min=1, max=32, update=tag_mesh, description='Number of quads across the fill')
    bulge: FloatProperty(name='Bulge', default=0.15, soft_min=-1.0, soft_max=1.0, update=tag_mesh,
                         description='How far the middle of the fill pushes out, as a fraction of its width. Negative pushes in')
    offset: FloatProperty(name='Offset', default=0.0, subtype='DISTANCE', update=tag_mesh,
                          description='Move the middle of the fill out or in by a fixed distance')


class StylistGroup(PropertyGroup):
    uid: IntProperty()
    color: FloatVectorProperty(name='Colour', size=3, subtype='COLOR', min=0.0, max=1.0, default=(0.35, 0.2, 0.1), update=tag_mesh,
                               description='Colour of the group\'s curves, and of its hair in Curve Hair mode')
    visible: BoolProperty(name='Visible', default=True, update=tag_mesh, description='Show this group and include it in the hair')
    locked: BoolProperty(name='Locked', default=False, description='Stop this group from being selected or edited')
    mirror: BoolProperty(name='Symmetry', default=False, update=tag_mesh,
                         description='Mirror this group across the middle of the head while you work')
    material: PointerProperty(type=bpy.types.Material)


class StylistVariant(PropertyGroup):
    preset: StringProperty(default='', options={'HIDDEN'})     # the preset this look started from
    count: IntProperty(name='Strand Count', default=120, min=1, max=2000, update=tag_texture, description='Number of strands in the lock')
    length: FloatProperty(name='Length', default=0.95, min=0.05, max=1.0, subtype='FACTOR', update=tag_texture,
                          description='Length of the strands, as a fraction of the texture height')
    length_random: FloatProperty(name='Length Randomness', default=0.25, min=0.0, max=1.0, subtype='FACTOR', update=tag_texture,
                                 description='How much strand lengths differ from each other')
    spread: FloatProperty(name='Root Spread', default=0.8, min=0.05, max=1.0, subtype='FACTOR', update=tag_texture,
                          description='How much of the lock\'s width the roots cover')
    root_thickness: FloatProperty(name='Root Thickness', default=2.4, min=0.1, max=20.0, update=tag_texture,
                                  description='Strand thickness at the root, in pixels of a 1024 pixel texture')
    tip_thickness: FloatProperty(name='Tip Thickness', default=1.0, min=0.05, max=20.0, update=tag_texture,
                                 description='Strand thickness at the tip, in pixels of a 1024 pixel texture')
    wave_size: FloatProperty(name='Wave Size', default=0.0, min=0.0, max=1.0, subtype='FACTOR', update=tag_texture,
                             description='How far strands swing from side to side')
    wave_frequency: FloatProperty(name='Wave Frequency', default=2.0, min=0.1, max=30.0, update=tag_texture,
                                  description='Number of waves along a full-length strand')
    clump: FloatProperty(name='Clump', default=0.0, min=0.0, max=1.0, subtype='FACTOR', update=tag_texture,
                         description='How strongly strands gather into bunches towards the tip')
    clump_count: IntProperty(name='Clumps', default=4, min=1, max=40, update=tag_texture, description='Number of bunches the strands gather into')
    frizz: FloatProperty(name='Frizz', default=0.0, min=0.0, max=1.0, subtype='FACTOR', update=tag_texture,
                         description='Small random kinks along each strand')
    flyaways: FloatProperty(name='Flyaways', default=0.05, min=0.0, max=1.0, subtype='FACTOR', update=tag_texture,
                            description='Share of strands that stray away from the lock')
    ends: EnumProperty(name='Hair Ends', update=tag_texture, description='How the strands finish', items=[
        ('TAPERED', 'Tapered', 'Strands thin out and fade at the tip'),
        ('BLUNT', 'Square', 'Strands stop at nearly the same length, as if cut straight'),
        ('SHAPED', 'Shaped', 'The lock ends in the shape of a 2D curve you draw in the viewport and pick below'),
        ('WISPY', 'Wispy', 'Strands end at very different lengths and fade over a long distance')])
    end_shape: PointerProperty(name='End Shape', type=bpy.types.Object, update=tag_texture,
                               poll=lambda self, ob: ob.type == 'CURVE',
                               description='A 2D curve drawn in the viewport. Left to right across the lock, its height '
                                           'is where the strands end. Press Redraw Texture after editing the curve')
    color: FloatVectorProperty(name='Base Colour', size=3, subtype='COLOR', min=0.0, max=1.0, default=(0.19, 0.1, 0.05),
                               update=tag_texture, description='Colour of the hair')
    root_darken: FloatProperty(name='Root Darkening', default=0.3, min=0.0, max=1.0, subtype='FACTOR', update=tag_texture,
                               description='Make the hair darker near the root')
    tip_lighten: FloatProperty(name='Tip Lightening', default=0.15, min=0.0, max=1.0, subtype='FACTOR', update=tag_texture,
                               description='Make the hair lighter near the tip')
    variation: FloatProperty(name='Strand Variation', default=0.25, min=0.0, max=1.0, subtype='FACTOR', update=tag_texture,
                             description='How much the colour differs from strand to strand')
    highlight_amount: FloatProperty(name='Highlights', default=0.0, min=0.0, max=1.0, subtype='FACTOR', update=tag_texture,
                                    description='Share of the hair that is highlighted')
    highlight_width: FloatProperty(name='Highlight Width', default=0.15, min=0.01, max=1.0, subtype='FACTOR', update=tag_texture,
                                   description='Width of each highlight streak, as a fraction of the lock')
    highlight_color: FloatVectorProperty(name='Highlight Colour', size=3, subtype='COLOR', min=0.0, max=1.0, default=(0.75, 0.55, 0.3),
                                         update=tag_texture, description='Colour of the highlighted strands')
    seed: IntProperty(name='Seed', default=1, min=0, update=tag_texture, description='Change this for a different random arrangement')


class StylistHair(PropertyGroup):
    is_hair: BoolProperty(default=False)
    mode: EnumProperty(name='Mode', items=[
        ('CURVES', 'Curve Hair', 'Anime-style hair: locks built from curves as a quad mesh'),
        ('CARDS', 'Hair Cards', 'Flat strips, each showing a lock from a strand texture')])
    head: PointerProperty(name='Head', type=bpy.types.Object, description='The head mesh this hair is drawn on')
    guides: CollectionProperty(type=StylistGuide)
    walls: CollectionProperty(type=StylistWall)
    groups: CollectionProperty(type=StylistGroup)
    active_group: IntProperty(name='Active Group', default=0, description='New lines you draw go into this group')
    active_guide: IntProperty(default=-1)
    card_index: IntProperty(name='Card', get=_card_index_get, set=_card_index_set)
    next_uid: IntProperty(default=1)
    surface_offset: FloatProperty(name='Surface Offset', default=0.005, min=0.0, subtype='DISTANCE',
                                  description='How far above the head new points are placed')
    keep_above: BoolProperty(name='Keep Above Head', default=True, update=tag_mesh,
                             description='Lift hair that dips just under the head\'s surface between two points back above it')
    in_front: BoolProperty(name='Show Through Head', default=False, description='Draw the lines you drew on top of everything')
    show_mesh: BoolProperty(name='Show Hair', default=True, update=tag_mesh, description='Show the hair itself; turn off to see only the lines you drew')
    tri_count: IntProperty(default=0)
    # curve hair
    mesh_notes: StringProperty(options={'HIDDEN'}, description='What keep.py needs to notice and keep edits of the mesh')
    mesh_hidden: PointerProperty(type=bpy.types.Mesh, options={'HIDDEN'}, description='Edited mesh of hair that is hidden')
    lock_defaults: PointerProperty(type=StylistLockSettings)
    has_uv: BoolProperty(name='Has UVs', default=False,
                         description='The curve hair has UVs from Generate UVs; any edit clears them')
    sharp: BoolProperty(name='Sharp Edges', default=True, update=tag_mesh,
                        description='Keep the corners of the locks crisp; only the gentle curves are shaded smooth')
    sharp_angle: FloatProperty(name='Sharp Angle', default=0.7854, min=0.0, max=3.1416, subtype='ANGLE', update=tag_mesh,
                               description='Edges where faces meet at more than this angle stay sharp')
    loop_step: FloatProperty(name='Loop Step', default=0.05, min=0.0001, subtype='DISTANCE', update=tag_mesh,
                             description='Distance between edge loops along a lock. Larger means fewer polygons')
    deviation: FloatProperty(name='Deviation', default=0.0, min=0.0, max=1.5708, subtype='ANGLE', update=tag_mesh,
                             description='Add an extra edge loop for every this much of bend in the curve. 0 turns it off')
    smooth: BoolProperty(name='Smooth Shading', default=True, update=tag_mesh, description='Shade the hair smooth')
    # hair cards
    card_defaults: PointerProperty(type=StylistCardSettings)
    variants: CollectionProperty(type=StylistVariant)
    active_variant: IntProperty(name='Active Variant', default=0)
    texture_size: EnumProperty(name='Texture LOD', update=tag_texture, default='1024',
                               description='Resolution of the strand texture. Lower uses less memory in the game', items=[
                                   ('4096', '4096', 'Highest quality'), ('2048', '2048', 'High quality'),
                                   ('1024', '1024', 'Medium quality'), ('512', '512', 'Low quality'), ('256', '256', 'Lowest quality')])
    image: PointerProperty(name='Texture', type=bpy.types.Image, description='The strand texture drawn by Stylist')
    card_material: PointerProperty(type=bpy.types.Material)
    sort_cards: BoolProperty(name='Sort Inner to Outer', default=True, update=tag_mesh,
                             description='Order cards from the scalp outwards, which reduces see-through sorting errors')


class StylistProfilePoint(PropertyGroup):
    co: FloatVectorProperty(name='Point', size=2, default=(0.0, 0.0), soft_min=-1.0, soft_max=1.0, update=tag_scene_profiles,
                            description='Position of this corner of the cross-section. X is across the lock, Y is away from the head')


class StylistProfile(PropertyGroup):
    points: CollectionProperty(type=StylistProfilePoint)


class StylistScene(PropertyGroup):
    head: PointerProperty(name='Head', type=bpy.types.Object, poll=lambda self, ob: ob.type == 'MESH' and not ob.stylist.is_hair,
                          description='The head mesh that new hair is drawn on')
    active_hair: PointerProperty(name='Hair', type=bpy.types.Object, poll=lambda self, ob: ob.type == 'MESH' and ob.stylist.is_hair,
                                 description='The hair the Stylist tools work on')
    profiles: CollectionProperty(type=StylistProfile)
    active_profile: IntProperty(default=0)
    simplify: FloatProperty(name='Simplify', default=50.0, min=1.0, max=100.0,
                            description='How much a freehand stroke is simplified. Higher gives fewer points and a smoother line')
    snap: BoolProperty(name='Snap', default=False,
                       description='Join each hair curve you draw to the curves right beside it, as one mesh')
    brush_size: IntProperty(name='Size', default=60, min=5, max=500, subtype='PIXEL', description='Radius of the brush on screen')
    brush_strength: FloatProperty(name='Strength', default=1.0, min=0.0, max=1.0, subtype='FACTOR', description='How strongly the brush moves points')
    brush_front_only: BoolProperty(name='Front Only', default=True, description='Only move points that are not hidden behind the head')
    scissors_delete: BoolProperty(name='Delete Tip Side', default=False,
                                  description='After a cut, delete the part towards the tip. Otherwise keep both parts')
    slide: BoolProperty(name='Stick to Head', default=False,
                        description='Keep moved points on the surface of the head. Hold Ctrl while moving to switch this temporarily')


CLASSES = (StylistPoint, StylistLockSettings, StylistCardSettings, StylistGuide, StylistWall, StylistGroup, StylistVariant,
           StylistHair, StylistProfilePoint, StylistProfile, StylistScene)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.stylist = PointerProperty(type=StylistHair)
    bpy.types.Scene.stylist = PointerProperty(type=StylistScene)


def unregister():
    if bpy.app.timers.is_registered(_flush):
        bpy.app.timers.unregister(_flush)
    del bpy.types.Scene.stylist
    del bpy.types.Object.stylist
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
