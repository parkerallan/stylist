# SPDX-License-Identifier: GPL-3.0-or-later
"""The plain materials the glTF exporter needs: a flat colour per curve-hair group, one textured material for cards."""
import bpy


def _principled(mat):
    nt = mat.node_tree
    if nt is None:
        mat.use_nodes = True
        nt = mat.node_tree
    for n in nt.nodes:
        if n.bl_idname == 'ShaderNodeBsdfPrincipled':
            return n
    out = None
    for n in nt.nodes:
        if n.bl_idname == 'ShaderNodeOutputMaterial':
            out = n
    if out is None:
        out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return bsdf


def group_material(ob, grp):
    mat = grp.material
    if mat is None:
        mat = bpy.data.materials.new(f'{ob.name} {grp.name}')
        grp.material = mat
    col = (grp.color[0], grp.color[1], grp.color[2], 1.0)
    bsdf = _principled(mat)
    if tuple(bsdf.inputs['Base Color'].default_value) != col:
        bsdf.inputs['Base Color'].default_value = col
        bsdf.inputs['Roughness'].default_value = 0.6
    if tuple(mat.diffuse_color) != col:
        mat.diffuse_color = col
    return mat


def card_material(ob):
    h = ob.stylist
    mat = h.card_material
    if mat is None:
        mat = bpy.data.materials.new(f'{ob.name} Cards')
        h.card_material = mat
    bsdf = _principled(mat)
    nt = mat.node_tree
    tex = None
    for n in nt.nodes:
        if n.bl_idname == 'ShaderNodeTexImage':
            tex = n
    if tex is None:
        tex = nt.nodes.new('ShaderNodeTexImage')
        tex.location = (bsdf.location[0] - 320, bsdf.location[1])
        nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
        nt.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
        bsdf.inputs['Roughness'].default_value = 0.6
        mat.use_backface_culling = False
        try:
            mat.surface_render_method = 'BLENDED'
        except Exception:
            pass
    if tex.image != h.image:
        tex.image = h.image
    return mat


def ensure(ob):
    """Make the hair object's material slots match its mode and groups."""
    h = ob.stylist
    me = ob.data
    want = [card_material(ob)] if h.mode == 'CARDS' else [group_material(ob, g) for g in h.groups]
    have = [m for m in me.materials]
    if have != want:
        me.materials.clear()
        for m in want:
            me.materials.append(m)
