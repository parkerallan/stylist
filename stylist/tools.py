# SPDX-License-Identifier: GPL-3.0-or-later
"""The Stylist tools, picked in the Stylist menu (ui.py), and their shortcuts."""
import sys

import bpy
from bpy.types import WorkSpaceTool

from . import words, core

# Shortcuts shared by every Stylist tool. Also listed in the sidebar's Shortcuts panel (ui.py).
COMMON = (
    ('stylist.move', {'type': 'G', 'value': 'PRESS'}, None),
    ('stylist.rotate', {'type': 'R', 'value': 'PRESS'}, None),
    ('stylist.resize', {'type': 'S', 'value': 'PRESS'}, None),
    ('stylist.wall_add', {'type': 'F', 'value': 'PRESS'}, None),
    ('stylist.scale', {'type': 'S', 'value': 'PRESS', 'alt': True}, None),
    ('stylist.extend', {'type': 'E', 'value': 'PRESS'}, None),
    ('stylist.duplicate', {'type': 'D', 'value': 'PRESS', 'shift': True}, None),
    ('stylist.delete', {'type': 'X', 'value': 'PRESS'}, None),
    ('stylist.delete', {'type': 'DEL', 'value': 'PRESS'}, None),
    ('stylist.select_all', {'type': 'A', 'value': 'PRESS'}, None),
    ('stylist.select_linked', {'type': 'L', 'value': 'PRESS'}, None),
    ('stylist.merge', {'type': 'M', 'value': 'PRESS'}, None),
    ('stylist.split_end', {'type': 'Y', 'value': 'PRESS'}, None),
    ('stylist.subdivide', {'type': 'W', 'value': 'PRESS'}, None),
)

SHORTCUTS = [
    ('Select tool', [('Click', 'Select a point or a guide'), ('Shift Click', 'Add to the selection'),
                     ('Drag', 'Box select'), ('Double-click', 'Select the whole guide')]),
    ('Draw tool', [('Click', 'Place points, root first'), ('Drag', 'Draw freehand'), ('Enter / Right-click', 'Finish the guide'),
                   ('Backspace', 'Remove the last point'), ('Esc', 'Cancel')]),
    ('Scissors tool', [('Drag', 'Cut the guides the line crosses'), ('Ctrl Drag', 'Cut and delete the tip side')]),
    ('Brush tool', [('Drag', 'Push points'), ('[ and ]', 'Brush size')]),
    ('Any Stylist tool', [('G', 'Move selected points'), ('G G', 'Slide selected points along their curve'), ('X / Y / Z while moving', 'Move along that axis (again: local)'),
                          ('Ctrl while moving', 'Keep points on the head'), ('R', 'Rotate selected points (X / Y / Z: axis); one point: turn the mesh there'),
                          ('S', 'Scale selected points (X / Y / Z: axis); one point: the mesh there (X / Y)'),
                          ('Alt S', 'Scale the mesh at selected points (X: width, Y: thickness)'),
                          ('F', 'Fill between the selected points of two hair curves'), ('E', 'Extend from the tip'),
                          ('E on a middle point', 'Branch from it'), ('Y', 'Split the tip into two'),
                          ('Shift D', 'Duplicate'), ('X / Delete', 'Delete'), ('A', 'Select all / none'),
                          ('L', 'Select whole guide'), ('M', 'Merge points'), ('W', 'Add points between selected')]),
]


class StylistSelectTool(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_idname = 'stylist.tool_select'
    bl_label = 'Stylist Select'
    bl_description = (lambda _context, _item, _km, t='Select and move the points of hair guides': words.say(t, _context))
    bl_icon = 'ops.generic.select_box'
    bl_keymap = (
        ('stylist.select', {'type': 'LEFTMOUSE', 'value': 'PRESS'}, {'properties': [('extend', False)]}),
        ('stylist.select', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'shift': True}, {'properties': [('extend', True)]}),
        ('stylist.select_linked', {'type': 'LEFTMOUSE', 'value': 'DOUBLE_CLICK'}, None),
    ) + COMMON


class StylistDrawTool(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_idname = 'stylist.tool_draw'
    bl_label = 'Stylist Draw'
    bl_description = (lambda _context, _item, _km, t='Draw hair guides on the head: click point by point, or drag for a freehand stroke': words.say(t, _context))
    bl_icon = 'ops.curve.draw'
    bl_keymap = (
        ('stylist.draw', {'type': 'LEFTMOUSE', 'value': 'PRESS'}, None),
    ) + COMMON


class StylistScissorsTool(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_idname = 'stylist.tool_scissors'
    bl_label = 'Stylist Scissors'
    bl_description = (lambda _context, _item, _km, t='Cut hair guides by dragging a line across them': words.say(t, _context))
    bl_icon = 'ops.mesh.knife_tool'
    bl_keymap = (
        ('stylist.scissors', {'type': 'LEFTMOUSE', 'value': 'PRESS'}, None),
        ('stylist.scissors', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'ctrl': True}, None),
    ) + COMMON


class StylistBrushTool(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_idname = 'stylist.tool_brush'
    bl_label = 'Stylist Brush'
    bl_description = (lambda _context, _item, _km, t='Push many guide points at once': words.say(t, _context))
    bl_icon = 'brush.particle.comb'
    bl_keymap = (
        ('stylist.brush', {'type': 'LEFTMOUSE', 'value': 'PRESS'}, None),
        ('stylist.brush', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'ctrl': True}, None),
        ('stylist.brush_size', {'type': 'LEFT_BRACKET', 'value': 'PRESS', 'repeat': True}, {'properties': [('factor', 1 / 1.2)]}),
        ('stylist.brush_size', {'type': 'RIGHT_BRACKET', 'value': 'PRESS', 'repeat': True}, {'properties': [('factor', 1.2)]}),
    ) + COMMON


TOOLS = (StylistSelectTool, StylistDrawTool, StylistScissorsTool, StylistBrushTool)


def _toolbar():
    from bl_ui.space_toolsystem_common import ToolSelectPanelHelper
    return ToolSelectPanelHelper._tool_class_from_space_type('VIEW_3D')


def _menu_tools(context):
    """Blender can only switch to tools it finds in its toolbar's list. This entry gives it ours, except when the
    toolbar (or its pop-up) is being drawn: they are shown in the Stylist menu instead."""
    caller = sys._getframe(1).f_back
    if caller is not None and caller.f_code.co_name == 'draw_cls':
        return ()
    return tuple(t._bl_tool for t in TOOLS)


def register():
    if bpy.app.background:
        return
    for t in TOOLS:
        bpy.utils.register_tool(t)
    listed = _toolbar()._tools['OBJECT']
    ours = [t._bl_tool for t in TOOLS]
    listed[:] = [item for item in listed if not any(item is o for o in ours)] + [_menu_tools]


def unregister():
    if bpy.app.background:
        return
    listed = _toolbar()._tools['OBJECT']
    if _menu_tools in listed:
        listed.remove(_menu_tools)
        listed.extend(t._bl_tool for t in TOOLS)   # unregister_tool looks for them here
    for t in reversed(TOOLS):
        try:
            bpy.utils.unregister_tool(t)
        except Exception:
            pass
