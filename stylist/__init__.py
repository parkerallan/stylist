# SPDX-License-Identifier: GPL-3.0-or-later
"""Stylist: game-ready head hair for Blender, as curve hair (anime) or hair cards.

Layout:
  geom.py, texture.py   pure numpy, never bpy: curve and mesh maths, and the 2D strand texture painter
  props.py              everything stored in the .blend file
  core.py, view.py      the head's surface, guide helpers, screen <-> head space
  build.py              guides -> the hair mesh
  keep.py               keeps the user's own edits of the hair mesh
  overlay.py            guides drawn in the viewport
  ops_edit.py           draw, select, move, brush, scissors and the one-click edits
  ops_hair.py           head, hair, groups, symmetry, connected edges, hair from one curve, UVs
  texture_ops.py        the strand texture inside Blender
  tools.py, ui.py       tools, shortcuts and the sidebar tab
"""
import bpy
from bpy.app.handlers import persistent

from . import build, core, keep, materials, ops_edit, ops_hair, overlay, props, texture_ops, tools, ui, words

_CLASSES = ops_edit.CLASSES + ops_hair.CLASSES + texture_ops.CLASSES + ui.CLASSES


@persistent
def _refresh(*_args):
    """After undo, redo or loading a file the meshes are already right; the caches are not."""
    core.clear_cache()
    keep.waiting.clear()
    overlay.tag()


def register():
    props.register()
    words.add_descriptions(_CLASSES)
    words.add_labels(_CLASSES)
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    tools.register()
    overlay.register()
    words.register()
    for hl in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
        hl.append(_refresh)


def unregister():
    for hl in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
        if _refresh in hl:
            hl.remove(_refresh)
    words.unregister()
    overlay.unregister()
    tools.unregister()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    props.unregister()
