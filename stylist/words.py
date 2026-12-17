# SPDX-License-Identifier: GPL-3.0-or-later
"""The lines the artist draws are called curves in curve hair and guides in hair cards. Every shared text says
"guide"; in curve hair it is shown as "curve"."""
import re

import bpy

from . import core

_WORDS = {'guide': 'curve', 'guides': 'curves', 'Guide': 'Curve', 'Guides': 'Curves', 'GUIDE': 'CURVE', 'GUIDES': 'CURVES'}
_RE = re.compile(r'\b(guides?|Guides?|GUIDES?)\b')


def mode(context=None):
    context = context or bpy.context
    try:
        ob = core.get_hair(context)
    except Exception:
        ob = None
    return ob.stylist.mode if ob is not None else None


def say(text, context=None):
    """`text` as the active hair calls its lines."""
    if mode(context) != 'CURVES':
        return text
    return _RE.sub(lambda m: _WORDS[m.group(0)], text)


def _description(cls, context, _properties):
    return say(cls.bl_description, context)


def add_descriptions(classes):
    """Operators whose tooltip mentions guides get a tooltip that follows the hair's mode."""
    for cls in classes:
        if issubclass(cls, bpy.types.Operator) and _RE.search(getattr(cls, 'bl_description', '') or ''):
            cls.description = classmethod(_description)


# Operator names (bl_label) are fixed once registered: these are registered again when the active hair's mode changes
_LABELS = []        # (class, label for hair cards)
_state = {'mode': None}


def add_labels(classes):
    for cls in classes:
        if issubclass(cls, bpy.types.Operator) and _RE.search(cls.bl_label):
            _LABELS.append((cls, cls.bl_label))


def _sync():
    m = mode()
    if m is not None and m != _state['mode']:
        _state['mode'] = m
        for cls, label in _LABELS:
            new = _RE.sub(lambda x: _WORDS[x.group(0)], label) if m == 'CURVES' else label
            if cls.bl_label != new:
                bpy.utils.unregister_class(cls)
                cls.bl_label = new
                bpy.utils.register_class(cls)
    return 0.5


def register():
    _state['mode'] = None
    bpy.app.timers.register(_sync, first_interval=0.2, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_sync):
        bpy.app.timers.unregister(_sync)
    for cls, label in _LABELS:
        cls.bl_label = label
